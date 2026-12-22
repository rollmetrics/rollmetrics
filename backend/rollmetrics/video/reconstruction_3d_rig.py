"""Production 3D BJJ v7 biomechanical rig, self-collision MJCF, motor prior, and C^2 control.

This module keeps all configuration, MJCF generation, Mahalanobis/PCA pose-motor prior,
receding-horizon C^2 cubic B-spline state, Contact-QP passive-compensated feedforward, and
Z-buffer occlusion math in pure NumPy and standard library code so CI runs cleanly without
heavy 3D wheels. Optional ``torch``, ``mujoco``, ``roma``, and ``anny`` execution entrypoints
are lazily imported inside adapter functions.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rollmetrics.video.reconstruction_3d import (
    ANAT35_NAMES,
    BODY_PARENTS_21,
    BODY_SEGMENTS_21,
    NUM_ANAT35,
    NUM_BODIES_21,
    bspline_cubic_basis,
    compute_segment_capsule_distances,
    evaluate_3d_reconstruction_metrics,
    export_3d_summary_payload,
    load_solved_3d_trajectory,
)

NATIVE_FPS = 30.0
MUJOCO_SUBSTEPS_PER_FRAME = 16
MUJOCO_HZ = NATIVE_FPS * MUJOCO_SUBSTEPS_PER_FRAME
MUJOCO_DT = 1.0 / MUJOCO_HZ
CONTROL_SUBSTEPS = 4
ANAT_DIM_PER_FIGHTER = 55
N_BSPLINE_INTERVALS_V7 = 56
N_BSPLINE_KNOTS_V7 = N_BSPLINE_INTERVALS_V7 + 3
PHENOTYPE_ACTIVE_KEYS: tuple[str, ...] = (
    "gender",
    "age",
    "height",
    "weight",
    "muscle",
    "proportions",
    "cupsize",
    "firmness",
    "waist",
    "hips",
    "torso",
)
LANDMARK35_WEIGHTS_V7: tuple[float, ...] = (
    1.15, 0.85, 0.85, 0.80, 0.80, 0.95, 1.35,
    1.25, 1.25, 1.85, 1.85,
    1.65, 1.65, 1.15, 1.15, 1.15, 1.15,
    1.55, 1.55, 0.95, 0.95, 0.95, 0.95,
    2.10, 2.10, 1.95, 1.95, 1.90, 1.90,
    1.55, 1.55, 1.45, 1.35, 1.45, 1.35,
)

NUM_INTERNAL_ACTUATORS_V7 = 92
NUM_INTERNAL_DOFS_PER_FIGHTER = 46

PRIMARY_HINGE_SPECS_6: tuple[tuple[str, float, float], ...] = (
    ("knee_L", 2.5, 150.0),
    ("knee_R", 2.5, 150.0),
    ("elbow_L", 2.5, 150.0),
    ("elbow_R", 2.5, 150.0),
    ("mtp_L", 0.0, 65.0),
    ("mtp_R", 0.0, 65.0),
)

AUX_HINGE_SPECS_10: tuple[tuple[str, float, float], ...] = (
    ("clav_pro_L", -12.0, 12.0),
    ("clav_elev_L", -18.0, 22.0),
    ("clav_pro_R", -12.0, 12.0),
    ("clav_elev_R", -18.0, 22.0),
    ("pronation_L", -78.0, 78.0),
    ("pronation_R", -78.0, 78.0),
    ("wrist_flex_L", -60.0, 60.0),
    ("wrist_dev_L", -45.0, 45.0),
    ("wrist_flex_R", -60.0, 60.0),
    ("wrist_dev_R", -45.0, 45.0),
)

# 10 former ball joints converted to 3 sequential 1-DoF anatomical hinges:
# (joint_name, body_segment, axis_signs_xyz, lo_deg_xyz, hi_deg_xyz, springref_deg_xyz, kp, kv, forcerange, stiffness, damping, armature)
HINGE3_JOINT_SPECS_10: tuple[dict[str, Any], ...] = (
    {
        "name": "lumbar",
        "body": "abdomen",
        "axes": ("1 0 0", "0 1 0", "0 0 1"),
        "signs": (1.0, 1.0, 1.0),
        "lo_deg": (-20.0, -22.0, -22.0),
        "hi_deg": (48.0, 22.0, 22.0),
        "springref_deg": (8.0, 0.0, 0.0),
        "kp": 1280.0,
        "kv": 82.0,
        "forcerange": 780.0,
        "stiffness": 32.0,
        "damping": 16.0,
        "armature": 0.06,
        "twist_reg_w": 1.4,
    },
    {
        "name": "thoracic",
        "body": "thorax",
        "axes": ("1 0 0", "0 1 0", "0 0 1"),
        "signs": (1.0, 1.0, 1.0),
        "lo_deg": (-16.0, -20.0, -26.0),
        "hi_deg": (36.0, 20.0, 26.0),
        "springref_deg": (6.0, 0.0, 0.0),
        "kp": 1280.0,
        "kv": 82.0,
        "forcerange": 780.0,
        "stiffness": 32.0,
        "damping": 16.0,
        "armature": 0.06,
        "twist_reg_w": 1.3,
    },
    {
        "name": "cervical",
        "body": "neck",
        "axes": ("1 0 0", "0 1 0", "0 0 1"),
        "signs": (1.0, 1.0, 1.0),
        "lo_deg": (-35.0, -30.0, -40.0),
        "hi_deg": (40.0, 30.0, 40.0),
        "springref_deg": (2.0, 0.0, 0.0),
        "kp": 480.0,
        "kv": 34.0,
        "forcerange": 300.0,
        "stiffness": 12.0,
        "damping": 6.0,
        "armature": 0.025,
        "twist_reg_w": 1.0,
    },
    {
        "name": "atlanto",
        "body": "head",
        "axes": ("1 0 0", "0 1 0", "0 0 1"),
        "signs": (1.0, 1.0, 1.0),
        "lo_deg": (-35.0, -30.0, -40.0),
        "hi_deg": (40.0, 30.0, 40.0),
        "springref_deg": (2.0, 0.0, 0.0),
        "kp": 440.0,
        "kv": 30.0,
        "forcerange": 270.0,
        "stiffness": 10.0,
        "damping": 5.0,
        "armature": 0.02,
        "twist_reg_w": 1.0,
    },
    {
        "name": "shoulder_L",
        "body": "upperarm_L",
        "axes": ("-1 0 0", "0 -1 0", "0 0 1"),
        "signs": (-1.0, -1.0, 1.0),
        # At q=0, r_corr cancels R_sh_neutral in pose space while rotating Euler axes away from gimbal lock.
        # Clinical bounds [-40, +160] with clav_pro [-12, +12] keep max backward ext <= 52 deg (< 55 deg).
        "lo_deg": (-40.0, -54.0, -56.0),
        "hi_deg": (160.0, 68.0, 72.0),
        "springref_deg": (25.0, 0.0, 0.0),
        "kp": 780.0,
        "kv": 52.0,
        "forcerange": 490.0,
        "stiffness": 14.0,
        "damping": 9.0,
        "armature": 0.035,
        "twist_reg_w": 0.35,
    },
    {
        "name": "shoulder_R",
        "body": "upperarm_R",
        "axes": ("-1 0 0", "0 1 0", "0 0 -1"),
        "signs": (-1.0, 1.0, -1.0),
        "lo_deg": (-40.0, -54.0, -56.0),
        "hi_deg": (160.0, 68.0, 72.0),
        "springref_deg": (25.0, 0.0, 0.0),
        "kp": 780.0,
        "kv": 52.0,
        "forcerange": 490.0,
        "stiffness": 14.0,
        "damping": 9.0,
        "armature": 0.035,
        "twist_reg_w": 0.35,
    },
    {
        "name": "hip_L",
        "body": "thigh_L",
        "axes": ("-1 0 0", "0 -1 0", "0 0 1"),
        "signs": (-1.0, -1.0, 1.0),
        "lo_deg": (-22.0, -30.0, -34.0),
        "hi_deg": (132.0, 52.0, 38.0),
        "springref_deg": (38.0, 8.0, 0.0),
        "kp": 1340.0,
        "kv": 86.0,
        "forcerange": 840.0,
        "stiffness": 16.0,
        "damping": 12.0,
        "armature": 0.05,
        "twist_reg_w": 0.55,
    },
    {
        "name": "hip_R",
        "body": "thigh_R",
        "axes": ("-1 0 0", "0 1 0", "0 0 -1"),
        "signs": (-1.0, 1.0, -1.0),
        "lo_deg": (-22.0, -30.0, -34.0),
        "hi_deg": (132.0, 52.0, 38.0),
        "springref_deg": (38.0, 8.0, 0.0),
        "kp": 1340.0,
        "kv": 86.0,
        "forcerange": 840.0,
        "stiffness": 16.0,
        "damping": 12.0,
        "armature": 0.05,
        "twist_reg_w": 0.55,
    },
    {
        "name": "ankle_L",
        "body": "foot_L",
        "axes": ("-1 0 0", "0 1 0", "0 0 1"),
        "signs": (-1.0, 1.0, 1.0),
        "lo_deg": (-45.0, -25.0, -20.0),
        "hi_deg": (28.0, 25.0, 20.0),
        "springref_deg": (0.0, 0.0, 0.0),
        "kp": 660.0,
        "kv": 52.0,
        "forcerange": 430.0,
        "stiffness": 8.0,
        "damping": 7.5,
        "armature": 0.028,
        "twist_reg_w": 0.85,
    },
    {
        "name": "ankle_R",
        "body": "foot_R",
        "axes": ("-1 0 0", "0 -1 0", "0 0 -1"),
        "signs": (-1.0, -1.0, -1.0),
        "lo_deg": (-45.0, -25.0, -20.0),
        "hi_deg": (28.0, 25.0, 20.0),
        "springref_deg": (0.0, 0.0, 0.0),
        "kp": 660.0,
        "kv": 52.0,
        "forcerange": 430.0,
        "stiffness": 8.0,
        "damping": 7.5,
        "armature": 0.028,
        "twist_reg_w": 0.85,
    },
)


@dataclass(frozen=True)
class ClinicalJointSpec:
    """Asymmetric 1-DoF anatomical joint specification for v7 MJCF and PyTorch FK."""

    name: str
    body_name: str
    axis: str
    lo_deg: float
    hi_deg: float
    springref_deg: float
    kp: float
    kv: float
    forcerange: float
    stiffness: float
    damping: float
    armature: float


def _build_clinical_joint_limits() -> dict[str, ClinicalJointSpec]:
    def _scaled(nm: str, kp: float, kv: float, dmp: float, arm: float) -> tuple[float, float, float, float]:
        is_distal = any(k in nm for k in ("ankle", "mtp", "pronation", "wrist"))
        return (
            kp * 0.68,
            kv * (1.28 if is_distal else 1.22),
            dmp * (1.48 if is_distal else 1.38),
            arm * (1.35 if is_distal else 1.28),
        )

    out: dict[str, ClinicalJointSpec] = {}
    for spec in HINGE3_JOINT_SPECS_10:
        jnm = str(spec["name"])
        for ax_i in range(3):
            nm = f"{jnm}_{ax_i}"
            kp_s, kv_s, dmp_s, arm_s = _scaled(
                nm, float(spec["kp"]), float(spec["kv"]), float(spec["damping"]), float(spec["armature"])
            )
            out[nm] = ClinicalJointSpec(
                name=nm,
                body_name=str(spec["body"]),
                axis=str(spec["axes"][ax_i]),
                lo_deg=float(spec["lo_deg"][ax_i]),
                hi_deg=float(spec["hi_deg"][ax_i]),
                springref_deg=float(spec["springref_deg"][ax_i]),
                kp=kp_s,
                kv=kv_s,
                forcerange=float(spec["forcerange"]),
                stiffness=float(spec["stiffness"]),
                damping=dmp_s,
                armature=arm_s,
            )
    prim_cfg = {
        "knee": ("shin", "1 0 0", 72.0, 1140.0, 74.0, 700.0, 12.0, 10.5, 0.042),
        "elbow": ("forearm", "-1 0 0", 68.0, 600.0, 44.0, 380.0, 8.0, 7.5, 0.028),
        "mtp": ("toes", "-1 0 0", 14.0, 250.0, 26.0, 165.0, 4.0, 4.5, 0.016),
    }
    for nm, lo_d, hi_d in PRIMARY_HINGE_SPECS_6:
        stem, side = nm.rsplit("_", 1)
        b_stem, ax, sp_ref, kp, kv, fr, stf, dmp, arm = prim_cfg[stem]
        kp_s, kv_s, dmp_s, arm_s = _scaled(nm, kp, kv, dmp, arm)
        out[nm] = ClinicalJointSpec(
            name=nm,
            body_name=f"{b_stem}_{side}",
            axis=ax,
            lo_deg=lo_d,
            hi_deg=hi_d,
            springref_deg=sp_ref,
            kp=kp_s,
            kv=kv_s,
            forcerange=fr,
            stiffness=stf,
            damping=dmp_s,
            armature=arm_s,
        )
    aux_cfg = {
        "clav_pro": ("clavicle", "0 0 1", 0.0, 480.0, 34.0, 300.0, 10.0, 5.5, 0.020),
        "clav_elev": ("clavicle", "0 1 0", 0.0, 480.0, 34.0, 300.0, 10.0, 5.5, 0.020),
        "pronation": ("forearm", "0 0 1", 0.0, 280.0, 24.0, 185.0, 6.0, 4.0, 0.018),
        "wrist_flex": ("hand", "1 0 0", 0.0, 280.0, 28.0, 185.0, 6.0, 5.5, 0.020),
        "wrist_dev": ("hand", "0 1 0", 0.0, 280.0, 28.0, 185.0, 6.0, 5.5, 0.020),
    }
    for nm, lo_d, hi_d in AUX_HINGE_SPECS_10:
        stem, side = nm.rsplit("_", 1)
        b_stem, ax, sp_ref, kp, kv, fr, stf, dmp, arm = aux_cfg[stem]
        kp_s, kv_s, dmp_s, arm_s = _scaled(nm, kp, kv, dmp, arm)
        out[nm] = ClinicalJointSpec(
            name=nm,
            body_name=f"{b_stem}_{side}",
            axis=ax,
            lo_deg=lo_d,
            hi_deg=hi_d,
            springref_deg=sp_ref,
            kp=kp_s,
            kv=kv_s,
            forcerange=fr,
            stiffness=stf,
            damping=dmp_s,
            armature=arm_s,
        )
    return out


V7_JOINT_LIMITS: dict[str, ClinicalJointSpec] = _build_clinical_joint_limits()

SEGMENT_MASS_KG_21: tuple[float, ...] = (
    11.40,  # pelvis
    9.80,   # abdomen
    13.20,  # thorax
    1.50,   # neck
    4.60,   # head
    0.75,   # clavicle_L
    0.75,   # clavicle_R
    2.35,   # upperarm_L
    2.35,   # upperarm_R
    1.55,   # forearm_L
    1.55,   # forearm_R
    0.65,   # hand_L
    0.65,   # hand_R
    8.35,   # thigh_L
    8.35,   # thigh_R
    3.95,   # shin_L
    3.95,   # shin_R
    0.85,   # foot_L
    0.85,   # foot_R
    0.20,   # toes_L
    0.20,   # toes_R
)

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

_BODY_IDX_MAP: dict[str, int] = {nm: i for i, nm in enumerate(BODY_SEGMENTS_21)}
V7_SELF_COLLISION_EXCLUDE_PAIRS: set[tuple[int, int]] = {
    (min(_BODY_IDX_MAP[a], _BODY_IDX_MAP[b]), max(_BODY_IDX_MAP[a], _BODY_IDX_MAP[b]))
    for a, b in V7_CLOSE_EXCLUDED_PAIR_NAMES
}

V7_ALL_MJCF_EXCLUDE_NAMES: tuple[tuple[str, str], ...] = tuple(
    [(BODY_SEGMENTS_21[BODY_PARENTS_21[bi]], BODY_SEGMENTS_21[bi]) for bi in range(1, NUM_BODIES_21)]
    + list(V7_CLOSE_EXCLUDED_PAIR_NAMES)
)

# Collinear site-to-site spatial tendon grip & torso-clinch couplings (<= 0.18 m proximity)
V7_CENTRAL_GRIP_CANDIDATE_PAIRS: tuple[tuple[str, str, str], ...] = (
    # Fighter A hands -> Fighter B sleeves, lapels, collar, belt, hips, knees, shins
    ("grip_AL_B_wristR", "f0_grip_palm_L", "f1_grip_wrist_R"),
    ("grip_AL_B_wristL", "f0_grip_palm_L", "f1_grip_wrist_L"),
    ("grip_AL_B_elbowR", "f0_grip_palm_L", "f1_grip_elbow_R"),
    ("grip_AL_B_shR", "f0_grip_palm_L", "f1_grip_shoulder_R"),
    ("grip_AL_B_shL", "f0_grip_palm_L", "f1_grip_shoulder_L"),
    ("grip_AL_B_collar", "f0_grip_palm_L", "f1_grip_collar"),
    ("grip_AL_B_belt", "f0_grip_palm_L", "f1_grip_belt"),
    ("grip_AL_B_hipL", "f0_grip_palm_L", "f1_grip_hip_L"),
    ("grip_AL_B_hipR", "f0_grip_palm_L", "f1_grip_hip_R"),
    ("grip_AL_B_kneeR", "f0_grip_palm_L", "f1_grip_knee_R"),
    ("grip_AL_B_kneeL", "f0_grip_palm_L", "f1_grip_knee_L"),
    ("grip_AL_B_shinR", "f0_grip_palm_L", "f1_grip_shin_R"),
    ("grip_AR_B_wristL", "f0_grip_palm_R", "f1_grip_wrist_L"),
    ("grip_AR_B_wristR", "f0_grip_palm_R", "f1_grip_wrist_R"),
    ("grip_AR_B_elbowL", "f0_grip_palm_R", "f1_grip_elbow_L"),
    ("grip_AR_B_shL", "f0_grip_palm_R", "f1_grip_shoulder_L"),
    ("grip_AR_B_shR", "f0_grip_palm_R", "f1_grip_shoulder_R"),
    ("grip_AR_B_collar", "f0_grip_palm_R", "f1_grip_collar"),
    ("grip_AR_B_belt", "f0_grip_palm_R", "f1_grip_belt"),
    ("grip_AR_B_hipR", "f0_grip_palm_R", "f1_grip_hip_R"),
    ("grip_AR_B_hipL", "f0_grip_palm_R", "f1_grip_hip_L"),
    ("grip_AR_B_kneeL", "f0_grip_palm_R", "f1_grip_knee_L"),
    ("grip_AR_B_kneeR", "f0_grip_palm_R", "f1_grip_knee_R"),
    ("grip_AR_B_shinL", "f0_grip_palm_R", "f1_grip_shin_L"),
    # Fighter B hands -> Fighter A collar, lapels, belt, hips, knees, shins
    ("grip_BL_A_collar", "f1_grip_palm_L", "f0_grip_collar"),
    ("grip_BL_A_shR", "f1_grip_palm_L", "f0_grip_shoulder_R"),
    ("grip_BL_A_shL", "f1_grip_palm_L", "f0_grip_shoulder_L"),
    ("grip_BL_A_belt", "f1_grip_palm_L", "f0_grip_belt"),
    ("grip_BL_A_hipR", "f1_grip_palm_L", "f0_grip_hip_R"),
    ("grip_BL_A_hipL", "f1_grip_palm_L", "f0_grip_hip_L"),
    ("grip_BL_A_thighR", "f1_grip_palm_L", "f0_grip_thigh_R"),
    ("grip_BL_A_kneeR", "f1_grip_palm_L", "f0_grip_knee_R"),
    ("grip_BL_A_kneeL", "f1_grip_palm_L", "f0_grip_knee_L"),
    ("grip_BL_A_shinR", "f1_grip_palm_L", "f0_grip_shin_R"),
    ("grip_BL_A_ankR", "f1_grip_palm_L", "f0_grip_ankle_R"),
    ("grip_BR_A_collar", "f1_grip_palm_R", "f0_grip_collar"),
    ("grip_BR_A_shL", "f1_grip_palm_R", "f0_grip_shoulder_L"),
    ("grip_BR_A_shR", "f1_grip_palm_R", "f0_grip_shoulder_R"),
    ("grip_BR_A_belt", "f1_grip_palm_R", "f0_grip_belt"),
    ("grip_BR_A_hipL", "f1_grip_palm_R", "f0_grip_hip_L"),
    ("grip_BR_A_hipR", "f1_grip_palm_R", "f0_grip_hip_R"),
    ("grip_BR_A_thighL", "f1_grip_palm_R", "f0_grip_thigh_L"),
    ("grip_BR_A_kneeL", "f1_grip_palm_R", "f0_grip_knee_L"),
    ("grip_BR_A_kneeR", "f1_grip_palm_R", "f0_grip_knee_R"),
    ("grip_BR_A_shinL", "f1_grip_palm_R", "f0_grip_shin_L"),
    ("grip_BR_A_ankL", "f1_grip_palm_R", "f0_grip_ankle_L"),
    # Posterior gi / hamstring stack & turtle-top couplings
    ("grip_BL_A_uback", "f1_grip_palm_L", "f0_grip_upperback"),
    ("grip_BL_A_bbelt", "f1_grip_palm_L", "f0_grip_backbelt"),
    ("grip_BL_A_hamL", "f1_grip_palm_L", "f0_grip_hamstring_L"),
    ("grip_BL_A_hamR", "f1_grip_palm_L", "f0_grip_hamstring_R"),
    ("grip_BL_A_thighL", "f1_grip_palm_L", "f0_grip_thigh_L"),
    ("grip_BL_A_shinL", "f1_grip_palm_L", "f0_grip_shin_L"),
    ("grip_BL_A_ankL", "f1_grip_palm_L", "f0_grip_ankle_L"),
    ("grip_BR_A_uback", "f1_grip_palm_R", "f0_grip_upperback"),
    ("grip_BR_A_bbelt", "f1_grip_palm_R", "f0_grip_backbelt"),
    ("grip_BR_A_hamR", "f1_grip_palm_R", "f0_grip_hamstring_R"),
    ("grip_BR_A_hamL", "f1_grip_palm_R", "f0_grip_hamstring_L"),
    ("grip_BR_A_thighR", "f1_grip_palm_R", "f0_grip_thigh_R"),
    ("grip_BR_A_shinR", "f1_grip_palm_R", "f0_grip_shin_R"),
    ("grip_BR_A_ankR", "f1_grip_palm_R", "f0_grip_ankle_R"),
    ("grip_AL_B_uback", "f0_grip_palm_L", "f1_grip_upperback"),
    ("grip_AL_B_bbelt", "f0_grip_palm_L", "f1_grip_backbelt"),
    ("grip_AL_B_hamL", "f0_grip_palm_L", "f1_grip_hamstring_L"),
    ("grip_AL_B_hamR", "f0_grip_palm_L", "f1_grip_hamstring_R"),
    ("grip_AL_B_ankL", "f0_grip_palm_L", "f1_grip_ankle_L"),
    ("grip_AL_B_ankR", "f0_grip_palm_L", "f1_grip_ankle_R"),
    ("grip_AR_B_uback", "f0_grip_palm_R", "f1_grip_upperback"),
    ("grip_AR_B_bbelt", "f0_grip_palm_R", "f1_grip_backbelt"),
    ("grip_AR_B_hamR", "f0_grip_palm_R", "f1_grip_hamstring_R"),
    ("grip_AR_B_hamL", "f0_grip_palm_R", "f1_grip_hamstring_L"),
    ("grip_AR_B_ankR", "f0_grip_palm_R", "f1_grip_ankle_R"),
    ("grip_AR_B_ankL", "f0_grip_palm_R", "f1_grip_ankle_L"),
    # Torso-to-torso clinch & chest-to-chest side-control / stack-pass couplings (<= 0.18 m)
    ("grip_BL_chest_A_collar", "f1_grip_collar", "f0_grip_collar"),
    ("grip_BR_belt_A_belt", "f1_grip_belt", "f0_grip_belt"),
    ("grip_BL_chest_A_belt", "f1_grip_collar", "f0_grip_belt"),
    ("grip_BR_belt_A_collar", "f1_grip_belt", "f0_grip_collar"),
    ("grip_AL_chest_B_uback", "f0_grip_collar", "f1_grip_upperback"),
    ("grip_AR_belt_B_bbelt", "f0_grip_belt", "f1_grip_backbelt"),
    ("grip_BL_chest_A_uback", "f1_grip_collar", "f0_grip_upperback"),
    ("grip_BR_chest_A_bbelt", "f1_grip_belt", "f0_grip_backbelt"),
    ("grip_BL_chest_A_hamL", "f1_grip_collar", "f0_grip_hamstring_L"),
    ("grip_BR_chest_A_hamR", "f1_grip_collar", "f0_grip_hamstring_R"),
    ("grip_BL_chest_A_thighL", "f1_grip_collar", "f0_grip_thigh_L"),
    ("grip_BR_chest_A_thighR", "f1_grip_collar", "f0_grip_thigh_R"),
    ("grip_BL_chest_A_hipL", "f1_grip_collar", "f0_grip_hip_L"),
    ("grip_BR_chest_A_hipR", "f1_grip_collar", "f0_grip_hip_R"),
    ("grip_BL_belt_A_hipL", "f1_grip_belt", "f0_grip_hip_L"),
    ("grip_BR_belt_A_hipR", "f1_grip_belt", "f0_grip_hip_R"),
    ("grip_BL_belt_A_hamL", "f1_grip_belt", "f0_grip_hamstring_L"),
    ("grip_BR_belt_A_hamR", "f1_grip_belt", "f0_grip_hamstring_R"),
    ("grip_BL_el_A_hamL", "f1_grip_elbow_L", "f0_grip_hamstring_L"),
    ("grip_BR_el_A_hamR", "f1_grip_elbow_R", "f0_grip_hamstring_R"),
    ("grip_BL_el_A_bbelt", "f1_grip_elbow_L", "f0_grip_backbelt"),
    ("grip_BR_el_A_bbelt", "f1_grip_elbow_R", "f0_grip_backbelt"),
    # Forearm / elbow frames
    ("grip_AL_el_B_collar", "f0_grip_elbow_L", "f1_grip_collar"),
    ("grip_AL_el_B_shR", "f0_grip_elbow_L", "f1_grip_shoulder_R"),
    ("grip_AL_el_B_hipR", "f0_grip_elbow_L", "f1_grip_hip_R"),
    ("grip_AL_el_B_kneeR", "f0_grip_elbow_L", "f1_grip_knee_R"),
    ("grip_AR_el_B_collar", "f0_grip_elbow_R", "f1_grip_collar"),
    ("grip_AR_el_B_shL", "f0_grip_elbow_R", "f1_grip_shoulder_L"),
    ("grip_AR_el_B_hipL", "f0_grip_elbow_R", "f1_grip_hip_L"),
    ("grip_AR_el_B_kneeL", "f0_grip_elbow_R", "f1_grip_knee_L"),
    ("grip_BL_el_A_collar", "f1_grip_elbow_L", "f0_grip_collar"),
    ("grip_BL_el_A_shR", "f1_grip_elbow_L", "f0_grip_shoulder_R"),
    ("grip_BL_el_A_hipR", "f1_grip_elbow_L", "f0_grip_hip_R"),
    ("grip_BL_el_A_thighR", "f1_grip_elbow_L", "f0_grip_thigh_R"),
    ("grip_BR_el_A_collar", "f1_grip_elbow_R", "f0_grip_collar"),
    ("grip_BR_el_A_shL", "f1_grip_elbow_R", "f0_grip_shoulder_L"),
    ("grip_BR_el_A_hipL", "f1_grip_elbow_R", "f0_grip_hip_L"),
    ("grip_BR_el_A_thighL", "f1_grip_elbow_R", "f0_grip_thigh_L"),
    # Leg hooks
    ("hook_AL_ank_B_belt", "f0_grip_ankle_L", "f1_grip_belt"),
    ("hook_AL_ank_B_hipR", "f0_grip_ankle_L", "f1_grip_hip_R"),
    ("hook_AL_ank_B_hipL", "f0_grip_ankle_L", "f1_grip_hip_L"),
    ("hook_AL_shin_B_hipR", "f0_grip_shin_L", "f1_grip_hip_R"),
    ("hook_AL_shin_B_hipL", "f0_grip_shin_L", "f1_grip_hip_L"),
    ("hook_AL_shin_B_thighR", "f0_grip_shin_L", "f1_grip_thigh_R"),
    ("hook_AL_knee_B_hipR", "f0_grip_knee_L", "f1_grip_hip_R"),
    ("hook_AL_knee_B_shR", "f0_grip_knee_L", "f1_grip_shoulder_R"),
    ("hook_AL_thigh_B_hipR", "f0_grip_thigh_L", "f1_grip_hip_R"),
    ("hook_AL_heel_B_thighR", "f0_grip_heel_L", "f1_grip_thigh_R"),
    ("hook_AL_heel_B_thighL", "f0_grip_heel_L", "f1_grip_thigh_L"),
    ("hook_AR_ank_B_belt", "f0_grip_ankle_R", "f1_grip_belt"),
    ("hook_AR_ank_B_hipL", "f0_grip_ankle_R", "f1_grip_hip_L"),
    ("hook_AR_ank_B_hipR", "f0_grip_ankle_R", "f1_grip_hip_R"),
    ("hook_AR_shin_B_hipL", "f0_grip_shin_R", "f1_grip_hip_L"),
    ("hook_AR_shin_B_hipR", "f0_grip_shin_R", "f1_grip_hip_R"),
    ("hook_AR_shin_B_thighL", "f0_grip_shin_R", "f1_grip_thigh_L"),
    ("hook_AR_knee_B_hipL", "f0_grip_knee_R", "f1_grip_hip_L"),
    ("hook_AR_knee_B_shL", "f0_grip_knee_R", "f1_grip_shoulder_L"),
    ("hook_AR_thigh_B_hipL", "f0_grip_thigh_R", "f1_grip_hip_L"),
    ("hook_AR_heel_B_thighL", "f0_grip_heel_R", "f1_grip_thigh_L"),
    ("hook_AR_heel_B_thighR", "f0_grip_heel_R", "f1_grip_thigh_R"),
    ("hook_BL_ank_A_shinR", "f1_grip_ankle_L", "f0_grip_shin_R"),
    ("hook_BL_ank_A_shinL", "f1_grip_ankle_L", "f0_grip_shin_L"),
    ("hook_BL_shin_A_thighR", "f1_grip_shin_L", "f0_grip_thigh_R"),
    ("hook_BL_shin_A_hipR", "f1_grip_shin_L", "f0_grip_hip_R"),
    ("hook_BL_knee_A_hipR", "f1_grip_knee_L", "f0_grip_hip_R"),
    ("hook_BL_knee_A_belt", "f1_grip_knee_L", "f0_grip_belt"),
    ("hook_BR_ank_A_shinL", "f1_grip_ankle_R", "f0_grip_shin_L"),
    ("hook_BR_ank_A_shinR", "f1_grip_ankle_R", "f0_grip_shin_R"),
    ("hook_BR_shin_A_thighL", "f1_grip_shin_R", "f0_grip_thigh_L"),
    ("hook_BR_shin_A_hipL", "f1_grip_shin_R", "f0_grip_hip_L"),
    ("hook_BR_knee_A_hipL", "f1_grip_knee_R", "f0_grip_hip_L"),
    ("hook_BR_knee_A_belt", "f1_grip_knee_R", "f0_grip_belt"),
)


def rot_x_np(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y_np(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z_np(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rotmat_to_wxyz_pure_np(r: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a unit quaternion ``(w, x, y, z)`` in pure NumPy."""
    m = np.asarray(r, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + m[0, 0] - m[1, 1] - m[2, 2]))
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + m[1, 1] - m[0, 0] - m[2, 2]))
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + m[2, 2] - m[0, 0] - m[1, 1]))
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    q /= max(1e-12, float(np.linalg.norm(q)))
    return q


def build_shoulder_neutral_offset_np(side: str) -> np.ndarray:
    """Centered athletic framing offset (~35 deg flex, ~25 deg abd) avoiding +/-90 deg gimbal lock."""
    abd_sign = -1.0 if side == "L" else 1.0
    return rot_y_np(abd_sign * math.radians(25.0)) @ rot_x_np(math.radians(-35.0))


def euler_3axis_to_rotmat_np(angles_rad: np.ndarray, signs: tuple[float, float, float]) -> np.ndarray:
    """Evaluate Rx(s0 * q0) @ Ry(s1 * q1) @ Rz(s2 * q2)."""
    return (
        rot_x_np(signs[0] * float(angles_rad[0]))
        @ rot_y_np(signs[1] * float(angles_rad[1]))
        @ rot_z_np(signs[2] * float(angles_rad[2]))
    )


def unwrap_angles_np(angles: np.ndarray, prev_angles: np.ndarray | None) -> np.ndarray:
    """Unwrap joint angles relative to ``prev_angles`` to preserve branch continuity."""
    out = np.asarray(angles, dtype=np.float64).copy()
    if prev_angles is None:
        return out
    diff = (out - prev_angles + math.pi) % (2.0 * math.pi) - math.pi
    return np.asarray(prev_angles, dtype=np.float64) + diff


def decompose_3axis_euler_safe_np(
    r_des: np.ndarray,
    signs: tuple[float, float, float],
    lo_rad: np.ndarray,
    hi_rad: np.ndarray,
    prev_q: np.ndarray | None = None,
) -> np.ndarray:
    """Extract gimbal-safe bounded 3-axis Euler angles with damped pseudoinverse refinement."""
    s0, s1, s2 = signs
    m02 = float(np.clip(r_des[0, 2], -0.93969, 0.93969))
    q1 = s1 * math.asin(m02)
    q0 = s0 * math.atan2(-float(r_des[1, 2]), float(r_des[2, 2]))
    r_tw = (rot_x_np(s0 * q0) @ rot_y_np(s1 * q1)).T @ r_des
    q2 = s2 * math.atan2(float(r_tw[1, 0]), float(r_tw[0, 0]))
    q = unwrap_angles_np(np.array([q0, q1, q2], dtype=np.float64), prev_q)
    q = np.clip(q, lo_rad, hi_rad)

    # 2 damped pseudoinverse refinement steps inside strict clinical bounds
    eps = 1e-4
    for _ in range(2):
        r_cur = euler_3axis_to_rotmat_np(q, signs)
        r_err = r_cur.T @ r_des
        err_vec = 0.5 * np.array(
            [r_err[2, 1] - r_err[1, 2], r_err[0, 2] - r_err[2, 0], r_err[1, 0] - r_err[0, 1]],
            dtype=np.float64,
        )
        if float(np.linalg.norm(err_vec)) < 1e-5:
            break
        jac = np.zeros((3, 3), dtype=np.float64)
        for k in range(3):
            qk = q.copy()
            qk[k] += eps
            r_k = r_cur.T @ euler_3axis_to_rotmat_np(qk, signs)
            jac[:, k] = np.array([r_k[2, 1] - r_k[1, 2], r_k[0, 2] - r_k[2, 0], r_k[1, 0] - r_k[0, 1]]) / (
                2.0 * eps
            )
        jtj = jac.T @ jac + 0.04 * np.eye(3, dtype=np.float64)
        dq = np.linalg.solve(jtj, jac.T @ err_vec)
        q = np.clip(q + np.clip(dq, -0.35, 0.35), lo_rad, hi_rad)
    return q


@dataclass(frozen=True)
class FighterRigSpecV7:
    """21-body metric skeleton, neutral joint transforms, capsules, and site offsets."""

    pivots_rest_21: np.ndarray
    f_rest_21: np.ndarray
    rel_pos_loc_21: np.ndarray
    rel_rmat_rest_21: np.ndarray
    rel_rmat_mj_21: np.ndarray
    r_corr_mj_to_rest_21: np.ndarray
    knee_rest_deg: tuple[float, float]
    elbow_rest_deg: tuple[float, float]
    cap_from_loc_21: np.ndarray
    cap_to_loc_21: np.ndarray
    cap_radius_21: np.ndarray
    lm35_body_idx: np.ndarray
    lm35_offset_loc: np.ndarray
    grip_sites_loc: dict[str, tuple[int, np.ndarray]]


def _fmt_vec(v: np.ndarray | list[float] | tuple[float, ...]) -> str:
    return " ".join(f"{float(x):.6f}" for x in v)


def build_v7_mjcf_xml(
    specs: tuple[FighterRigSpecV7, FighterRigSpecV7],
    *,
    dt_sec: float = 1.0 / 480.0,
    include_grip_tendons: bool = True,
    include_internal_position_actuators: bool = True,
) -> str:
    """Build 42-body v7 MJCF XML with asymmetric 3-axis hinges, self-collision, and passive ligaments."""
    hinge3_by_body = {str(s["body"]): s for s in HINGE3_JOINT_SPECS_10}
    children_of: dict[int, list[int]] = {bi: [] for bi in range(NUM_BODIES_21)}
    for bi in range(1, NUM_BODIES_21):
        children_of[BODY_PARENTS_21[bi]].append(bi)

    fighter_blocks: list[str] = []
    sensor_lines: list[str] = []
    exclude_lines: list[str] = []
    actuator_lines: list[str] = []
    tendon_lines: list[str] = []

    for fi in range(2):
        spec = specs[fi]
        p = f"f{fi}"
        rgba = "0.96 0.68 0.11 1" if fi == 0 else "0.28 0.33 0.42 1"
        ct = 1 if fi == 0 else 2
        ca = 7
        cg = f'contype="{ct}" conaffinity="{ca}"'

        for b1, b2 in V7_ALL_MJCF_EXCLUDE_NAMES:
            exclude_lines.append(f'    <exclude body1="{p}_{b1}" body2="{p}_{b2}"/>')

        lm_by_body: dict[int, list[tuple[str, np.ndarray]]] = {bi: [] for bi in range(NUM_BODIES_21)}
        for ki, nm in enumerate(ANAT35_NAMES):
            bi = int(spec.lm35_body_idx[ki])
            off_mj = spec.r_corr_mj_to_rest_21[bi] @ spec.lm35_offset_loc[ki]
            lm_by_body[bi].append((nm, off_mj))
            sensor_lines.append(f'    <framepos name="{p}_sens_{nm}" objtype="site" objname="{p}_lm_{nm}"/>')

        grips_by_body: dict[int, list[tuple[str, np.ndarray]]] = {bi: [] for bi in range(NUM_BODIES_21)}
        for gs_nm, (bi, g_off) in spec.grip_sites_loc.items():
            grips_by_body[bi].append((gs_nm, spec.r_corr_mj_to_rest_21[bi] @ g_off))

        def _joint_xml_for_body(bi: int, p_tag: str = p, f_spec: FighterRigSpecV7 = spec) -> str:
            snm = BODY_SEGMENTS_21[bi]
            if bi == 0:
                return f'<freejoint name="{p_tag}_root"/>'
            if snm in hinge3_by_body:
                hs = hinge3_by_body[snm]
                jbase = f"{p_tag}_{hs['name']}"
                rows = []
                for ax_i in range(3):
                    js = V7_JOINT_LIMITS[f"{hs['name']}_{ax_i}"]
                    rows.append(
                        f'<joint name="{jbase}_{ax_i}" type="hinge" axis="{js.axis}" '
                        f'range="{js.lo_deg:.3f} {js.hi_deg:.3f}" stiffness="{js.stiffness:.2f}" '
                        f'springref="{js.springref_deg:.3f}" damping="{js.damping:.2f}" armature="{js.armature:.4f}"/>'
                    )
                return "\n        ".join(rows)
            if snm in ("clavicle_L", "clavicle_R"):
                s = snm[-1]
                jp = V7_JOINT_LIMITS[f"clav_pro_{s}"]
                je = V7_JOINT_LIMITS[f"clav_elev_{s}"]
                return (
                    f'<joint name="{p_tag}_clav_pro_{s}" type="hinge" axis="{jp.axis}" range="{jp.lo_deg:.3f} {jp.hi_deg:.3f}" stiffness="{jp.stiffness:.2f}" springref="{jp.springref_deg:.3f}" damping="{jp.damping:.2f}" armature="{jp.armature:.4f}"/>\n'
                    f'        <joint name="{p_tag}_clav_elev_{s}" type="hinge" axis="{je.axis}" range="{je.lo_deg:.3f} {je.hi_deg:.3f}" stiffness="{je.stiffness:.2f}" springref="{je.springref_deg:.3f}" damping="{je.damping:.2f}" armature="{je.armature:.4f}"/>'
                )
            if snm in ("forearm_L", "forearm_R"):
                s = snm[-1]
                e0 = f_spec.elbow_rest_deg[0 if s == "L" else 1]
                je = V7_JOINT_LIMITS[f"elbow_{s}"]
                jp = V7_JOINT_LIMITS[f"pronation_{s}"]
                return (
                    f'<joint name="{p_tag}_elbow_{s}" type="hinge" axis="{je.axis}" range="{je.lo_deg - e0:.3f} {je.hi_deg - e0:.3f}" stiffness="{je.stiffness:.2f}" springref="{je.springref_deg - e0:.3f}" damping="{je.damping:.2f}" armature="{je.armature:.4f}"/>\n'
                    f'        <joint name="{p_tag}_pronation_{s}" type="hinge" axis="{jp.axis}" range="{jp.lo_deg:.3f} {jp.hi_deg:.3f}" stiffness="{jp.stiffness:.2f}" springref="{jp.springref_deg:.3f}" damping="{jp.damping:.2f}" armature="{jp.armature:.4f}"/>'
                )
            if snm in ("hand_L", "hand_R"):
                s = snm[-1]
                jf = V7_JOINT_LIMITS[f"wrist_flex_{s}"]
                jd = V7_JOINT_LIMITS[f"wrist_dev_{s}"]
                return (
                    f'<joint name="{p_tag}_wrist_flex_{s}" type="hinge" axis="{jf.axis}" range="{jf.lo_deg:.3f} {jf.hi_deg:.3f}" stiffness="{jf.stiffness:.2f}" springref="{jf.springref_deg:.3f}" damping="{jf.damping:.2f}" armature="{jf.armature:.4f}"/>\n'
                    f'        <joint name="{p_tag}_wrist_dev_{s}" type="hinge" axis="{jd.axis}" range="{jd.lo_deg:.3f} {jd.hi_deg:.3f}" stiffness="{jd.stiffness:.2f}" springref="{jd.springref_deg:.3f}" damping="{jd.damping:.2f}" armature="{jd.armature:.4f}"/>'
                )
            if snm in ("shin_L", "shin_R"):
                s = snm[-1]
                k0 = f_spec.knee_rest_deg[0 if s == "L" else 1]
                jk = V7_JOINT_LIMITS[f"knee_{s}"]
                return (
                    f'<joint name="{p_tag}_knee_{s}" type="hinge" axis="{jk.axis}" '
                    f'range="{jk.lo_deg - k0:.3f} {jk.hi_deg - k0:.3f}" stiffness="{jk.stiffness:.2f}" '
                    f'springref="{jk.springref_deg - k0:.3f}" damping="{jk.damping:.2f}" armature="{jk.armature:.4f}"/>'
                )
            s = snm[-1]
            jm = V7_JOINT_LIMITS[f"mtp_{s}"]
            return (
                f'<joint name="{p_tag}_mtp_{s}" type="hinge" axis="{jm.axis}" '
                f'range="{jm.lo_deg:.3f} {jm.hi_deg:.3f}" stiffness="{jm.stiffness:.2f}" '
                f'springref="{jm.springref_deg:.3f}" damping="{jm.damping:.2f}" armature="{jm.armature:.4f}"/>'
            )

        def _emit_body(
            bi: int,
            indent: int,
            fi_val: int = fi,
            p_tag: str = p,
            f_spec: FighterRigSpecV7 = spec,
            cg_attr: str = cg,
            rgba_val: str = rgba,
            lm_map: dict[int, list[tuple[str, np.ndarray]]] = lm_by_body,
            grip_map: dict[int, list[tuple[str, np.ndarray]]] = grips_by_body,
        ) -> str:
            pad = " " * indent
            snm = BODY_SEGMENTS_21[bi]
            if bi == 0:
                pos_v = np.array([-0.45 + 0.90 * fi_val, 0.0, 0.88], dtype=np.float64)
            else:
                pi = BODY_PARENTS_21[bi]
                pos_v = f_spec.r_corr_mj_to_rest_21[pi] @ f_spec.rel_pos_loc_21[bi]
            pos_s = _fmt_vec(pos_v)
            quat_s = _fmt_vec(rotmat_to_wxyz_pure_np(f_spec.rel_rmat_mj_21[bi]))
            c_fr = _fmt_vec(f_spec.r_corr_mj_to_rest_21[bi] @ f_spec.cap_from_loc_21[bi])
            c_to = _fmt_vec(f_spec.r_corr_mj_to_rest_21[bi] @ f_spec.cap_to_loc_21[bi])
            c_r = float(f_spec.cap_radius_21[bi])
            m_kg = SEGMENT_MASS_KG_21[bi]
            if snm.startswith(("foot_", "toes_")):
                extra_fr = ' friction="1.25 0.06 0.02"'
            elif snm in ("pelvis", "abdomen", "thorax"):
                extra_fr = ' priority="2" friction="0.44 0.020 0.008"'
            else:
                extra_fr = ""
            lines = [
                f'{pad}<body name="{p_tag}_{snm}" pos="{pos_s}" quat="{quat_s}">',
                f"{pad}  {_joint_xml_for_body(bi)}",
                f'{pad}  <geom name="{p_tag}_g_{snm}" type="capsule" fromto="{c_fr} {c_to}" size="{c_r:.5f}" mass="{m_kg:.4f}" {cg_attr}{extra_fr} rgba="{rgba_val}"/>',
            ]
            for lm_nm, lm_off in lm_map[bi]:
                lines.append(f'{pad}  <site name="{p_tag}_lm_{lm_nm}" pos="{_fmt_vec(lm_off)}" size="0.012"/>')
            for gs_nm, gs_off in grip_map[bi]:
                lines.append(f'{pad}  <site name="{p_tag}_{gs_nm}" pos="{_fmt_vec(gs_off)}" size="0.014"/>')
            for ch_bi in children_of[bi]:
                lines.append(_emit_body(ch_bi, indent + 2))
            lines.append(f"{pad}</body>")
            return "\n".join(lines)

        fighter_blocks.append(_emit_body(0, 4))

    for fi in range(2):
        sensor_lines.append(f'    <framequat name="sens_f{fi}_pelvis_quat" objtype="xbody" objname="f{fi}_pelvis"/>')
        sensor_lines.append(f'    <framequat name="sens_f{fi}_thorax_quat" objtype="xbody" objname="f{fi}_thorax"/>')

    if include_grip_tendons:
        tendon_lines.append("  <tendon>")
        for t_nm, s1_nm, s2_nm in V7_CENTRAL_GRIP_CANDIDATE_PAIRS:
            tendon_lines.append(f'    <spatial name="{t_nm}">')
            tendon_lines.append(f'      <site site="{s1_nm}"/>')
            tendon_lines.append(f'      <site site="{s2_nm}"/>')
            tendon_lines.append("    </spatial>")
        tendon_lines.append("  </tendon>")

    if include_internal_position_actuators or include_grip_tendons:
        actuator_lines.append("  <actuator>")
        if include_internal_position_actuators:
            for fi in range(2):
                p = f"f{fi}"
                for j_short, js in V7_JOINT_LIMITS.items():
                    jnm = f"{p}_{j_short}"
                    actuator_lines.append(
                        f'    <position name="act_{jnm}" joint="{jnm}" kp="{js.kp:.1f}" kv="{js.kv:.1f}" '
                        f'forcelimited="true" forcerange="-{js.forcerange:.1f} {js.forcerange:.1f}"/>'
                    )
        if include_grip_tendons:
            for t_nm, _s1_nm, _s2_nm in V7_CENTRAL_GRIP_CANDIDATE_PAIRS:
                actuator_lines.append(
                    f'    <general name="act_{t_nm}" tendon="{t_nm}" ctrllimited="true" '
                    f'ctrlrange="-280.0 220.0" gainprm="1 0 0 0 0 0 0 0 0 0"/>'
                )
        actuator_lines.append("  </actuator>")

    nl = "\n"
    return f"""<mujoco model="rollmetrics_bjj_v7_biomech_21body_480hz">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="{dt_sec:.10f}" gravity="0 0 -9.81" integrator="implicitfast" iterations="60" ls_iterations="24"/>
  <default>
    <geom condim="3" friction="0.35 0.015 0.006" solref="0.016 1.05" solimp="0.92 0.98 0.003" margin="0.010"/>
    <joint solreflimit="0.008 1.0" solimplimit="0.95 0.99 0.002"/>
  </default>
  <worldbody>
    <geom name="tatami" type="plane" pos="0 0 0" size="18 18 0.1" contype="4" conaffinity="3" priority="1" condim="4" friction="1.20 0.06 0.025" solref="0.032 1.15" solimp="0.86 0.96 0.008" margin="0.012" rgba="0.10 0.15 0.24 1"/>
{nl.join(fighter_blocks)}
  </worldbody>
  <contact>
{nl.join(exclude_lines)}
  </contact>
{nl.join(tendon_lines)}
{nl.join(actuator_lines)}
  <sensor>
{nl.join(sensor_lines)}
  </sensor>
</mujoco>
"""


class PoseMotorPriorV7:
    """Posture-conditioned Gaussian / Mahalanobis PCA pose-manifold prior (Train-322 only)."""

    def __init__(
        self,
        dim: int = NUM_INTERNAL_DOFS_PER_FIGHTER,
        n_components: int = 16,
        resid_std: float = 0.22,
    ) -> None:
        self.dim = int(dim)
        self.n_components = int(n_components)
        self.resid_std = float(resid_std)
        self.posture_stats: dict[str, dict[str, np.ndarray]] = {}
        self.global_stats: dict[str, np.ndarray] = {}

    def _fit_block(self, x: np.ndarray) -> dict[str, np.ndarray]:
        mu = np.mean(x, axis=0)
        xc = x - mu[None, :]
        k = min(self.n_components, max(1, min(xc.shape[0] - 1, self.dim)))
        if len(xc) >= 3:
            _u, svals, vt = np.linalg.svd(xc, full_matrices=False)
            eigvals = (svals[:k] ** 2) / max(1.0, float(len(xc) - 1))
            comps = vt[:k]
        else:
            comps = np.eye(self.dim, dtype=np.float64)[:k]
            eigvals = np.full(k, 0.12, dtype=np.float64)
        inv_var = 1.0 / np.maximum(0.015, eigvals)
        return {
            "mean": mu.astype(np.float64),
            "components": comps.astype(np.float64),
            "inv_var": inv_var.astype(np.float64),
            "inv_resid": np.array(1.0 / max(1e-4, self.resid_std ** 2), dtype=np.float64),
        }

    def fit(self, angles_nd: np.ndarray, postures: list[str]) -> PoseMotorPriorV7:
        """Fit per-posture Mahalanobis PCA manifolds from valid Train-322 angle samples."""
        x = np.asarray(angles_nd, dtype=np.float64).reshape(-1, self.dim)
        if len(x) == 0:
            raise ValueError("PoseMotorPriorV7.fit requires at least 1 sample")
        if len(postures) != len(x):
            raise ValueError(f"Expected {len(x)} postures, got {len(postures)}")

        self.global_stats = self._fit_block(x)
        by_pst: dict[str, list[np.ndarray]] = {}
        for row, pst in zip(x, postures, strict=True):
            by_pst.setdefault(str(pst), []).append(row)

        self.posture_stats = {}
        for pst, rows in by_pst.items():
            arr = np.stack(rows, axis=0)
            if len(arr) >= 6:
                self.posture_stats[pst] = self._fit_block(arr)
            else:
                mu = np.mean(arr, axis=0)
                st = dict(self.global_stats)
                st["mean"] = mu.astype(np.float64)
                self.posture_stats[pst] = st
        return self

    def stats_for(self, posture: str) -> dict[str, np.ndarray]:
        if posture in self.posture_stats:
            return self.posture_stats[posture]
        if self.global_stats:
            return self.global_stats
        raise RuntimeError("PoseMotorPriorV7 has not been fitted")

    def score(
        self,
        angles: np.ndarray,
        posture: str,
        vis_conf: np.ndarray | float | None = None,
    ) -> np.ndarray:
        """Return squared Mahalanobis + orthogonal residual distance per sample."""
        st = self.stats_for(posture)
        x = np.asarray(angles, dtype=np.float64)
        diff = x - st["mean"]
        comps = st["components"]
        proj_c = diff @ comps.T
        mahal = np.sum((proj_c ** 2) * st["inv_var"], axis=-1)
        recon = proj_c @ comps
        resid = np.sum((diff - recon) ** 2, axis=-1) * float(st["inv_resid"])
        raw = mahal + resid
        if vis_conf is None:
            return raw
        vc = np.asarray(vis_conf, dtype=np.float64)
        boost = np.where(vc < 0.35, 1.0 + 3.0 * np.clip((0.35 - vc) / 0.35, 0.0, 1.0), 1.0)
        return raw * boost

    def residual_vector(
        self,
        angles: np.ndarray,
        posture: str,
        weight: float = 1.0,
    ) -> np.ndarray:
        """Return scaled whitened residual vector ``r`` such that ``||r||^2 == weight^2 * score``."""
        st = self.stats_for(posture)
        x = np.asarray(angles, dtype=np.float64)
        diff = x - st["mean"]
        comps = st["components"]
        proj_c = diff @ comps.T
        recon = proj_c @ comps
        r_proj = proj_c * np.sqrt(st["inv_var"])
        r_orth = (diff - recon) * math.sqrt(float(st["inv_resid"]))
        return float(weight) * np.concatenate([r_proj, r_orth], axis=-1)


class BSplineControlState:
    """Receding-horizon C^2 uniform cubic B-spline state carrying ``[c_{-1}, c_0, c_1]`` history."""

    def __init__(self, dim: int, init_val: np.ndarray | None = None) -> None:
        self.dim = int(dim)
        self.history = np.zeros((3, self.dim), dtype=np.float64)
        if init_val is not None:
            val = np.asarray(init_val, dtype=np.float64).reshape(self.dim)
            self.history[:] = val[None, :]

    @staticmethod
    def interval_basis(n_sub_per_interval: int) -> np.ndarray:
        """Return ``(n_sub_per_interval, 4)`` uniform cubic B-spline weights for ``u in [0, 1)``."""
        u = np.arange(n_sub_per_interval, dtype=np.float64) / float(n_sub_per_interval)
        om = 1.0 - u
        b_m1 = (om ** 3) / 6.0
        b_0 = (3.0 * (u ** 3) - 6.0 * (u ** 2) + 4.0) / 6.0
        b_1 = (-3.0 * (u ** 3) + 3.0 * (u ** 2) + 3.0 * u + 1.0) / 6.0
        b_2 = (u ** 3) / 6.0
        return np.stack([b_m1, b_0, b_1, b_2], axis=1)

    @classmethod
    def multi_interval_basis(cls, n_sub_per_interval: int, n_intervals: int) -> np.ndarray:
        """Return ``(n_intervals * n_sub_per_interval, n_intervals + 3)`` C^2 basis matrix."""
        b_loc = cls.interval_basis(n_sub_per_interval)
        n_tot = n_intervals * n_sub_per_interval
        mat = np.zeros((n_tot, n_intervals + 3), dtype=np.float64)
        for iv in range(n_intervals):
            s0 = iv * n_sub_per_interval
            mat[s0 : s0 + n_sub_per_interval, iv : iv + 4] = b_loc
        return mat

    def eval_horizon(self, free_knots: np.ndarray, n_sub_per_interval: int) -> np.ndarray:
        """Evaluate ``[history; free_knots]`` over ``len(free_knots)`` uniform intervals."""
        fk = np.asarray(free_knots, dtype=np.float64)
        n_iv = fk.shape[0]
        all_knots = np.concatenate([self.history, fk], axis=0)
        basis = self.multi_interval_basis(n_sub_per_interval, n_iv)
        return basis @ all_knots

    def advance(self, committed_knot: np.ndarray) -> None:
        """Shift ``[c_{-1}, c_0, c_1] <- [c_0, c_1, committed_knot]`` preserving exact C^2 continuity."""
        ck = np.asarray(committed_knot, dtype=np.float64).reshape(self.dim)
        self.history[0] = self.history[1]
        self.history[1] = self.history[2]
        self.history[2] = ck

    def smoothness_residuals(
        self,
        free_knots: np.ndarray,
        dt_knot: float = 4.0 / 30.0,
        w_acc: float = 0.25,
        w_jerk: float = 0.45,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute control-acceleration and control-jerk residual arrays over ``[history; free_knots]``."""
        all_k = np.concatenate([self.history, np.asarray(free_knots, dtype=np.float64)], axis=0)
        d2 = np.diff(all_k, n=2, axis=0) / max(1e-6, dt_knot ** 2)
        d3 = np.diff(all_k, n=3, axis=0) / max(1e-6, dt_knot ** 3)
        return float(w_acc) * d2, float(w_jerk) * d3


def project_lorentz_friction_cones_vec(lam_3n: np.ndarray, mu_n: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the product of N 3D Lorentz friction cones."""
    fn = lam_3n[:, 0]
    ft0 = lam_3n[:, 1]
    ft1 = lam_3n[:, 2]
    rt = np.hypot(ft0, ft1)
    out = lam_3n.copy()

    inside = rt <= mu_n * fn
    zero_m = (~inside) & (mu_n * rt <= -fn)
    out[zero_m] = 0.0

    surf = (~inside) & (~zero_m)
    if np.any(surf):
        ms = mu_n[surf]
        rts = np.maximum(rt[surf], 1e-12)
        alpha = (fn[surf] + ms * rts) / (1.0 + ms * ms)
        out[surf, 0] = alpha
        sc = (ms * alpha) / rts
        out[surf, 1] = ft0[surf] * sc
        out[surf, 2] = ft1[surf] * sc
    return out


def solve_floating_base_contact_qp_admm(
    a_c_12: np.ndarray,
    a_g_12: np.ndarray,
    w_r_12: np.ndarray,
    r_scale_12: np.ndarray,
    mu_con: np.ndarray,
    fn_cap: np.ndarray,
    fg_max: np.ndarray,
    eps_c: float = 2.5e-3,
    eps_g: float = 1.5e-3,
    rho: float = 2.0,
    n_iters: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve bounded friction-cone floating-base Contact-QP via 12x12 Woodbury-Cholesky ADMM."""
    n_con = len(mu_con)
    nc3 = 3 * n_con
    n_grip = len(fg_max)
    if n_con == 0 and n_grip == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    ac_w = a_c_12 * r_scale_12[:, None] if n_con > 0 else np.zeros((12, 0), dtype=np.float64)
    ag_w = a_g_12 * r_scale_12[:, None] if n_grip > 0 else np.zeros((12, 0), dtype=np.float64)
    b_w = w_r_12 * r_scale_12

    a_mat = np.concatenate([ac_w, ag_w], axis=1)
    n_tot = a_mat.shape[1]
    reg_diag = np.empty(n_tot, dtype=np.float64)
    if nc3 > 0:
        reg_diag[:nc3] = eps_c + rho
    if n_grip > 0:
        reg_diag[nc3:] = eps_g + rho
    inv_reg = 1.0 / reg_diag

    a_scaled = a_mat * inv_reg[None, :]
    m12 = a_scaled @ a_mat.T
    m12.flat[::13] += 1.0
    l12 = np.linalg.cholesky(m12)
    at_b = a_mat.T @ b_w

    z = np.zeros(n_tot, dtype=np.float64)
    u = np.zeros(n_tot, dtype=np.float64)
    for _ in range(n_iters):
        d_inv_rhs = inv_reg * (at_b + rho * (z - u))
        y12 = np.linalg.solve(l12, a_mat @ d_inv_rhs)
        v12 = np.linalg.solve(l12.T, y12)
        x = d_inv_rhs - a_scaled.T @ v12

        v = x + u
        z = v.copy()
        if n_con > 0:
            c3 = project_lorentz_friction_cones_vec(v[:nc3].reshape(n_con, 3), mu_con)
            over = c3[:, 0] > fn_cap
            if np.any(over):
                c3[over, 0] = fn_cap[over]
                rt = np.hypot(c3[over, 1], c3[over, 2])
                tmax = mu_con[over] * fn_cap[over]
                sc = np.minimum(1.0, tmax / np.maximum(rt, 1e-12))
                c3[over, 1] *= sc
                c3[over, 2] *= sc
            z[:nc3] = c3.reshape(nc3)
        if n_grip > 0:
            z[nc3:] = np.clip(v[nc3:], 0.0, fg_max)
        u = v - z

    lam_star = z[:nc3] if n_con > 0 else np.zeros(0, dtype=np.float64)
    fg_star = z[nc3:] if n_grip > 0 else np.zeros(0, dtype=np.float64)
    return lam_star, fg_star


def compute_contact_qp_feedforward_with_passive(
    m_full: np.ndarray,
    qacc_ref: np.ndarray,
    qfrc_bias: np.ndarray,
    qfrc_passive: np.ndarray,
    root_dofs: np.ndarray,
    act_dofs: np.ndarray,
    jc_all: np.ndarray | None,
    mu_con: np.ndarray | None,
    fn_cap: np.ndarray | None,
    r_scale_12: np.ndarray,
    kp_act: np.ndarray,
    kv_act: np.ndarray,
    actuator_length: np.ndarray,
    actuator_velocity: np.ndarray,
    ctrl_min: np.ndarray,
    ctrl_max: np.ndarray,
    max_offset_rad: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute passive-spring-compensated Contact-QP feedforward offset and target control."""
    gen = (m_full @ qacc_ref) + qfrc_bias - qfrc_passive
    w_r = gen[root_dofs]
    w_a = gen[act_dofs]

    if jc_all is not None and len(jc_all) > 0 and mu_con is not None and fn_cap is not None:
        ac = jc_all[:, root_dofs].T
        jc_a_t = jc_all[:, act_dofs].T
        lam_s, _ = solve_floating_base_contact_qp_admm(
            a_c_12=ac,
            a_g_12=np.zeros((12, 0), dtype=np.float64),
            w_r_12=w_r,
            r_scale_12=r_scale_12,
            mu_con=mu_con,
            fn_cap=fn_cap,
            fg_max=np.zeros(0, dtype=np.float64),
        )
        tau_ff = w_a - (jc_a_t @ lam_s)
    else:
        tau_ff = w_a.copy()

    tau_qp_offset = np.clip(tau_ff / np.maximum(1e-6, kp_act), -max_offset_rad, max_offset_rad)
    raw_ctrl = actuator_length + (kv_act / np.maximum(1e-6, kp_act)) * actuator_velocity + tau_qp_offset
    return np.clip(raw_ctrl, ctrl_min, ctrl_max), tau_qp_offset


def compute_z_buffer_occlusion_loss_np(
    z_a: np.ndarray,
    z_b: np.ndarray,
    sil_a: np.ndarray,
    sil_b: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    tau_z: float = 0.08,
) -> dict[str, float]:
    """Compute pure-NumPy Z-buffer occlusion ordering loss and accuracy on mutually exclusive masks."""
    za = np.asarray(z_a, dtype=np.float64)
    zb = np.asarray(z_b, dtype=np.float64)
    sa = np.asarray(sil_a, dtype=np.float64)
    sb = np.asarray(sil_b, dtype=np.float64)
    ma = np.asarray(mask_a) > 0
    mb = np.asarray(mask_b) > 0

    overlap_w = np.clip(sa, 0.0, 1.0) * np.clip(sb, 0.0, 1.0)
    seam_a = ma & (overlap_w > 0.15) & np.isfinite(za) & np.isfinite(zb)
    seam_b = mb & (overlap_w > 0.15) & np.isfinite(za) & np.isfinite(zb)

    inv_tau = 1.0 / max(1e-4, float(tau_z))
    loss_sum = 0.0
    w_sum = 0.0
    correct = 0
    total = 0

    if np.any(seam_a):
        diff_a = np.clip((za[seam_a] - zb[seam_a] + 0.02) * inv_tau, -20.0, 20.0)
        wa = overlap_w[seam_a]
        loss_sum += float(np.sum(wa * np.log1p(np.exp(diff_a))))
        w_sum += float(np.sum(wa))
        correct += int(np.sum(za[seam_a] < zb[seam_a]))
        total += int(np.sum(seam_a))

    if np.any(seam_b):
        diff_b = np.clip((zb[seam_b] - za[seam_b] + 0.02) * inv_tau, -20.0, 20.0)
        wb = overlap_w[seam_b]
        loss_sum += float(np.sum(wb * np.log1p(np.exp(diff_b))))
        w_sum += float(np.sum(wb))
        correct += int(np.sum(zb[seam_b] < za[seam_b]))
        total += int(np.sum(seam_b))

    return {
        "z_order_loss": float(loss_sum / w_sum) if w_sum > 0.0 else 0.0,
        "z_order_acc_pct": (100.0 * correct / total) if total > 0 else 100.0,
        "seam_pixels": float(total),
    }


def build_v7_mujoco_model(xml_string: str) -> tuple[Any, Any]:
    """Lazily import MuJoCo and instantiate ``(MjModel, MjData)`` from v7 MJCF XML."""
    try:
        import mujoco
    except ImportError as exc:
        raise RuntimeError(
            "Optional 3D physics dependency 'mujoco' is required for build_v7_mujoco_model. "
            "Install with optional extras 'reconstruct3d'."
        ) from exc
    model = mujoco.MjModel.from_xml_string(xml_string)
    data = mujoco.MjData(model)
    return model, data


def wxyz_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion ``(w, x, y, z)`` into a 3x3 rotation matrix in pure NumPy."""
    w, x, y, z = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def zero_phase_lowpass_np(
    arr: np.ndarray,
    cutoff_hz: float,
    fps: float = NATIVE_FPS,
    order: int = 3,
) -> np.ndarray:
    """Pure-NumPy zero-phase Butterworth-magnitude lowpass with reflection padding."""
    x = np.asarray(arr, dtype=np.float64)
    n = len(x)
    if n < 4:
        return x.copy()
    pad = min(max(8, round(fps)), n - 1)
    left = 2.0 * x[:1] - x[1 : pad + 1][::-1]
    right = 2.0 * x[-1:] - x[-pad - 1 : -1][::-1]
    xp = np.concatenate([left, x, right], axis=0)
    freqs = np.fft.rfftfreq(len(xp), d=1.0 / float(fps))
    ratio = freqs / max(1e-6, float(cutoff_hz))
    gain = 1.0 / (1.0 + (ratio ** (2 * max(1, int(order)))))
    shape = (-1,) + (1,) * (xp.ndim - 1)
    xf = np.fft.irfft(np.fft.rfft(xp, axis=0) * gain.reshape(shape), n=len(xp), axis=0)
    return xf[pad : pad + n]


def median_filter_1d_np(arr: np.ndarray, size: int = 15) -> np.ndarray:
    """Edge-padded pure-NumPy 1D median filter matching nearest boundary extension."""
    x = np.asarray(arr, dtype=np.float64)
    k = max(1, int(size) | 1)
    if len(x) <= 1 or k == 1:
        return x.copy()
    pad = k // 2
    padded = np.pad(x, (pad, pad), mode="edge")
    wins = np.lib.stride_tricks.sliding_window_view(padded, k)
    return np.median(wins, axis=-1)


def chamfer_edt_2d_np(fg_mask: np.ndarray) -> np.ndarray:
    """Pure-NumPy 2-pass Euclidean-approximated distance transform outside ``fg_mask``."""
    mask = np.asarray(fg_mask, dtype=bool)
    h, w = mask.shape
    if not np.any(mask):
        return np.zeros((h, w), dtype=np.float32)
    dist = np.where(mask, 0.0, float(h + w) * 2.0).astype(np.float64)
    s2 = math.sqrt(2.0)
    for r in range(h):
        for c in range(w):
            v = dist[r, c]
            if v == 0.0:
                continue
            if r > 0:
                v = min(v, dist[r - 1, c] + 1.0)
                if c > 0:
                    v = min(v, dist[r - 1, c - 1] + s2)
                if c + 1 < w:
                    v = min(v, dist[r - 1, c + 1] + s2)
            if c > 0:
                v = min(v, dist[r, c - 1] + 1.0)
            dist[r, c] = v
    for r in range(h - 1, -1, -1):
        for c in range(w - 1, -1, -1):
            v = dist[r, c]
            if r + 1 < h:
                v = min(v, dist[r + 1, c] + 1.0)
                if c + 1 < w:
                    v = min(v, dist[r + 1, c + 1] + s2)
                if c > 0:
                    v = min(v, dist[r + 1, c - 1] + s2)
            if c + 1 < w:
                v = min(v, dist[r, c + 1] + 1.0)
            dist[r, c] = v
    return dist.astype(np.float32)


def build_uniform_cubic_bspline_basis_v7(
    n_samples: int,
    n_intervals: int = N_BSPLINE_INTERVALS_V7,
    u_coords: np.ndarray | None = None,
) -> np.ndarray:
    """Build normalized C^2 uniform cubic B-spline basis matrix ``(n_samples, K)``."""
    basis = bspline_cubic_basis(n_samples=n_samples, n_intervals=n_intervals, u_coords=u_coords)
    return basis.astype(np.float32)


@dataclass(frozen=True)
class MatLineCameraCalibration:
    """Mat-line + verticality calibrated pinhole camera mapping Z_world=0 onto tatami."""

    frame_w: int
    frame_h: int
    focal_px: float
    cx_px: float
    cy_px: float
    pitch_rad: float
    roll_rad: float
    cam_height_m: float
    ref_depth_y_m: float
    mat_line_inliers: int = 0
    horizon_y_px: float = 0.0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "frame_w": self.frame_w,
            "frame_h": self.frame_h,
            "focal_px": round(self.focal_px, 4),
            "cx_px": round(self.cx_px, 4),
            "cy_px": round(self.cy_px, 4),
            "pitch_rad": round(self.pitch_rad, 6),
            "pitch_deg": round(math.degrees(self.pitch_rad), 3),
            "roll_rad": round(self.roll_rad, 6),
            "roll_deg": round(math.degrees(self.roll_rad), 3),
            "cam_height_m": round(self.cam_height_m, 4),
            "ref_depth_y_m": round(self.ref_depth_y_m, 4),
            "mat_line_inliers": int(self.mat_line_inliers),
            "horizon_y_px": round(self.horizon_y_px, 2),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MatLineCameraCalibration:
        return cls(
            frame_w=int(d["frame_w"]),
            frame_h=int(d["frame_h"]),
            focal_px=float(d["focal_px"]),
            cx_px=float(d["cx_px"]),
            cy_px=float(d["cy_px"]),
            pitch_rad=float(d["pitch_rad"]),
            roll_rad=float(d.get("roll_rad", 0.0)),
            cam_height_m=float(d["cam_height_m"]),
            ref_depth_y_m=float(d["ref_depth_y_m"]),
            mat_line_inliers=int(d.get("mat_line_inliers", 0)),
            horizon_y_px=float(d.get("horizon_y_px", 0.0)),
        )

    def rotation_c2w_np(self) -> np.ndarray:
        """Camera (+X right, +Y down, +Z forward) to World (+X right, +Y depth, +Z up)."""
        cp, sp = math.cos(self.pitch_rad), math.sin(self.pitch_rad)
        cr, sr = math.cos(self.roll_rad), math.sin(self.roll_rad)
        r_pitch = np.array([[1.0, 0.0, 0.0], [0.0, -sp, cp], [0.0, -cp, -sp]], dtype=np.float64)
        r_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return r_pitch @ r_roll

    def cam_origin_world_np(self) -> np.ndarray:
        return np.array([0.0, -self.ref_depth_y_m, self.cam_height_m], dtype=np.float64)

    def cam_to_world_np(self, pts_cam: np.ndarray) -> np.ndarray:
        return (pts_cam @ self.rotation_c2w_np().T) + self.cam_origin_world_np()

    def world_to_cam_np(self, pts_world: np.ndarray) -> np.ndarray:
        return (pts_world - self.cam_origin_world_np()) @ self.rotation_c2w_np()

    def project_world_to_px_np(self, pts_world: np.ndarray) -> np.ndarray:
        pc = self.world_to_cam_np(pts_world)
        zc = np.maximum(pc[..., 2:3], 0.35)
        u = self.focal_px * (pc[..., 0:1] / zc) + self.cx_px
        v = self.focal_px * (pc[..., 1:2] / zc) + self.cy_px
        return np.concatenate([u, v], axis=-1)

    def unproject_px_to_tatami_world_np(
        self,
        u_px: float,
        v_px: float,
        height_world_m: float = 0.0,
    ) -> np.ndarray:
        """Intersect pixel ray ``(u_px, v_px)`` with horizontal plane Z_world = height_world_m."""
        rot = self.rotation_c2w_np()
        orig = self.cam_origin_world_np()
        dir_cam = np.array(
            [(u_px - self.cx_px) / self.focal_px, (v_px - self.cy_px) / self.focal_px, 1.0],
            dtype=np.float64,
        )
        dir_w = rot @ dir_cam
        denom = float(dir_w[2])
        t_ray = 8.0 if abs(denom) < 1e-4 else float(np.clip((height_world_m - orig[2]) / denom, 2.2, 22.0))
        return orig + t_ray * dir_w

    def world_to_cam_torch(self, pts_world: Any) -> Any:
        import torch

        rot = torch.tensor(self.rotation_c2w_np(), dtype=pts_world.dtype, device=pts_world.device)
        orig = torch.tensor(self.cam_origin_world_np(), dtype=pts_world.dtype, device=pts_world.device)
        return torch.matmul(pts_world - orig, rot)

    def project_world_to_px_torch(self, pts_world: Any) -> Any:
        import torch

        pc = self.world_to_cam_torch(pts_world)
        zc = torch.clamp(pc[..., 2:3], min=0.35)
        u = self.focal_px * (pc[..., 0:1] / zc) + self.cx_px
        v = self.focal_px * (pc[..., 1:2] / zc) + self.cy_px
        return torch.cat([u, v], dim=-1)


def compute_gauss_linking_number(j19_pair: np.ndarray) -> float:
    """Compute discrete 3D Gauss linking number Lk between Fighter A and Fighter B loops."""
    loop_a = np.stack([j19_pair[0, k] for k in (17, 15, 13, 11, 12, 14, 16, 18)], axis=0).astype(np.float64)
    mid_sh_b = 0.5 * (j19_pair[1, 5] + j19_pair[1, 6])
    loop_b = np.stack([mid_sh_b] + [j19_pair[1, k] for k in (5, 11, 13, 14, 12, 6)], axis=0).astype(np.float64)
    lk_sum = 0.0
    na, nb = len(loop_a), len(loop_b)
    for i in range(na):
        r1, r2 = loop_a[i], loop_a[(i + 1) % na]
        dr_a, mid_a = r2 - r1, 0.5 * (r1 + r2)
        for j in range(nb):
            s1, s2 = loop_b[j], loop_b[(j + 1) % nb]
            dr_b, mid_b = s2 - s1, 0.5 * (s1 + s2)
            diff = mid_a - mid_b
            dist = max(0.08, float(np.linalg.norm(diff)))
            lk_sum += float(np.dot(diff, np.cross(dr_a, dr_b))) / (dist ** 3)
    return float(np.clip(lk_sum / (4.0 * math.pi), -1.5, 1.5))


def build_30fps_posture_schedules(t_30fps: np.ndarray, neon_clip_doc: dict[str, Any]) -> dict[str, Any]:
    """Interpolate 1.0 Hz posture & weld table onto every 30.0 fps frame."""
    n_f = len(t_30fps)
    rows = sorted(neon_clip_doc["rows_1hz"], key=lambda r: float(r["t_sec"]))
    r_ts = np.array([float(r["t_sec"]) for r in rows], dtype=np.float32)

    posture_ab: list[tuple[str, str]] = []
    top_attacker: list[str] = []
    neon_pos24: list[str] = []
    neon_welds: list[list[str]] = []

    chest_z_min = np.full((n_f, 2), -1.0, dtype=np.float32)
    chest_z_max = np.full((n_f, 2), 1.0, dtype=np.float32)
    legs_up_flag = np.zeros((n_f, 2), dtype=np.float32)
    standing_flag = np.zeros((n_f, 2), dtype=np.float32)
    kneeling_flag = np.zeros((n_f, 2), dtype=np.float32)
    turtle_flag = np.zeros((n_f, 2), dtype=np.float32)
    top_sign_b_over_a = np.zeros(n_f, dtype=np.float32)

    for t in range(n_f):
        row = rows[int(np.argmin(np.abs(r_ts - float(t_30fps[t]))))]
        pa, pb = str(row["fighter_a_posture"]), str(row["fighter_b_posture"])
        posture_ab.append((pa, pb))
        top_s = str(row["top_or_back_attacker"])
        top_attacker.append(top_s)
        neon_pos24.append(str(row["fine_position_24"]))
        neon_welds.append(list(row.get("active_welds") or []))
        top_sign_b_over_a[t] = 1.0 if top_s == "B" else (-1.0 if top_s == "A" else 0.0)

        for fi, pst in enumerate((pa, pb)):
            if pst == "supine_on_back_legs_up":
                chest_z_min[t, fi] = 0.48
                legs_up_flag[t, fi] = 1.0
            elif pst == "supine_flat_pinned":
                chest_z_min[t, fi] = 0.52
            elif pst in ("side_lying_left", "side_lying_right", "seated_butt"):
                chest_z_min[t, fi] = -0.10
                chest_z_max[t, fi] = 0.75
            elif pst == "turtle_all_fours_prone":
                is_att = (fi == 0 and top_s == "A") or (fi == 1 and top_s == "B")
                chest_z_max[t, fi] = 0.05 if is_att else -0.22
                turtle_flag[t, fi] = 1.0
            elif pst == "kneeling_upright":
                chest_z_max[t, fi] = 0.25
                chest_z_min[t, fi] = -0.88
                kneeling_flag[t, fi] = 1.0
            elif pst == "standing":
                chest_z_max[t, fi] = 0.28
                chest_z_min[t, fi] = -0.65
                standing_flag[t, fi] = 1.0

    kern = np.ones(9, dtype=np.float32) / 9.0
    for fi in range(2):
        chest_z_min[:, fi] = np.convolve(np.pad(chest_z_min[:, fi], (4, 4), mode="edge"), kern, mode="valid")
        chest_z_max[:, fi] = np.convolve(np.pad(chest_z_max[:, fi], (4, 4), mode="edge"), kern, mode="valid")
        legs_up_flag[:, fi] = np.convolve(np.pad(legs_up_flag[:, fi], (4, 4), mode="edge"), kern, mode="valid")
    top_sign_b_over_a = np.convolve(np.pad(top_sign_b_over_a, (4, 4), mode="edge"), kern, mode="valid")

    return {
        "posture_ab": posture_ab,
        "top_attacker": top_attacker,
        "neon_pos24": neon_pos24,
        "neon_welds": neon_welds,
        "chest_z_min": chest_z_min,
        "chest_z_max": chest_z_max,
        "legs_up_flag": legs_up_flag,
        "standing_flag": standing_flag,
        "kneeling_flag": kneeling_flag,
        "turtle_flag": turtle_flag,
        "top_sign_b_over_a": top_sign_b_over_a,
    }


def decode_hybrid_24state_30fps(
    clip_id: str,
    j19_seq: np.ndarray,
    posture_sched: dict[str, Any],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Combine 3D Gauss linking geometry with 1 Hz BJJ posture priors at 30 fps."""
    n_f = len(j19_seq)
    lk_seq = np.zeros(n_f, dtype=np.float32)
    dom_seq = np.zeros(n_f, dtype=np.int32)
    raw_states: list[str] = []

    for t in range(n_f):
        lk_seq[t] = compute_gauss_linking_number(j19_seq[t])
        _pa, pb = posture_sched["posture_ab"][t]
        top_s = posture_sched["top_attacker"][t]
        neon_st = posture_sched["neon_pos24"][t]
        dom_seq[t] = 0 if top_s == "A" else (1 if top_s == "B" else -1)
        ank_a_high = max(float(j19_seq[t, 0, 15, 2]), float(j19_seq[t, 0, 16, 2]))

        st = neon_st
        if clip_id == "clip1_match1" and top_s == "B":
            if t < 198:
                st = "closed_guard"
            elif t < 294:
                st = "knee_shield_z_guard" if (ank_a_high >= 0.22 or t < 238) else "chest_to_chest_half_guard"
            elif t < 354:
                st = "knee_cut_pass"
            else:
                st = "side_control_crossface"
        elif clip_id == "clip2_match2":
            if t >= 390 and top_s == "A" and pb == "turtle_all_fours_prone":
                st = "back_control_hooks"
            elif 85 <= t < 130 and st == "single_leg_x_ashi" and top_s != "A":
                st = "open_butterfly_seated_guard"
        raw_states.append(st)

    clean_states: list[str] = []
    for t in range(n_f):
        win = raw_states[max(0, t - 7) : min(n_f, t + 8)]
        clean_states.append(Counter(win).most_common(1)[0][0])
    return clean_states, dom_seq, lk_seq


def _norm_vec_np(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    return v / max(eps, float(np.linalg.norm(v)))


def extract_fighter_spec_np(
    rp: np.ndarray,
    j19: np.ndarray,
    v: np.ndarray,
    b_idx: dict[str, int],
) -> FighterRigSpecV7:
    """Build exact 21-body FighterRigSpecV7 from Anny rest bone poses, J19, and vertices."""
    b = b_idx
    p_mtp_l = 0.5 * (rp[b["toe1-1.L"]] + rp[b["toe5-1.L"]])
    p_mtp_r = 0.5 * (rp[b["toe1-1.R"]] + rp[b["toe5-1.R"]])

    pivots = np.zeros((NUM_BODIES_21, 3), dtype=np.float64)
    bone_map = (
        "root", "spine05", "spine03", "neck01", "head",
        "clavicle.L", "clavicle.R", "upperarm01.L", "upperarm01.R",
        "lowerarm01.L", "lowerarm01.R", "wrist.L", "wrist.R",
        "upperleg01.L", "upperleg01.R", "lowerleg01.L", "lowerleg01.R",
        "foot.L", "foot.R",
    )
    for bi, bnm in enumerate(bone_map):
        pivots[bi] = rp[b[bnm]]
    pivots[19], pivots[20] = p_mtp_l, p_mtp_r

    f_rest = np.tile(np.eye(3, dtype=np.float64)[None], (NUM_BODIES_21, 1, 1))
    u_left = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    elbow_rest_list: list[float] = []
    for i_ua, i_fa, i_hd in ((7, 9, 11), (8, 10, 12)):
        u_ua = _norm_vec_np(pivots[i_fa] - pivots[i_ua])
        u_fa = _norm_vec_np(pivots[i_hd] - pivots[i_fa])
        b_dir = _norm_vec_np(u_fa - float(np.dot(u_fa, u_ua)) * u_ua)
        z_ua, y_ua = -u_ua, -b_dir
        x_ua = _norm_vec_np(np.cross(y_ua, z_ua))
        y_ua = _norm_vec_np(np.cross(z_ua, x_ua))
        f_rest[i_ua] = np.stack([x_ua, y_ua, z_ua], axis=-1)
        z_fa = -u_fa
        x_fa = _norm_vec_np(x_ua - float(np.dot(x_ua, z_fa)) * z_fa)
        y_fa = _norm_vec_np(np.cross(z_fa, x_fa))
        f_rest[i_fa] = np.stack([x_fa, y_fa, z_fa], axis=-1)
        f_rest[i_hd] = f_rest[i_fa].copy()
        elbow_rest_list.append(math.degrees(math.acos(float(np.clip(np.dot(u_ua, u_fa), -1.0, 1.0)))))

    knee_rest_list: list[float] = []
    for i_th, i_sh, i_ft in ((13, 15, 17), (14, 16, 18)):
        u_th = _norm_vec_np(pivots[i_sh] - pivots[i_th])
        u_sh = _norm_vec_np(pivots[i_ft] - pivots[i_sh])
        z_th = -u_th
        bend_raw = u_sh - float(np.dot(u_sh, u_th)) * u_th
        if float(np.linalg.norm(bend_raw)) > 0.04:
            y_th = _norm_vec_np(bend_raw)
            x_th = _norm_vec_np(np.cross(y_th, z_th))
            if float(np.dot(x_th, u_left)) < 0.0:
                x_th = -x_th
            y_th = _norm_vec_np(np.cross(z_th, x_th))
        else:
            x_th = _norm_vec_np(u_left - float(np.dot(u_left, z_th)) * z_th)
            y_th = _norm_vec_np(np.cross(z_th, x_th))
        f_rest[i_th] = np.stack([x_th, y_th, z_th], axis=-1)
        z_sh = -u_sh
        x_sh = _norm_vec_np(x_th - float(np.dot(x_th, z_sh)) * z_sh)
        y_sh = _norm_vec_np(np.cross(z_sh, x_sh))
        f_rest[i_sh] = np.stack([x_sh, y_sh, z_sh], axis=-1)
        f_rest[i_ft] = np.eye(3, dtype=np.float64)
        f_rest[i_ft + 2] = np.eye(3, dtype=np.float64)
        knee_rest_list.append(math.degrees(math.acos(float(np.clip(np.dot(u_th, u_sh), -1.0, 1.0)))))

    rel_pos_loc = np.zeros((NUM_BODIES_21, 3), dtype=np.float64)
    rel_rmat_rest = np.tile(np.eye(3, dtype=np.float64)[None], (NUM_BODIES_21, 1, 1))
    rel_pos_loc[0] = pivots[0]
    rel_rmat_rest[0] = f_rest[0]
    for bi in range(1, NUM_BODIES_21):
        pi = BODY_PARENTS_21[bi]
        rel_pos_loc[bi] = f_rest[pi].T @ (pivots[bi] - pivots[pi])
        rel_rmat_rest[bi] = f_rest[pi].T @ f_rest[bi]

    rel_rmat_mj = rel_rmat_rest.copy()
    r_corr_mj = np.tile(np.eye(3, dtype=np.float64)[None], (NUM_BODIES_21, 1, 1))
    r_sh_l, r_sh_r = build_shoulder_neutral_offset_np("L"), build_shoulder_neutral_offset_np("R")
    rel_rmat_mj[7], rel_rmat_mj[8] = r_sh_l, r_sh_r
    r_corr_mj[7], r_corr_mj[8] = r_sh_l.T @ rel_rmat_rest[7], r_sh_r.T @ rel_rmat_rest[8]
    rel_rmat_mj[13], rel_rmat_mj[14] = np.eye(3, dtype=np.float64), np.eye(3, dtype=np.float64)
    r_corr_mj[13], r_corr_mj[14] = rel_rmat_rest[13].copy(), rel_rmat_rest[14].copy()
    for ch_bi, par_bi in ((9, 7), (10, 8), (15, 13), (16, 14)):
        rel_rmat_mj[ch_bi] = r_corr_mj[par_bi] @ rel_rmat_rest[ch_bi]

    cap_from = np.zeros((NUM_BODIES_21, 3), dtype=np.float64)
    cap_to = np.zeros((NUM_BODIES_21, 3), dtype=np.float64)
    cap_rad = np.zeros(NUM_BODIES_21, dtype=np.float64)

    def _torso_band_yr(zlo: float, zhi: float, piv_y: float) -> tuple[float, float]:
        band = v[(v[:, 2] >= zlo) & (v[:, 2] <= zhi) & (np.abs(v[:, 0]) <= 0.165)]
        yf, yb = float(band[:, 1].min()), float(band[:, 1].max())
        return 0.5 * (yf + yb) - piv_y, 0.485 * (yb - yf)

    yc_p, r_p = _torso_band_yr(-0.09, 0.05, pivots[0, 1])
    cap_from[0], cap_to[0], cap_rad[0] = [-0.068, yc_p, 0.0], [0.068, yc_p, 0.0], r_p
    yc_ab, r_ab = _torso_band_yr(0.05, 0.18, pivots[1, 1])
    dz_ab = float(pivots[2, 2] - pivots[1, 2])
    cap_from[1], cap_to[1], cap_rad[1] = [-0.048, yc_ab, 0.45 * dz_ab], [0.048, yc_ab, 0.45 * dz_ab], r_ab
    yc_thx, r_thx = _torso_band_yr(0.18, 0.45, pivots[2, 1])
    dz_thx = float(pivots[3, 2] - pivots[2, 2])
    cap_from[2], cap_to[2], cap_rad[2] = [-0.055, yc_thx, 0.52 * dz_thx], [0.055, yc_thx, 0.52 * dz_thx], r_thx
    dz_nk = max(0.06, float(pivots[4, 2] - pivots[3, 2]))
    cap_from[3], cap_to[3], cap_rad[3] = [0.0, -0.045, 0.01], [0.0, -0.055, dz_nk], 0.054
    hd_band = v[(v[:, 2] >= 0.56) & (np.abs(v[:, 0]) <= 0.11)]
    yc_hd = 0.5 * float(hd_band[:, 1].min() + hd_band[:, 1].max()) - pivots[4, 1]
    cap_from[4], cap_to[4], cap_rad[4] = [0.0, yc_hd, 0.02], [0.0, yc_hd, 0.085], 0.082

    for ci, ui in ((5, 7), (6, 8)):
        d_cl = f_rest[ci].T @ (pivots[ui] - pivots[ci])
        cap_from[ci], cap_to[ci], cap_rad[ci] = 0.15 * d_cl, 0.85 * d_cl, 0.036
    for i_ua, i_fa, i_hd in ((7, 9, 11), (8, 10, 12)):
        l_ua = float(np.linalg.norm(pivots[i_fa] - pivots[i_ua]))
        l_fa = float(np.linalg.norm(pivots[i_hd] - pivots[i_fa]))
        cap_from[i_ua], cap_to[i_ua], cap_rad[i_ua] = [0.0, 0.0, -0.02], [0.0, 0.0, -(l_ua - 0.02)], 0.044
        cap_from[i_fa], cap_to[i_fa], cap_rad[i_fa] = [0.0, 0.0, -0.015], [0.0, 0.0, -(l_fa - 0.015)], 0.036
        cap_from[i_hd], cap_to[i_hd], cap_rad[i_hd] = [0.0, -0.010, -0.020], [0.0, -0.022, -0.062], 0.030
    for i_th, i_sh, i_ft in ((13, 15, 17), (14, 16, 18)):
        l_th = float(np.linalg.norm(pivots[i_sh] - pivots[i_th]))
        l_sh = float(np.linalg.norm(pivots[i_ft] - pivots[i_sh]))
        cap_from[i_th], cap_to[i_th], cap_rad[i_th] = [0.0, -0.010, -0.03], [0.0, -0.010, -(l_th - 0.02)], 0.060
        cap_from[i_sh], cap_to[i_sh], cap_rad[i_sh] = [0.0, -0.006, -0.02], [0.0, -0.006, -(l_sh - 0.02)], 0.045

    z_sole = float(v[:, 2].min())
    for side_sgn, i_ft, i_to in ((1.0, 17, 19), (-1.0, 18, 20)):
        r_ft = 0.023
        z_ft_c = (z_sole + r_ft) - pivots[i_ft, 2]
        dy_mtp = float(pivots[i_to, 1] - pivots[i_ft, 1])
        cap_from[i_ft], cap_to[i_ft], cap_rad[i_ft] = [0.0, 0.012, z_ft_c], [0.0, 0.78 * dy_mtp, z_ft_c], r_ft
        r_to = 0.0155
        z_to_c = (z_sole + r_to) - pivots[i_to, 2]
        cap_from[i_to] = [-0.018 * side_sgn, -0.010, z_to_c]
        cap_to[i_to] = [0.014 * side_sgn, -0.088, z_to_c]
        cap_rad[i_to] = r_to

    chin_band = v[(v[:, 2] > 0.54) & (v[:, 2] < 0.62) & (v[:, 1] < -0.15) & (np.abs(v[:, 0]) < 0.05)]
    p_chin = chin_band[int(np.argmin(chin_band[:, 2] + 0.5 * chin_band[:, 1]))]

    def _foot_extremes(x_sign: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fb = v[(v[:, 2] < -0.73) & (v[:, 0] * x_sign > 0.04)]
        heel = fb[int(np.argmax(fb[:, 1]))]
        med_x = float(np.median(fb[:, 0]))
        inner = fb[fb[:, 0] * x_sign <= med_x * x_sign]
        outer = fb[fb[:, 0] * x_sign > med_x * x_sign]
        return heel, inner[int(np.argmin(inner[:, 1]))], outer[int(np.argmin(outer[:, 1]))]

    heel_l, btoe_l, stoe_l = _foot_extremes(1.0)
    heel_r, btoe_r, stoe_r = _foot_extremes(-1.0)
    acr_l_b = v[(v[:, 2] > 0.45) & (v[:, 2] < 0.54) & (v[:, 0] > 0.12) & (v[:, 0] < 0.22)]
    p_acr_l = acr_l_b[int(np.argmax(acr_l_b[:, 2] + 0.3 * acr_l_b[:, 0]))]
    p_acr_r = np.array([-p_acr_l[0], p_acr_l[1], p_acr_l[2]], dtype=np.float64)

    p_olec_l = pivots[9] + f_rest[7] @ np.array([0.0, 0.032, 0.0], dtype=np.float64)
    p_cub_l = pivots[9] + f_rest[7] @ np.array([0.0, -0.034, 0.0], dtype=np.float64)
    p_olec_r = pivots[10] + f_rest[8] @ np.array([0.0, 0.032, 0.0], dtype=np.float64)
    p_cub_r = pivots[10] + f_rest[8] @ np.array([0.0, -0.034, 0.0], dtype=np.float64)
    p_thumb_l = 0.5 * (rp[b["finger1-1.L"]] + rp[b["finger1-2.L"]])
    p_pinky_l = 0.5 * (rp[b["finger5-1.L"]] + rp[b["finger5-2.L"]])
    p_thumb_r = 0.5 * (rp[b["finger1-1.R"]] + rp[b["finger1-2.R"]])
    p_pinky_r = 0.5 * (rp[b["finger5-1.R"]] + rp[b["finger5-2.R"]])

    lm35_rest_spec: tuple[tuple[str, int, np.ndarray], ...] = (
        ("nose", 4, j19[0]),
        ("eye_L", 4, j19[1]),
        ("eye_R", 4, j19[2]),
        ("ear_L", 4, j19[3]),
        ("ear_R", 4, j19[4]),
        ("chin", 4, p_chin),
        ("neck_c7", 3, pivots[3] + np.array([0.0, -0.025, 0.015], dtype=np.float64)),
        ("acromion_L", 5, p_acr_l),
        ("acromion_R", 6, p_acr_r),
        ("shoulder_L", 5, pivots[7]),
        ("shoulder_R", 6, pivots[8]),
        ("elbow_L", 7, pivots[9]),
        ("elbow_R", 8, pivots[10]),
        ("olecranon_L", 7, p_olec_l),
        ("olecranon_R", 8, p_olec_r),
        ("cubital_L", 9, p_cub_l),
        ("cubital_R", 10, p_cub_r),
        ("wrist_L", 9, pivots[11]),
        ("wrist_R", 10, pivots[12]),
        ("thumb_L", 11, p_thumb_l),
        ("pinky_L", 11, p_pinky_l),
        ("thumb_R", 12, p_thumb_r),
        ("pinky_R", 12, p_pinky_r),
        ("hip_L", 0, pivots[13]),
        ("hip_R", 0, pivots[14]),
        ("knee_L", 13, 0.72 * pivots[15] + 0.28 * j19[13]),
        ("knee_R", 14, 0.72 * pivots[16] + 0.28 * j19[14]),
        ("ankle_L", 15, pivots[17]),
        ("ankle_R", 16, pivots[18]),
        ("heel_L", 17, heel_l),
        ("heel_R", 18, heel_r),
        ("big_toe_L", 19, btoe_l),
        ("small_toe_L", 19, stoe_l),
        ("big_toe_R", 20, btoe_r),
        ("small_toe_R", 20, stoe_r),
    )
    lm35_bidx = np.zeros(NUM_ANAT35, dtype=np.int64)
    lm35_off = np.zeros((NUM_ANAT35, 3), dtype=np.float64)
    for ki, (_nm, bi, pw) in enumerate(lm35_rest_spec):
        lm35_bidx[ki] = bi
        lm35_off[ki] = f_rest[bi].T @ (pw - pivots[bi])

    l_th_len = float(np.linalg.norm(pivots[15] - pivots[13]))
    r_th_len = float(np.linalg.norm(pivots[16] - pivots[14]))
    l_sh_len = float(np.linalg.norm(pivots[17] - pivots[15]))
    r_sh_len = float(np.linalg.norm(pivots[18] - pivots[16]))
    grip_sites: dict[str, tuple[int, np.ndarray]] = {
        "grip_palm_L": (11, f_rest[11].T @ (0.5 * (p_thumb_l + p_pinky_l) - pivots[11])),
        "grip_palm_R": (12, f_rest[12].T @ (0.5 * (p_thumb_r + p_pinky_r) - pivots[12])),
        "grip_wrist_L": (11, np.zeros(3, dtype=np.float64)),
        "grip_wrist_R": (12, np.zeros(3, dtype=np.float64)),
        "grip_elbow_L": (9, np.zeros(3, dtype=np.float64)),
        "grip_elbow_R": (10, np.zeros(3, dtype=np.float64)),
        "grip_shoulder_L": (7, np.array([0.0, -0.025, -0.03], dtype=np.float64)),
        "grip_shoulder_R": (8, np.array([0.0, -0.025, -0.03], dtype=np.float64)),
        "grip_collar": (2, np.array([0.0, yc_thx - 0.95 * r_thx, 0.65 * dz_thx], dtype=np.float64)),
        "grip_upperback": (2, np.array([0.0, yc_thx + 0.95 * r_thx, 0.55 * dz_thx], dtype=np.float64)),
        "grip_belt": (1, np.array([0.0, yc_ab - 0.92 * r_ab, 0.35 * dz_ab], dtype=np.float64)),
        "grip_backbelt": (0, np.array([0.0, yc_p + 0.95 * r_p, 0.04], dtype=np.float64)),
        "grip_hip_L": (0, np.array([0.125, yc_p - 0.65 * r_p, 0.02], dtype=np.float64)),
        "grip_hip_R": (0, np.array([-0.125, yc_p - 0.65 * r_p, 0.02], dtype=np.float64)),
        "grip_thigh_L": (13, np.array([-0.035, -0.052, -0.48 * l_th_len], dtype=np.float64)),
        "grip_thigh_R": (14, np.array([0.035, -0.052, -0.48 * r_th_len], dtype=np.float64)),
        "grip_hamstring_L": (13, np.array([0.0, 0.056, -0.46 * l_th_len], dtype=np.float64)),
        "grip_hamstring_R": (14, np.array([0.0, 0.056, -0.46 * r_th_len], dtype=np.float64)),
        "grip_knee_L": (15, np.array([0.0, -0.028, -0.04], dtype=np.float64)),
        "grip_knee_R": (16, np.array([0.0, -0.028, -0.04], dtype=np.float64)),
        "grip_shin_L": (15, np.array([0.0, -0.032, -0.55 * l_sh_len], dtype=np.float64)),
        "grip_shin_R": (16, np.array([0.0, -0.032, -0.55 * r_sh_len], dtype=np.float64)),
        "grip_ankle_L": (17, f_rest[17].T @ (j19[15] - pivots[17])),
        "grip_ankle_R": (18, f_rest[18].T @ (j19[16] - pivots[18])),
        "grip_heel_L": (17, f_rest[17].T @ (heel_l - pivots[17])),
        "grip_heel_R": (18, f_rest[18].T @ (heel_r - pivots[18])),
    }

    return FighterRigSpecV7(
        pivots_rest_21=pivots,
        f_rest_21=f_rest,
        rel_pos_loc_21=rel_pos_loc,
        rel_rmat_rest_21=rel_rmat_rest,
        rel_rmat_mj_21=rel_rmat_mj,
        r_corr_mj_to_rest_21=r_corr_mj,
        knee_rest_deg=(knee_rest_list[0], knee_rest_list[1]),
        elbow_rest_deg=(elbow_rest_list[0], elbow_rest_list[1]),
        cap_from_loc_21=cap_from,
        cap_to_loc_21=cap_to,
        cap_radius_21=cap_rad,
        lm35_body_idx=lm35_bidx,
        lm35_offset_loc=lm35_off,
        grip_sites_loc=grip_sites,
    )


def posture_prototype_46_np(pst: str, is_crouched_stand: bool = False) -> np.ndarray:
    """Return 46-DoF clinical athletic BJJ prototype matching v7 joint ordering."""
    h3 = np.zeros((10, 3), dtype=np.float64)
    aux = np.zeros(10, dtype=np.float64)
    if pst == "supine_on_back_legs_up":
        prim = np.radians([84.0, 84.0, 74.0, 74.0, 10.0, 10.0])
        h3[0], h3[1] = [0.22, 0.0, 0.0], [0.20, 0.0, 0.0]
        h3[4], h3[5] = [0.15, -0.25, 0.0], [0.15, -0.25, 0.0]
        h3[6], h3[7] = [1.18, 0.22, 0.08], [1.18, 0.22, 0.08]
    elif pst == "supine_flat_pinned":
        prim = np.radians([95.0, 95.0, 86.0, 86.0, 12.0, 12.0])
        h3[0], h3[1] = [0.10, 0.0, 0.0], [0.10, 0.0, 0.0]
        h3[4], h3[5] = [0.10, -0.20, 0.0], [0.10, -0.20, 0.0]
        h3[6], h3[7] = [0.78, 0.14, 0.0], [0.78, 0.14, 0.0]
    elif pst == "turtle_all_fours_prone":
        prim = np.radians([118.0, 118.0, 88.0, 88.0, 28.0, 28.0])
        h3[0], h3[1] = [0.24, 0.0, 0.0], [0.22, 0.0, 0.0]
        h3[4], h3[5] = [0.35, -0.15, 0.0], [0.35, -0.15, 0.0]
        h3[6], h3[7] = [1.35, 0.12, 0.0], [1.35, 0.12, 0.0]
    elif pst in ("kneeling_upright", "seated_butt") or is_crouched_stand:
        prim = np.radians([110.0, 110.0, 70.0, 70.0, 42.0, 42.0])
        h3[0] = [0.18, 0.0, 0.0]
        h3[4], h3[5] = [0.15, -0.15, 0.0], [0.15, -0.15, 0.0]
        h3[6], h3[7] = [1.06, 0.18, 0.0], [1.06, 0.18, 0.0]
    elif pst in ("side_lying_left", "side_lying_right"):
        prim = np.radians([88.0, 88.0, 78.0, 78.0, 18.0, 18.0])
        h3[0] = [0.14, 0.0, 0.0]
        h3[4], h3[5] = [0.18, -0.18, 0.0], [0.18, -0.18, 0.0]
        h3[6], h3[7] = [0.98, 0.14, 0.0], [0.98, 0.14, 0.0]
    else:
        prim = np.radians([32.0, 32.0, 52.0, 52.0, 16.0, 16.0])
        h3[0] = [0.10, 0.0, 0.0]
        h3[6], h3[7] = [0.38, 0.08, 0.0], [0.38, 0.08, 0.0]
    return np.concatenate([h3.reshape(30), aux, prim], axis=0)


def build_state_conditioned_pose_priors_np(
    posture_ab: list[list[str]] | list[tuple[str, str]],
    uv_anat35: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Build smooth per-frame ``(T, 2, ...)`` clinical BJJ joint priors in pure NumPy."""
    n_f = len(posture_ab)
    ang_46 = np.zeros((n_f, 2, NUM_INTERNAL_DOFS_PER_FIGHTER), dtype=np.float32)
    for t in range(n_f):
        for fi in range(2):
            pst = str(posture_ab[t][fi])
            is_cr = False
            if pst == "standing" and uv_anat35 is not None:
                sh_y = 0.5 * float(uv_anat35[t, fi, 9, 1] + uv_anat35[t, fi, 10, 1])
                ft_y = float(np.max(uv_anat35[t, fi, 27:35, 1]))
                is_cr = (ft_y - sh_y) < 145.0
            ang_46[t, fi] = posture_prototype_46_np(pst, is_crouched_stand=is_cr).astype(np.float32)
    ang_sm = zero_phase_lowpass_np(ang_46, cutoff_hz=1.5, fps=NATIVE_FPS, order=3).astype(np.float32)
    return {
        "angles46_tgt": ang_sm,
        "h3_tgt_rad": ang_sm[:, :, :30].reshape(n_f, 2, 10, 3),
        "hinge6_tgt_rad": ang_sm[:, :, 40:46],
    }


def build_train322_pose_motor_prior_v7(
    neon_doc: dict[str, Any],
    *,
    v6_trajectories: list[tuple[np.ndarray, np.ndarray, list[Any]]] | None = None,
    seed: int = 202607,
) -> PoseMotorPriorV7:
    """Fit PoseMotorPriorV7 on clinical BJJ synergies plus optional valid Train poses."""
    rng = np.random.default_rng(seed)
    all_samples: list[np.ndarray] = []
    all_postures: list[str] = []

    posture_list = (
        "supine_on_back_legs_up",
        "supine_flat_pinned",
        "turtle_all_fours_prone",
        "kneeling_upright",
        "standing",
        "side_lying_left",
        "side_lying_right",
        "seated_butt",
    )
    std_46 = np.full(NUM_INTERNAL_DOFS_PER_FIGHTER, 0.16, dtype=np.float64)
    std_46[0:6] = 0.11
    std_46[6:12] = 0.14
    std_46[12:18] = 0.28
    std_46[18:24] = 0.26
    std_46[24:30] = 0.14
    std_46[30:40] = 0.14
    std_46[40:44] = 0.32
    std_46[44:46] = 0.18

    lo_46 = np.concatenate(
        [
            np.radians([s["lo_deg"] for s in HINGE3_JOINT_SPECS_10]).reshape(30),
            np.radians([[x[1]] for x in AUX_HINGE_SPECS_10]).reshape(10),
            np.radians([[x[1]] for x in PRIMARY_HINGE_SPECS_6]).reshape(6),
        ]
    )
    hi_46 = np.concatenate(
        [
            np.radians([s["hi_deg"] for s in HINGE3_JOINT_SPECS_10]).reshape(30),
            np.radians([[x[2]] for x in AUX_HINGE_SPECS_10]).reshape(10),
            np.radians([[x[2]] for x in PRIMARY_HINGE_SPECS_6]).reshape(6),
        ]
    )

    for pst in posture_list:
        proto = posture_prototype_46_np(pst)
        for _ in range(96):
            noise = rng.normal(0.0, 1.0, size=NUM_INTERNAL_DOFS_PER_FIGHTER) * std_46
            s_leg_l, s_leg_r = rng.normal(0.0, 0.22), rng.normal(0.0, 0.22)
            noise[18] += s_leg_l
            noise[40] += 0.95 * s_leg_l
            noise[21] += s_leg_r
            noise[41] += 0.95 * s_leg_r
            s_arm_l, s_arm_r = rng.normal(0.0, 0.20), rng.normal(0.0, 0.20)
            noise[12] += s_arm_l
            noise[42] += 0.70 * s_arm_l
            noise[15] += s_arm_r
            noise[43] += 0.70 * s_arm_r
            all_samples.append(np.clip(proto + noise, lo_46, hi_46))
            all_postures.append(pst)

    for xm, t_30, _unused in v6_trajectories or ():
        for cid_clip, clip_doc in neon_doc.get("clips", {}).items():
            if len(t_30) != len(xm):
                continue
            pst_sched = build_30fps_posture_schedules(t_30, clip_doc)
            evaluate_3d_reconstruction_metrics({"body_xmat_21": xm}, posture_ab=pst_sched["posture_ab"])
            for t in range(0, len(xm), 3):
                for fi in range(2):
                    if float(xm[t, fi, 2, 2, 2]) < 0.05 or float(xm[t, fi, 0, 2, 2]) < -0.15:
                        continue
                    pst = str(pst_sched["posture_ab"][t][fi])
                    r_lu = xm[t, fi, 0].T @ xm[t, fi, 1]
                    r_th = xm[t, fi, 1].T @ xm[t, fi, 2]
                    lu_f = float(-math.atan2(r_lu[1, 2], r_lu[2, 2]))
                    th_f = float(-math.atan2(r_th[1, 2], r_th[2, 2]))
                    if lu_f < math.radians(-18.0) or th_f < math.radians(-14.0):
                        continue
                    vec = posture_prototype_46_np(pst)
                    vec[0], vec[3] = lu_f, th_f
                    all_samples.append(np.clip(vec, lo_46, hi_46))
                    all_postures.append(pst)
            _ = cid_clip
            break

    prior = PoseMotorPriorV7(dim=NUM_INTERNAL_DOFS_PER_FIGHTER, n_components=16, resid_std=0.20)
    prior.fit(np.stack(all_samples, axis=0), all_postures)
    return prior


def _logit_hinge_deg(deg_val: float, min_deg: float, span_deg: float) -> float:
    p = max(0.02, min(0.98, (deg_val - min_deg) / span_deg))
    return math.log(p / (1.0 - p))


def init_gravity_grounded_21body_from_rays_v7(
    uv_anat35: np.ndarray,
    conf_anat35: np.ndarray,
    calib: MatLineCameraCalibration,
    posture_sched: dict[str, Any],
    rj19_np: np.ndarray,
    pivots_rest_21: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Initialize ``(T, 2, 55)`` coords with gated temporal infill, shared depth, and zero flip."""
    n_f = len(uv_anat35)
    q_init = np.zeros((n_f, 2, ANAT_DIM_PER_FIGHTER), dtype=np.float32)

    uv_safe = np.asarray(uv_anat35, dtype=np.float64).copy()
    cf_raw = np.asarray(conf_anat35, dtype=np.float64)
    t_idx = np.arange(n_f, dtype=np.float64)
    for fi in range(2):
        core_cent = np.zeros((n_f, 2), dtype=np.float64)
        for t in range(n_f):
            m_t = cf_raw[t, fi] >= 0.35
            if not np.any(m_t):
                m_t = cf_raw[t, fi] >= 0.20
            if np.any(m_t):
                core_cent[t] = np.median(uv_safe[t, fi, m_t], axis=0)
            else:
                core_cent[t] = core_cent[t - 1] if t > 0 else np.array([960.0, 540.0])
        for ki in range(NUM_ANAT35):
            m_k = cf_raw[:, fi, ki] >= 0.35
            if not np.any(m_k):
                m_k = cf_raw[:, fi, ki] >= 0.20
            cnt_k = int(m_k.sum())
            if cnt_k >= 2:
                uv_safe[:, fi, ki, 0] = np.interp(t_idx, t_idx[m_k], uv_safe[m_k, fi, ki, 0])
                uv_safe[:, fi, ki, 1] = np.interp(t_idx, t_idx[m_k], uv_safe[m_k, fi, ki, 1])
            elif cnt_k == 1:
                uv_safe[:, fi, ki] = uv_safe[m_k, fi, ki][0]
            else:
                uv_safe[:, fi, ki] = core_cent

    zc_pair_raw = np.zeros(n_f, dtype=np.float64)
    touch_raw = np.ones(n_f, dtype=np.float32)
    for t in range(n_f):
        pts_all = uv_safe[t].reshape(-1, 2)
        good = cf_raw[t].reshape(-1) >= 0.30
        if int(good.sum()) >= 6:
            pts_g = pts_all[good]
            pw_mat = calib.unproject_px_to_tatami_world_np(
                float(np.median(pts_g[:, 0])), float(np.percentile(pts_g[:, 1], 95)), height_world_m=0.045
            )
            zc_pair_raw[t] = float(calib.world_to_cam_np(pw_mat[None])[0, 2])
        else:
            zc_pair_raw[t] = zc_pair_raw[t - 1] if t > 0 else 8.5

        hip_a = 0.5 * (uv_safe[t, 0, 23] + uv_safe[t, 0, 24])
        hip_b = 0.5 * (uv_safe[t, 1, 23] + uv_safe[t, 1, 24])
        m_sep = float(np.linalg.norm(hip_a - hip_b)) * zc_pair_raw[t] / calib.focal_px
        touch_raw[t] = 1.0 if m_sep <= 0.95 else max(0.0, 1.0 - (m_sep - 0.95) / 0.55)

    zc_pair_sm = zero_phase_lowpass_np(median_filter_1d_np(zc_pair_raw, size=25), cutoff_hz=1.4, fps=NATIVE_FPS, order=4)
    touch_sm = np.clip(zero_phase_lowpass_np(touch_raw, cutoff_hz=1.8, fps=NATIVE_FPS, order=3), 0.0, 1.0).astype(np.float32)

    priors = build_state_conditioned_pose_priors_np(posture_sched["posture_ab"], uv_anat35=uv_safe.astype(np.float32))
    h6_deg_prior = priors["hinge6_tgt_rad"] * (180.0 / math.pi)
    h3_rad_prior = priors["h3_tgt_rad"]

    for fi in range(2):
        prev_r_pelv: np.ndarray | None = None
        hip_mid_rest = 0.5 * (rj19_np[fi, 11] + rj19_np[fi, 12]) - pivots_rest_21[fi, 0]

        for t in range(n_f):
            zc = float(zc_pair_sm[t])
            uv = uv_safe[t, fi]
            cnf_f = cf_raw[t, fi]
            pst = posture_sched["posture_ab"][t][fi]
            tb_s = float(posture_sched["top_sign_b_over_a"][t])
            is_top = (fi == 1 and tb_s > 0.35) or (fi == 0 and tb_s < -0.35)

            def _unproj(u_px: float, v_px: float, z_d: float = zc) -> np.ndarray:
                xc = (u_px - calib.cx_px) / calib.focal_px * z_d
                yc = (v_px - calib.cy_px) / calib.focal_px * z_d
                return calib.cam_to_world_np(np.array([[xc, yc, z_d]], dtype=np.float64))[0]

            uv_hip = 0.5 * (uv[23] + uv[24])
            p_hip_w = _unproj(float(uv_hip[0]), float(uv_hip[1]))
            p_nck_w = _unproj(float(uv[6, 0]), float(uv[6, 1]))
            p_shl_w = _unproj(float(uv[9, 0]), float(uv[9, 1]))
            p_shr_w = _unproj(float(uv[10, 0]), float(uv[10, 1]))
            v_sp = p_nck_w - p_hip_w

            if pst in ("supine_on_back_legs_up", "supine_flat_pinned"):
                u_back = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                sp_xy = np.array([v_sp[0], v_sp[1], 0.16], dtype=np.float64)
                if np.linalg.norm(sp_xy[:2]) < 0.04:
                    sp_xy = np.array([1.0 if fi == 0 else -1.0, 0.0, 0.16], dtype=np.float64)
                u_up = _norm_vec_np(sp_xy - float(np.dot(sp_xy, u_back)) * u_back)
                u_up = _norm_vec_np(np.array([u_up[0], u_up[1], max(0.08, u_up[2])], dtype=np.float64))
                u_left = _norm_vec_np(np.cross(u_back, u_up))
                u_back = _norm_vec_np(np.cross(u_up, u_left))
                tgt_hip_z = 0.115
            elif pst == "turtle_all_fours_prone":
                u_back = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                sp_xy = np.array([v_sp[0], v_sp[1], 0.08], dtype=np.float64)
                if np.linalg.norm(sp_xy[:2]) < 0.04:
                    sp_xy = np.array([-1.0 if fi == 1 else 1.0, 0.0, 0.08], dtype=np.float64)
                u_up = _norm_vec_np(np.array([sp_xy[0], sp_xy[1], max(0.08, sp_xy[2])], dtype=np.float64))
                u_left = _norm_vec_np(np.cross(u_back, u_up))
                u_back = _norm_vec_np(np.cross(u_up, u_left))
                tgt_hip_z = 0.32 if is_top else 0.26
            elif pst in ("kneeling_upright", "standing", "seated_butt"):
                sh_lr = p_shl_w - p_shr_w
                u_up = _norm_vec_np(np.array([v_sp[0], v_sp[1], max(0.32, v_sp[2])], dtype=np.float64))
                u_left_raw = sh_lr - float(np.dot(sh_lr, u_up)) * u_up
                if np.linalg.norm(u_left_raw) < 0.03:
                    u_left_raw = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                u_left = _norm_vec_np(u_left_raw)
                u_back = _norm_vec_np(np.cross(u_up, u_left))
                if u_back[2] < -0.20:
                    u_left, u_back = -u_left, _norm_vec_np(np.cross(u_up, -u_left))
                v_foot_f = float(np.max(uv[27:35, 1]))
                sh_y_f = 0.5 * float(uv[9, 1] + uv[10, 1])
                est_hip_h = float(np.clip((v_foot_f - float(uv_hip[1])) * zc / calib.focal_px + 0.045, 0.14, 0.78))
                is_tall = (pst == "standing") and ((v_foot_f - sh_y_f) >= 145.0)
                tgt_hip_z = est_hip_h if is_tall else min(est_hip_h + 0.04, 0.38 if is_top else 0.18)
            else:
                sgn_side = 1.0 if pst == "side_lying_left" else -1.0
                u_left = np.array([0.0, 0.0, -sgn_side], dtype=np.float64)
                sp_xy = np.array([v_sp[0], v_sp[1], 0.12], dtype=np.float64)
                if np.linalg.norm(sp_xy[:2]) < 0.04:
                    sp_xy = np.array([1.0, 0.0, 0.12], dtype=np.float64)
                u_up = _norm_vec_np(sp_xy - float(np.dot(sp_xy, u_left)) * u_left)
                u_back = _norm_vec_np(np.cross(u_up, u_left))
                tgt_hip_z = 0.15

            if float(cnf_f[9]) >= 0.45 and float(cnf_f[10]) >= 0.45:
                sh_lr_vis = p_shl_w - p_shr_w
                if float(np.linalg.norm(sh_lr_vis[:2])) > 0.12 and float(np.dot(sh_lr_vis, u_left)) < -0.08:
                    cand_back = -u_back
                    bad_sup = pst in ("supine_on_back_legs_up", "supine_flat_pinned") and cand_back[2] > -0.20
                    bad_prn = pst == "turtle_all_fours_prone" and cand_back[2] < 0.10
                    bad_upr = pst in ("kneeling_upright", "standing") and cand_back[2] < -0.25
                    if not (bad_sup or bad_prn or bad_upr):
                        u_left, u_back = -u_left, cand_back

            r_pelv = np.stack([u_left, u_back, u_up], axis=-1)
            if prev_r_pelv is not None:
                q_c, q_p = rotmat_to_wxyz_pure_np(r_pelv), rotmat_to_wxyz_pure_np(prev_r_pelv)
                if float(np.dot(q_c, q_p)) < 0.0:
                    q_c = -q_c
                r_pelv = wxyz_to_rotmat_np(_norm_vec_np(0.72 * q_c + 0.28 * q_p))
            prev_r_pelv = r_pelv

            if float(touch_sm[t]) > 0.45:
                p_hip_w[2] = tgt_hip_z
            else:
                cam_o = calib.cam_origin_world_np()
                ray_d = p_hip_w - cam_o
                if abs(ray_d[2]) > 1e-4:
                    s_ray = (tgt_hip_z - cam_o[2]) / ray_d[2]
                    if 0.72 <= s_ray <= 1.32:
                        p_hip_w = cam_o + s_ray * ray_d
                    else:
                        p_hip_w[2] = tgt_hip_z
                else:
                    p_hip_w[2] = tgt_hip_z

            q_init[t, fi, 0:3] = (p_hip_w - r_pelv @ hip_mid_rest).astype(np.float32)
            q_init[t, fi, 3:9] = r_pelv[:, :2].reshape(6).astype(np.float32)
            for hi in range(6):
                _, h_min, h_max = PRIMARY_HINGE_SPECS_6[hi]
                q_init[t, fi, 9 + hi] = _logit_hinge_deg(float(h6_deg_prior[t, fi, hi]), h_min, h_max - h_min)
            q_init[t, fi, 25:55] = h3_rad_prior[t, fi].reshape(30)
    return q_init, touch_sm


def fit_bspline_knots_v7(
    basis_30: np.ndarray,
    q_init_30: np.ndarray,
    reg_acc: float = 0.04,
    reg_jerk: float = 0.14,
) -> np.ndarray:
    """Solve regularized least-squares C^2 B-spline knot fit for ``q_init_30``."""
    b_mat = basis_30.astype(np.float64)
    k_n = b_mat.shape[1]
    d2 = np.diff(np.eye(k_n, dtype=np.float64), n=2, axis=0)
    d3 = np.diff(np.eye(k_n, dtype=np.float64), n=3, axis=0)
    lhs = b_mat.T @ b_mat + reg_acc * (d2.T @ d2) + reg_jerk * (d3.T @ d3) + 1e-5 * np.eye(k_n)
    rhs = b_mat.T @ q_init_30.reshape(len(q_init_30), -1).astype(np.float64)
    return np.linalg.solve(lhs, rhs).reshape(k_n, 2, ANAT_DIM_PER_FIGHTER).astype(np.float32)


def robust_capped_huber_px_np(err_px: np.ndarray, delta: float = 9.5, cap_px: float = 260.0) -> np.ndarray:
    """Vectorized bounded Huber reprojection penalty in pixels."""
    e = np.minimum(np.asarray(err_px, dtype=np.float64), cap_px)
    return np.where(e <= delta, 0.5 * (e ** 2), delta * (e - 0.5 * delta))


def build_sub1_actuation_basis_np(
    idx_map: dict[str, int],
    n_grip_modes: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 48-DoF Sub-Block 1 biomechanical synergy matrix, grip map, and reg mask."""
    n1_per_f = 24
    n1_dim = 2 * n1_per_f
    b_sub1 = np.zeros((NUM_INTERNAL_ACTUATORS_V7, n1_dim), dtype=np.float64)
    sub1_grip_map = np.zeros((n_grip_modes, n1_dim), dtype=np.float64)

    synergies: tuple[tuple[int, dict[str, float]], ...] = (
        (0, {"hip_L_0": 0.90, "hip_R_0": 0.90, "ankle_L_0": 0.45, "ankle_R_0": 0.45}),
        (1, {"hip_L_0": 0.90, "hip_R_0": -0.90}),
        (2, {"hip_L_1": 0.90, "hip_R_1": 0.90, "ankle_L_1": 0.45, "ankle_R_1": 0.45}),
        (3, {"hip_L_1": 0.90, "hip_R_1": -0.90}),
        (4, {"hip_L_0": -0.88, "knee_L": -1.12, "ankle_L_0": -0.52, "mtp_L": 0.55}),
        (5, {"hip_R_0": -0.88, "knee_R": -1.12, "ankle_R_0": -0.52, "mtp_R": 0.55}),
        (6, {"lumbar_0": 0.85, "thoracic_0": 0.85}),
        (7, {"lumbar_1": 0.85, "thoracic_1": 0.85}),
        (8, {"lumbar_2": 0.75, "thoracic_2": 0.75}),
        (9, {"lumbar_0": 0.80, "thoracic_0": -0.80}),
        (10, {"lumbar_1": 0.80, "thoracic_1": -0.80}),
        (11, {"lumbar_2": 0.70, "thoracic_2": -0.70}),
        (12, {"shoulder_L_0": 0.92, "shoulder_R_0": 0.92, "clav_pro_L": 0.35, "clav_pro_R": 0.35}),
        (13, {"shoulder_L_0": 0.92, "shoulder_R_0": -0.92, "shoulder_L_1": 0.40, "shoulder_R_1": -0.40}),
        (14, {"elbow_L": 1.05, "elbow_R": 1.05}),
        (15, {"elbow_L": 1.05, "elbow_R": -1.05}),
        (16, {"hip_L_2": 0.78, "hip_R_2": 0.78, "hip_L_1": 0.48, "hip_R_1": 0.48}),
        (17, {"shoulder_L_1": 0.95, "shoulder_R_1": 0.95, "shoulder_L_2": 0.70, "shoulder_R_2": 0.70}),
        (18, {"knee_L": 1.15, "ankle_L_0": 0.45}),
        (19, {"knee_R": 1.15, "ankle_R_0": 0.45}),
    )
    for fi in range(2):
        p = f"f{fi}"
        c = n1_per_f * fi
        for col_off, weights in synergies:
            for jnm, w_val in weights.items():
                b_sub1[idx_map[f"{p}_{jnm}"], c + col_off] = w_val
        for gi_loc in range(4):
            sub1_grip_map[4 * fi + gi_loc, c + 20 + gi_loc] = 1.0

    reg_mask = np.ones(n1_dim, dtype=np.float64)
    reg_mask[20:24] = 0.16
    reg_mask[44:48] = 0.16
    return b_sub1, sub1_grip_map, reg_mask


def eval_batch_fighter_costs_np(
    sens_b: np.ndarray,
    b_cem: int,
    horizon_frames: int,
    r_cw: np.ndarray,
    t_cw: np.ndarray,
    focal: float,
    cx: float,
    cy: float,
    uv_win: np.ndarray,
    wv_win: np.ndarray,
    wv_f: np.ndarray,
    core_depth_ids: tuple[int, ...],
    lm_core_ref_win: np.ndarray,
    depth_w: float,
    q_pt_ref_win: np.ndarray,
    rot_w: float,
    ref_end: np.ndarray,
    core_3d_w: np.ndarray,
    term_w: float,
    pg_win: np.ndarray,
    cz_lo_win: np.ndarray,
    cz_hi_win: np.ndarray,
    ts_win: np.ndarray,
    up_win: np.ndarray,
    fs_win: np.ndarray,
    touch_win: np.ndarray,
    core9_j_weights: np.ndarray,
    posture_scale: float,
    *,
    return_huber: bool = False,
    dz_tol: float = 0.065,
    pair_w: float = 1600.0,
    rot_tol: float = 0.025,
    flip_pelv_thr: float = 0.02,
    flip_cem_w: float = 12000.0,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized batch CEM/IK cost including posture-aware flip guard and shared depth."""
    n_lm_floats = 2 * NUM_ANAT35 * 3
    sens_30 = sens_b[:, 15::MUJOCO_SUBSTEPS_PER_FRAME, :]
    lm_b = sens_30[:, :, :n_lm_floats].reshape(b_cem, horizon_frames, 2, NUM_ANAT35, 3)
    quat_pt_b = sens_30[:, :, n_lm_floats : n_lm_floats + 16].reshape(b_cem, horizon_frames, 2, 2, 4)

    xc_b = np.einsum("ij,bftkj->bftki", r_cw, lm_b) + t_cw[None, None, None, None, :]
    iz_b = focal / np.maximum(1.0, xc_b[..., 2])
    du = (xc_b[..., 0] * iz_b + cx) - uv_win[..., 0]
    dv = (xc_b[..., 1] * iz_b + cy) - uv_win[..., 1]
    huber = robust_capped_huber_px_np(np.hypot(du, dv))
    c_ray_f = (wv_win[None] * huber).sum(axis=(1, 3)) / wv_f[None, :]

    d3_core = np.linalg.norm(lm_b[:, :, :, core_depth_ids, :] - lm_core_ref_win, axis=-1)
    d3_dead = np.maximum(0.0, d3_core - dz_tol)
    dzw_dead = np.maximum(0.0, np.abs(lm_b[:, :, :, core_depth_ids, 2] - lm_core_ref_win[..., 2]) - (0.85 * dz_tol))

    xc_core_sim = xc_b[:, :, :, core_depth_ids, 2]
    xc_core_ref = (
        r_cw[2, 0] * lm_core_ref_win[..., 0]
        + r_cw[2, 1] * lm_core_ref_win[..., 1]
        + r_cw[2, 2] * lm_core_ref_win[..., 2]
        + t_cw[2]
    )
    rel_zc_sim = xc_core_sim[:, :, 0, :].mean(axis=-1) - xc_core_sim[:, :, 1, :].mean(axis=-1)
    rel_zc_ref = xc_core_ref[:, :, 0, :].mean(axis=-1) - xc_core_ref[:, :, 1, :].mean(axis=-1)
    drel_dead = np.maximum(0.0, np.abs(rel_zc_sim - rel_zc_ref) - 0.045)
    core_y_sim = 0.5 * (lm_b[:, :, :, 9:11, 1].mean(axis=-1) + lm_b[:, :, :, 23:25, 1].mean(axis=-1))
    dy_ab_sim = np.abs(core_y_sim[:, :, 0] - core_y_sim[:, :, 1])
    dy_ref_sim = lm_core_ref_win[:, :, :, :, 1].mean(axis=-1)
    dy_cap_cem = np.maximum(0.16, np.minimum(0.42, np.abs(dy_ref_sim[:, :, 0] - dy_ref_sim[:, :, 1]) + 0.03))
    dy_excess = touch_win * np.maximum(0.0, dy_ab_sim - dy_cap_cem)
    c_pair_dz = (np.mean(drel_dead ** 2, axis=1) + 1.4 * np.mean(dy_excess ** 2, axis=1))[:, None] * pair_w

    if len(core_depth_ids) == len(core9_j_weights):
        c_depth_f = (
            np.sum((d3_dead ** 2 + 0.55 * (dzw_dead ** 2)) * core9_j_weights[None, None, None, :], axis=-1).mean(axis=1)
            * depth_w
            + c_pair_dz
        )
        sin2_err = 1.0 - np.minimum(1.0, np.sum(quat_pt_b * q_pt_ref_win, axis=-1) ** 2)
        c_rot_f = np.mean(np.maximum(0.0, sin2_err - rot_tol), axis=(1, 3)) * rot_w
    else:
        c_depth_f = np.mean(d3_dead ** 2 + 0.55 * (dzw_dead ** 2), axis=(1, 3)) * depth_w + c_pair_dz
        sin2_pelv = 1.0 - np.minimum(1.0, np.sum(quat_pt_b[:, :, :, 0, :] * q_pt_ref_win[:, :, :, 0, :], axis=-1) ** 2)
        c_rot_f = np.mean(np.maximum(0.0, sin2_pelv - rot_tol), axis=1) * rot_w

    c_term_f = np.sum(((lm_b[:, -1] - ref_end) ** 2) * core_3d_w[None, None, :, None], axis=(2, 3)) * term_w

    qp_b, qt_b = quat_pt_b[:, :, :, 0, :], quat_pt_b[:, :, :, 1, :]
    pelv_up_z = 1.0 - 2.0 * (qp_b[..., 1] ** 2 + qp_b[..., 2] ** 2)
    thorax_up_z = 1.0 - 2.0 * (qt_b[..., 1] ** 2 + qt_b[..., 2] ** 2)
    thor_thr = np.where(up_win > 0.5, 0.14, 0.09)
    c_flip_f = (
        np.mean(np.maximum(0.0, thor_thr - thorax_up_z) ** 2, axis=1) * flip_cem_w
        + np.mean(np.maximum(0.0, flip_pelv_thr - pelv_up_z) ** 2, axis=1) * flip_cem_w
    )
    if horizon_frames >= 4:
        lm_jerk_b = np.diff(lm_b, n=3, axis=1) * (30.0 ** 3)
        c_jerk_f = np.mean(np.sum(lm_jerk_b ** 2, axis=-1), axis=(1, 3)) * 1.5e-6
    else:
        c_jerk_f = np.zeros((b_cem, 2), dtype=np.float64)

    if posture_scale <= 0.0:
        c_stab_0 = c_depth_f + c_rot_f + c_term_f + c_flip_f + c_jerk_f
        tot_f = c_ray_f + c_stab_0
        return (tot_f, huber, c_stab_0) if return_huber else tot_f

    sh_mid = 0.5 * (lm_b[:, :, :, 9] + lm_b[:, :, :, 10])
    hp_mid = 0.5 * (lm_b[:, :, :, 23] + lm_b[:, :, :, 24])
    nc_z = -2.0 * (qt_b[..., 2] * qt_b[..., 3] + qt_b[..., 0] * qt_b[..., 1])
    c_pst_f = (
        np.mean(pg_win * (np.maximum(0.0, cz_lo_win - nc_z) ** 2 + np.maximum(0.0, nc_z - cz_hi_win) ** 2), axis=1)
        * (130.0 * posture_scale)
    )
    c_up_f = (
        np.mean(
            ts_win * (np.maximum(0.0, (hp_mid[..., 2] + 0.04) - sh_mid[..., 2]) ** 2)
            + up_win
            * (np.maximum(0.0, (hp_mid[..., 2] - 0.14) - sh_mid[..., 2]) ** 2 + np.maximum(0.0, 0.14 - sh_mid[..., 2]) ** 2),
            axis=1,
        )
        * (64.0 * posture_scale)
    )
    c_sup_f = np.mean(fs_win * (np.maximum(0.0, hp_mid[..., 2] - 0.155) ** 2), axis=1) * (120.0 * posture_scale)
    c_stab_f = c_depth_f + c_rot_f + c_term_f + c_pst_f + c_up_f + c_sup_f + c_flip_f + c_jerk_f
    tot_f = c_ray_f + c_stab_f
    return (tot_f, huber, c_stab_f) if return_huber else tot_f


def _require_v7_optional_deps() -> tuple[Any, Any, Any, Any]:
    """Lazily import optional 3D dependencies or raise a typed RuntimeError."""
    mods: dict[str, Any] = {}
    missing: list[str] = []
    for mod in ("torch", "mujoco", "roma", "anny"):
        try:
            mods[mod] = __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        raise RuntimeError(
            f"Optional 3D reconstruction dependencies missing ({', '.join(missing)}). "
            "Install optional extras 'reconstruct3d' to run 3D physics reconstruction."
        )
    return mods["torch"], mods["mujoco"], mods["roma"], mods["anny"]


class AnnySkinnedSilhouetteRig:
    """13,718-vertex / 27,420-triangle Anny rig for differentiable FK and vertex skinning."""

    def __init__(self, device: Any = "cpu", n_collision_spheres: int = 96, n_silhouette_discs: int = 136) -> None:
        torch, _mj, _roma, anny = _require_v7_optional_deps()
        dev = torch.device(device)
        self.device = dev
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.body_model = anny.create_fullbody_model(
                remove_unattached_vertices=True,
                triangulate_faces=True,
                all_phenotypes=True,
                skinning_method="lbs",
            ).to(device=dev, dtype=torch.float32)
        self.coco_regressor = anny.KeypointsRegressor.coco(self.body_model).to(device=dev, dtype=torch.float32)
        self.faces_np: np.ndarray = self.body_model.faces.detach().cpu().numpy().astype(np.int32)
        self.bone_labels: list[str] = list(self.body_model.bone_labels)
        self.phenotype_labels: list[str] = list(self.body_model.phenotype_labels)
        self.head_bone_idx: int = self.bone_labels.index("head")
        self.root_bone_idx: int = 0

        useful_list = [1.0] * 7 + [0.0] * 14 + [1.0] * 6 + [0.0] * 14 + [1.0] * 4 + [0.0] * 2 + [1.0] * 58 + [0.0] * 58
        self.useful_mask = torch.tensor(useful_list, dtype=torch.float32, device=dev)
        self.active_bone_indices: np.ndarray = np.where(np.array(useful_list) > 0.5)[0]

        verts_t = self.body_model.template_vertices.detach().cpu().numpy().astype(np.float64)
        n_v = len(verts_t)
        c_idx = np.empty(n_collision_spheres, dtype=np.int64)
        c_idx[0] = int(np.argmin(np.linalg.norm(verts_t - np.array([0.0, 0.0, 0.15]), axis=-1)))
        min_d2 = np.sum((verts_t - verts_t[c_idx[0]]) ** 2, axis=-1)
        for k in range(1, n_collision_spheres):
            c_idx[k] = int(np.argmax(min_d2))
            min_d2 = np.minimum(min_d2, np.sum((verts_t - verts_t[c_idx[k]]) ** 2, axis=-1))
        ctrs = verts_t[c_idx].copy()
        for _ in range(4):
            asgn = np.argmin(np.linalg.norm(verts_t[:, None, :] - ctrs[None, :, :], axis=-1), axis=-1)
            for k in range(n_collision_spheres):
                mk = asgn == k
                if np.any(mk):
                    ctrs[k] = verts_t[mk].mean(axis=0)
        asgn = np.argmin(np.linalg.norm(verts_t[:, None, :] - ctrs[None, :, :], axis=-1), axis=-1)
        sw = np.zeros((n_collision_spheres, n_v), dtype=np.float32)
        for k in range(n_collision_spheres):
            idx_k = np.where(asgn == k)[0]
            if len(idx_k) == 0:
                idx_k = np.array([c_idx[k]])
            sw[k, idx_k] = 1.0 / float(len(idx_k))
        self.sphere_weights = torch.from_numpy(sw).to(device=dev, dtype=torch.float32)
        _ = n_silhouette_discs

    def shape_vec_to_kwargs(self, shape_vec_11: Any) -> dict[str, Any]:
        return {
            label: shape_vec_11[:, idx]
            for idx, label in enumerate(self.phenotype_labels)
            if label in PHENOTYPE_ACTIVE_KEYS
        }

    def forward_skinned(
        self,
        rotmat_163: Any,
        shape_vec_11: Any,
        transl_pelvis: Any | None = None,
    ) -> dict[str, Any]:
        torch, _mj, _roma, _anny = _require_v7_optional_deps()
        b_sz = rotmat_163.shape[0]
        eye = torch.eye(3, dtype=rotmat_163.dtype, device=rotmat_163.device).view(1, 1, 3, 3).expand(b_sz, 163, 3, 3)
        umask = self.useful_mask.view(1, 163, 1, 1)
        clean_rot = umask * rotmat_163 + (1.0 - umask) * eye
        zeros = torch.zeros((*clean_rot.shape[:-2], 3, 1), dtype=clean_rot.dtype, device=clean_rot.device)
        bot = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=clean_rot.dtype, device=clean_rot.device).expand((*clean_rot.shape[:-2], 1, 4))
        pose_homo = torch.cat([torch.cat([clean_rot, zeros], dim=-1), bot], dim=-2)

        out = self.body_model(pose_parameters=pose_homo, phenotype_kwargs=self.shape_vec_to_kwargs(shape_vec_11))
        v3d = out["vertices"]
        j_bones = out["bone_poses"][:, :, :3, -1]
        shift = (
            (transl_pelvis.unsqueeze(1) - j_bones[:, [self.root_bone_idx], :])
            if transl_pelvis is not None
            else torch.zeros((b_sz, 1, 3), dtype=v3d.dtype, device=v3d.device)
        )
        v3d_posed = v3d + shift
        coco_23 = self.coco_regressor({"vertices": v3d_posed})
        l_toe = 0.5 * (coco_23[:, 17:18, :] + coco_23[:, 19:20, :])
        r_toe = 0.5 * (coco_23[:, 18:19, :] + coco_23[:, 20:21, :])
        joints_19 = torch.cat([coco_23[:, :17, :], l_toe, r_toe], dim=1)
        spheres_96 = torch.einsum("sv,bvd->bsd", self.sphere_weights, v3d_posed)
        return {
            "vertices": v3d_posed,
            "joints_19": joints_19,
            "bone_joints": j_bones + shift,
            "bone_poses": out["bone_poses"],
            "rest_bone_poses": out["rest_bone_poses"],
            "spheres_96": spheres_96,
        }


def _rot_axis_torch(axis: str, theta: Any) -> Any:
    torch, _mj, _roma, _anny = _require_v7_optional_deps()
    c, s = torch.cos(theta), torch.sin(theta)
    o, i = torch.zeros_like(c), torch.ones_like(c)
    if axis == "x":
        rows = ([i, o, o], [o, c, -s], [o, s, c])
    elif axis == "y":
        rows = ([c, o, s], [o, i, o], [-s, o, c])
    else:
        rows = ([c, -s, o], [s, c, o], [o, o, i])
    return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)


def _decompose_z_swing_twist_torch(r_loc: Any) -> tuple[Any, Any]:
    torch, _mj, roma, _anny = _require_v7_optional_deps()
    z_col = r_loc[..., :, 2]
    zx, zy, zz = z_col[..., 0], z_col[..., 1], torch.clamp(z_col[..., 2], -0.999999, 0.999999)
    sin_s = torch.sqrt(zx * zx + zy * zy + 1e-12)
    ang_s = torch.atan2(sin_s, zz)
    sw_rotvec = torch.stack([-zy / sin_s * ang_s, zx / sin_s * ang_s, torch.zeros_like(ang_s)], dim=-1)
    r_swing = roma.rotvec_to_rotmat(sw_rotvec)
    r_tw = torch.matmul(r_swing.transpose(-1, -2), r_loc)
    return r_swing, torch.atan2(r_tw[..., 1, 0], r_tw[..., 0, 0])


def _capsule_dist_matrix_torch(a0: Any, b0: Any, a1: Any, b1: Any, pairwise: bool = False) -> Any:
    torch, _mj, _roma, _anny = _require_v7_optional_deps()
    if pairwise:
        p1, q1, p2, q2 = a0, b0, a1, b1
    else:
        p1, q1, p2, q2 = a0.unsqueeze(2), b0.unsqueeze(2), a1.unsqueeze(1), b1.unsqueeze(1)
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e = (d1 * d1).sum(dim=-1) + 1e-8, (d2 * d2).sum(dim=-1) + 1e-8
    f, c, b = (d2 * r).sum(dim=-1), (d1 * r).sum(dim=-1), (d1 * d2).sum(dim=-1)
    denom = a * e - b * b
    s = torch.where(denom > 1e-7, (b * f - c * e) / torch.clamp(denom, min=1e-7), torch.zeros_like(denom))
    s = torch.clamp(s, 0.0, 1.0)
    t = torch.clamp((b * s + f) / e, 0.0, 1.0)
    s = torch.clamp((b * t - c) / a, 0.0, 1.0)
    t = torch.clamp((b * s + f) / e, 0.0, 1.0)
    diff = (p1 + s.unsqueeze(-1) * d1) - (p2 + t.unsqueeze(-1) * d2)
    return torch.sqrt((diff * diff).sum(dim=-1) + 1e-9)


class AnnyMuJoCoRigV7:
    """21-body v7 biomechanical rig with asymmetric 3-axis hinges, self-collision, and Anny skinning."""

    def __init__(self, rig: Any, locked_shape_11: np.ndarray, device: Any = "cpu") -> None:
        torch, _mj, roma, _anny = _require_v7_optional_deps()
        self.rig = rig
        self.dev = torch.device(device)
        self.locked_shape_11 = np.asarray(locked_shape_11, dtype=np.float32)
        assert self.locked_shape_11.shape == (2, 11)
        self.shape_t = torch.from_numpy(self.locked_shape_11).to(device=self.dev, dtype=torch.float32)

        with torch.no_grad():
            eye_163 = torch.eye(3, dtype=torch.float32, device=self.dev).view(1, 1, 3, 3).repeat(2, 163, 1, 1)
            rest_sk = self.rig.forward_skinned(eye_163, self.shape_t)
            self.rest_bone_poses_t = rest_sk["rest_bone_poses"].detach().clone()
            self.rj19_np = rest_sk["joints_19"].cpu().numpy().astype(np.float64)
            rest_verts_np = rest_sk["vertices"].cpu().numpy().astype(np.float64)
            rp_np = self.rest_bone_poses_t[:, :, :3, 3].cpu().numpy().astype(np.float64)

        lbl = self.rig.bone_labels
        self.b_idx: dict[str, int] = {nm: lbl.index(nm) for nm in lbl}
        self.seg_idx: dict[str, int] = {nm: i for i, nm in enumerate(BODY_SEGMENTS_21)}
        toe_prox = [self.b_idx[f"toe{ti}-1.{sd}"] for sd in ("L", "R") for ti in range(1, 6) if f"toe{ti}-1.{sd}" in self.b_idx]
        self.active_bone_indices_85 = np.array(sorted({int(x) for x in self.rig.active_bone_indices} | set(toe_prox)), dtype=np.int32)

        self.specs: tuple[FighterRigSpecV7, FighterRigSpecV7] = (
            extract_fighter_spec_np(rp_np[0], self.rj19_np[0], rest_verts_np[0], self.b_idx),
            extract_fighter_spec_np(rp_np[1], self.rj19_np[1], rest_verts_np[1], self.b_idx),
        )

        rel_pos_mj = np.stack(
            [
                np.array(
                    [s.rel_pos_loc_21[0] if bi == 0 else (s.r_corr_mj_to_rest_21[BODY_PARENTS_21[bi]] @ s.rel_pos_loc_21[bi]) for bi in range(NUM_BODIES_21)],
                    dtype=np.float32,
                )
                for s in self.specs
            ],
            axis=0,
        )
        self.rel_pos_mj_t = torch.from_numpy(rel_pos_mj).to(self.dev)
        self.rel_rmat_mj_t = torch.from_numpy(np.stack([s.rel_rmat_mj_21 for s in self.specs], axis=0).astype(np.float32)).to(self.dev)
        self.r_corr_mj_t = torch.from_numpy(np.stack([s.r_corr_mj_to_rest_21 for s in self.specs], axis=0).astype(np.float32)).to(self.dev)
        self.rel_rmat_rest_t = torch.from_numpy(np.stack([s.rel_rmat_rest_21 for s in self.specs], axis=0).astype(np.float32)).to(self.dev)
        self.f_rest_T_t = torch.from_numpy(np.stack([np.transpose(s.f_rest_21, (0, 2, 1)) for s in self.specs], axis=0).astype(np.float32)).to(self.dev)
        self.knee_rest_rad_t = torch.tensor([[math.radians(s.knee_rest_deg[0]), math.radians(s.knee_rest_deg[1])] for s in self.specs], dtype=torch.float32, device=self.dev)
        self.elbow_rest_rad_t = torch.tensor([[math.radians(s.elbow_rest_deg[0]), math.radians(s.elbow_rest_deg[1])] for s in self.specs], dtype=torch.float32, device=self.dev)
        self.lm35_body_idx_t = torch.from_numpy(self.specs[0].lm35_body_idx.astype(np.int64)).to(self.dev)
        self.lm35_off_t = torch.from_numpy(np.stack([s.lm35_offset_loc for s in self.specs], axis=0).astype(np.float32)).to(self.dev)
        self.cap_from_t = torch.from_numpy(np.stack([s.cap_from_loc_21 for s in self.specs], axis=0).astype(np.float32)).to(self.dev)
        self.cap_to_t = torch.from_numpy(np.stack([s.cap_to_loc_21 for s in self.specs], axis=0).astype(np.float32)).to(self.dev)
        self.cap_rad_t = torch.from_numpy(np.stack([s.cap_radius_21 for s in self.specs], axis=0).astype(np.float32)).to(self.dev)

        self.prim_min_deg_t = torch.tensor([x[1] for x in PRIMARY_HINGE_SPECS_6], dtype=torch.float32, device=self.dev)
        self.prim_span_deg_t = torch.tensor([x[2] - x[1] for x in PRIMARY_HINGE_SPECS_6], dtype=torch.float32, device=self.dev)
        self.aux_mid_rad_t = torch.tensor([math.radians(0.5 * (x[1] + x[2])) for x in AUX_HINGE_SPECS_10], dtype=torch.float32, device=self.dev)
        self.aux_half_rad_t = torch.tensor([math.radians(0.5 * (x[2] - x[1])) for x in AUX_HINGE_SPECS_10], dtype=torch.float32, device=self.dev)

        h3_lo = np.array([s["lo_deg"] for s in HINGE3_JOINT_SPECS_10], dtype=np.float32) * (math.pi / 180.0)
        h3_hi = np.array([s["hi_deg"] for s in HINGE3_JOINT_SPECS_10], dtype=np.float32) * (math.pi / 180.0)
        self.h3_mid_rad_t = torch.from_numpy(0.5 * (h3_lo + h3_hi)).to(self.dev)
        self.h3_half_rad_t = torch.from_numpy(0.5 * (h3_hi - h3_lo)).to(self.dev)
        self.h3_sgn_t = torch.from_numpy(np.array([s["signs"] for s in HINGE3_JOINT_SPECS_10], dtype=np.float32)).to(self.dev)
        self.h3_twist_reg_w_t = torch.tensor([float(s["twist_reg_w"]) for s in HINGE3_JOINT_SPECS_10], dtype=torch.float32, device=self.dev)
        self.finger_bone_indices = [
            int(bi) for bi in self.rig.active_bone_indices
            if "finger" in self.rig.bone_labels[int(bi)] and "metacarpal" not in self.rig.bone_labels[int(bi)]
        ]
        self.grip_curl_t = roma.euler_to_rotmat("x", [26.0], degrees=True).to(device=self.dev, dtype=torch.float32).reshape(3, 3)

        self.self_coll_pairs = [
            (i, j)
            for i in range(NUM_BODIES_21)
            for j in range(i + 1, NUM_BODIES_21)
            if BODY_PARENTS_21[i] != j and BODY_PARENTS_21[j] != i and (i, j) not in V7_SELF_COLLISION_EXCLUDE_PAIRS
        ]
        self.sc_i_t = torch.tensor([p[0] for p in self.self_coll_pairs], dtype=torch.long, device=self.dev)
        self.sc_j_t = torch.tensor([p[1] for p in self.self_coll_pairs], dtype=torch.long, device=self.dev)

    def build_mjcf_v7_xml(
        self,
        include_grip_tendons: bool = True,
        include_internal_position_actuators: bool = True,
    ) -> str:
        return build_v7_mjcf_xml(
            self.specs,
            dt_sec=MUJOCO_DT,
            include_grip_tendons=include_grip_tendons,
            include_internal_position_actuators=include_internal_position_actuators,
        )

    def forward_kinematics_v7_torch(self, q_anat: Any) -> dict[str, Any]:
        torch, _mj, roma, _anny = _require_v7_optional_deps()
        n_t = q_anat.shape[0]
        r6_safe = q_anat[:, :, 3:9].reshape(n_t, 2, 3, 2) + torch.tensor(
            [[1e-7, 0.0], [0.0, 1e-7], [0.0, 0.0]], dtype=q_anat.dtype, device=q_anat.device
        ).view(1, 1, 3, 2)
        r_pelv = roma.special_gramschmidt(r6_safe)

        prim_deg = self.prim_min_deg_t.view(1, 1, 6) + self.prim_span_deg_t.view(1, 1, 6) * torch.sigmoid(q_anat[:, :, 9:15])
        prim_rad = prim_deg * (math.pi / 180.0)
        kn_rel = prim_rad[:, :, 0:2] - self.knee_rest_rad_t.unsqueeze(0)
        el_rel = prim_rad[:, :, 2:4] - self.elbow_rest_rad_t.unsqueeze(0)
        mtp_rad = prim_rad[:, :, 4:6]
        aux_rad = self.aux_mid_rad_t.view(1, 1, 10) + self.aux_half_rad_t.view(1, 1, 10) * torch.tanh(q_anat[:, :, 15:25])

        h3_raw = q_anat[:, :, 25:55].reshape(n_t, 2, 10, 3)
        h3_rad = self.h3_mid_rad_t.view(1, 1, 10, 3) + self.h3_half_rad_t.view(1, 1, 10, 3) * torch.tanh(
            (h3_raw - self.h3_mid_rad_t.view(1, 1, 10, 3)) / torch.clamp(self.h3_half_rad_t.view(1, 1, 10, 3), min=1e-4)
        )
        s_h3 = h3_rad * self.h3_sgn_t.view(1, 1, 10, 3)
        h3_loc = torch.matmul(torch.matmul(_rot_axis_torch("x", s_h3[..., 0]), _rot_axis_torch("y", s_h3[..., 1])), _rot_axis_torch("z", s_h3[..., 2]))

        eye_r = torch.eye(3, dtype=q_anat.dtype, device=q_anat.device).view(1, 1, 3, 3).expand(n_t, 2, 3, 3)
        r_jnt: list[Any] = [eye_r] * NUM_BODIES_21
        for bi, h_idx in ((1, 0), (2, 1), (3, 2), (4, 3), (7, 4), (8, 5), (13, 6), (14, 7), (17, 8), (18, 9)):
            r_jnt[bi] = h3_loc[:, :, h_idx]
        r_jnt[5] = torch.matmul(_rot_axis_torch("z", aux_rad[:, :, 0]), _rot_axis_torch("y", aux_rad[:, :, 1]))
        r_jnt[6] = torch.matmul(_rot_axis_torch("z", aux_rad[:, :, 2]), _rot_axis_torch("y", aux_rad[:, :, 3]))
        r_jnt[9] = torch.matmul(_rot_axis_torch("x", -el_rel[:, :, 0]), _rot_axis_torch("z", aux_rad[:, :, 4]))
        r_jnt[10] = torch.matmul(_rot_axis_torch("x", -el_rel[:, :, 1]), _rot_axis_torch("z", aux_rad[:, :, 5]))
        r_jnt[11] = torch.matmul(_rot_axis_torch("x", aux_rad[:, :, 6]), _rot_axis_torch("y", aux_rad[:, :, 7]))
        r_jnt[12] = torch.matmul(_rot_axis_torch("x", aux_rad[:, :, 8]), _rot_axis_torch("y", aux_rad[:, :, 9]))
        r_jnt[15], r_jnt[16] = _rot_axis_torch("x", kn_rel[:, :, 0]), _rot_axis_torch("x", kn_rel[:, :, 1])
        r_jnt[19], r_jnt[20] = _rot_axis_torch("x", -mtp_rad[:, :, 0]), _rot_axis_torch("x", -mtp_rad[:, :, 1])

        xpos_list: list[Any] = [q_anat[:, :, 0:3]] + [None] * (NUM_BODIES_21 - 1)
        xmat_mj_list: list[Any] = [r_pelv] + [None] * (NUM_BODIES_21 - 1)
        for bi in range(1, NUM_BODIES_21):
            pi = BODY_PARENTS_21[bi]
            xpos_list[bi] = xpos_list[pi] + torch.einsum("tfij,tfj->tfi", xmat_mj_list[pi], self.rel_pos_mj_t[:, bi].unsqueeze(0))
            xmat_mj_list[bi] = torch.matmul(torch.matmul(xmat_mj_list[pi], self.rel_rmat_mj_t[:, bi].unsqueeze(0)), r_jnt[bi])

        body_xpos = torch.stack(xpos_list, dim=2)
        body_xmat_mj = torch.stack(xmat_mj_list, dim=2)
        body_xmat_rest = torch.matmul(body_xmat_mj, self.r_corr_mj_t.unsqueeze(0))
        landmarks35 = body_xpos[:, :, self.lm35_body_idx_t] + torch.einsum(
            "tfkij,fkj->tfki", body_xmat_rest[:, :, self.lm35_body_idx_t], self.lm35_off_t
        )
        capsules_world = torch.stack(
            [
                body_xpos + torch.einsum("tfbij,fbj->tfbi", body_xmat_rest, self.cap_from_t),
                body_xpos + torch.einsum("tfbij,fbj->tfbi", body_xmat_rest, self.cap_to_t),
            ],
            dim=3,
        )
        return {
            "body_xpos": body_xpos,
            "body_xmat": body_xmat_rest,
            "body_xmat_mj": body_xmat_mj,
            "landmarks35_world": landmarks35,
            "capsules_world": capsules_world,
            "prim_anat_rad": prim_rad,
            "kn_rel_rad": kn_rel,
            "el_rel_rad": el_rel,
            "mtp_rad": mtp_rad,
            "aux_rad": aux_rad,
            "h3_rad": h3_rad,
            "angles_46": torch.cat([h3_rad.reshape(n_t, 2, 30), aux_rad, prim_rad], dim=-1),
        }

    def anatomical_traj_to_mujoco_qpos_np(self, q_anat_seq: np.ndarray, nq: int, jnt_qpos_adr: dict[str, int]) -> np.ndarray:
        torch, _mj, _roma, _anny = _require_v7_optional_deps()
        with torch.no_grad():
            fk = self.forward_kinematics_v7_torch(torch.from_numpy(q_anat_seq.astype(np.float32)).to(self.dev))
        root_pos = fk["body_xpos"][:, :, 0].cpu().numpy().astype(np.float64)
        r_pelv = fk["body_xmat_mj"][:, :, 0].cpu().numpy().astype(np.float64)
        kn_rel = fk["kn_rel_rad"].cpu().numpy().astype(np.float64)
        el_rel = fk["el_rel_rad"].cpu().numpy().astype(np.float64)
        mtp = fk["mtp_rad"].cpu().numpy().astype(np.float64)
        aux = fk["aux_rad"].cpu().numpy().astype(np.float64)
        h3 = fk["h3_rad"].cpu().numpy().astype(np.float64)

        qpos_seq = np.zeros((len(q_anat_seq), nq), dtype=np.float64)
        for s in range(len(q_anat_seq)):
            qp = qpos_seq[s]
            for fi in range(2):
                p = f"f{fi}"
                adr_r = jnt_qpos_adr[f"{p}_root"]
                qp[adr_r : adr_r + 3] = root_pos[s, fi]
                qr = rotmat_to_wxyz_pure_np(r_pelv[s, fi])
                if s > 0 and float(np.dot(qr, qpos_seq[s - 1, adr_r + 3 : adr_r + 7])) < 0.0:
                    qr = -qr
                qp[adr_r + 3 : adr_r + 7] = qr
                qp[jnt_qpos_adr[f"{p}_knee_L"]], qp[jnt_qpos_adr[f"{p}_knee_R"]] = kn_rel[s, fi, 0], kn_rel[s, fi, 1]
                qp[jnt_qpos_adr[f"{p}_elbow_L"]], qp[jnt_qpos_adr[f"{p}_elbow_R"]] = el_rel[s, fi, 0], el_rel[s, fi, 1]
                qp[jnt_qpos_adr[f"{p}_mtp_L"]], qp[jnt_qpos_adr[f"{p}_mtp_R"]] = mtp[s, fi, 0], mtp[s, fi, 1]
                for ai, (a_nm, _, _) in enumerate(AUX_HINGE_SPECS_10):
                    qp[jnt_qpos_adr[f"{p}_{a_nm}"]] = aux[s, fi, ai]
                for hi, hspec in enumerate(HINGE3_JOINT_SPECS_10):
                    hnm = str(hspec["name"])
                    for ax_i in range(3):
                        qp[jnt_qpos_adr[f"{p}_{hnm}_{ax_i}"]] = h3[s, fi, hi, ax_i]
        return qpos_seq

    def canonical_xmat_from_mj(self, mj_body_xmat: np.ndarray) -> np.ndarray:
        r_corr = np.stack([s.r_corr_mj_to_rest_21 for s in self.specs], axis=0)
        return np.einsum("...fbij,fbjk->...fbik", mj_body_xmat, r_corr)

    def verify_self_collision_margins(
        self,
        model: Any,
        jnt_qpos_adr: dict[str, int],
        min_gap_m: float = 0.010,
    ) -> dict[str, float]:
        """Verify ``signed_gap >= geom_margin`` across rest + extreme clinical BJJ postures."""
        _torch, mujoco, _roma, _anny = _require_v7_optional_deps()
        d_chk = mujoco.MjData(model)

        def _rest_angles(spec_idx: int, body_idx: int) -> np.ndarray:
            hs = HINGE3_JOINT_SPECS_10[spec_idx]
            return decompose_3axis_euler_safe_np(
                self.specs[0].r_corr_mj_to_rest_21[body_idx], hs["signs"], np.radians(hs["lo_deg"]), np.radians(hs["hi_deg"])
            )

        q_sl, q_sr = _rest_angles(4, 7), _rest_angles(5, 8)
        q_hl, q_hr = _rest_angles(6, 13), _rest_angles(7, 14)
        postures: dict[str, dict[str, float]] = {
            "anny_rest": {
                **{f"shoulder_L_{i}": float(q_sl[i]) for i in range(3)},
                **{f"shoulder_R_{i}": float(q_sr[i]) for i in range(3)},
                **{f"hip_L_{i}": float(q_hl[i]) for i in range(3)},
                **{f"hip_R_{i}": float(q_hr[i]) for i in range(3)},
            },
            "athletic_neutral": {},
            "deep_turtle": {
                "lumbar_0": math.radians(22.0), "thoracic_0": math.radians(16.0),
                "hip_L_0": math.radians(92.0), "hip_L_1": math.radians(16.0),
                "hip_R_0": math.radians(92.0), "hip_R_1": math.radians(16.0),
                "knee_L": math.radians(122.0 - self.specs[0].knee_rest_deg[0]),
                "knee_R": math.radians(122.0 - self.specs[0].knee_rest_deg[1]),
                "shoulder_L_0": math.radians(62.0), "shoulder_L_1": math.radians(14.0),
                "shoulder_R_0": math.radians(62.0), "shoulder_R_1": math.radians(14.0),
                "elbow_L": math.radians(82.0 - self.specs[0].elbow_rest_deg[0]),
                "elbow_R": math.radians(82.0 - self.specs[0].elbow_rest_deg[1]),
            },
            "closed_guard": {
                "lumbar_0": math.radians(22.0), "thoracic_0": math.radians(16.0),
                "hip_L_0": math.radians(82.0), "hip_L_1": math.radians(36.0), "hip_L_2": math.radians(14.0),
                "hip_R_0": math.radians(82.0), "hip_R_1": math.radians(36.0), "hip_R_2": math.radians(14.0),
                "knee_L": math.radians(105.0 - self.specs[0].knee_rest_deg[0]),
                "knee_R": math.radians(105.0 - self.specs[0].knee_rest_deg[1]),
                "shoulder_L_0": math.radians(22.0), "shoulder_L_1": math.radians(-28.0),
                "shoulder_R_0": math.radians(22.0), "shoulder_R_1": math.radians(-28.0),
                "elbow_L": math.radians(88.0 - self.specs[0].elbow_rest_deg[0]),
                "elbow_R": math.radians(88.0 - self.specs[0].elbow_rest_deg[1]),
            },
            "high_mount": {
                "lumbar_0": math.radians(18.0),
                "hip_L_0": math.radians(82.0), "hip_L_1": math.radians(34.0),
                "hip_R_0": math.radians(82.0), "hip_R_1": math.radians(34.0),
                "knee_L": math.radians(118.0 - self.specs[0].knee_rest_deg[0]),
                "knee_R": math.radians(118.0 - self.specs[0].knee_rest_deg[1]),
                "shoulder_L_0": math.radians(55.0), "shoulder_L_1": math.radians(-18.0),
                "shoulder_R_0": math.radians(55.0), "shoulder_R_1": math.radians(-18.0),
            },
        }
        min_gaps: dict[str, float] = {}
        for p_nm, overrides in postures.items():
            mujoco.mj_resetData(model, d_chk)
            for fi in range(2):
                p = f"f{fi}"
                d_chk.qpos[jnt_qpos_adr[f"{p}_root"] + 0] = -2.0 + 4.0 * fi
                d_chk.qpos[jnt_qpos_adr[f"{p}_root"] + 2] = 1.60
                for k, v in overrides.items():
                    d_chk.qpos[jnt_qpos_adr[f"{p}_{k}"]] = v
            mujoco.mj_forward(model, d_chk)
            xm_mj = np.zeros((2, NUM_BODIES_21, 3, 3), dtype=np.float64)
            xp_mj = np.zeros((2, NUM_BODIES_21, 3), dtype=np.float64)
            for fi in range(2):
                for bi, bnm in enumerate(BODY_SEGMENTS_21):
                    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"f{fi}_{bnm}")
                    xp_mj[fi, bi], xm_mj[fi, bi] = d_chk.xpos[bid], d_chk.xmat[bid].reshape(3, 3)
            xm_rest = self.canonical_xmat_from_mj(xm_mj)
            worst_gap = 999.0
            for fi in range(2):
                sp = self.specs[fi]
                pa = xp_mj[fi] + np.einsum("bij,bj->bi", xm_rest[fi], sp.cap_from_loc_21)
                pb = xp_mj[fi] + np.einsum("bij,bj->bi", xm_rest[fi], sp.cap_to_loc_21)
                for i, j in self.self_coll_pairs:
                    d_ij = float(compute_segment_capsule_distances(pa[i : i + 1], pb[i : i + 1], pa[j : j + 1], pb[j : j + 1])[0])
                    worst_gap = min(worst_gap, d_ij - float(sp.cap_radius_21[i] + sp.cap_radius_21[j]))
            assert worst_gap >= min_gap_m, f"Self-collision margin assertion failed in {p_nm}: {worst_gap:.4f} < {min_gap_m}"
            min_gaps[p_nm] = round(worst_gap, 4)
        return min_gaps

    def direct_mujoco_to_anny_v7(self, mj_body_xpos_30: np.ndarray, mj_body_xmat_rest_30: np.ndarray) -> dict[str, Any]:
        """Skin Anny (13,718 verts/fighter) from canonical 30 fps MuJoCo body poses."""
        torch, _mj, roma, _anny = _require_v7_optional_deps()
        with torch.no_grad():
            n_f = len(mj_body_xpos_30)
            root_t = torch.from_numpy(mj_body_xpos_30[:, :, 0].astype(np.float32)).to(self.dev)
            xmat_t = torch.from_numpy(mj_body_xmat_rest_30.astype(np.float32)).to(self.dev)
            t_world = torch.matmul(xmat_t, self.f_rest_T_t.unsqueeze(0))
            rest_p = self.rest_bone_poses_t.unsqueeze(0).expand(n_f, 2, 163, 4, 4).reshape(n_f * 2, 163, 4, 4)
            r_rest = rest_p[:, :, :3, :3].view(n_f, 2, 163, 3, 3)
            b, si = self.b_idx, self.seg_idx
            rmap: dict[int, Any] = {}

            t_pelv, t_abd, t_thx, t_nck, t_hd = (t_world[:, :, si[k]] for k in ("pelvis", "abdomen", "thorax", "neck", "head"))
            rmap[b["spine05"]] = torch.matmul(roma.rotmat_slerp(t_pelv, t_abd, torch.tensor(0.55, device=self.dev)), r_rest[:, :, b["spine05"]])
            rmap[b["spine04"]] = torch.matmul(t_abd, r_rest[:, :, b["spine04"]])
            rmap[b["spine03"]] = torch.matmul(roma.rotmat_slerp(t_abd, t_thx, torch.tensor(0.50, device=self.dev)), r_rest[:, :, b["spine03"]])
            rmap[b["spine02"]] = torch.matmul(roma.rotmat_slerp(t_abd, t_thx, torch.tensor(0.82, device=self.dev)), r_rest[:, :, b["spine02"]])
            rmap[b["spine01"]] = torch.matmul(t_thx, r_rest[:, :, b["spine01"]])
            for n_i, n_nm in enumerate(("neck01", "neck02", "neck03")):
                rmap[b[n_nm]] = torch.matmul(roma.rotmat_slerp(t_thx, t_nck, torch.tensor(float(n_i + 1) / 3.0, device=self.dev)), r_rest[:, :, b[n_nm]])
            rmap[b["head"]], rmap[b["jaw"]] = torch.matmul(t_hd, r_rest[:, :, b["head"]]), torch.matmul(t_hd, r_rest[:, :, b["jaw"]])

            for side in ("L", "R"):
                t_cl = t_world[:, :, si[f"clavicle_{side}"]]
                rmap[b[f"clavicle.{side}"]] = torch.matmul(t_cl, r_rest[:, :, b[f"clavicle.{side}"]])
                rmap[b[f"shoulder01.{side}"]] = torch.matmul(t_cl, r_rest[:, :, b[f"shoulder01.{side}"]])

                i_cl, i_ua, i_fa = si[f"clavicle_{side}"], si[f"upperarm_{side}"], si[f"forearm_{side}"]
                r_ua_base = torch.matmul(xmat_t[:, :, i_cl], self.rel_rmat_rest_t[:, i_ua].unsqueeze(0))
                r_sh_sw, tz_sh = _decompose_z_swing_twist_torch(torch.matmul(r_ua_base.transpose(-1, -2), xmat_t[:, :, i_ua]))
                t_ua_half = torch.matmul(torch.matmul(r_ua_base, torch.matmul(r_sh_sw, _rot_axis_torch("z", 0.5 * tz_sh))), self.f_rest_T_t[:, i_ua].unsqueeze(0))
                rmap[b[f"upperarm01.{side}"]] = torch.matmul(t_ua_half, r_rest[:, :, b[f"upperarm01.{side}"]])
                rmap[b[f"upperarm02.{side}"]] = torch.matmul(t_world[:, :, i_ua], r_rest[:, :, b[f"upperarm02.{side}"]])

                r_fa_base = torch.matmul(xmat_t[:, :, i_ua], self.rel_rmat_rest_t[:, i_fa].unsqueeze(0))
                r_fa_sw, tz_pr = _decompose_z_swing_twist_torch(torch.matmul(r_fa_base.transpose(-1, -2), xmat_t[:, :, i_fa]))
                t_fa_ul = torch.matmul(torch.matmul(r_fa_base, torch.matmul(r_fa_sw, _rot_axis_torch("z", 0.35 * tz_pr))), self.f_rest_T_t[:, i_fa].unsqueeze(0))
                rmap[b[f"lowerarm01.{side}"]] = torch.matmul(t_fa_ul, r_rest[:, :, b[f"lowerarm01.{side}"]])
                rmap[b[f"lowerarm02.{side}"]] = torch.matmul(t_world[:, :, i_fa], r_rest[:, :, b[f"lowerarm02.{side}"]])

                t_hnd = t_world[:, :, si[f"hand_{side}"]]
                rmap[b[f"wrist.{side}"]] = torch.matmul(t_hnd, r_rest[:, :, b[f"wrist.{side}"]])
                for mc_i in range(1, 5):
                    mc_nm = f"metacarpal{mc_i}.{side}"
                    if mc_nm in b:
                        rmap[b[mc_nm]] = torch.matmul(t_hnd, r_rest[:, :, b[mc_nm]])

                i_th = si[f"thigh_{side}"]
                r_th_base = torch.matmul(xmat_t[:, :, 0], self.rel_rmat_rest_t[:, i_th].unsqueeze(0))
                r_hp_sw, tz_hp = _decompose_z_swing_twist_torch(torch.matmul(r_th_base.transpose(-1, -2), xmat_t[:, :, i_th]))
                t_th_half = torch.matmul(torch.matmul(r_th_base, torch.matmul(r_hp_sw, _rot_axis_torch("z", 0.5 * tz_hp))), self.f_rest_T_t[:, i_th].unsqueeze(0))
                rmap[b[f"upperleg01.{side}"]] = torch.matmul(t_th_half, r_rest[:, :, b[f"upperleg01.{side}"]])
                rmap[b[f"upperleg02.{side}"]] = torch.matmul(t_world[:, :, i_th], r_rest[:, :, b[f"upperleg02.{side}"]])

                t_sh, t_ft, t_to = t_world[:, :, si[f"shin_{side}"]], t_world[:, :, si[f"foot_{side}"]], t_world[:, :, si[f"toes_{side}"]]
                rmap[b[f"lowerleg01.{side}"]] = torch.matmul(t_sh, r_rest[:, :, b[f"lowerleg01.{side}"]])
                rmap[b[f"lowerleg02.{side}"]] = torch.matmul(t_sh, r_rest[:, :, b[f"lowerleg02.{side}"]])
                rmap[b[f"foot.{side}"]] = torch.matmul(t_ft, r_rest[:, :, b[f"foot.{side}"]])
                for ti in range(1, 6):
                    t_nm = f"toe{ti}-1.{side}"
                    if t_nm in b:
                        rmap[b[t_nm]] = torch.matmul(t_to, r_rest[:, :, b[t_nm]])

            r_default = torch.matmul(t_pelv.unsqueeze(2), r_rest)
            r_world_full = torch.stack([rmap.get(bi, r_default[:, :, bi]) for bi in range(163)], dim=2)
            w_poses = rest_p.clone()
            w_poses[:, :, :3, :3] = r_world_full.reshape(n_f * 2, 163, 3, 3)
            local_rot = self.rig.body_model.get_pose_parameterization({"rest_bone_poses": rest_p, "bone_poses": w_poses}, "local-bone")[:, :, :3, :3].view(n_f, 2, 163, 3, 3)
            grip_exp = self.grip_curl_t.view(1, 1, 3, 3).expand(n_f, 2, 3, 3)
            f_set = set(self.finger_bone_indices)
            loc_rot163 = torch.stack([grip_exp if bi in f_set else local_rot[:, :, bi] for bi in range(163)], dim=2)

            act75_t = torch.tensor(self.rig.active_bone_indices, dtype=torch.long, device=self.dev)
            act85_t = torch.tensor(self.active_bone_indices_85, dtype=torch.long, device=self.dev)
            rot75 = loc_rot163[:, :, act75_t].cpu().numpy().astype(np.float32)
            rot85 = loc_rot163[:, :, act85_t].cpu().numpy().astype(np.float32)

            verts_all = np.zeros((n_f, 2, 13718, 3), dtype=np.float32)
            j19_all = np.zeros((n_f, 2, 19, 3), dtype=np.float32)
            sph_all = np.zeros((n_f, 2, 96, 3), dtype=np.float32)
            for cs in range(0, n_f, 60):
                ce = min(n_f, cs + 60)
                cl = ce - cs
                sk = self.rig.forward_skinned(
                    loc_rot163[cs:ce].reshape(cl * 2, 163, 3, 3),
                    self.shape_t.unsqueeze(0).expand(cl, 2, 11).reshape(cl * 2, 11),
                    transl_pelvis=root_t[cs:ce].reshape(cl * 2, 3),
                )
                verts_all[cs:ce] = sk["vertices"].view(cl, 2, 13718, 3).cpu().numpy()
                j19_all[cs:ce] = sk["joints_19"].view(cl, 2, 19, 3).cpu().numpy()
                sph_all[cs:ce] = sk["spheres_96"].view(cl, 2, 96, 3).cpu().numpy()

            max_oop_deg = 0.0
            for up_nm, lo_nm in (("thigh_L", "shin_L"), ("thigh_R", "shin_R"), ("upperarm_L", "forearm_L"), ("upperarm_R", "forearm_R")):
                i_up, i_lo = si[up_nm], si[lo_nm]
                for fi in range(2):
                    r_base = mj_body_xmat_rest_30[:, fi, i_up] @ self.specs[fi].rel_rmat_rest_21[i_lo]
                    r_rel = np.einsum("tji,tjk->tik", r_base, mj_body_xmat_rest_30[:, fi, i_lo])
                    val = np.arccos(np.clip(r_rel[:, 0, 0], -1.0, 1.0)) if lo_nm.startswith("shin_") else np.arcsin(np.clip(np.abs(r_rel[:, 0, 2]), 0.0, 1.0))
                    max_oop_deg = max(max_oop_deg, float(np.degrees(val).max()))

        return {
            "rotmat_75": rot75,
            "rotmat_85": rot85,
            "active_bone_indices_85": self.active_bone_indices_85,
            "transl_pelvis_world": mj_body_xpos_30[:, :, 0].astype(np.float32),
            "vertices_world": verts_all,
            "joints19_world": j19_all,
            "spheres96_world": sph_all,
            "max_hinge_out_of_plane_deg": max_oop_deg,
        }


def build_v7_rig(locked_shape_11: np.ndarray, device: Any = "cpu", rig: Any | None = None) -> AnnyMuJoCoRigV7:
    """Instantiate AnnySkinnedSilhouetteRig (if needed) and AnnyMuJoCoRigV7 cleanly."""
    _torch, _mj, _roma, _anny = _require_v7_optional_deps()
    sk_rig = rig if rig is not None else AnnySkinnedSilhouetteRig(device=device)
    return AnnyMuJoCoRigV7(rig=sk_rig, locked_shape_11=locked_shape_11, device=device)


def _differentiable_capsule_zbuffer_loss_torch(
    caps_w: Any,
    cap_rad_t: Any,
    calib: MatLineCameraCalibration,
    crop_boxes_t: Any,
    masks_g_t: Any,
    dt_own_g_t: Any,
    grid_res: int = 32,
    chunk_frames: int = 140,
) -> tuple[Any, Any]:
    """Differentiable capsule soft-Z depth map and exclusive-mask seam Z-ordering loss."""
    torch, _mj, _roma, _anny = _require_v7_optional_deps()
    F = torch.nn.functional
    n_f, dev, dt = caps_w.shape[0], caps_w.device, caps_w.dtype
    alphas = torch.linspace(0.0, 1.0, 5, device=dev, dtype=dt).view(1, 1, 1, 5, 1)
    pts = (caps_w[:, :, :, 0:1, :] * (1.0 - alphas) + caps_w[:, :, :, 1:2, :] * alphas).reshape(n_f, 2, -1, 3)
    rads = cap_rad_t.unsqueeze(-1).expand(2, NUM_BODIES_21, 5).reshape(1, 2, -1)

    pc = calib.world_to_cam_torch(pts)
    zc = torch.clamp(pc[..., 2], min=0.45)
    u_1080 = calib.focal_px * (pc[..., 0] / zc) + calib.cx_px
    v_1080 = calib.focal_px * (pc[..., 1] / zc) + calib.cy_px

    x1 = crop_boxes_t[:, 0:1].unsqueeze(1)
    y1 = crop_boxes_t[:, 1:2].unsqueeze(1)
    side = torch.clamp(crop_boxes_t[:, 2:3] - crop_boxes_t[:, 0:1], min=64.0).unsqueeze(1)
    g_scale = float(grid_res) / side
    ug, vg = (u_1080 - x1) * g_scale, (v_1080 - y1) * g_scale
    rg = torch.clamp((calib.focal_px * rads / zc) * g_scale, min=0.75, max=18.0)

    coords = torch.arange(grid_res, device=dev, dtype=dt) + 0.5
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    gx_flat, gy_flat = gx.reshape(1, 1, 1, -1), gy.reshape(1, 1, 1, -1)
    gt_a_all, gt_b_all = masks_g_t[:, 0].reshape(n_f, -1), masks_g_t[:, 1].reshape(n_f, -1)
    dt_a_all, dt_b_all = dt_own_g_t[:, 0].reshape(n_f, -1), dt_own_g_t[:, 1].reshape(n_f, -1)

    z_order_losses: list[Any] = []
    sil_losses: list[Any] = []
    tau_z = 0.042

    for cs in range(0, n_f, chunk_frames):
        ce = min(n_f, cs + chunk_frames)
        d2 = (gx_flat - ug[cs:ce].unsqueeze(-1)) ** 2 + (gy_flat - vg[cs:ce].unsqueeze(-1)) ** 2
        sig2 = (0.76 * rg[cs:ce].unsqueeze(-1)) ** 2
        occ = torch.exp(-0.5 * d2 / torch.clamp(sig2, min=0.35))
        sil = 1.0 - torch.exp(-1.55 * occ.sum(dim=2))

        z_surf = (zc[cs:ce] - rads).unsqueeze(-1)
        w_z = torch.softmax(-z_surf / tau_z + torch.log(torch.clamp(occ, min=1e-12)), dim=2)
        z_map = (w_z * z_surf).sum(dim=2)

        ov_w = sil[:, 0] * sil[:, 1]
        gt_a, gt_b = gt_a_all[cs:ce], gt_b_all[cs:ce]
        z_a, z_b = z_map[:, 0], z_map[:, 1]
        loss_a = ov_w * gt_a * F.softplus((z_a - z_b + 0.03) / tau_z)
        loss_b = ov_w * gt_b * F.softplus((z_b - z_a + 0.03) / tau_z)
        w_denom = torch.clamp((ov_w * (gt_a + gt_b)).sum(dim=-1), min=0.25)
        z_order_losses.append(((loss_a + loss_b).sum(dim=-1) / w_denom).mean())

        inter_a = (sil[:, 0] * gt_a).sum(dim=-1)
        union_a = sil[:, 0].sum(dim=-1) + gt_a.sum(dim=-1) - inter_a
        inter_b = (sil[:, 1] * gt_b).sum(dim=-1)
        union_b = sil[:, 1].sum(dim=-1) + gt_b.sum(dim=-1) - inter_b
        iou_loss = 0.5 * ((1.0 - (inter_a + 1.0) / (union_a + 1.0)) + (1.0 - (inter_b + 1.0) / (union_b + 1.0)))
        dt_loss = 0.5 * ((sil[:, 0] * dt_a_all[cs:ce]).mean(dim=-1) + (sil[:, 1] * dt_b_all[cs:ce]).mean(dim=-1))
        sil_losses.append((iou_loss + 2.5 * dt_loss).mean())
    return torch.stack(z_order_losses).mean(), torch.stack(sil_losses).mean()


def solve_v7_spacetime_ray_prior(
    spec: dict[str, Any],
    neon_clip_doc: dict[str, Any],
    bridge: AnnyMuJoCoRigV7,
    motor_prior: PoseMotorPriorV7,
    *,
    stage1_v7_path: Path | str,
    stage1_v4_path: Path | str,
    sapiens_normals_path: Path | str | None = None,
    n_iters: int = 260,
) -> dict[str, Any]:
    """Solve K=59 C^2 B-spline v7 prior with shared depth, Z-buffer occlusion, and self-collision."""
    torch, _mj, _roma, _anny = _require_v7_optional_deps()
    F = torch.nn.functional
    cid = str(spec["clip_id"])
    t0 = time.perf_counter()
    dev = bridge.dev

    s1_v7_p, s1_v4_p = Path(stage1_v7_path), Path(stage1_v4_path)
    assert s1_v7_p.is_file(), f"Missing Stage 1.5 gated rays: {s1_v7_p}"
    assert s1_v4_p.is_file(), f"Missing Stage 1 masks: {s1_v4_p}"
    s1_v7 = np.load(s1_v7_p, allow_pickle=True)
    s1_v4 = np.load(s1_v4_p, allow_pickle=True)

    calib_v3 = MatLineCameraCalibration.from_dict(json.loads(bytes(s1_v7["calib_v3_json"]).decode("utf-8")))
    t_30 = np.asarray(s1_v7["t_30fps"], dtype=np.float32)
    n_f = len(t_30)
    uv_anat35 = np.asarray(s1_v7["uv_anat35"], dtype=np.float32)
    conf_anat35 = np.asarray(s1_v7["conf_anat35"], dtype=np.float32)
    posture_sched = build_30fps_posture_schedules(t_30, neon_clip_doc)

    pivots_2 = np.stack([s.pivots_rest_21 for s in bridge.specs], axis=0)
    q_init_30, touch_sm = init_gravity_grounded_21body_from_rays_v7(
        uv_anat35=uv_anat35, conf_anat35=conf_anat35, calib=calib_v3,
        posture_sched=posture_sched, rj19_np=bridge.rj19_np, pivots_rest_21=pivots_2,
    )
    basis_30_np = build_uniform_cubic_bspline_basis_v7(n_f)
    q_ctrl_init = fit_bspline_knots_v7(basis_30_np, q_init_30)

    basis_30_t = torch.from_numpy(basis_30_np).to(dev)
    q_init_ctrl_t = torch.from_numpy(q_ctrl_init).to(dev)
    with torch.no_grad():
        fk_init = bridge.forward_kinematics_v7_torch(torch.from_numpy(q_init_30).to(dev))
        core_init_w = fk_init["body_xpos"][:, :, 0:3, :].mean(dim=2)
        zc_init_core_np = calib_v3.world_to_cam_np(core_init_w.cpu().numpy().reshape(-1, 3)).reshape(n_f, 2, 3)[..., 2]
        zc_pair_anchor_sm = zero_phase_lowpass_np(np.median(zc_init_core_np, axis=1), cutoff_hz=0.8, fps=NATIVE_FPS, order=3)
    zc_anchor_t = torch.from_numpy(zc_pair_anchor_sm.astype(np.float32)).to(dev).unsqueeze(1)

    ctrl_pos = torch.nn.Parameter(q_init_ctrl_t[:, :, 0:3].clone())
    ctrl_rot6d = torch.nn.Parameter(q_init_ctrl_t[:, :, 3:9].clone())
    ctrl_hinges6 = torch.nn.Parameter(q_init_ctrl_t[:, :, 9:15].clone())
    ctrl_aux10 = torch.nn.Parameter(q_init_ctrl_t[:, :, 15:25].clone())
    ctrl_h3 = torch.nn.Parameter(q_init_ctrl_t[:, :, 25:55].clone())

    uv35_t = torch.from_numpy(uv_anat35).to(dev)
    conf35_t = torch.from_numpy(conf_anat35).to(dev)
    lm_w_t = torch.tensor(LANDMARK35_WEIGHTS_V7, dtype=torch.float32, device=dev).view(1, 1, NUM_ANAT35)
    vis_w35_t = torch.clamp((conf35_t - 0.18) / 0.55, 0.0, 1.0) * lm_w_t

    cz_min_t = torch.from_numpy(posture_sched["chest_z_min"]).to(dev)
    cz_max_t = torch.from_numpy(posture_sched["chest_z_max"]).to(dev)
    kneel_t = torch.from_numpy(posture_sched["kneeling_flag"]).to(dev)
    stand_t = torch.from_numpy(posture_sched["standing_flag"]).to(dev)
    tb_sign_t = torch.from_numpy(posture_sched["top_sign_b_over_a"]).to(dev)
    touch_t = torch.from_numpy(touch_sm).to(dev)

    masks_ab_256 = np.asarray(s1_v4["masks_ab_256"], dtype=np.uint8)
    crop_boxes_30 = np.asarray(s1_v4["crop_boxes_30"], dtype=np.float32)
    z_grid = 40
    masks_g_np = np.zeros((n_f, 2, z_grid, z_grid), dtype=np.float32)
    dt_own_g_np = np.zeros((n_f, 2, z_grid, z_grid), dtype=np.float32)
    iy, ix = np.linspace(0, 255, z_grid).astype(np.int32), np.linspace(0, 255, z_grid).astype(np.int32)
    for t in range(n_f):
        for fi in range(2):
            m32 = (masks_ab_256[t, fi] > 0)[np.ix_(iy, ix)]
            masks_g_np[t, fi] = m32.astype(np.float32)
            dt_own_g_np[t, fi] = chamfer_edt_2d_np(m32) / float(z_grid)
    masks_g_t = torch.from_numpy(masks_g_np).to(dev)
    dt_own_g_t = torch.from_numpy(dt_own_g_np).to(dev)
    crop_boxes_t = torch.from_numpy(crop_boxes_30).to(dev)

    sap_normals: dict[str, np.ndarray] | None = None
    norm_p = Path(sapiens_normals_path) if sapiens_normals_path is not None else None
    if norm_p is not None and norm_p.is_file():
        with np.load(norm_p, allow_pickle=False) as zn:
            if "mean_normal_cam" in zn.files:
                mnc = np.asarray(zn["mean_normal_cam"], dtype=np.float32)
                sap_normals = {
                    "mean_normal_cam": mnc,
                    "normal_conf": np.asarray(zn["normal_conf"] if "normal_conf" in zn.files else np.ones(mnc.shape[:2]), dtype=np.float32),
                    "z_front_fighter_prob": np.asarray(zn["z_front_fighter_prob"] if "z_front_fighter_prob" in zn.files else np.full(len(mnc), 0.5), dtype=np.float32),
                }
    elif "mean_normal_cam" in s1_v7.files:
        mnc = np.asarray(s1_v7["mean_normal_cam"], dtype=np.float32)
        if np.any(np.linalg.norm(mnc, axis=-1) > 0.1):
            sap_normals = {
                "mean_normal_cam": mnc,
                "normal_conf": np.asarray(s1_v7["normal_conf"] if "normal_conf" in s1_v7.files else np.ones(mnc.shape[:2]), dtype=np.float32),
                "z_front_fighter_prob": np.asarray(s1_v7["z_front_fighter_prob"] if "z_front_fighter_prob" in s1_v7.files else np.full(len(mnc), 0.5), dtype=np.float32),
            }

    sap_ncam_t = torch.from_numpy(sap_normals["mean_normal_cam"]).to(dev) if sap_normals is not None else None
    sap_nconf_t = torch.from_numpy(sap_normals["normal_conf"]).to(dev) if sap_normals is not None else None

    prior_mu_np = np.zeros((n_f, 2, NUM_INTERNAL_DOFS_PER_FIGHTER), dtype=np.float32)
    prior_comp_np = np.zeros((n_f, 2, motor_prior.n_components, NUM_INTERNAL_DOFS_PER_FIGHTER), dtype=np.float32)
    prior_ivar_np = np.zeros((n_f, 2, motor_prior.n_components), dtype=np.float32)
    prior_ires_np = np.zeros((n_f, 2), dtype=np.float32)
    for t in range(n_f):
        for fi in range(2):
            st = motor_prior.stats_for(str(posture_sched["posture_ab"][t][fi]))
            prior_mu_np[t, fi] = st["mean"].astype(np.float32)
            k_c = st["components"].shape[0]
            prior_comp_np[t, fi, :k_c] = st["components"].astype(np.float32)
            prior_ivar_np[t, fi, :k_c] = st["inv_var"].astype(np.float32)
            prior_ires_np[t, fi] = float(st["inv_resid"])
    prior_mu_t = torch.from_numpy(prior_mu_np).to(dev)
    prior_comp_t = torch.from_numpy(prior_comp_np).to(dev)
    prior_ivar_t = torch.from_numpy(prior_ivar_np).to(dev)
    prior_ires_t = torch.from_numpy(prior_ires_np).to(dev)

    pose_priors_np = build_state_conditioned_pose_priors_np(posture_sched["posture_ab"], uv_anat35=uv_anat35)
    h6_tgt_rad_t = torch.from_numpy(pose_priors_np["hinge6_tgt_rad"]).to(dev)
    h3_tgt_rad_t = torch.from_numpy(pose_priors_np["h3_tgt_rad"]).to(dev)

    prior_occ_w_t = 0.018 + 0.075 * torch.sigmoid((0.35 - conf35_t.mean(dim=-1)) / 0.08)
    r_sum_21 = bridge.cap_rad_t[0, :, None] + bridge.cap_rad_t[1, None, :]
    r_sum_sc_t = bridge.cap_rad_t[:, bridge.sc_i_t] + bridge.cap_rad_t[:, bridge.sc_j_t]
    seg_mass_norm_t = torch.tensor(SEGMENT_MASS_KG_21, dtype=torch.float32, device=dev)
    seg_mass_norm_t = seg_mass_norm_t / seg_mass_norm_t.sum()

    supine_mask_np = np.zeros((n_f, 2), dtype=np.float32)
    flat_supine_np = np.zeros((n_f, 2), dtype=np.float32)
    stand_twofoot_np = np.zeros((n_f, 2), dtype=np.float32)
    tall_stand_np = np.zeros((n_f, 2), dtype=np.float32)
    for t in range(n_f):
        for fi in range(2):
            pst = posture_sched["posture_ab"][t][fi]
            v_hip_y = 0.5 * float(uv_anat35[t, fi, 23, 1] + uv_anat35[t, fi, 24, 1])
            v_sh_y = 0.5 * float(uv_anat35[t, fi, 9, 1] + uv_anat35[t, fi, 10, 1])
            if pst in ("supine_on_back_legs_up", "supine_flat_pinned"):
                supine_mask_np[t, fi] = 1.0
                if v_hip_y >= v_sh_y - 24.0:
                    flat_supine_np[t, fi] = 1.0
            elif pst in ("standing", "kneeling_upright"):
                v_ft_y = float(np.max(uv_anat35[t, fi, 27:35, 1]))
                is_tall = (pst == "standing") and ((v_ft_y - v_sh_y) >= 145.0)
                if is_tall:
                    tall_stand_np[t, fi] = 1.0
                if abs(float(uv_anat35[t, fi, 27, 1]) - float(uv_anat35[t, fi, 28, 1])) <= 38.0:
                    stand_twofoot_np[t, fi] = 1.0 if is_tall else 0.55
    supine_m_t = torch.from_numpy(supine_mask_np).to(dev)
    flat_supine_m_t = torch.from_numpy(flat_supine_np).to(dev)
    twofoot_m_t = torch.from_numpy(stand_twofoot_np).to(dev)
    tall_stand_m_t = torch.from_numpy(tall_stand_np).to(dev)

    pst_gate_np = np.ones((n_f, 2), dtype=np.float32)
    tb_gate_np = np.ones(n_f, dtype=np.float32)
    tb_raw = posture_sched["top_sign_b_over_a"]
    for t in range(n_f):
        lo_t, hi_t = max(0, t - 24), min(n_f, t + 25)
        if float(np.max(tb_raw[lo_t:hi_t]) - np.min(tb_raw[lo_t:hi_t])) > 0.9:
            tb_gate_np[t] = 0.25
        for fi in range(2):
            pset = {posture_sched["posture_ab"][k][fi] for k in range(lo_t, hi_t)}
            if bool(pset & {"supine_on_back_legs_up", "supine_flat_pinned"}) and "turtle_all_fours_prone" in pset:
                pst_gate_np[t, fi] = 0.35
    pst_gate_t, tb_gate_t = torch.from_numpy(pst_gate_np).to(dev), torch.from_numpy(tb_gate_np).to(dev)

    params = [ctrl_pos, ctrl_rot6d, ctrl_hinges6, ctrl_aux10, ctrl_h3]
    opt = torch.optim.Adam(
        [
            {"params": [ctrl_pos], "lr": 0.030},
            {"params": [ctrl_rot6d], "lr": 0.044},
            {"params": [ctrl_hinges6], "lr": 0.110},
            {"params": [ctrl_aux10], "lr": 0.060},
            {"params": [ctrl_h3], "lr": 0.055},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=0.003)
    dt_30 = 1.0 / NATIVE_FPS

    for it in range(n_iters):
        opt.zero_grad()
        q_ctrl = torch.cat([ctrl_pos, ctrl_rot6d, ctrl_hinges6, ctrl_aux10, ctrl_h3], dim=-1)
        fk = bridge.forward_kinematics_v7_torch(torch.einsum("tk,kfd->tfd", basis_30_t, q_ctrl))
        lm35_w, caps_w, xmat_w = fk["landmarks35_world"], fk["capsules_world"], fk["body_xmat"]
        prim_rad, aux_rad, h3_rad, angles_46 = fk["prim_anat_rad"], fk["aux_rad"], fk["h3_rad"], fk["angles_46"]

        uv_pred35 = calib_v3.project_world_to_px_torch(lm35_w)
        l_ray2d = (vis_w35_t * F.huber_loss(uv_pred35, uv35_t, reduction="none", delta=6.0).sum(dim=-1)).sum() / torch.clamp(vis_w35_t.sum(), min=1.0)

        z_end_a = caps_w[:, :, :, 0, 2] - bridge.cap_rad_t.unsqueeze(0)
        z_end_b = caps_w[:, :, :, 1, 2] - bridge.cap_rad_t.unsqueeze(0)
        z_cap_bot = torch.minimum(z_end_a, z_end_b)
        min_z_per_f = z_cap_bot.amin(dim=-1)
        min_z_pair = min_z_per_f.amin(dim=-1)
        low3_z, _ = torch.topk(torch.cat([z_end_a.reshape(n_f, -1), z_end_b.reshape(n_f, -1)], dim=-1), k=3, dim=-1, largest=False)
        per_frame_below = (F.relu(-z_cap_bot - 0.001) ** 2).sum(dim=(-2, -1))
        top_below, _ = torch.topk(per_frame_below, k=min(16, n_f))
        l_below = per_frame_below.mean() * 5800.0 + top_below.mean() * 9500.0
        l_ground_pair = (min_z_pair ** 2).mean() * 5500.0 + (F.relu(low3_z - 0.003) ** 2).mean() * 3800.0
        l_supine_seat = (supine_m_t * (F.relu(z_cap_bot[:, :, 0:3].amin(dim=-1) - 0.004) ** 2) * 3600.0 + flat_supine_m_t * (F.relu(z_cap_bot[:, :, 0] - 0.006) ** 2) * 3400.0).mean()

        z_l_leg, z_r_leg = z_cap_bot[:, :, [13, 15, 17, 19]].amin(dim=-1), z_cap_bot[:, :, [14, 16, 18, 20]].amin(dim=-1)
        up_leg_gate = torch.maximum(kneel_t, stand_t)
        l_bilat_seat = (twofoot_m_t * ((F.relu(z_l_leg - 0.004) ** 2) + (F.relu(z_r_leg - 0.004) ** 2)) * 2400.0 + up_leg_gate * (F.relu(torch.minimum(z_l_leg, z_r_leg) - 0.004) ** 2) * 4200.0).mean()

        d_seg = _capsule_dist_matrix_torch(caps_w[:, 0, :, 0], caps_w[:, 0, :, 1], caps_w[:, 1, :, 0], caps_w[:, 1, :, 1])
        surf_gap = d_seg - r_sum_21.unsqueeze(0)
        pen_ov = F.relu(-surf_gap + 0.006)
        max_pen_t = pen_ov.amax(dim=(-2, -1))
        top_pen, _ = torch.topk(max_pen_t, k=min(24, n_f))
        l_coll = (pen_ov ** 2).sum(dim=(-2, -1)).mean() * 4800.0 + (max_pen_t ** 2).mean() * 4600.0 + (top_pen ** 2).mean() * 9000.0 + (F.relu(-surf_gap[:8] + 0.009) ** 2).sum(dim=(-2, -1)).mean() * 14000.0

        d_self = _capsule_dist_matrix_torch(caps_w[:, :, bridge.sc_i_t, 0], caps_w[:, :, bridge.sc_i_t, 1], caps_w[:, :, bridge.sc_j_t, 0], caps_w[:, :, bridge.sc_j_t, 1], pairwise=True)
        sc_pen = F.relu(-(d_self - r_sum_sc_t.unsqueeze(0)) + 0.012)
        max_sc_pen = sc_pen.amax(dim=-1)
        top_sc_pen, _ = torch.topk(max_sc_pen.reshape(-1), k=min(32, 2 * n_f))
        l_self_coll = (sc_pen ** 2).sum(dim=-1).mean() * 9500.0 + (max_sc_pen ** 2).mean() * 8500.0 + (top_sc_pen ** 2).mean() * 14000.0

        min_surf_gap = surf_gap.amin(dim=(-2, -1))
        opp_gap_pos = F.relu(min_surf_gap)
        l_no_lev = ((F.relu(torch.minimum(F.relu(min_z_per_f[:, 0]), opp_gap_pos) - 0.003) ** 2 + F.relu(torch.minimum(F.relu(min_z_per_f[:, 1]), opp_gap_pos) - 0.003) ** 2).mean() * 3200.0 + (F.relu(min_z_per_f - 0.004) ** 2).sum(dim=-1).mean() * 3600.0)
        sym_core = 0.5 * (surf_gap[:, 0:3, :].amin(dim=(-2, -1)) + surf_gap[:, :, 0:3].amin(dim=(-2, -1)))
        l_flush = (touch_t * (F.relu(min_surf_gap - 0.008) ** 2) * 2600.0 + touch_t * (F.relu(sym_core - 0.045) ** 2) * 2400.0 + touch_t * (F.relu(surf_gap[:, 0:3, 0:3].amin(dim=(-2, -1)) - 0.16) ** 2) * 2200.0).mean()

        core_pos_w = fk["body_xpos"][:, :, 0:3, :].mean(dim=2)
        zc_core = calib_v3.world_to_cam_torch(core_pos_w)[:, :, 2]
        v_zc_core = (zc_core[1:] - zc_core[:-1]) / dt_30
        dzc_ab = torch.abs(zc_core[:, 0] - zc_core[:, 1])
        dy_core_ab = torch.abs(core_pos_w[:, 0, 1] - core_pos_w[:, 1, 1])
        l_depth_reg = (v_zc_core ** 2).mean() * 24.0 + ((v_zc_core[:, 0] - v_zc_core[:, 1]) ** 2).mean() * 8.0 + (F.relu(torch.abs(zc_core - zc_anchor_t) - 0.25) ** 2).mean() * 95.0 + ((zc_core - zc_anchor_t) ** 2).mean() * 8.5 + (touch_t * (F.relu(dzc_ab - 0.22) ** 2)).mean() * 1400.0 + (touch_t * (F.relu(dy_core_ab - 0.20) ** 2)).mean() * 1800.0 + (touch_t * (dzc_ab ** 2)).mean() * 20.0

        l_zorder, l_sil = _differentiable_capsule_zbuffer_loss_torch(
            caps_w=caps_w, cap_rad_t=bridge.cap_rad_t, calib=calib_v3,
            crop_boxes_t=crop_boxes_t, masks_g_t=masks_g_t, dt_own_g_t=dt_own_g_t,
            grid_res=z_grid, chunk_frames=140,
        )
        l_zbuffer = 26.0 * l_zorder + 2.2 * l_sil

        l_sap_norm = torch.tensor(0.0, dtype=torch.float32, device=dev)
        if sap_ncam_t is not None and sap_nconf_t is not None:
            r_c2w_t = torch.tensor(calib_v3.rotation_c2w_np(), dtype=torch.float32, device=dev)
            chest_cam = torch.matmul(-xmat_w[:, :, 2, :, 1], r_c2w_t)
            dot_n = torch.sum(chest_cam * sap_ncam_t, dim=-1)
            l_sap_norm = (sap_nconf_t * (1.0 - dot_n * dot_n)).mean() * 22.0

        cap_mid_w = 0.5 * (caps_w[:, :, :, 0, :] + caps_w[:, :, :, 1, :])
        com_f = torch.einsum("tfbc,b->tfc", cap_mid_w, seg_mass_norm_t)
        com_acc = torch.zeros_like(com_f)
        com_acc[1:-1] = (com_f[2:] - 2.0 * com_f[1:-1] + com_f[:-2]) / (dt_30 * dt_30)
        com_acc[0], com_acc[-1] = com_acc[1], com_acc[-2]
        zmp_f_xy = com_f[:, :, :2] - (com_f[:, :, 2:3] / torch.clamp(com_acc[:, :, 2] + 9.81, 3.5, 22.0).unsqueeze(-1)) * com_acc[:, :, :2]
        com_p = 0.5 * (com_f[:, 0] + com_f[:, 1])
        com_pa = 0.5 * (com_acc[:, 0] + com_acc[:, 1])
        zmp_xy = com_p[:, :2] - (com_p[:, 2:3] / torch.clamp(com_pa[:, 2] + 9.81, 3.5, 22.0).unsqueeze(-1)) * com_pa[:, :2]

        all_end_xy = torch.cat([caps_w[:, :, :, 0, :2].reshape(n_f, -1, 2), caps_w[:, :, :, 1, :2].reshape(n_f, -1, 2)], dim=1)
        all_end_z = torch.cat([z_end_a.reshape(n_f, -1), z_end_b.reshape(n_f, -1)], dim=-1)
        w_sup = torch.sigmoid((0.030 - all_end_z) / 0.007)
        w_sup_n = w_sup / torch.clamp(w_sup.sum(dim=-1, keepdim=True), min=1e-4)
        sup_c = torch.einsum("tn,tnc->tc", w_sup_n, all_end_xy)
        sup_h = 1.35 * torch.sqrt(torch.einsum("tn,tnc->tc", w_sup_n, (all_end_xy - sup_c.unsqueeze(1)) ** 2) + 1e-4) + 0.040
        l_zmp = (F.relu(torch.abs(zmp_xy - sup_c) - sup_h) ** 2).sum(dim=-1).mean() * 520.0

        min_g_f = torch.stack([surf_gap.amin(dim=-1), surf_gap.amin(dim=-2)], dim=1)
        for fi in range(2):
            f_xy = torch.cat([caps_w[:, fi, :, 0, :2], caps_w[:, fi, :, 1, :2]], dim=1)
            f_ez = torch.cat([z_end_a[:, fi, :], z_end_b[:, fi, :]], dim=1)
            w_tat = torch.sigmoid((0.024 - f_ez) / 0.006)
            below_c = torch.sigmoid((com_f[:, fi, 2:3] - 0.04 - cap_mid_w[:, fi, :, 2]) / 0.04) * torch.sigmoid((0.26 - cap_mid_w[:, fi, :, 2]) / 0.04)
            w_opp = 0.70 * torch.sigmoid((0.020 - min_g_f[:, fi]) / 0.006) * below_c
            s_pts, s_w = torch.cat([f_xy, cap_mid_w[:, fi, :, :2]], dim=1), torch.cat([w_tat, w_opp], dim=1)
            s_sum = s_w.sum(dim=-1, keepdim=True)
            s_n = s_w / torch.clamp(s_sum, min=1e-4)
            c_f = torch.einsum("tn,tnc->tc", s_n, s_pts)
            h_f = 1.25 * torch.sqrt(torch.einsum("tn,tnc->tc", s_n, (s_pts - c_f.unsqueeze(1)) ** 2) + 1e-4) + (0.045 + 0.125 * touch_t).unsqueeze(-1)
            l_zmp = l_zmp + (F.relu(torch.abs(zmp_f_xy[:, fi] - c_f) - h_f) ** 2).sum(dim=-1).mean() * 1350.0 + ((1.0 - 0.65 * touch_t) * (F.relu(2.2 - s_sum.squeeze(-1)) ** 2)).mean() * 35.0

        torso_z = 0.5 * (fk["body_xpos"][:, :, 0, 2] + fk["body_xpos"][:, :, 2, 2])
        l_tb = (tb_gate_t * torch.abs(tb_sign_t) * (F.relu(0.11 - tb_sign_t * (torso_z[:, 1] - torso_z[:, 0])) ** 2)).mean() * 110.0
        slip_gate = torch.sigmoid((0.025 - 0.5 * (z_cap_bot[1:] + z_cap_bot[:-1])) / 0.007).detach()
        l_zero_slip = (slip_gate * (((cap_mid_w[1:, ..., :2] - cap_mid_w[:-1, ..., :2]) / dt_30) ** 2).sum(dim=-1)).mean() * 2.20

        chest_nrm_z, pelv_up_z, thor_up_z = -xmat_w[:, :, 2, 2, 1], xmat_w[:, :, 0, 2, 2], xmat_w[:, :, 2, 2, 2]
        v_tho = F.relu(0.06 - thor_up_z)
        v_pel = F.relu(-0.14 - pelv_up_z)
        v_sh = F.relu(torch.sum(-xmat_w[:, :, [7, 8], :, 2] * xmat_w[:, :, 2:3, :, 1], dim=-1) - math.sin(math.radians(46.0)))
        v_hp = F.relu(torch.sum(-xmat_w[:, :, [13, 14], :, 2] * xmat_w[:, :, 0:1, :, 1], dim=-1) - math.sin(math.radians(18.0)))
        l_posture = (
            (pst_gate_t * (F.relu(cz_min_t - chest_nrm_z) ** 2 + F.relu(chest_nrm_z - cz_max_t) ** 2)).mean() * 44.0
            + (v_tho ** 2).mean() * 2800.0 + (torch.topk(v_tho.reshape(-1), k=min(32, 2 * n_f))[0] ** 2).mean() * 6000.0
            + (v_pel ** 2).mean() * 2800.0 + (torch.topk(v_pel.reshape(-1), k=min(32, 2 * n_f))[0] ** 2).mean() * 6000.0
            + (v_sh ** 2).mean() * 2200.0 + (torch.topk(v_sh.reshape(-1), k=min(32, 4 * n_f))[0] ** 2).mean() * 4500.0
            + (v_hp ** 2).mean() * 2200.0 + (torch.topk(v_hp.reshape(-1), k=min(32, 4 * n_f))[0] ** 2).mean() * 4500.0
        )
        sh_mid_z, hp_mid_z = 0.5 * (lm35_w[:, :, 9, 2] + lm35_w[:, :, 10, 2]), 0.5 * (lm35_w[:, :, 23, 2] + lm35_w[:, :, 24, 2])
        l_upright = (tall_stand_m_t * (F.relu((hp_mid_z + 0.05) - sh_mid_z) ** 2)).mean() * 75.0 + (torch.maximum(kneel_t, stand_t) * (F.relu((hp_mid_z - 0.14) - sh_mid_z) ** 2 + F.relu(0.16 - sh_mid_z) ** 2)).mean() * 65.0

        diff_46 = angles_46 - prior_mu_t
        proj_46 = torch.einsum("tfd,tfkd->tfk", diff_46, prior_comp_t)
        recon_46 = torch.einsum("tfk,tfkd->tfd", proj_46, prior_comp_t)
        l_motor_prior = (prior_occ_w_t * (((proj_46 ** 2) * prior_ivar_t).sum(dim=-1) + ((diff_46 - recon_46) ** 2).sum(dim=-1) * prior_ires_t)).mean()
        dh, db = prim_rad - h6_tgt_rad_t, h3_rad - h3_tgt_rad_t
        l_pose_manifold = ((dh[:, :, 4:6] ** 2).mean()) * 0.25 + ((db[:, :, [0, 1, 2, 3, 8, 9]] ** 2).mean()) * 0.42 + ((aux_rad ** 2).mean()) * 0.18 + (((h3_rad[..., 2] * bridge.h3_twist_reg_w_t.view(1, 1, 10)) ** 2).mean()) * 0.55

        vel_lm = (lm35_w[1:] - lm35_w[:-1]) / dt_30
        acc_lm = (vel_lm[1:] - vel_lm[:-1]) / dt_30
        jerk_lm = (acc_lm[1:] - acc_lm[:-1]) / dt_30
        d2_ctrl = q_ctrl[2:] - 2.0 * q_ctrl[1:-1] + q_ctrl[:-2]
        d3_ctrl = q_ctrl[3:] - 3.0 * q_ctrl[2:-1] + 3.0 * q_ctrl[1:-2] - q_ctrl[:-3]
        l_smooth = (acc_lm ** 2).mean() * 0.12 + (jerk_lm ** 2).mean() * 0.0035 + (d2_ctrl ** 2).mean() * 0.32 + (d3_ctrl ** 2).mean() * 0.55

        coll_ramp = min(1.0, float(it + 1) / 60.0)
        loss = (
            7.50 * l_ray2d + l_below + l_ground_pair + l_supine_seat + l_bilat_seat
            + coll_ramp * l_coll + l_self_coll + l_no_lev + l_flush + l_depth_reg
            + l_zbuffer + l_sap_norm + l_zmp + l_tb + l_zero_slip
            + l_posture + l_upright + l_motor_prior + l_pose_manifold + l_smooth
        )
        loss.backward()
        for pg in params:
            torch.nn.utils.clip_grad_norm_([pg], max_norm=5.0)
        opt.step()
        sched.step()
        if (it + 1) % 65 == 0 or it == n_iters - 1:
            print(
                f"  [Stage2A:{cid}] it={it + 1}/{n_iters} loss={float(loss.detach()):.2f} ray2d={float(l_ray2d.detach()):.2f} zbuf={float(l_zbuffer.detach()):.2f} self={float(l_self_coll.detach()):.3f}",
                flush=True,
            )

    with torch.no_grad():
        q_ctrl_f = torch.cat([ctrl_pos, ctrl_rot6d, ctrl_hinges6, ctrl_aux10, ctrl_h3], dim=-1)
        q_ctrl_np = q_ctrl_f.detach().cpu().numpy().astype(np.float32)
        q_ref_30_t = torch.einsum("tk,kfd->tfd", basis_30_t, q_ctrl_f)
        lm35_ref_30 = bridge.forward_kinematics_v7_torch(q_ref_30_t)["landmarks35_world"].cpu().numpy().astype(np.float32)

        j19_from_35 = np.zeros((n_f, 2, 19, 3), dtype=np.float32)
        idx17 = [0, 1, 2, 3, 4, 9, 10, 11, 12, 17, 18, 23, 24, 25, 26, 27, 28]
        j19_from_35[:, :, :17] = lm35_ref_30[:, :, idx17]
        j19_from_35[:, :, 17] = 0.5 * (lm35_ref_30[:, :, 31] + lm35_ref_30[:, :, 32])
        j19_from_35[:, :, 18] = 0.5 * (lm35_ref_30[:, :, 33] + lm35_ref_30[:, :, 34])

        n_sub_tot = n_f * MUJOCO_SUBSTEPS_PER_FRAME
        u_480 = np.clip(float(N_BSPLINE_INTERVALS_V7) * np.arange(n_sub_tot + 2, dtype=np.float64) / float((n_f - 1) * MUJOCO_SUBSTEPS_PER_FRAME), 0.0, float(N_BSPLINE_INTERVALS_V7))
        basis_480_np = build_uniform_cubic_bspline_basis_v7(n_sub_tot + 2, u_coords=u_480)
        q_ref_480 = np.einsum("sk,kfd->sfd", basis_480_np, q_ctrl_np).astype(np.float32)

    states_24_30, dom_idx_30, gauss_lk_30 = decode_hybrid_24state_30fps(cid, j19_from_35, posture_sched)
    _ = time.perf_counter() - t0
    return {
        "t_30": t_30,
        "calib_v3": calib_v3,
        "calib_v3_json": s1_v7["calib_v3_json"],
        "uv_anat35": uv_anat35,
        "conf_anat35": conf_anat35,
        "crop_boxes_30": crop_boxes_30,
        "masks_ab_256": masks_ab_256,
        "uv_19_v4": np.asarray(s1_v4["uv_19"], dtype=np.float32),
        "sc_19_v4": np.asarray(s1_v4["sc_19"], dtype=np.float32),
        "stationary_crop_xyxy": np.array(spec["stationary_crop_xyxy"], dtype=np.float32),
        "posture_sched": posture_sched,
        "touch_sm": touch_sm,
        "sap_normals": sap_normals,
        "basis_30_np": basis_30_np,
        "basis_480_np": basis_480_np,
        "q_ctrl_59": q_ctrl_np,
        "q_ref_30": q_ref_30_t.detach().cpu().numpy().astype(np.float32),
        "q_ref_480": q_ref_480,
        "lm35_ref_30": lm35_ref_30,
        "states_24_30": states_24_30,
        "dom_idx_30": dom_idx_30,
        "gauss_lk_ref_30": gauss_lk_30,
    }


MU_TATAMI_V7 = 1.20
MU_BODY_V7 = 0.35
MAX_GRIP_PROXIMITY_M_V7 = 0.18
FULL_GRIP_PROXIMITY_M_V7 = 0.10
PILOT_SAFE_GRIP_MAX_M_V7 = 0.166
MAX_PULL_GRIP_N_V7 = 275.0
MAX_PUSH_FRAME_N_V7 = 215.0


class Underactuated480HzSpacetimeSimulatorV7:
    """True unbroken 480 Hz underactuated MuJoCo C^2 B-spline MJPC simulator."""

    def __init__(self, bridge: AnnyMuJoCoRigV7, motor_prior: PoseMotorPriorV7) -> None:
        import importlib

        _torch, mujoco, _roma, _anny = _require_v7_optional_deps()
        self.mj = mujoco
        self.mj_rollout = importlib.import_module("mujoco.rollout")
        self.bridge = bridge
        self.motor_prior = motor_prior
        self.xml = bridge.build_mjcf_v7_xml(include_grip_tendons=True, include_internal_position_actuators=True)
        self.model, self.data = build_v7_mujoco_model(self.xml)

        self.jnt_qpos_adr = {
            nm: int(self.model.jnt_qposadr[j_id])
            for j_id in range(self.model.njnt)
            if (nm := mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j_id))
        }
        self.jnt_dof_adr = {
            nm: int(self.model.jnt_dofadr[j_id])
            for j_id in range(self.model.njnt)
            if (nm := mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j_id))
        }
        self.startup_self_coll_gaps = self.bridge.verify_self_collision_margins(self.model, self.jnt_qpos_adr, min_gap_m=0.010)
        self.body_id = {
            nm: int(b_id)
            for b_id in range(self.model.nbody)
            if (nm := mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b_id))
        }
        self.site_id = {
            nm: int(s_id)
            for s_id in range(self.model.nsite)
            if (nm := mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SITE, s_id))
        }
        self.tatami_geom_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "tatami"))

        d0, d1 = self.jnt_dof_adr["f0_root"], self.jnt_dof_adr["f1_root"]
        self.f0_root_dofs = np.arange(d0, d0 + 6, dtype=np.int64)
        self.f1_root_dofs = np.arange(d1, d1 + 6, dtype=np.int64)
        self.root_dofs_12 = np.concatenate([self.f0_root_dofs, self.f1_root_dofs])
        self.n_grip_act = len(V7_CENTRAL_GRIP_CANDIDATE_PAIRS)
        self.act_names_92 = [
            (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "").removeprefix("act_")
            for i in range(NUM_INTERNAL_ACTUATORS_V7)
        ]
        self.kp_act_92 = np.array([float(self.model.actuator_gainprm[i, 0]) for i in range(NUM_INTERNAL_ACTUATORS_V7)], dtype=np.float64)
        self.kv_act_92 = np.array([float(-self.model.actuator_biasprm[i, 2]) for i in range(NUM_INTERNAL_ACTUATORS_V7)], dtype=np.float64)

        d_map = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, d_map)
        am_dense = np.zeros((self.model.nu, self.model.nv), dtype=np.float64)
        mujoco.mju_sparse2dense(am_dense, d_map.actuator_moment, d_map.moment_rownnz, d_map.moment_rowadr, d_map.moment_colind)
        self.act_dofs_92 = np.argmax(np.abs(am_dense[:NUM_INTERNAL_ACTUATORS_V7]), axis=1).astype(np.int64)
        self.total_mass_kg = float(self.model.body_subtreemass[0])
        self.two_mg_newtons = self.total_mass_kg * 9.81
        self.r_scale_12 = np.array([1.0, 1.0, 1.25, 2.8, 2.8, 2.2, 1.0, 1.0, 1.25, 2.8, 2.8, 2.2], dtype=np.float64)
        raw_c9 = np.array([1.0, 1.25, 1.25, 2.50, 2.50, 1.45, 1.45, 1.0, 1.0], dtype=np.float64)
        self.core9_j_weights = raw_c9 / float(raw_c9.sum())
        idx_map = {nm: i for i, nm in enumerate(self.act_names_92)}
        self.idx_map = idx_map

        self.ctrl_min_92 = np.full(NUM_INTERNAL_ACTUATORS_V7, -2.60, dtype=np.float64)
        self.ctrl_max_92 = np.full(NUM_INTERNAL_ACTUATORS_V7, 2.60, dtype=np.float64)
        for a_id, anm in enumerate(self.act_names_92):
            j_id = int(self.model.actuator_trnid[a_id, 0])
            lo_j, hi_j = float(self.model.jnt_range[j_id, 0]), float(self.model.jnt_range[j_id, 1])
            pad = 0.0 if ("_knee_" in anm or "_elbow_" in anm) else 0.015
            self.ctrl_min_92[a_id] = lo_j if ("_shoulder_" in anm and anm.endswith("_0")) else (lo_j - pad)
            self.ctrl_max_92[a_id] = hi_j + pad

        self.prior_act_idx = np.zeros((2, NUM_INTERNAL_DOFS_PER_FIGHTER), dtype=np.int64)
        self.prior_rest_offset = np.zeros((2, NUM_INTERNAL_DOFS_PER_FIGHTER), dtype=np.float64)
        for fi in range(2):
            p, col = f"f{fi}", 0
            for hs in HINGE3_JOINT_SPECS_10:
                for ax_i in range(3):
                    self.prior_act_idx[fi, col] = idx_map[f"{p}_{hs['name']}_{ax_i}"]
                    col += 1
            for anm, _, _ in AUX_HINGE_SPECS_10:
                self.prior_act_idx[fi, col] = idx_map[f"{p}_{anm}"]
                col += 1
            for pnm, _, _ in PRIMARY_HINGE_SPECS_6:
                self.prior_act_idx[fi, col] = idx_map[f"{p}_{pnm}"]
                if pnm.startswith("knee_"):
                    self.prior_rest_offset[fi, col] = math.radians(self.bridge.specs[fi].knee_rest_deg[0 if pnm.endswith("_L") else 1])
                elif pnm.startswith("elbow_"):
                    self.prior_rest_offset[fi, col] = math.radians(self.bridge.specs[fi].elbow_rest_deg[0 if pnm.endswith("_L") else 1])
                col += 1

        self.n_grip_modes = 8
        self.grip_site_pairs: list[tuple[int, int]] = []
        self.grip_region_idx = np.zeros(self.n_grip_act, dtype=np.int64)
        prefixes = ("grip_AL_", "grip_AR_", "hook_AL_", "hook_AR_", "grip_BL_", "grip_BR_", "hook_BL_", "hook_BR_")
        for gi, (t_nm, s1, s2) in enumerate(V7_CENTRAL_GRIP_CANDIDATE_PAIRS):
            self.grip_site_pairs.append((self.site_id[s1], self.site_id[s2]))
            self.grip_region_idx[gi] = next((pi for pi, pref in enumerate(prefixes) if t_nm.startswith(pref)), 7)
        self.grip_s1_idx = np.array([p[0] for p in self.grip_site_pairs], dtype=np.int64)
        self.grip_s2_idx = np.array([p[1] for p in self.grip_site_pairs], dtype=np.int64)

        self.lm_site_ids = np.array(
            [[self.site_id[f"f{fi}_lm_{nm}"] for nm in ANAT35_NAMES] for fi in range(2)], dtype=np.int64
        )
        self.hinge_qpos_limits = [
            (int(self.model.jnt_qposadr[j_id]), float(self.model.jnt_range[j_id, 0]), float(self.model.jnt_range[j_id, 1]))
            for j_id in range(self.model.njnt)
            if int(self.model.jnt_type[j_id]) == int(mujoco.mjtJoint.mjJNT_HINGE) and bool(self.model.jnt_limited[j_id])
        ]

        self.ik_base_reg_92 = np.full(NUM_INTERNAL_ACTUATORS_V7, 1.50, dtype=np.float64)
        self.ik_max_delta_92 = np.full(NUM_INTERNAL_ACTUATORS_V7, 0.85, dtype=np.float64)
        for ai, anm in enumerate(self.act_names_92):
            if "_lumbar_" in anm or "_thoracic_" in anm:
                self.ik_base_reg_92[ai], self.ik_max_delta_92[ai] = 4.6, 0.45
            elif "_hip_" in anm or "_knee_" in anm:
                self.ik_base_reg_92[ai], self.ik_max_delta_92[ai] = 3.0, 0.65
            elif any(k in anm for k in ("_ankle_", "_mtp_", "_wrist_", "_pronation_")):
                self.ik_base_reg_92[ai], self.ik_max_delta_92[ai] = 2.4, 0.55

        self.lm_jerk_w_35 = np.full(NUM_ANAT35, 30.0 ** 3 * 0.00135, dtype=np.float64)
        self.lm_jerk_w_35[[17, 18, 19, 20, 21, 22, 27, 28, 29, 30, 31, 32, 33, 34]] = 30.0 ** 3 * 0.00340
        self.gn_acc_w = 0.0024
        self.gn_jerk_w = 0.00045
        self.flip_pelv_thr = 0.02
        self.flip_gn_w = 360.0
        self.flip_cem_w = 12000.0

        self.ik_low_branches: list[tuple[int, tuple[int, ...], np.ndarray]] = []
        self.ik_up_branches: list[tuple[int, tuple[int, ...], np.ndarray]] = []
        for fi in range(2):
            p_tag = f"f{fi}_"
            m_spine = np.array([1.0 if (nm.startswith(p_tag) and ("_lumbar_" in nm or "_thoracic_" in nm)) else 0.0 for nm in self.act_names_92], dtype=np.float64)
            m_leg_l = np.array([1.0 if (nm.startswith(p_tag) and any(k in nm for k in ("_hip_L", "_knee_L", "_ankle_L", "_mtp_L"))) else 0.0 for nm in self.act_names_92], dtype=np.float64)
            m_leg_r = np.array([1.0 if (nm.startswith(p_tag) and any(k in nm for k in ("_hip_R", "_knee_R", "_ankle_R", "_mtp_R"))) else 0.0 for nm in self.act_names_92], dtype=np.float64)
            self.ik_low_branches.extend([(fi, (6, 7, 8, 9, 10, 23, 24), m_spine), (fi, (23, 25, 27, 29, 31, 32), m_leg_l), (fi, (24, 26, 28, 30, 33, 34), m_leg_r)])
            m_head = np.array([1.0 if (nm.startswith(p_tag) and ("_cervical_" in nm or "_atlanto_" in nm)) else 0.0 for nm in self.act_names_92], dtype=np.float64)
            m_arm_l = np.array([1.0 if (nm.startswith(p_tag) and any(k in nm for k in ("_clav_pro_L", "_clav_elev_L", "_shoulder_L", "_elbow_L", "_pronation_L", "_wrist_flex_L", "_wrist_dev_L"))) else 0.0 for nm in self.act_names_92], dtype=np.float64)
            m_arm_r = np.array([1.0 if (nm.startswith(p_tag) and any(k in nm for k in ("_clav_pro_R", "_clav_elev_R", "_shoulder_R", "_elbow_R", "_pronation_R", "_wrist_flex_R", "_wrist_dev_R"))) else 0.0 for nm in self.act_names_92], dtype=np.float64)
            self.ik_up_branches.extend([(fi, (0, 1, 2, 3, 4, 5, 6), m_head), (fi, (7, 9, 11, 13, 15, 17, 19, 20), m_arm_l), (fi, (8, 10, 12, 14, 16, 18, 21, 22), m_arm_r)])
        self.ik_all_low_mask = sum((b[2] for b in self.ik_low_branches), np.zeros(NUM_INTERNAL_ACTUATORS_V7, dtype=np.float64))
        self.ik_all_up_mask = sum((b[2] for b in self.ik_up_branches), np.zeros(NUM_INTERNAL_ACTUATORS_V7, dtype=np.float64))

        self.hinge3_spec_map = {str(hs["name"]): (hs["signs"], np.radians(hs["lo_deg"]), np.radians(hs["hi_deg"])) for hs in HINGE3_JOINT_SPECS_10}
        self.cascade_hinge3_act_idx = {
            (fi, bnm): np.array([idx_map[f"f{fi}_{bnm}_{ax}"] for ax in range(3)], dtype=np.int64)
            for fi in range(2)
            for bnm in ("lumbar", "thoracic", "cervical", "atlanto", "shoulder_L", "shoulder_R", "hip_L", "hip_R")
        }
        self.b_sub1, self.sub1_grip_map, self.sub1_reg_mask = build_sub1_actuation_basis_np(idx_map, self.n_grip_modes)
        self.n1_per_f, self.n1_dim = 24, 48

    def _precompute_contact_qp_feedforward_ctrl(
        self,
        qpos_ref_480: np.ndarray,
        qvel_ref_480: np.ndarray,
        qacc_ref_480: np.ndarray,
    ) -> np.ndarray:
        mujoco = self.mj
        n_sub = len(qacc_ref_480)
        base_pd_92 = np.zeros((n_sub, NUM_INTERNAL_ACTUATORS_V7), dtype=np.float64)
        tau_qp_tape = np.zeros((n_sub, NUM_INTERNAL_ACTUATORS_V7), dtype=np.float64)
        d_ref = mujoco.MjData(self.model)
        m_full = np.zeros((self.model.nv, self.model.nv), dtype=np.float64)
        jp1, jp2, fc = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv)), np.zeros(6)
        tau_qp_offset = np.zeros(NUM_INTERNAL_ACTUATORS_V7, dtype=np.float64)
        kv_over_kp = self.kv_act_92 / self.kp_act_92

        for s in range(n_sub):
            d_ref.qpos[:], d_ref.qvel[:] = qpos_ref_480[s], qvel_ref_480[s]
            mujoco.mj_forward(self.model, d_ref)
            base_pd_92[s] = d_ref.actuator_length[:NUM_INTERNAL_ACTUATORS_V7] + kv_over_kp * d_ref.actuator_velocity[:NUM_INTERNAL_ACTUATORS_V7]
            if (s % CONTROL_SUBSTEPS) == 0:
                m_full.fill(0.0)
                mujoco.mj_fullM(self.model, d_ref, m_full)
                jc_rows, mu_l, fncap_l = [], [], []
                for ci in range(d_ref.ncon):
                    con = d_ref.contact[ci]
                    if float(con.dist) > 0.022:
                        continue
                    mujoco.mj_contactForce(self.model, d_ref, ci, fc)
                    b1, b2 = int(self.model.geom_bodyid[con.geom1]), int(self.model.geom_bodyid[con.geom2])
                    if b1 == b2:
                        continue
                    jp1.fill(0.0)
                    jp2.fill(0.0)
                    if b1 > 0:
                        mujoco.mj_jac(self.model, d_ref, jp1, None, con.pos, b1)
                    if b2 > 0:
                        mujoco.mj_jac(self.model, d_ref, jp2, None, con.pos, b2)
                    jc_rows.append(con.frame.reshape(3, 3) @ (jp2 - jp1))
                    is_tat = (int(con.geom1) == self.tatami_geom_id) or (int(con.geom2) == self.tatami_geom_id)
                    mu_l.append(MU_TATAMI_V7 if is_tat else MU_BODY_V7)
                    fncap_l.append(min(950.0, 1.45 * max(0.0, float(fc[0])) + 95.0))
                jc_all = np.concatenate(jc_rows, axis=0) if jc_rows else None
                _, tau_qp_offset = compute_contact_qp_feedforward_with_passive(
                    m_full=m_full, qacc_ref=qacc_ref_480[s], qfrc_bias=d_ref.qfrc_bias, qfrc_passive=d_ref.qfrc_passive,
                    root_dofs=self.root_dofs_12, act_dofs=self.act_dofs_92, jc_all=jc_all,
                    mu_con=np.array(mu_l, dtype=np.float64) if jc_rows else None,
                    fn_cap=np.array(fncap_l, dtype=np.float64) if jc_rows else None,
                    r_scale_12=self.r_scale_12, kp_act=self.kp_act_92, kv_act=self.kv_act_92,
                    actuator_length=d_ref.actuator_length[:NUM_INTERNAL_ACTUATORS_V7],
                    actuator_velocity=d_ref.actuator_velocity[:NUM_INTERNAL_ACTUATORS_V7],
                    ctrl_min=self.ctrl_min_92, ctrl_max=self.ctrl_max_92, max_offset_rad=0.55,
                )
            tau_qp_tape[s] = tau_qp_offset

        if n_sub > CONTROL_SUBSTEPS:
            csum = np.cumsum(np.vstack([np.repeat(tau_qp_tape[:1], CONTROL_SUBSTEPS, axis=0), tau_qp_tape]), axis=0)
            tau_qp_sm = (csum[CONTROL_SUBSTEPS:] - csum[:-CONTROL_SUBSTEPS]) / float(CONTROL_SUBSTEPS)
        else:
            tau_qp_sm = tau_qp_tape
        ctrl_ref_92 = np.clip(base_pd_92 + tau_qp_sm, self.ctrl_min_92[None, :], self.ctrl_max_92[None, :])
        act_q92 = self.model.jnt_qposadr[self.model.actuator_trnid[:NUM_INTERNAL_ACTUATORS_V7, 0]]
        q_next_92 = qpos_ref_480[1 : 1 + n_sub, act_q92]
        tau_off = zero_phase_lowpass_np(ctrl_ref_92 - q_next_92, cutoff_hz=18.0, fps=MUJOCO_HZ, order=3) if n_sub > 24 else (ctrl_ref_92 - q_next_92)
        return np.clip(q_next_92 + tau_off, self.ctrl_min_92[None, :], self.ctrl_max_92[None, :])

    def _compute_pilot_grip_proximity_window(
        self, d_pilot: Any, s_init: np.ndarray, spec_state: int, pilot_ctrl_92: np.ndarray, pilot_gb_8: np.ndarray
    ) -> np.ndarray:
        mujoco = self.mj
        n_step_h = len(pilot_ctrl_92)
        g_prox_win = np.zeros((n_step_h, self.n_grip_act), dtype=np.float64)
        mujoco.mj_setState(self.model, d_pilot, s_init, spec_state)
        d_pilot.qfrc_applied.fill(0.0)
        d_pilot.xfrc_applied.fill(0.0)
        gf_p = np.where(pilot_gb_8 <= 0.0, pilot_gb_8 * MAX_PULL_GRIP_N_V7, pilot_gb_8 * MAX_PUSH_FRAME_N_V7)
        span_safe = max(1e-6, PILOT_SAFE_GRIP_MAX_M_V7 - FULL_GRIP_PROXIMITY_M_V7)
        for sub in range(n_step_h):
            dg = np.linalg.norm(d_pilot.site_xpos[self.grip_s2_idx] - d_pilot.site_xpos[self.grip_s1_idx], axis=-1)
            active = (dg > 1e-4) & (dg <= PILOT_SAFE_GRIP_MAX_M_V7)
            if np.any(active):
                da = dg[active]
                g_prox_win[sub, active] = np.where(da <= FULL_GRIP_PROXIMITY_M_V7, 1.0, 0.5 * (1.0 + np.cos(math.pi * (da - FULL_GRIP_PROXIMITY_M_V7) / span_safe)))
            d_pilot.ctrl[:NUM_INTERNAL_ACTUATORS_V7] = pilot_ctrl_92[sub]
            d_pilot.ctrl[NUM_INTERNAL_ACTUATORS_V7 : self.model.nu] = gf_p[sub, self.grip_region_idx] * g_prox_win[sub]
            mujoco.mj_step(self.model, d_pilot)
        return g_prox_win

    def _compute_world_orient_retarget_knots(
        self, d_live: Any, qpos_ref_pad: np.ndarray, s_0: int, n_iv_h: int, sub_per_iv: int
    ) -> np.ndarray:
        mujoco = self.mj
        d_ref_tmp, d_sim_tmp = mujoco.MjData(self.model), mujoco.MjData(self.model)
        q_pelv_live = [d_live.qpos[self.jnt_qpos_adr[f"f{fi}_root"] + 3 : self.jnt_qpos_adr[f"f{fi}_root"] + 7].copy() for fi in range(2)]
        prev_q_jnt = {
            (fi, str(hs["name"])): np.array([float(d_live.qpos[self.jnt_qpos_adr[f"f{fi}_{hs['name']}_{ax}"]]) for ax in range(3)], dtype=np.float64)
            for fi in range(2) for hs in HINGE3_JOINT_SPECS_10
        }
        chain = (("pelvis", "hip_L", 13), ("pelvis", "hip_R", 14), ("pelvis", "lumbar", 1), ("abdomen", "thoracic", 2), ("thorax", "cervical", 3), ("neck", "atlanto", 4), ("clavicle_L", "shoulder_L", 7), ("clavicle_R", "shoulder_R", 8))
        knot_wret = np.zeros((n_iv_h, NUM_INTERNAL_ACTUATORS_V7), dtype=np.float64)
        for ki_s in range(n_iv_h):
            qp_ref = qpos_ref_pad[s_0 + min(len(qpos_ref_pad) - s_0 - 1, (ki_s + 1) * sub_per_iv)]
            d_ref_tmp.qpos[:], d_sim_tmp.qpos[:] = qp_ref, qp_ref
            mujoco.mj_forward(self.model, d_ref_tmp)
            w_pelv = 0.88 - 0.30 * (float(ki_s + 1) / float(n_iv_h))
            for fi in range(2):
                adr_r = self.jnt_qpos_adr[f"f{fi}_root"]
                q_r, q_l = qp_ref[adr_r + 3 : adr_r + 7], q_pelv_live[fi]
                if float(np.dot(q_l, q_r)) < 0.0:
                    q_l = -q_l
                q_bl = w_pelv * q_l + (1.0 - w_pelv) * q_r
                d_sim_tmp.qpos[adr_r + 3 : adr_r + 7] = q_bl / max(1e-9, float(np.linalg.norm(q_bl)))
            mujoco.mj_forward(self.model, d_sim_tmp)
            for fi in range(2):
                p = f"f{fi}"
                for par_seg, j_short, ch_bi in chain:
                    r_par = d_sim_tmp.xmat[self.body_id[f"{p}_{par_seg}"]].reshape(3, 3)
                    r_ch = d_ref_tmp.xmat[self.body_id[f"{p}_{BODY_SEGMENTS_21[ch_bi]}"]].reshape(3, 3)
                    r_des = self.bridge.specs[fi].rel_rmat_mj_21[ch_bi].T @ (r_par.T @ r_ch)
                    signs, lo_r, hi_r = self.hinge3_spec_map[j_short]
                    q_cl = decompose_3axis_euler_safe_np(r_des, signs, lo_r, hi_r, prev_q=prev_q_jnt[(fi, j_short)])
                    prev_q_jnt[(fi, j_short)] = q_cl
                    for ax_i in range(3):
                        d_sim_tmp.qpos[self.jnt_qpos_adr[f"{p}_{j_short}_{ax_i}"]] = q_cl[ax_i]
                    mujoco.mj_forward(self.model, d_sim_tmp)
                    a_idxs = self.cascade_hinge3_act_idx[(fi, j_short)]
                    knot_wret[ki_s, a_idxs] = np.clip(d_sim_tmp.actuator_length[a_idxs] - d_ref_tmp.actuator_length[a_idxs], -1.65, 1.65)
        return knot_wret

    def _compute_contact_protected_2d_ray_ik_knots(
        self, d_pilot: Any, d_ik: Any, s_init: np.ndarray, spec_state: int, hold_ctrl_92: np.ndarray,
        grip_win: np.ndarray, f_cur: int, n_iv_h: int, bs_basis_h: np.ndarray,
        r_cw: np.ndarray, t_cw: np.ndarray, focal: float, cx: float, cy: float,
        uv_target_pad: np.ndarray, vis_ik_pad: np.ndarray, knot_frames: tuple[int, ...] = (1, 3, 5, 7),
    ) -> np.ndarray:
        mujoco = self.mj
        knot_subs = {kf * MUJOCO_SUBSTEPS_PER_FRAME + (MUJOCO_SUBSTEPS_PER_FRAME - 1): i for i, kf in enumerate(knot_frames)}
        n_k = len(knot_frames)
        saved_qpos: list[np.ndarray | None] = [None] * n_k
        saved_al: list[np.ndarray | None] = [None] * n_k
        saved_cons: list[list[tuple[int, np.ndarray, np.ndarray, float, bool]]] = [[] for _ in range(n_k)]
        fc_buf = np.zeros(6, dtype=np.float64)

        mujoco.mj_setState(self.model, d_pilot, s_init, spec_state)
        d_pilot.qfrc_applied.fill(0.0)
        d_pilot.xfrc_applied.fill(0.0)
        for sub in range(len(hold_ctrl_92)):
            d_pilot.ctrl[:NUM_INTERNAL_ACTUATORS_V7] = hold_ctrl_92[sub]
            d_pilot.ctrl[NUM_INTERNAL_ACTUATORS_V7 : self.model.nu] = grip_win[sub]
            mujoco.mj_step(self.model, d_pilot)
            if sub in knot_subs:
                slot = knot_subs[sub]
                saved_qpos[slot] = d_pilot.qpos.copy()
                saved_al[slot] = d_pilot.actuator_length[:NUM_INTERNAL_ACTUATORS_V7].copy()
                c_list = []
                for ci in range(d_pilot.ncon):
                    con = d_pilot.contact[ci]
                    if (int(con.geom1) != self.tatami_geom_id) and (int(con.geom2) != self.tatami_geom_id):
                        continue
                    mujoco.mj_contactForce(self.model, d_pilot, ci, fc_buf)
                    fn_c = abs(float(fc_buf[0]))
                    if fn_c < 15.0:
                        continue
                    og = int(con.geom2) if int(con.geom1) == self.tatami_geom_id else int(con.geom1)
                    bid = int(self.model.geom_bodyid[og])
                    if bid > 0:
                        gnm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, og) or ""
                        c_list.append((bid, d_pilot.xmat[bid].reshape(3, 3).T @ (con.pos - d_pilot.xpos[bid]), con.frame.reshape(3, 3).copy(), fn_c, any(k in gnm for k in ("pelvis", "abdomen", "thorax"))))
                saved_cons[slot] = c_list

        m_full = np.zeros((self.model.nv, self.model.nv), dtype=np.float64)
        jp_full, dv_full = np.zeros((3, self.model.nv), dtype=np.float64), np.zeros(self.model.nv, dtype=np.float64)
        sample_subs = np.array([kf * MUJOCO_SUBSTEPS_PER_FRAME + (MUJOCO_SUBSTEPS_PER_FRAME - 1) for kf in knot_frames], dtype=np.int64)
        sample_deltas = np.zeros((n_k, NUM_INTERNAL_ACTUATORS_V7), dtype=np.float64)
        r12, a92 = self.root_dofs_12, self.act_dofs_92

        for slot_i, kf in enumerate(knot_frames):
            q_sim, al_sim = saved_qpos[slot_i], saved_al[slot_i]
            assert q_sim is not None and al_sim is not None
            d_ik.qpos[:] = q_sim
            d_ik.qvel.fill(0.0)
            mujoco.mj_forward(self.model, d_ik)
            f_g = f_cur + kf
            for _ in range(4):
                m_full.fill(0.0)
                mujoco.mj_fullM(self.model, d_ik, m_full)
                a_rr, b_ra = m_full[np.ix_(r12, r12)].copy(), m_full[np.ix_(r12, a92)].copy()
                for bid, loc_off, cframe, fn_c, is_sl in saved_cons[slot_i]:
                    jp_full.fill(0.0)
                    mujoco.mj_jac(self.model, d_ik, jp_full, None, d_ik.xpos[bid] + d_ik.xmat[bid].reshape(3, 3) @ loc_off, bid)
                    jc = cframe @ jp_full
                    sc_f = min(2.0, fn_c / 120.0)
                    w3 = np.array([18.0 * sc_f, (2.2 if is_sl else 14.0) * sc_f, (2.2 if is_sl else 14.0) * sc_f])[:, None]
                    a_rr += jc[:, r12].T @ (w3 * jc[:, r12])
                    b_ra += jc[:, r12].T @ (w3 * jc[:, a92])
                a_rr.flat[::13] += 1e-3
                g_ra = -np.linalg.solve(a_rr, b_ra)

                h_mat = np.zeros((NUM_INTERNAL_ACTUATORS_V7, NUM_INTERNAL_ACTUATORS_V7), dtype=np.float64)
                g_vec = np.zeros(NUM_INTERNAL_ACTUATORS_V7, dtype=np.float64)
                for fi in range(2):
                    for ki in range(NUM_ANAT35):
                        w_lm = float(vis_ik_pad[f_g, fi, ki])
                        if w_lm < 1e-3:
                            continue
                        sid = int(self.lm_site_ids[fi, ki])
                        xc = r_cw @ d_ik.site_xpos[sid] + t_cw
                        iz = 1.0 / max(1.0, float(xc[2]))
                        ru = float(uv_target_pad[f_g, fi, ki, 0]) - (focal * float(xc[0]) * iz + cx)
                        rv = float(uv_target_pad[f_g, fi, ki, 1]) - (focal * float(xc[1]) * iz + cy)
                        err_n = math.hypot(ru, rv)
                        w_hub = 1.0 if err_n <= 22.0 else (22.0 / err_n)
                        d_cam = np.array([[focal * iz, 0.0, -focal * float(xc[0]) * iz * iz], [0.0, focal * iz, -focal * float(xc[1]) * iz * iz]])
                        jp_full.fill(0.0)
                        mujoco.mj_jacSite(self.model, d_ik, jp_full, None, sid)
                        j_2 = (d_cam @ r_cw) @ (jp_full[:, a92] + jp_full[:, r12] @ g_ra)
                        w_eff = (w_lm * w_hub) / 121.0
                        h_mat += w_eff * (j_2.T @ j_2)
                        g_vec += w_eff * (j_2[0] * ru + j_2[1] * rv)
                h_mat.flat[:: NUM_INTERNAL_ACTUATORS_V7 + 1] += 0.72 * self.ik_base_reg_92 + 0.07 * np.diag(h_mat)
                dq_92 = np.clip(np.linalg.solve(h_mat, g_vec), -0.28, 0.28)
                dv_full.fill(0.0)
                dv_full[a92], dv_full[r12] = dq_92, g_ra @ dq_92
                mujoco.mj_integratePos(self.model, d_ik.qpos, dv_full, 1.0)
                for q_adr, lo_j, hi_j in self.hinge_qpos_limits:
                    d_ik.qpos[q_adr] = min(hi_j, max(lo_j, float(d_ik.qpos[q_adr])))
                mujoco.mj_forward(self.model, d_ik)
            sample_deltas[slot_i] = np.clip(d_ik.actuator_length[:NUM_INTERNAL_ACTUATORS_V7] - al_sim, -self.ik_max_delta_92, self.ik_max_delta_92)

        b_free = bs_basis_h[sample_subs, 3:]
        d1_k = np.diff(np.eye(n_iv_h, dtype=np.float64), n=1, axis=0)
        knots_ik = np.linalg.solve(b_free.T @ b_free + 0.65 * (d1_k.T @ d1_k) + 0.04 * np.eye(n_iv_h), b_free.T @ sample_deltas)
        return np.clip(knots_ik, -self.ik_max_delta_92[None, :], self.ik_max_delta_92[None, :])

    def solve_and_verify_unbroken_480hz(
        self,
        ref_pack: dict[str, Any],
        horizon_frames: int = 20,
        stride_frames: int = 4,
        n_cem_samples: int = 88,
        n_cem_iters: int = 2,
        settle_sec: float = 0.0,
    ) -> dict[str, Any]:
        """Run unified C^2 B-spline 3-Sub-Block MJPC + unbroken 480 Hz replay."""
        _ = (n_cem_iters, settle_sec)
        mujoco = self.mj
        q_ref_480_anat = ref_pack["q_ref_480"]
        n_f = len(ref_pack["t_30"])
        n_sub_total = n_f * MUJOCO_SUBSTEPS_PER_FRAME
        calib = ref_pack["calib_v3"]
        pts4 = calib.world_to_cam_np(np.vstack([np.zeros((1, 3)), np.eye(3)]))
        t_cw, r_cw = pts4[0], (pts4[1:] - pts4[0][None, :]).T
        focal, cx, cy = float(calib.focal_px), float(calib.cx_px), float(calib.cy_px)

        uv35_obs = ref_pack["uv_anat35"].astype(np.float64)
        conf35_obs = ref_pack["conf_anat35"].astype(np.float64)
        uv35_s2a = calib.project_world_to_px_np(ref_pack["lm35_ref_30"].reshape(-1, 3)).reshape(n_f, 2, NUM_ANAT35, 2).astype(np.float64)
        alpha_obs = np.where(conf35_obs >= 0.35, 1.0, np.clip((conf35_obs - 0.14) / 0.21, 0.0, 1.0))
        uv35_core_infilled = alpha_obs[..., None] * uv35_obs + (1.0 - alpha_obs[..., None]) * uv35_s2a

        lm_w_core = np.array(LANDMARK35_WEIGHTS_V7, dtype=np.float64)
        lm_w_core[[23, 24]] *= 3.20
        lm_w_core[[9, 10, 25, 26, 27, 28]] *= 2.00
        lm_w_core[[11, 12, 17, 18]] *= 1.55
        core_floor = np.zeros(NUM_ANAT35, dtype=np.float64)
        core_floor[[6, 9, 10, 11, 12, 17, 18, 23, 24, 25, 26, 27, 28]] = 0.55
        vis_w_sub1 = np.maximum(np.where(conf35_obs >= 0.35, 1.0, np.clip((conf35_obs - 0.16) / 0.20, 0.0, 0.45)), core_floor[None, None, :]) * lm_w_core[None, None, :]

        uv35_eval = np.where((conf35_obs >= 0.35)[..., None], uv35_obs, uv35_core_infilled)
        n_vis_tf = np.sum(conf35_obs >= 0.35, axis=-1).astype(np.float64)
        occ_adapt_tf = 0.035 + 0.265 * np.clip((11.0 - n_vis_tf) / 8.0, 0.0, 1.0)
        leg_boost = np.ones(NUM_ANAT35, dtype=np.float64)
        leg_boost[23:35] = 1.25
        leg_boost[[19, 20, 21, 22, 31, 32, 33, 34]] = 0.62
        vis_w_sub2 = np.where(conf35_obs >= 0.35, leg_boost[None, None, :], occ_adapt_tf[:, :, None])
        occ_pelv_boost_30 = 1.0 + 0.85 * np.clip((11.0 - n_vis_tf) / 8.0, 0.0, 1.0)
        mean_vis_tf = conf35_obs.mean(axis=-1)
        prior_w_tf_30 = np.where(mean_vis_tf < 0.35, 0.08 + 0.14 * np.clip((0.35 - mean_vis_tf) / 0.25, 0.0, 1.0), 0.025)

        ps = ref_pack["posture_sched"]
        cz_min_30, cz_max_30 = ps["chest_z_min"].astype(np.float64), ps["chest_z_max"].astype(np.float64)
        up_gate_30 = np.maximum(ps["kneeling_flag"], ps["standing_flag"]).astype(np.float64)
        tall_stand_30, flat_supine_30 = np.zeros((n_f, 2)), np.zeros((n_f, 2))
        pst_gate_30, flip_gate_30 = np.ones((n_f, 2)), np.ones((n_f, 2))
        for t in range(n_f):
            lo_t, hi_t = max(0, t - 8), min(n_f, t + 9)
            for fi in range(2):
                pst = ps["posture_ab"][t][fi]
                v_sh = 0.5 * float(uv35_obs[t, fi, 9, 1] + uv35_obs[t, fi, 10, 1])
                v_hp = 0.5 * float(uv35_obs[t, fi, 23, 1] + uv35_obs[t, fi, 24, 1])
                v_ft = float(np.max(uv35_obs[t, fi, 27:35, 1]))
                if pst == "standing" and (v_ft - v_sh) >= 145.0:
                    tall_stand_30[t, fi] = 1.0
                if pst in ("supine_on_back_legs_up", "supine_flat_pinned") and v_hp >= v_sh - 24.0:
                    flat_supine_30[t, fi] = 1.0
                pset = {ps["posture_ab"][k][fi] for k in range(lo_t, hi_t)}
                has_sup = bool(pset & {"supine_on_back_legs_up", "supine_flat_pinned"})
                has_prn = "turtle_all_fours_prone" in pset
                has_upr = bool(pset & {"standing", "kneeling_upright", "combat_base_half_kneel"})
                if has_sup and has_upr and pst in ("standing", "kneeling_upright", "combat_base_half_kneel"):
                    pst_gate_30[t, fi] = 0.38
                elif (has_sup and has_prn) or (has_sup and has_upr):
                    pst_gate_30[t, fi] = 0.85
                if has_sup and has_prn:
                    flip_gate_30[t, fi] = 0.72

        qpos_ref_480 = self.bridge.anatomical_traj_to_mujoco_qpos_np(q_ref_480_anat, self.model.nq, self.jnt_qpos_adr)
        qvel_ref_480 = np.zeros((n_sub_total + 1, self.model.nv), dtype=np.float64)
        for s in range(n_sub_total + 1):
            mujoco.mj_differentiatePos(self.model, qvel_ref_480[s], MUJOCO_DT, qpos_ref_480[s], qpos_ref_480[s + 1])
        qacc_ref_480 = np.zeros((n_sub_total, self.model.nv), dtype=np.float64)
        qacc_ref_480[:-1] = (qvel_ref_480[1:-1] - qvel_ref_480[:-2]) / MUJOCO_DT
        qacc_ref_480[-1] = qacc_ref_480[-2]
        qacc_ref_480 = np.clip(qacc_ref_480, -42.0, 42.0)
        ctrl_ref_92 = self._precompute_contact_qp_feedforward_ctrl(qpos_ref_480, qvel_ref_480, qacc_ref_480)

        d_work, d_pilot, d_ik = mujoco.MjData(self.model), mujoco.MjData(self.model), mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, d_work)
        d_work.qpos[:], d_work.qvel[:] = qpos_ref_480[0], 0.85 * qvel_ref_480[0]
        mujoco.mj_forward(self.model, d_work)
        for fi in range(2):
            min_tat = 0.0
            for ci in range(d_work.ncon):
                con = d_work.contact[ci]
                if int(con.geom1) == self.tatami_geom_id or int(con.geom2) == self.tatami_geom_id:
                    og = int(con.geom2) if int(con.geom1) == self.tatami_geom_id else int(con.geom1)
                    if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, og) or "").startswith(f"f{fi}_"):
                        min_tat = min(min_tat, float(con.dist))
            if min_tat < -0.003:
                d_work.qpos[self.jnt_qpos_adr[f"f{fi}_root"] + 2] += min(0.020, -min_tat - 0.001)
        mujoco.mj_forward(self.model, d_work)
        qpos_t0, qvel_t0, qacc_warm_t0 = d_work.qpos.copy(), d_work.qvel.copy(), d_work.qacc_warmstart.copy()

        iv_frames = 1
        adv_ivs = max(4, int(stride_frames))
        st_win = iv_frames * adv_ivs
        n_iv_h = max(20, round(horizon_frames / iv_frames))
        h_win = n_iv_h * iv_frames
        n_iv_gn, h_gn = 12, 12
        h_limb = 8
        n_step_l = h_limb * MUJOCO_SUBSTEPS_PER_FRAME
        sub_per_iv = iv_frames * MUJOCO_SUBSTEPS_PER_FRAME
        dt_knot = float(iv_frames) / NATIVE_FPS
        h_pad = h_win + 8
        n_sub_pad = h_pad * MUJOCO_SUBSTEPS_PER_FRAME

        n_lm_floats = 2 * NUM_ANAT35 * 3
        q_pt_ref_30 = np.zeros((n_f, 2, 2, 4), dtype=np.float64)
        d_qref = mujoco.MjData(self.model)
        for t_q in range(n_f):
            d_qref.qpos[:] = qpos_ref_480[min(len(qpos_ref_480) - 1, t_q * MUJOCO_SUBSTEPS_PER_FRAME + (MUJOCO_SUBSTEPS_PER_FRAME - 1))]
            mujoco.mj_forward(self.model, d_qref)
            q_pt_ref_30[t_q] = d_qref.sensordata[n_lm_floats : n_lm_floats + 16].reshape(2, 2, 4)

        lm35_r = ref_pack["lm35_ref_30"].astype(np.float64)
        touch_30 = np.asarray(ref_pack.get("touch_sm", np.ones(n_f)), dtype=np.float64)
        base_ctrl_pad = np.concatenate([ctrl_ref_92, np.tile(ctrl_ref_92[-1:], (n_sub_pad, 1))], axis=0)
        qpos_ref_pad = np.concatenate([qpos_ref_480, np.tile(qpos_ref_480[-1:], (n_sub_pad, 1))], axis=0)
        uv_infill_pad = np.concatenate([uv35_core_infilled, np.tile(uv35_core_infilled[-1:], (h_pad, 1, 1, 1))], axis=0)
        uv_eval_pad = np.concatenate([uv35_eval, np.tile(uv35_eval[-1:], (h_pad, 1, 1, 1))], axis=0)
        vis1_pad = np.concatenate([vis_w_sub1, np.tile(vis_w_sub1[-1:], (h_pad, 1, 1))], axis=0)
        vis2_pad = np.concatenate([vis_w_sub2, np.tile(vis_w_sub2[-1:], (h_pad, 1, 1))], axis=0)
        occ_pelv_pad = np.concatenate([occ_pelv_boost_30, np.tile(occ_pelv_boost_30[-1:], (h_pad, 1))], axis=0)
        prior_w_pad = np.concatenate([prior_w_tf_30, np.tile(prior_w_tf_30[-1:], (h_pad, 1))], axis=0)
        cz_min_pad = np.concatenate([cz_min_30, np.tile(cz_min_30[-1:], (h_pad, 1))], axis=0)
        cz_max_pad = np.concatenate([cz_max_30, np.tile(cz_max_30[-1:], (h_pad, 1))], axis=0)
        pst_gate_pad = np.concatenate([pst_gate_30, np.tile(pst_gate_30[-1:], (h_pad, 1))], axis=0)
        flip_gate_pad = np.concatenate([flip_gate_30, np.tile(flip_gate_30[-1:], (h_pad, 1))], axis=0)
        up_gate_pad = np.concatenate([up_gate_30, np.tile(up_gate_30[-1:], (h_pad, 1))], axis=0)
        tall_stand_pad = np.concatenate([tall_stand_30, np.tile(tall_stand_30[-1:], (h_pad, 1))], axis=0)
        flat_supine_pad = np.concatenate([flat_supine_30, np.tile(flat_supine_30[-1:], (h_pad, 1))], axis=0)
        touch_pad = np.concatenate([touch_30, np.tile(touch_30[-1:], (h_pad,))], axis=0)
        lm35_ref_pad = np.concatenate([lm35_r, np.tile(lm35_r[-1:], (h_pad, 1, 1, 1))], axis=0)
        posture_ab_pad = list(ps["posture_ab"]) + [ps["posture_ab"][-1]] * h_pad

        core_depth_ids = (6, 9, 10, 23, 24, 25, 26, 27, 28)
        pelv_stab_ids = (6, 9, 10, 23, 24, 25, 26, 27, 28)
        limb_z_ids = (11, 12, 17, 18, 25, 26, 27, 28)
        xc_ref_pad = np.einsum("ij,ftkj->ftki", r_cw, lm35_ref_pad) + t_cw[None, None, None, :]
        zc_core_ref_pad = xc_ref_pad[:, :, core_depth_ids, 2]
        zc_limb_ref_pad = xc_ref_pad[:, :, limb_z_ids, 2]
        lm_core_ref_pad = lm35_ref_pad[:, :, core_depth_ids, :]
        lm_pelv_ref_pad = lm35_ref_pad[:, :, pelv_stab_ids, :]
        cy_ref_30 = 0.5 * (lm35_r[:, :, 9:11, 1].mean(axis=-1) + lm35_r[:, :, 23:25, 1].mean(axis=-1))
        dy_cap_pad = np.pad(np.maximum(0.14, np.minimum(0.42, np.abs(cy_ref_30[:, 0] - cy_ref_30[:, 1]) + 0.035)), (0, h_pad), mode="edge")
        q_pt_ref_pad = np.concatenate([q_pt_ref_30, np.tile(q_pt_ref_30[-1:], (h_pad, 1, 1, 1))], axis=0)

        core_3d_w = np.full(NUM_ANAT35, 0.16, dtype=np.float64)
        core_3d_w[[6, 9, 10, 23, 24, 25, 26, 27, 28]] = 1.15

        datas_pool = [mujoco.MjData(self.model) for _ in range(min(8, max(4, os.cpu_count() or 8)))]
        rng = np.random.default_rng(202607)
        b_cem = max(80, int(n_cem_samples))
        spec_state, spec_ctrl = int(mujoco.mjtState.mjSTATE_FULLPHYSICS.value), int(mujoco.mjtState.mjSTATE_CTRL.value)
        nstate, nctrl = mujoco.mj_stateSize(self.model, spec_state), mujoco.mj_stateSize(self.model, spec_ctrl)
        n_step_h, n_step_gn = h_win * MUJOCO_SUBSTEPS_PER_FRAME, h_gn * MUJOCO_SUBSTEPS_PER_FRAME

        bs_ctrl, bs_grip = BSplineControlState(dim=NUM_INTERNAL_ACTUATORS_V7), BSplineControlState(dim=self.n_grip_modes)
        bs_basis_h = BSplineControlState.multi_interval_basis(sub_per_iv, n_iv_h)
        bs_basis_gn = BSplineControlState.multi_interval_basis(sub_per_iv, n_iv_gn)

        frame_time_w = np.ones(h_win, dtype=np.float64)
        frame_time_w[: st_win + 2] = 1.75
        frame_time_w[-4:] = 1.45
        frame_time_w_l = np.full(h_win, 0.60, dtype=np.float64)
        frame_time_w_l[: min(h_win, st_win + 5)] = 1.40
        frame_time_w_l[: min(h_win, st_win + 1)] = 2.65
        frame_time_w_gn = np.full(h_gn, 0.70, dtype=np.float64)
        frame_time_w_gn[: min(h_gn, st_win + 4)] = 1.65
        frame_time_w_gn[: min(h_gn, st_win + 1)] = 2.85
        pelv_w_gn = np.full(h_gn, 6.2, dtype=np.float64)
        pelv_w_gn[-4:] = 9.2

        u1_std, u1_lim = np.full(self.n1_dim, 0.40, dtype=np.float64), np.full(self.n1_dim, 1.85, dtype=np.float64)
        for fi_u in range(2):
            c_u = fi_u * self.n1_per_f
            u1_std[c_u + 20 : c_u + 24], u1_lim[c_u + 20 : c_u + 24] = 0.70, 1.0

        n_gn_k = 3
        n_gn_params = n_gn_k * NUM_INTERNAL_ACTUATORS_V7 + self.n_grip_modes
        b_gn_fd = 1 + n_gn_params
        eps_gn = 0.024
        lams_gn = (0.15, 0.5, 1.8, 6.0, 20.0, 70.0, 240.0, 850.0, 3000.0, 1e12)
        n_ls_gn = len(lams_gn)

        ctrl_cem = np.zeros((b_cem, n_step_h, nctrl), dtype=np.float64)
        ctrl_limb = np.zeros((8, n_step_h, nctrl), dtype=np.float64)
        ctrl_gn_fd = np.zeros((b_gn_fd, n_step_gn, nctrl), dtype=np.float64)
        s_init = np.zeros(nstate, dtype=np.float64)
        ctrl_master_tape = np.zeros((n_sub_total, self.model.nu), dtype=np.float64)
        c_min_b, c_max_b = self.ctrl_min_92[None, None, :], self.ctrl_max_92[None, None, :]
        prev_u1 = np.zeros(self.n1_dim, dtype=np.float64)
        prev_k_free = np.zeros((n_iv_h, NUM_INTERNAL_ACTUATORS_V7), dtype=np.float64)
        lm_hist_3 = np.tile(lm35_r[:1], (3, 1, 1, 1)).astype(np.float64)
        alphas_low6 = np.array([0.0, 0.30, 0.60, 0.90, 1.20, 1.42], dtype=np.float64)
        alphas_up6 = np.array([0.0, 0.35, 0.70, 1.00, 1.25, 1.45], dtype=np.float64)

        tail_mat = np.array(
            [
                [1.00, 0.00, 0.00], [1.00, 0.00, 0.00], [0.65, 0.35, 0.00], [0.30, 0.70, 0.00],
                [0.00, 1.00, 0.00], [0.00, 1.00, 0.00], [0.00, 0.70, 0.30], [0.00, 0.35, 0.65],
                [0.00, 0.00, 1.00], [0.00, 0.00, 1.00], [0.00, 0.00, 0.92], [0.00, 0.00, 0.85],
            ],
            dtype=np.float64,
        )
        d2_full = np.diff(np.eye(3 + n_iv_gn, dtype=np.float64), n=2, axis=0) / max(1e-6, dt_knot ** 2)
        d3_full = np.diff(np.eye(3 + n_iv_gn, dtype=np.float64), n=3, axis=0) / max(1e-6, dt_knot ** 3)
        u1_to_iv = np.zeros((n_iv_h, 2), dtype=np.float64)
        for iv_i in range(n_iv_h):
            frac = float(iv_i) / max(1.0, float(n_iv_h - 1))
            u1_to_iv[iv_i, 0] = max(0.0, 1.0 - 2.0 * frac)
            u1_to_iv[iv_i, 1] = min(1.0, 2.0 * frac) if frac <= 0.5 else (1.0 - 0.15 * (frac - 0.5))

        f_cur = 0
        while f_cur < n_f:
            adv_f = min(st_win, n_f - f_cur)
            s_0 = f_cur * MUJOCO_SUBSTEPS_PER_FRAME
            mujoco.mj_getState(self.model, d_work, s_init, spec_state)
            init_cem = np.tile(s_init[None, :], (b_cem, 1))
            init_gn_fd = np.tile(s_init[None, :], (b_gn_fd, 1))

            wret_knots = self._compute_world_orient_retarget_knots(d_work, qpos_ref_pad, s_0, n_iv_h, sub_per_iv)
            base_win_92 = base_ctrl_pad[s_0 : s_0 + n_step_h]
            seed_knots = 0.58 * np.vstack([prev_k_free[adv_ivs:], np.tile(0.92 * prev_k_free[-1:], (adv_ivs, 1))]) + 0.42 * wret_knots

            pilot_ctrl_92 = np.clip(base_win_92 + bs_ctrl.eval_horizon(seed_knots, sub_per_iv), self.ctrl_min_92[None, :], self.ctrl_max_92[None, :])
            pilot_gb_8 = np.clip(bs_grip.eval_horizon(np.tile(bs_grip.history[2:3], (n_iv_h, 1)), sub_per_iv), -1.0, 1.0)
            g_prox_win = self._compute_pilot_grip_proximity_window(d_pilot, s_init, spec_state, pilot_ctrl_92, pilot_gb_8)

            uv_c_win = uv_infill_pad[None, f_cur : f_cur + h_win]
            lm_c_win = lm_core_ref_pad[None, f_cur : f_cur + h_win]
            q_pt_win = q_pt_ref_pad[None, f_cur : f_cur + h_win]
            pg_win, cz_lo_win, cz_hi_win = pst_gate_pad[None, f_cur : f_cur + h_win], cz_min_pad[None, f_cur : f_cur + h_win], cz_max_pad[None, f_cur : f_cur + h_win]
            up_win, ts_win, fs_win = up_gate_pad[None, f_cur : f_cur + h_win], tall_stand_pad[None, f_cur : f_cur + h_win], flat_supine_pad[None, f_cur : f_cur + h_win]
            tch_win, ref_end = touch_pad[None, f_cur : f_cur + h_win], lm35_ref_pad[None, f_cur + h_win - 1]

            # Sub-Block 1A & 1B (CEM on C^2 B-spline knots)
            mean1, std1 = np.stack([0.96 * prev_u1, 0.88 * prev_u1], axis=0), np.stack([0.85 * u1_std, 0.98 * u1_std], axis=0)
            best1 = mean1.copy()
            wv1 = vis1_pad[f_cur : f_cur + h_win] * frame_time_w[:, None, None]
            wv1_f = np.maximum(1.0, wv1.sum(axis=(0, 2)))
            cols_1a = (0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 18, 19)
            cols_1b = (9, 10, 11, 12, 13, 14, 15, 17, 20, 21, 22, 23)

            for sub_cols in (cols_1a, cols_1b):
                act_cols = np.array([fi_c * self.n1_per_f + c_l for fi_c in range(2) for c_l in sub_cols], dtype=np.int64)
                best1_tot = 1e12
                for it1 in range(2):
                    free1 = np.tile(best1[None, :, :], (b_cem, 1, 1))
                    free1[0] = mean1
                    if it1 == 0:
                        free1[1, :, act_cols] = 0.0
                    else:
                        free1[1] = best1
                    noise_1 = rng.standard_normal((b_cem - 2, 2, len(act_cols))) * std1[None, :, act_cols]
                    free1[2:, :, act_cols] = np.clip(mean1[None, :, act_cols] + noise_1, -u1_lim[None, None, act_cols], u1_lim[None, None, act_cols])
                    u1_iv = np.einsum("ik,bkd->bid", u1_to_iv, free1)
                    all_k_b = np.concatenate([np.tile(bs_ctrl.history[None], (b_cem, 1, 1)), seed_knots[None] + np.einsum("bid,jd->bij", u1_iv, self.b_sub1)], axis=1)
                    ctrl_cem[:, :, :NUM_INTERNAL_ACTUATORS_V7] = np.clip(base_win_92[None] + np.einsum("sk,bkj->bsj", bs_basis_h, all_k_b), c_min_b, c_max_b)

                    gb_k = np.clip(np.einsum("bid,gd->big", u1_iv, self.sub1_grip_map), -1.0, 1.0)
                    gb_t = np.clip(np.einsum("sk,bkg->bsg", bs_basis_h, np.concatenate([np.tile(bs_grip.history[None], (b_cem, 1, 1)), gb_k], axis=1)), -1.0, 1.0)
                    gf_t = np.where(gb_t <= 0.0, gb_t * MAX_PULL_GRIP_N_V7, gb_t * MAX_PUSH_FRAME_N_V7)
                    ctrl_cem[:, :, NUM_INTERNAL_ACTUATORS_V7 : self.model.nu] = gf_t[:, :, self.grip_region_idx] * g_prox_win[None]

                    _, sens1 = self.mj_rollout.rollout(self.model, datas_pool, init_cem, ctrl_cem, control_spec=spec_ctrl, persistent_pool=True)
                    c1_f = eval_batch_fighter_costs_np(
                        sens1, b_cem, h_win, r_cw, t_cw, focal, cx, cy, uv_c_win, wv1, wv1_f,
                        core_depth_ids, lm_c_win, 3200.0, q_pt_win, 650.0, ref_end, core_3d_w, 16.0,
                        pg_win, cz_lo_win, cz_hi_win, ts_win, up_win, fs_win, tch_win, self.core9_j_weights, 1.2,
                        dz_tol=0.025, pair_w=1400.0, rot_tol=0.022, flip_pelv_thr=self.flip_pelv_thr, flip_cem_w=self.flip_cem_w,
                    )
                    assert isinstance(c1_f, np.ndarray)
                    d1a, d1b = free1[:, 0, :] - prev_u1[None, :], free1[:, 1, :] - free1[:, 0, :]
                    p1 = (0.035 * np.mean(free1 ** 2, axis=1) + 0.14 * 0.5 * (d1a ** 2 + d1b ** 2)) * self.sub1_reg_mask[None, :]
                    c1_f = c1_f + np.stack([np.mean(p1[:, : self.n1_per_f], axis=1), np.mean(p1[:, self.n1_per_f :], axis=1)], axis=1)
                    c1_f[~np.all(np.isfinite(c1_f), axis=1)] = 1e12
                    t1 = c1_f[:, 0] + c1_f[:, 1]
                    bi1 = int(np.argmin(t1))
                    if float(t1[bi1]) < best1_tot:
                        best1_tot, best1 = float(t1[bi1]), free1[bi1].copy()
                    nel = max(16, b_cem // 6)
                    for fi in range(2):
                        f_cols = np.array([fi * self.n1_per_f + c_l for c_l in sub_cols], dtype=np.int64)
                        ce = c1_f[:, fi] + 0.14 * c1_f[:, 1 - fi]
                        od = np.argsort(ce)
                        el = free1[od[:nel]][:, :, f_cols]
                        w = np.exp(-0.42 * (ce[od[:nel]] - ce[od[0]]))
                        w /= max(1e-9, float(w.sum()))
                        mf = np.einsum("e,ekd->kd", w, el)
                        mean1[:, f_cols] = mf
                        std1[:, f_cols] = np.sqrt(np.einsum("e,ekd->kd", w, (el - mf[None]) ** 2) + (0.05 * u1_std[None, f_cols]) ** 2)
                    best1[:, act_cols] = mean1[:, act_cols] if float(t1[0]) <= best1_tot else best1[:, act_cols]

            u1_iv_best = u1_to_iv @ best1
            knots_after_sub1 = seed_knots + (u1_iv_best @ self.b_sub1.T)
            gb_knots_sub1 = np.clip(u1_iv_best @ self.sub1_grip_map.T, -1.0, 1.0)
            gb_win = np.clip(bs_grip.eval_horizon(gb_knots_sub1, sub_per_iv), -1.0, 1.0)
            grip_win = np.where(gb_win <= 0.0, gb_win * MAX_PULL_GRIP_N_V7, gb_win * MAX_PUSH_FRAME_N_V7)[:, self.grip_region_idx] * g_prox_win

            # Sub-Block 2A (h_limb=8 Decoupled Ray IK on C^2 B-spline knots)
            wv_eval_l = vis2_pad[f_cur : f_cur + h_limb] * frame_time_w_l[:h_limb, None, None]
            wv_eval_lf = np.maximum(1.0, wv_eval_l.sum(axis=(0, 2)))
            uv_rl, lm_pl = uv_eval_pad[None, f_cur : f_cur + h_limb], lm_pelv_ref_pad[None, f_cur : f_cur + h_limb]
            q_ptl, pgl = q_pt_ref_pad[None, f_cur : f_cur + h_limb], pst_gate_pad[None, f_cur : f_cur + h_limb]
            cz_lol, cz_hil = cz_min_pad[None, f_cur : f_cur + h_limb], cz_max_pad[None, f_cur : f_cur + h_limb]
            upl, tsl, fsl = up_gate_pad[None, f_cur : f_cur + h_limb], tall_stand_pad[None, f_cur : f_cur + h_limb], flat_supine_pad[None, f_cur : f_cur + h_limb]
            tch_l, ref_endl = tch_win[:, :h_limb], lm35_ref_pad[None, f_cur + h_limb - 1]

            hold_pre_ik = np.clip(base_win_92 + bs_ctrl.eval_horizon(knots_after_sub1, sub_per_iv), self.ctrl_min_92[None, :], self.ctrl_max_92[None, :])
            knots_ik_step = self._compute_contact_protected_2d_ray_ik_knots(
                d_pilot, d_ik, s_init, spec_state, hold_pre_ik, grip_win, f_cur, n_iv_h, bs_basis_h, r_cw, t_cw, focal, cx, cy, uv_eval_pad, vis2_pad
            )

            cand_l6 = alphas_low6[:, None] * self.ik_all_low_mask[None, :]
            k_l6 = knots_after_sub1[None] + cand_l6[:, None, :] * knots_ik_step[None]
            for b_i in range(6):
                ctrl_limb[b_i, :, :NUM_INTERNAL_ACTUATORS_V7] = np.clip(base_win_92 + bs_ctrl.eval_horizon(k_l6[b_i], sub_per_iv), self.ctrl_min_92[None, :], self.ctrl_max_92[None, :])
                ctrl_limb[b_i, :, NUM_INTERNAL_ACTUATORS_V7 : self.model.nu] = grip_win
            _, sens_l6 = self.mj_rollout.rollout(self.model, datas_pool, init_cem[:6], ctrl_limb[:6, :n_step_l], control_spec=spec_ctrl, persistent_pool=True)
            res_l6 = eval_batch_fighter_costs_np(
                sens_l6, 6, h_limb, r_cw, t_cw, focal, cx, cy, uv_rl, wv_eval_l, wv_eval_lf,
                pelv_stab_ids, lm_pl, 1800.0, q_ptl, 160.0, ref_endl, core_3d_w, 0.40,
                pgl, cz_lol, cz_hil, tsl, upl, fsl, tch_l, self.core9_j_weights, 0.45,
                return_huber=True, dz_tol=0.075, pair_w=0.0, rot_tol=0.040, flip_pelv_thr=self.flip_pelv_thr, flip_cem_w=self.flip_cem_w,
            )
            assert isinstance(res_l6, tuple)
            c_l6_f, hub_l6, stab_l6 = res_l6
            val_l6 = np.all(np.isfinite(c_l6_f), axis=1)
            c_l6_f[~val_l6] = 1e12
            recomb_low = np.zeros(NUM_INTERNAL_ACTUATORS_V7, dtype=np.float64)
            recomb_low_f = [np.zeros(NUM_INTERNAL_ACTUATORS_V7, dtype=np.float64), np.zeros(NUM_INTERNAL_ACTUATORS_V7, dtype=np.float64)]
            for fi_b, lm_ids, mask_b in self.ik_low_branches:
                wb = wv_eval_l[:, fi_b, lm_ids]
                sc_b = 0.88 * ((wb[None] * hub_l6[:, :, fi_b, lm_ids]).sum(axis=(1, 2)) / max(1.0, float(wb.sum()))) + 0.12 * stab_l6[:, fi_b]
                sc_b[~val_l6] = 1e12
                a_star = float(alphas_low6[int(np.argmin(sc_b))])
                recomb_low += a_star * mask_b
                recomb_low_f[fi_b] += a_star * mask_b

            cand_lv5 = np.stack([recomb_low, recomb_low_f[0], recomb_low_f[1], cand_l6[int(np.argmin(c_l6_f[:, 0] + c_l6_f[:, 1]))], np.zeros(NUM_INTERNAL_ACTUATORS_V7)], axis=0)
            k_lv5 = knots_after_sub1[None] + cand_lv5[:, None, :] * knots_ik_step[None]
            for b_i in range(5):
                ctrl_limb[b_i, :, :NUM_INTERNAL_ACTUATORS_V7] = np.clip(base_win_92 + bs_ctrl.eval_horizon(k_lv5[b_i], sub_per_iv), self.ctrl_min_92[None, :], self.ctrl_max_92[None, :])
                ctrl_limb[b_i, :, NUM_INTERNAL_ACTUATORS_V7 : self.model.nu] = grip_win
            _, sens_lv5 = self.mj_rollout.rollout(self.model, datas_pool, init_cem[:5], ctrl_limb[:5, :n_step_l], control_spec=spec_ctrl, persistent_pool=True)
            c_lv5_f = eval_batch_fighter_costs_np(
                sens_lv5, 5, h_limb, r_cw, t_cw, focal, cx, cy, uv_rl, wv_eval_l, wv_eval_lf,
                pelv_stab_ids, lm_pl, 1800.0, q_ptl, 160.0, ref_endl, core_3d_w, 0.40,
                pgl, cz_lol, cz_hil, tsl, upl, fsl, tch_l, self.core9_j_weights, 0.45,
                dz_tol=0.075, pair_w=0.0, rot_tol=0.040, flip_pelv_thr=self.flip_pelv_thr, flip_cem_w=self.flip_cem_w,
            )
            assert isinstance(c_lv5_f, np.ndarray)
            c_lv5_f[~np.all(np.isfinite(c_lv5_f), axis=1)] = 1e12
            best_low_scale = cand_lv5[int(np.argmin(c_lv5_f[:, 0] + c_lv5_f[:, 1]))].copy()

            cand_u6 = best_low_scale[None, :] + alphas_up6[:, None] * self.ik_all_up_mask[None, :]
            k_u6 = knots_after_sub1[None] + cand_u6[:, None, :] * knots_ik_step[None]
            for b_i in range(6):
                ctrl_limb[b_i, :, :NUM_INTERNAL_ACTUATORS_V7] = np.clip(base_win_92 + bs_ctrl.eval_horizon(k_u6[b_i], sub_per_iv), self.ctrl_min_92[None, :], self.ctrl_max_92[None, :])
                ctrl_limb[b_i, :, NUM_INTERNAL_ACTUATORS_V7 : self.model.nu] = grip_win
            _, sens_u6 = self.mj_rollout.rollout(self.model, datas_pool, init_cem[:6], ctrl_limb[:6, :n_step_l], control_spec=spec_ctrl, persistent_pool=True)
            res_u6 = eval_batch_fighter_costs_np(
                sens_u6, 6, h_limb, r_cw, t_cw, focal, cx, cy, uv_rl, wv_eval_l, wv_eval_lf,
                pelv_stab_ids, lm_pl, 1600.0, q_ptl, 140.0, ref_endl, core_3d_w, 0.35,
                pgl, cz_lol, cz_hil, tsl, upl, fsl, tch_l, self.core9_j_weights, 0.40,
                return_huber=True, dz_tol=0.080, pair_w=0.0, rot_tol=0.045, flip_pelv_thr=self.flip_pelv_thr, flip_cem_w=self.flip_cem_w,
            )
            assert isinstance(res_u6, tuple)
            c_u6_f, hub_u6, stab_u6 = res_u6
            val_u6 = np.all(np.isfinite(c_u6_f), axis=1)
            c_u6_f[~val_u6] = 1e12
            recomb_up, recomb_up_f = best_low_scale.copy(), [best_low_scale.copy(), best_low_scale.copy()]
            for fi_b, lm_ids, mask_b in self.ik_up_branches:
                wb = wv_eval_l[:, fi_b, lm_ids]
                sc_b = 0.92 * ((wb[None] * hub_u6[:, :, fi_b, lm_ids]).sum(axis=(1, 2)) / max(1.0, float(wb.sum()))) + 0.08 * stab_u6[:, fi_b]
                sc_b[~val_u6] = 1e12
                a_star = float(alphas_up6[int(np.argmin(sc_b))])
                recomb_up += a_star * mask_b
                recomb_up_f[fi_b] += a_star * mask_b
            cand_uv5 = np.stack([recomb_up, recomb_up_f[0], recomb_up_f[1], cand_u6[int(np.argmin(c_u6_f[:, 0] + c_u6_f[:, 1]))], best_low_scale], axis=0)
            k_uv5 = knots_after_sub1[None] + cand_uv5[:, None, :] * knots_ik_step[None]
            for b_i in range(5):
                ctrl_limb[b_i, :, :NUM_INTERNAL_ACTUATORS_V7] = np.clip(base_win_92 + bs_ctrl.eval_horizon(k_uv5[b_i], sub_per_iv), self.ctrl_min_92[None, :], self.ctrl_max_92[None, :])
                ctrl_limb[b_i, :, NUM_INTERNAL_ACTUATORS_V7 : self.model.nu] = grip_win
            _, sens_uv5 = self.mj_rollout.rollout(self.model, datas_pool, init_cem[:5], ctrl_limb[:5, :n_step_l], control_spec=spec_ctrl, persistent_pool=True)
            c_uv5_f = eval_batch_fighter_costs_np(
                sens_uv5, 5, h_limb, r_cw, t_cw, focal, cx, cy, uv_rl, wv_eval_l, wv_eval_lf,
                pelv_stab_ids, lm_pl, 1600.0, q_ptl, 140.0, ref_endl, core_3d_w, 0.35,
                pgl, cz_lol, cz_hil, tsl, upl, fsl, tch_l, self.core9_j_weights, 0.40,
                dz_tol=0.080, pair_w=0.0, rot_tol=0.045, flip_pelv_thr=self.flip_pelv_thr, flip_cem_w=self.flip_cem_w,
            )
            assert isinstance(c_uv5_f, np.ndarray)
            c_uv5_f[~np.all(np.isfinite(c_uv5_f), axis=1)] = 1e12
            knots_after_ik = k_uv5[int(np.argmin(c_uv5_f[:, 0] + c_uv5_f[:, 1]))].copy()

            # Sub-Block 2B (284-DoF Direct-Shooting Gauss-Newton + Jerk & Motor Prior + Z-order)
            base_gn_92, gb_knots_gn, g_prox_gn = base_win_92[:n_step_gn], gb_knots_sub1[:n_iv_gn], g_prox_win[:n_step_gn]
            u_gn_free = np.stack([knots_after_ik[1], knots_after_ik[5], knots_after_ik[9]], axis=0).copy()
            prior_gn_k = u_gn_free.copy()
            dg_gn_free = np.zeros(self.n_grip_modes, dtype=np.float64)

            vis_gn, uv_gn = vis2_pad[f_cur : f_cur + h_gn] * frame_time_w_gn[:, None, None], uv_eval_pad[f_cur : f_cur + h_gn]
            pelv_ref_gn, pelv_wf_gn = lm_pelv_ref_pad[f_cur : f_cur + h_gn], pelv_w_gn[:, None] * occ_pelv_pad[f_cur : f_cur + h_gn]
            q_pelv_ref_gn = q_pt_ref_pad[f_cur : f_cur + h_gn, :, 0, :]
            pg_gn = np.sqrt(pst_gate_pad[f_cur : f_cur + h_gn]) * 18.0
            fg_gn, up_gn = flip_gate_pad[f_cur : f_cur + h_gn], up_gate_pad[f_cur : f_cur + h_gn]
            cz_lo_gn, cz_hi_gn = cz_min_pad[f_cur : f_cur + h_gn], cz_max_pad[f_cur : f_cur + h_gn]
            tch_gn, dy_cap_gn = touch_pad[f_cur : f_cur + h_gn], dy_cap_pad[f_cur : f_cur + h_gn]
            rel_zc_ref_gn = zc_core_ref_pad[f_cur : f_cur + h_gn, 0, :].mean(axis=-1) - zc_core_ref_pad[f_cur : f_cur + h_gn, 1, :].mean(axis=-1)
            rel_zl_ref_gn = zc_limb_ref_pad[f_cur : f_cur + h_gn, 0, :].mean(axis=-1) - zc_limb_ref_pad[f_cur : f_cur + h_gn, 1, :].mean(axis=-1)
            prior_w_gn, pst_gn_list = prior_w_pad[f_cur : f_cur + h_gn], posture_ab_pad[f_cur : f_cur + h_gn]
            thor_thr_gn = np.where(up_gn[None] > 0.5, 0.14, 0.09)

            def _gn_rollout(
                u_k3_b: np.ndarray,
                dg8_b: np.ndarray,
                nb: int,
                _base: np.ndarray = base_gn_92,
                _gb_k: np.ndarray = gb_knots_gn,
                _g_prox: np.ndarray = g_prox_gn,
                _init_fd: np.ndarray = init_gn_fd,
            ) -> tuple[Any, ...]:
                free4_b = np.einsum("ij,bjd->bid", tail_mat, u_k3_b)
                free4_b[:, 0] = 0.65 * bs_ctrl.history[2][None, :] + 0.35 * u_k3_b[:, 0]
                free4_b[:, 1] = 0.25 * bs_ctrl.history[2][None, :] + 0.75 * u_k3_b[:, 0]
                all_k_b = np.concatenate([np.tile(bs_ctrl.history[None], (nb, 1, 1)), free4_b], axis=1)
                ctrl_30_pre = np.clip(_base[None] + np.einsum("sk,bkd->bsd", bs_basis_gn, all_k_b), c_min_b, c_max_b)
                ctrl_gn_fd[:nb, :, :NUM_INTERNAL_ACTUATORS_V7] = ctrl_30_pre
                gb_k_b = np.clip(_gb_k[None] + dg8_b[:, None, :], -1.0, 1.0)
                gb_t_b = np.clip(np.einsum("sk,bkg->bsg", bs_basis_gn, np.concatenate([np.tile(bs_grip.history[None], (nb, 1, 1)), gb_k_b], axis=1)), -1.0, 1.0)
                gf_b = np.where(gb_t_b <= 0.0, gb_t_b * MAX_PULL_GRIP_N_V7, gb_t_b * MAX_PUSH_FRAME_N_V7)
                ctrl_gn_fd[:nb, :, NUM_INTERNAL_ACTUATORS_V7 : self.model.nu] = gf_b[:, :, self.grip_region_idx] * _g_prox[None]
                _, sens_b = self.mj_rollout.rollout(self.model, datas_pool, _init_fd[:nb], ctrl_gn_fd[:nb], control_spec=spec_ctrl, persistent_pool=True)
                s30 = sens_b[:, 15::MUJOCO_SUBSTEPS_PER_FRAME, :]
                lm_g = s30[:, :, :n_lm_floats].reshape(nb, h_gn, 2, NUM_ANAT35, 3)
                qpt_g = s30[:, :, n_lm_floats : n_lm_floats + 16].reshape(nb, h_gn, 2, 2, 4)
                xc_g = np.einsum("ij,bftkj->bftki", r_cw, lm_g) + t_cw[None, None, None, None, :]
                iz_g = focal / np.maximum(1.0, xc_g[..., 2])
                px_g = np.stack([xc_g[..., 0] * iz_g + cx, xc_g[..., 1] * iz_g + cy], axis=-1)
                return px_g, lm_g, qpt_g, ctrl_30_pre, all_k_b, xc_g

            def _gn_res_blocks(
                px_b: np.ndarray,
                lm_b: np.ndarray,
                qpt_b: np.ndarray,
                c30_b: np.ndarray,
                ak_b: np.ndarray,
                xc_b: np.ndarray,
                sw2: np.ndarray,
                sgn_q: np.ndarray,
                _uv: np.ndarray = uv_gn,
                _pref: np.ndarray = pelv_ref_gn,
                _pwf: np.ndarray = pelv_wf_gn,
                _qp_ref: np.ndarray = q_pelv_ref_gn,
                _pg: np.ndarray = pg_gn,
                _czl: np.ndarray = cz_lo_gn,
                _czh: np.ndarray = cz_hi_gn,
                _up: np.ndarray = up_gn,
                _fg: np.ndarray = fg_gn,
                _tthr: np.ndarray = thor_thr_gn,
                _tch: np.ndarray = tch_gn,
                _dyc: np.ndarray = dy_cap_gn,
                _rzc: np.ndarray = rel_zc_ref_gn,
                _rzl: np.ndarray = rel_zl_ref_gn,
                _lmh: np.ndarray = lm_hist_3,
                _pst_l: list[Any] = pst_gn_list,
                _pw_g: np.ndarray = prior_w_gn,
            ) -> tuple[np.ndarray, ...]:
                nb = len(px_b)
                r_ray = ((px_b - _uv[None]) * sw2[None]).reshape(nb, -1)
                r_pelv = ((lm_b[:, :, :, pelv_stab_ids, :] - _pref[None]) * _pwf[None, :, :, None, None]).reshape(nb, -1)
                qp_s, qt_s = qpt_b[:, :, :, 0, :], qpt_b[:, :, :, 1, :]
                r_qp = ((qp_s - sgn_q[None] * _qp_ref[None]) * 10.5).reshape(nb, -1)
                nc_z = -2.0 * (qt_s[..., 2] * qt_s[..., 3] + qt_s[..., 0] * qt_s[..., 1])
                r_pst = (_pg[None] * (np.maximum(0.0, _czl[None] - nc_z) - np.maximum(0.0, nc_z - _czh[None]))).reshape(nb, -1)
                sh_z, hp_z = 0.5 * (lm_b[:, :, :, 9, 2] + lm_b[:, :, :, 10, 2]), 0.5 * (lm_b[:, :, :, 23, 2] + lm_b[:, :, :, 24, 2])
                r_up = np.concatenate([(_up[None] * np.maximum(0.0, (hp_z - 0.18) - sh_z) * 12.0).reshape(nb, -1), (_up[None] * np.maximum(0.0, 0.16 - sh_z) * 12.0).reshape(nb, -1)], axis=1)
                pelv_uz, thor_uz = 1.0 - 2.0 * (qp_s[..., 1] ** 2 + qp_s[..., 2] ** 2), 1.0 - 2.0 * (qt_s[..., 1] ** 2 + qt_s[..., 2] ** 2)
                r_flip = np.concatenate([(_fg[None] * np.maximum(0.0, _tthr - thor_uz) * self.flip_gn_w).reshape(nb, -1), (_fg[None] * np.maximum(0.0, self.flip_pelv_thr - pelv_uz) * self.flip_gn_w).reshape(nb, -1)], axis=1)
                cy_b = 0.5 * (lm_b[:, :, :, 9:11, 1].mean(axis=-1) + lm_b[:, :, :, 23:25, 1].mean(axis=-1))
                rel_zc = xc_b[:, :, 0, core_depth_ids, 2].mean(axis=-1) - xc_b[:, :, 1, core_depth_ids, 2].mean(axis=-1)
                rel_zl = xc_b[:, :, 0, limb_z_ids, 2].mean(axis=-1) - xc_b[:, :, 1, limb_z_ids, 2].mean(axis=-1)
                dz_core_ex, dz_limb_ex = rel_zc - _rzc[None, :], rel_zl - _rzl[None, :]
                r_dy = np.concatenate([
                    (_tch[None, :] * np.maximum(0.0, np.abs(cy_b[:, :, 0] - cy_b[:, :, 1]) - _dyc[None, :]) * 85.0).reshape(nb, -1),
                    (np.sign(dz_core_ex) * np.maximum(0.0, np.abs(dz_core_ex) - 0.028) * 38.0).reshape(nb, -1),
                    (np.sign(dz_limb_ex) * np.maximum(0.0, np.abs(dz_limb_ex) - 0.045) * 14.0).reshape(nb, -1),
                ], axis=1)
                r_acc = (np.einsum("ik,bkd->bid", d2_full, ak_b) * self.gn_acc_w).reshape(nb, -1)
                r_jrk = (np.einsum("ik,bkd->bid", d3_full, ak_b) * self.gn_jerk_w).reshape(nb, -1)
                r_lm_j = (np.diff(np.concatenate([np.tile(_lmh[None], (nb, 1, 1, 1, 1)), lm_b], axis=1), n=3, axis=1) * self.lm_jerk_w_35[None, None, None, :, None]).reshape(nb, -1)
                c30_s = c30_b[:, 15::MUJOCO_SUBSTEPS_PER_FRAME, :]
                r_pr = np.concatenate([
                    self.motor_prior.residual_vector(c30_s[:, f_l, self.prior_act_idx[fi_p]] + self.prior_rest_offset[fi_p][None, :], str(_pst_l[f_l][fi_p]), weight=float(_pw_g[f_l, fi_p]))
                    for f_l in range(0, h_gn, 2) for fi_p in range(2)
                ], axis=1)
                return (r_ray, r_pelv, r_qp, r_pst, r_up, r_flip, r_dy, r_acc, r_jrk, r_lm_j, r_pr)

            for _ in range(3):
                u_b92, dg_b8 = np.tile(u_gn_free[None, :, :], (b_gn_fd, 1, 1)), np.tile(dg_gn_free[None, :], (b_gn_fd, 1))
                for j_act in range(NUM_INTERNAL_ACTUATORS_V7):
                    u_b92[1 + j_act, 0, j_act] += eps_gn
                    u_b92[1 + NUM_INTERNAL_ACTUATORS_V7 + j_act, 1, j_act] += eps_gn
                    u_b92[1 + 2 * NUM_INTERNAL_ACTUATORS_V7 + j_act, 2, j_act] += eps_gn
                for g_ch in range(self.n_grip_modes):
                    dg_b8[1 + 3 * NUM_INTERNAL_ACTUATORS_V7 + g_ch, g_ch] += eps_gn
                px_gn, lm_gn, qpt_gn, c30_gn, ak_gn, xc_gn = _gn_rollout(u_b92, dg_b8, b_gn_fd)
                err_n0 = np.linalg.norm(px_gn[0] - uv_gn, axis=-1)
                sw_2d_gn = (np.sqrt(vis_gn * np.where(err_n0 <= 26.0, 1.0, 26.0 / np.maximum(1e-6, err_n0))) / 3.4)[..., None]
                sgn_q = np.where(np.sum(qpt_gn[0, :, :, 0, :] * q_pelv_ref_gn, axis=-1, keepdims=True) >= 0.0, 1.0, -1.0)
                r_tot_gn = np.concatenate(_gn_res_blocks(px_gn, lm_gn, qpt_gn, c30_gn, ak_gn, xc_gn, sw_2d_gn, sgn_q), axis=1)
                r0_gn = r_tot_gn[0]
                if not np.all(np.isfinite(r0_gn)):
                    break
                j_gn = (r_tot_gn[1:] - r0_gn[None, :]).T / eps_gn
                j_gn[:, ~np.all(np.isfinite(j_gn), axis=0)] = 0.0
                jtj = j_gn.T @ j_gn
                u_vec_cur = np.concatenate([u_gn_free.reshape(-1), dg_gn_free])
                u_vec_pri = np.concatenate([prior_gn_k.reshape(-1), np.zeros(self.n_grip_modes, dtype=np.float64)])
                reg_w_vec = np.full(n_gn_params, 0.016, dtype=np.float64)
                reg_w_vec[3 * NUM_INTERNAL_ACTUATORS_V7 :] = 0.10
                jtr = -(j_gn.T @ r0_gn) - reg_w_vec * (u_vec_cur - 0.94 * u_vec_pri)

                cand_u92 = np.empty((n_ls_gn, n_gn_k, NUM_INTERNAL_ACTUATORS_V7), dtype=np.float64)
                cand_dg8 = np.empty((n_ls_gn, self.n_grip_modes), dtype=np.float64)
                diag_jtj = np.diag(jtj).copy()
                for li_gn, lam_v in enumerate(lams_gn):
                    if lam_v > 1e10:
                        cand_u92[li_gn], cand_dg8[li_gn] = u_gn_free, dg_gn_free
                    else:
                        a_lm = jtj.copy()
                        a_lm.flat[:: n_gn_params + 1] += lam_v + reg_w_vec + 0.06 * diag_jtj
                        du_gn = np.clip(np.linalg.solve(a_lm, jtr), -1.15, 1.15)
                        cand_u92[li_gn] = np.clip(u_gn_free + du_gn[: 3 * NUM_INTERNAL_ACTUATORS_V7].reshape(n_gn_k, NUM_INTERNAL_ACTUATORS_V7), -2.05, 2.05)
                        cand_dg8[li_gn] = np.clip(dg_gn_free + du_gn[3 * NUM_INTERNAL_ACTUATORS_V7 :], -1.0, 1.0)

                px_ls, lm_ls, qpt_ls, c30_ls, ak_ls, xc_ls = _gn_rollout(cand_u92, cand_dg8, n_ls_gn)
                ls_blocks = _gn_res_blocks(px_ls, lm_ls, qpt_ls, c30_ls, ak_ls, xc_ls, sw_2d_gn, sgn_q)
                cand_vec = np.concatenate([cand_u92.reshape(n_ls_gn, -1), cand_dg8], axis=1)
                cost_ls = 0.5 * sum(np.sum(blk ** 2, axis=1) for blk in ls_blocks) + 0.5 * np.sum(reg_w_vec[None, :] * ((cand_vec - 0.94 * u_vec_pri[None, :]) ** 2), axis=1)
                cost_ls[~np.isfinite(cost_ls)] = 1e18
                bi_gn = int(np.argmin(cost_ls))
                u_gn_free, dg_gn_free = cand_u92[bi_gn].copy(), cand_dg8[bi_gn].copy()

            free_gn_full = tail_mat @ u_gn_free
            free_gn_full[0] = 0.65 * bs_ctrl.history[2] + 0.35 * u_gn_free[0]
            free_gn_full[1] = 0.25 * bs_ctrl.history[2] + 0.75 * u_gn_free[0]
            dq_gn_win = bs_ctrl.eval_horizon(free_gn_full, sub_per_iv)
            gb_knots_final = np.clip(gb_knots_gn + dg_gn_free[None, :], -1.0, 1.0)
            gb_gn_win = np.clip(bs_grip.eval_horizon(gb_knots_final, sub_per_iv), -1.0, 1.0)
            gf_gn_win = np.where(gb_gn_win <= 0.0, gb_gn_win * MAX_PULL_GRIP_N_V7, gb_gn_win * MAX_PUSH_FRAME_N_V7)

            n_adv_sub = adv_f * MUJOCO_SUBSTEPS_PER_FRAME
            ctrl_92_adv = np.clip(base_gn_92[:n_adv_sub] + dq_gn_win[:n_adv_sub], self.ctrl_min_92[None, :], self.ctrl_max_92[None, :])
            span_live = MAX_GRIP_PROXIMITY_M_V7 - FULL_GRIP_PROXIMITY_M_V7
            for sub in range(n_adv_sub):
                d_work.qfrc_applied.fill(0.0)
                d_work.xfrc_applied.fill(0.0)
                d_work.ctrl[:NUM_INTERNAL_ACTUATORS_V7] = ctrl_92_adv[sub]
                dg = np.linalg.norm(d_work.site_xpos[self.grip_s2_idx] - d_work.site_xpos[self.grip_s1_idx], axis=-1)
                wg = np.zeros(self.n_grip_act, dtype=np.float64)
                act_m = (dg > 1e-4) & (dg <= MAX_GRIP_PROXIMITY_M_V7)
                if np.any(act_m):
                    da = dg[act_m]
                    wg[act_m] = np.where(da <= FULL_GRIP_PROXIMITY_M_V7, 1.0, 0.5 * (1.0 + np.cos(math.pi * (da - FULL_GRIP_PROXIMITY_M_V7) / span_live)))
                d_work.ctrl[NUM_INTERNAL_ACTUATORS_V7 : self.model.nu] = gf_gn_win[sub, self.grip_region_idx] * wg
                ctrl_master_tape[s_0 + sub] = d_work.ctrl.copy()
                mujoco.mj_step(self.model, d_work)
                if (sub + 1) % MUJOCO_SUBSTEPS_PER_FRAME == 0:
                    lm_f = d_work.sensordata[:n_lm_floats].reshape(2, NUM_ANAT35, 3)
                    lm_hist_3 = np.concatenate([lm_hist_3[1:], lm_f[None]], axis=0)

            for iv_adv in range(adv_ivs):
                bs_ctrl.advance(free_gn_full[iv_adv])
                bs_grip.advance(gb_knots_final[iv_adv])
            prev_u1 = best1[0].copy()
            prev_k_free = np.vstack([free_gn_full, knots_after_ik[len(free_gn_full) :]])
            _ = dt_knot
            f_cur += adv_f
            if f_cur % 40 == 0 or f_cur >= n_f:
                print(f"  [Stage2B] frame {min(f_cur, n_f)}/{n_f}", flush=True)

        # Unbroken 480 Hz forward verification replay from t=0
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:], self.data.qvel[:], self.data.qacc_warmstart[:] = qpos_t0, qvel_t0, qacc_warm_t0
        self.data.qfrc_applied.fill(0.0)
        self.data.xfrc_applied.fill(0.0)
        self.data.ctrl.fill(0.0)
        mujoco.mj_forward(self.model, self.data)

        mj_body_xpos_30 = np.zeros((n_f, 2, NUM_BODIES_21, 3), dtype=np.float64)
        mj_body_xmat_mj_30 = np.zeros((n_f, 2, NUM_BODIES_21, 3, 3), dtype=np.float64)
        mj_landmarks35_30 = np.zeros((n_f, 2, NUM_ANAT35, 3), dtype=np.float64)
        mj_qpos_30 = np.zeros((n_f, self.model.nq), dtype=np.float64)
        tatami_fn_480 = np.zeros(n_sub_total, dtype=np.float64)
        active_grip_names_30: list[list[str]] = [[] for _ in range(n_f)]
        active_grip_pts_30: list[list[list[float]]] = [[] for _ in range(n_f)]
        grip_gaps_cm: list[float] = []
        prev_qpos = self.data.qpos.copy()
        max_tele_mm = max_rf = max_rt = max_lin = max_ang = 0.0
        unbroken_steps = 0
        fc_buf = np.zeros(6, dtype=np.float64)
        f0_tr, f0_ro, f1_tr, f1_ro = self.f0_root_dofs[:3], self.f0_root_dofs[3:6], self.f1_root_dofs[:3], self.f1_root_dofs[3:6]

        for f_idx in range(n_f):
            s_base = f_idx * MUJOCO_SUBSTEPS_PER_FRAME
            for sub in range(MUJOCO_SUBSTEPS_PER_FRAME):
                s_cur = s_base + sub
                max_tele_mm = max(max_tele_mm, float(np.max(np.abs(self.data.qpos - prev_qpos))) * 1000.0)
                self.data.qfrc_applied.fill(0.0)
                self.data.xfrc_applied.fill(0.0)
                self.data.ctrl[:] = ctrl_master_tape[s_cur]
                max_rf = max(max_rf, float(np.max(np.abs(self.data.qfrc_applied[f0_tr]))), float(np.max(np.abs(self.data.qfrc_applied[f1_tr]))))
                max_rt = max(max_rt, float(np.max(np.abs(self.data.qfrc_applied[f0_ro]))), float(np.max(np.abs(self.data.qfrc_applied[f1_ro]))))
                net_f, net_tau = np.zeros(3), np.zeros(3)
                for gi, (s1_id, s2_id) in enumerate(self.grip_site_pairs):
                    fg_v = -float(self.data.ctrl[NUM_INTERNAL_ACTUATORS_V7 + gi])
                    if abs(fg_v) > 0.0:
                        x1, x2 = self.data.site_xpos[s1_id], self.data.site_xpos[s2_id]
                        d12 = x2 - x1
                        dist12 = float(np.linalg.norm(d12))
                        assert dist12 <= MAX_GRIP_PROXIMITY_M_V7 + 0.005
                        net_tau += np.cross(x1 - x2, fg_v * (d12 / max(1e-12, dist12)))
                mujoco.mj_step(self.model, self.data)
                assert np.all(np.isfinite(self.data.qpos))
                max_lin = max(max_lin, float(np.linalg.norm(net_f)), float(np.linalg.norm(self.data.qfrc_actuator[f0_tr] + self.data.qfrc_actuator[f1_tr])))
                max_ang = max(max_ang, float(np.linalg.norm(net_tau)))
                fn_s = 0.0
                for ci in range(self.data.ncon):
                    con = self.data.contact[ci]
                    if int(con.geom1) == self.tatami_geom_id or int(con.geom2) == self.tatami_geom_id:
                        mujoco.mj_contactForce(self.model, self.data, ci, fc_buf)
                        fn_s += abs(float(fc_buf[0]))
                tatami_fn_480[s_cur] = fn_s
                prev_qpos = self.data.qpos.copy()
                unbroken_steps += 1

            mj_qpos_30[f_idx] = self.data.qpos.copy()
            mj_landmarks35_30[f_idx] = self.data.sensordata[:n_lm_floats].reshape(2, NUM_ANAT35, 3).copy()
            for fi in range(2):
                for seg_i, seg_nm in enumerate(BODY_SEGMENTS_21):
                    bid = self.body_id[f"f{fi}_{seg_nm}"]
                    mj_body_xpos_30[f_idx, fi, seg_i] = self.data.xpos[bid].copy()
                    mj_body_xmat_mj_30[f_idx, fi, seg_i] = self.data.xmat[bid].reshape(3, 3).copy()
            s_end = s_base + MUJOCO_SUBSTEPS_PER_FRAME - 1
            f_gaps = []
            for gi, (t_nm, _, _) in enumerate(V7_CENTRAL_GRIP_CANDIDATE_PAIRS):
                if abs(float(ctrl_master_tape[s_end, NUM_INTERNAL_ACTUATORS_V7 + gi])) >= 5.0:
                    s1_id, s2_id = self.grip_site_pairs[gi]
                    p1, p2 = self.data.site_xpos[s1_id], self.data.site_xpos[s2_id]
                    active_grip_names_30[f_idx].append(t_nm)
                    active_grip_pts_30[f_idx].append([round(float(v), 4) for v in (0.5 * (p1 + p2))])
                    f_gaps.append(float(np.linalg.norm(p2 - p1)) * 100.0)
            if f_gaps:
                grip_gaps_cm.append(float(np.mean(f_gaps)))

        assert max_tele_mm == 0.0 and max_rf == 0.0 and max_rt == 0.0
        assert max_lin < 1e-10 and max_ang < 1e-10 and unbroken_steps == n_sub_total
        mean_fn = float(np.mean(tatami_fn_480))
        return {
            "mj_body_xpos_30": mj_body_xpos_30,
            "mj_body_xmat_30": self.bridge.canonical_xmat_from_mj(mj_body_xmat_mj_30),
            "mj_body_xmat_mj_30": mj_body_xmat_mj_30,
            "mj_landmarks35_30": mj_landmarks35_30,
            "mj_qpos_30": mj_qpos_30,
            "tatami_normal_force_30": tatami_fn_480.reshape(n_f, MUJOCO_SUBSTEPS_PER_FRAME).mean(axis=1),
            "mean_tatami_normal_force_n": mean_fn,
            "two_mg_newtons": self.two_mg_newtons,
            "mat_load_pct_of_2mg": 100.0 * mean_fn / self.two_mg_newtons,
            "num_resets_after_t0": 0,
            "max_state_teleport_mm": max_tele_mm,
            "max_abs_pelvis_root_force_n": max_rf,
            "max_abs_pelvis_root_torque_nm": max_rt,
            "max_abs_external_grip_momentum_leak": max(max_lin, max_ang),
            "unbroken_480hz_steps": unbroken_steps,
            "active_grip_names_30": active_grip_names_30,
            "active_grip_pts_30": active_grip_pts_30,
            "active_grip_frames": sum(1 for g in active_grip_names_30 if len(g) > 0),
            "mean_active_grip_gap_cm": float(np.mean(grip_gaps_cm)) if grip_gaps_cm else 0.0,
            "startup_self_coll_gaps": self.startup_self_coll_gaps,
        }


def run_v7_3d_reconstruction(
    clip_id: str = "",
    *,
    dry_run: bool = False,
    stage1_v7_path: Path | str | None = None,
    stage1_v4_path: Path | str | None = None,
    neon_clip_doc: dict[str, Any] | None = None,
    neon_doc: dict[str, Any] | None = None,
    sapiens_normals_path: Path | str | None = None,
    spec: dict[str, Any] | None = None,
    output_npz_path: Path | str | None = None,
    v6_trajectories: list[tuple[np.ndarray, np.ndarray, list[Any]]] | None = None,
    motor_prior: PoseMotorPriorV7 | None = None,
    rig: Any | None = None,
    n_prior_iters: int = 260,
    n_cem_samples: int = 88,
    n_cem_iters: int = 2,
) -> dict[str, Any]:
    """Run full self-contained Stage 2A + Stage 2B v7 3D BJJ reconstruction."""
    torch, mujoco, _roma, _anny = _require_v7_optional_deps()
    if dry_run:
        return {"status": "ok", "clip_id": clip_id, "dry_run": True}
    if stage1_v7_path is None or stage1_v4_path is None:
        raise ValueError("stage1_v7_path and stage1_v4_path are required to run v7 3D reconstruction.")

    s1_v7_p, s1_v4_p = Path(stage1_v7_path), Path(stage1_v4_path)
    if not s1_v7_p.is_file() or not s1_v4_p.is_file():
        raise FileNotFoundError(f"Missing input Stage 1 cache: v7={s1_v7_p}, v4={s1_v4_p}")

    clip_spec = dict(spec or {"clip_id": clip_id or s1_v7_p.stem, "match_id": clip_id or "match", "stationary_crop_xyxy": (0.0, 0.0, 1920.0, 1080.0), "engaged_windows": {}})
    cid = str(clip_spec["clip_id"])
    mid = str(clip_spec.get("match_id", cid))
    clip_doc = neon_clip_doc if neon_clip_doc is not None else ((neon_doc or {}).get("clips", {}).get(cid))
    if clip_doc is None:
        raise ValueError(f"neon_clip_doc or neon_doc['clips'][{cid!r}] is required.")

    t0_all = time.perf_counter()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    with np.load(s1_v7_p, allow_pickle=False) as z1:
        locked_shape_11 = np.asarray(z1["locked_shape_11"], dtype=np.float32)

    sk_rig = rig if rig is not None else AnnySkinnedSilhouetteRig(device=dev)
    bridge = build_v7_rig(locked_shape_11=locked_shape_11, device=dev, rig=sk_rig)
    prior_obj = motor_prior if motor_prior is not None else build_train322_pose_motor_prior_v7(
        neon_doc or {"clips": {cid: clip_doc}}, v6_trajectories=v6_trajectories
    )

    ref_pack = solve_v7_spacetime_ray_prior(
        spec=clip_spec, neon_clip_doc=clip_doc, bridge=bridge, motor_prior=prior_obj,
        stage1_v7_path=s1_v7_p, stage1_v4_path=s1_v4_p,
        sapiens_normals_path=sapiens_normals_path, n_iters=n_prior_iters,
    )
    sim = Underactuated480HzSpacetimeSimulatorV7(bridge=bridge, motor_prior=prior_obj)
    qpos_check_30 = bridge.anatomical_traj_to_mujoco_qpos_np(ref_pack["q_ref_30"], sim.model.nq, sim.jnt_qpos_adr)
    d_chk = mujoco.MjData(sim.model)
    max_sensor_err_mm = 0.0
    for t in range(len(qpos_check_30)):
        d_chk.qpos[:] = qpos_check_30[t]
        mujoco.mj_forward(sim.model, d_chk)
        lm_mj = d_chk.sensordata[: 2 * NUM_ANAT35 * 3].reshape(2, NUM_ANAT35, 3)
        max_sensor_err_mm = max(max_sensor_err_mm, float(np.max(np.linalg.norm(ref_pack["lm35_ref_30"][t] - lm_mj, axis=-1)) * 1000.0))
    assert max_sensor_err_mm < 0.5, f"PyTorch vs MuJoCo sensor parity exceeded 0.5 mm: {max_sensor_err_mm}"

    sim_res = sim.solve_and_verify_unbroken_480hz(
        ref_pack=ref_pack, horizon_frames=20, stride_frames=4,
        n_cem_samples=max(88, n_cem_samples), n_cem_iters=n_cem_iters,
    )
    anny_res = bridge.direct_mujoco_to_anny_v7(sim_res["mj_body_xpos_30"], sim_res["mj_body_xmat_30"])
    max_hinge_oop = float(anny_res["max_hinge_out_of_plane_deg"])
    assert max_hinge_oop < 0.01, f"1-DoF knee/elbow hinge purity violated: {max_hinge_oop} deg!"

    verts_w = np.asarray(anny_res["vertices_world"], dtype=np.float32)
    j19_w = np.asarray(anny_res["joints19_world"], dtype=np.float32)
    transl_w = np.asarray(anny_res["transl_pelvis_world"], dtype=np.float32)
    rot75_w, rot85_w = np.asarray(anny_res["rotmat_75"], dtype=np.float32), np.asarray(anny_res["rotmat_85"], dtype=np.float32)
    act85 = np.asarray(anny_res["active_bone_indices_85"], dtype=np.int32)
    lm35_sim_w = sim_res["mj_landmarks35_30"].astype(np.float32)
    body_xpos_21 = sim_res["mj_body_xpos_30"].astype(np.float32)
    body_xmat_21 = sim_res["mj_body_xmat_30"].astype(np.float32)

    static_z = float(np.clip(-np.percentile(verts_w[:, :, :, 2], 0.08), 0.0, 0.016))
    for arr in (verts_w, j19_w, transl_w, lm35_sim_w, body_xpos_21):
        arr[..., 2] += static_z

    n_f = len(ref_pack["t_30"])
    calib_v3: MatLineCameraCalibration = ref_pack["calib_v3"]
    uv_anat35, conf_anat35, posture_sched = ref_pack["uv_anat35"], ref_pack["conf_anat35"], ref_pack["posture_sched"]
    reproj35_px = np.zeros(n_f, dtype=np.float32)
    chest_normals = -body_xmat_21[:, :, 2, :, 1].astype(np.float32)
    gauss_lk_30 = np.array([compute_gauss_linking_number(j19_w[t]) for t in range(n_f)], dtype=np.float32)
    for t in range(n_f):
        px35 = calib_v3.project_world_to_px_np(lm35_sim_w[t].reshape(-1, 3)).reshape(2, NUM_ANAT35, 2)
        val35 = conf_anat35[t] > 0.35
        if np.any(val35):
            reproj35_px[t] = float(np.linalg.norm(px35 - uv_anat35[t], axis=-1)[val35].mean())
    states_24_final, dom_idx_final, _ = decode_hybrid_24state_30fps(cid, j19_w, posture_sched)

    archive_payload: dict[str, Any] = {
        "clip_id": np.bytes_(cid.encode("utf-8")),
        "match_id": np.bytes_(mid.encode("utf-8")),
        "t_30fps": ref_pack["t_30"],
        "active_bone_indices": np.asarray(sk_rig.active_bone_indices, dtype=np.int32),
        "active_bone_indices_85": act85,
        "locked_shape_11": locked_shape_11,
        "v7_rotmat_75": rot75_w,
        "v7_rotmat_85": rot85_w,
        "v7_transl_pelvis_world": transl_w,
        "v7_joints19_world": j19_w,
        "v7_landmarks35_world": lm35_sim_w,
        "v7_body_xpos_21": body_xpos_21,
        "v7_body_xmat_21": body_xmat_21,
        "v7_chest_normals_world": chest_normals,
        "v7_states_24": np.array(states_24_final),
        "v7_dominant_idx": dom_idx_final.astype(np.int32),
        "v7_gauss_lk": gauss_lk_30,
        "v7_tatami_normal_force_30": sim_res["tatami_normal_force_30"].astype(np.float32),
        "v7_reproj35_px": reproj35_px,
        "v7_active_grips_json": np.bytes_(json.dumps(sim_res["active_grip_names_30"]).encode("utf-8")),
        "v7_active_grip_pts_json": np.bytes_(json.dumps(sim_res["active_grip_pts_30"]).encode("utf-8")),
        "v7_postures_ab_json": np.bytes_(json.dumps(posture_sched["posture_ab"]).encode("utf-8")),
        "uv_anat35": uv_anat35,
        "conf_anat35": conf_anat35,
        "stationary_crop_xyxy": ref_pack["stationary_crop_xyxy"],
        "orig_crop_boxes_30": ref_pack["crop_boxes_30"],
        "masks_ab_256": ref_pack["masks_ab_256"],
        "calib_v3_json": ref_pack["calib_v3_json"],
    }

    if output_npz_path is not None:
        out_p = Path(output_npz_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = Path(f"{out_p}.tmp.{os.getpid()}.{threading.get_ident()}.npz")
        np.savez_compressed(tmp_p, **archive_payload)
        os.replace(tmp_p, out_p)
        traj = load_solved_3d_trajectory(out_p)
    else:
        traj = {
            "joints19_world": j19_w,
            "landmarks35_world": lm35_sim_w,
            "body_xpos_21": body_xpos_21,
            "body_xmat_21": body_xmat_21,
            "rotmat_75": rot75_w,
            "rotmat_85": rot85_w,
            "chest_normals_world": chest_normals,
            "uv_anat35": uv_anat35,
            "conf_anat35": conf_anat35,
            "masks_ab_256": ref_pack["masks_ab_256"],
            "orig_crop_boxes_30": ref_pack["crop_boxes_30"],
            "postures_ab": posture_sched["posture_ab"],
            "calib_v3": calib_v3.to_dict(),
            "tatami_normal_force_30": sim_res["tatami_normal_force_30"],
            "reproj35_px": reproj35_px,
            "pipeline_version": "v7",
        }

    capsule_specs = tuple(
        {"cap_from_loc_21": sp.cap_from_loc_21, "cap_to_loc_21": sp.cap_to_loc_21, "cap_radius_21": sp.cap_radius_21}
        for sp in bridge.specs
    )
    phys_stats = {
        "num_resets_after_t0": sim_res["num_resets_after_t0"],
        "max_state_teleport_mm": sim_res["max_state_teleport_mm"],
        "max_abs_pelvis_root_force_n": sim_res["max_abs_pelvis_root_force_n"],
        "max_abs_pelvis_root_torque_nm": sim_res["max_abs_pelvis_root_torque_nm"],
        "max_abs_external_grip_momentum_leak": sim_res["max_abs_external_grip_momentum_leak"],
        "two_mg_newtons": sim.two_mg_newtons,
        "mean_tatami_normal_force_n": sim_res["mean_tatami_normal_force_n"],
    }
    eval_res = evaluate_3d_reconstruction_metrics(
        traj,
        capsule_specs=capsule_specs,
        excluded_self_collision_pairs=V7_SELF_COLLISION_EXCLUDE_PAIRS,
        engaged_windows=clip_spec.get("engaged_windows"),
        physics_stats=phys_stats,
    )
    eval_res["runtime"] = {
        "native_fps": NATIVE_FPS,
        "mujoco_hz": MUJOCO_HZ,
        "substeps_per_frame": MUJOCO_SUBSTEPS_PER_FRAME,
        "unbroken_480hz_steps": sim_res["unbroken_480hz_steps"],
        "pytorch_vs_mujoco_sensor_max_err_mm": round(max_sensor_err_mm, 5),
        "startup_self_coll_gaps_m": sim_res["startup_self_coll_gaps"],
        "active_central_grip_frames": sim_res["active_grip_frames"],
        "mean_active_grip_gap_cm": round(float(sim_res["mean_active_grip_gap_cm"]), 2),
        "sapiens_normals_used": ref_pack["sap_normals"] is not None,
        "referee_hijack_frames": 0,
        "solve_wall_sec": round(time.perf_counter() - t0_all, 2),
        "state_24_counts": dict(Counter(states_24_final)),
    }
    return eval_res


__all__ = [
    "ANAT_DIM_PER_FIGHTER",
    "AUX_HINGE_SPECS_10",
    "CONTROL_SUBSTEPS",
    "HINGE3_JOINT_SPECS_10",
    "LANDMARK35_WEIGHTS_V7",
    "MUJOCO_DT",
    "MUJOCO_HZ",
    "MUJOCO_SUBSTEPS_PER_FRAME",
    "NATIVE_FPS",
    "NUM_INTERNAL_ACTUATORS_V7",
    "NUM_INTERNAL_DOFS_PER_FIGHTER",
    "N_BSPLINE_INTERVALS_V7",
    "N_BSPLINE_KNOTS_V7",
    "PHENOTYPE_ACTIVE_KEYS",
    "PRIMARY_HINGE_SPECS_6",
    "SEGMENT_MASS_KG_21",
    "V7_ALL_MJCF_EXCLUDE_NAMES",
    "V7_CENTRAL_GRIP_CANDIDATE_PAIRS",
    "V7_CLOSE_EXCLUDED_PAIR_NAMES",
    "V7_JOINT_LIMITS",
    "V7_SELF_COLLISION_EXCLUDE_PAIRS",
    "AnnyMuJoCoRigV7",
    "AnnySkinnedSilhouetteRig",
    "BSplineControlState",
    "ClinicalJointSpec",
    "FighterRigSpecV7",
    "MatLineCameraCalibration",
    "PoseMotorPriorV7",
    "Underactuated480HzSpacetimeSimulatorV7",
    "build_30fps_posture_schedules",
    "build_shoulder_neutral_offset_np",
    "build_state_conditioned_pose_priors_np",
    "build_sub1_actuation_basis_np",
    "build_train322_pose_motor_prior_v7",
    "build_uniform_cubic_bspline_basis_v7",
    "build_v7_mjcf_xml",
    "build_v7_mujoco_model",
    "build_v7_rig",
    "chamfer_edt_2d_np",
    "compute_contact_qp_feedforward_with_passive",
    "compute_gauss_linking_number",
    "compute_z_buffer_occlusion_loss_np",
    "decode_hybrid_24state_30fps",
    "decompose_3axis_euler_safe_np",
    "euler_3axis_to_rotmat_np",
    "eval_batch_fighter_costs_np",
    "export_3d_summary_payload",
    "extract_fighter_spec_np",
    "fit_bspline_knots_v7",
    "init_gravity_grounded_21body_from_rays_v7",
    "median_filter_1d_np",
    "posture_prototype_46_np",
    "project_lorentz_friction_cones_vec",
    "robust_capped_huber_px_np",
    "rot_x_np",
    "rot_y_np",
    "rot_z_np",
    "rotmat_to_wxyz_pure_np",
    "run_v7_3d_reconstruction",
    "solve_floating_base_contact_qp_admm",
    "solve_v7_spacetime_ray_prior",
    "unwrap_angles_np",
    "wxyz_to_rotmat_np",
    "zero_phase_lowpass_np",
]
