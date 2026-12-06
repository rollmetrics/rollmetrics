"""Unit tests for the 5-stage streaming CV + coupled IBJJF match-state cascade."""

from __future__ import annotations

import numpy as np
from rollmetrics.video.streaming_state_cascade import (
    CausalIBJJFGestureHead,
    CoupledMatchStateMachine,
    PoseObservables,
    extract_athlete_pose_observables,
    extract_ibjjf_rulebook_features,
)


def _make_ref_kp133(*, right_raised: bool = False, both_horiz: bool = False) -> tuple[np.ndarray, np.ndarray]:
    kp = np.zeros((133, 2), dtype=np.float32)
    sc = np.ones(133, dtype=np.float32) * 0.9
    kp[0] = [100.0, 50.0]   # nose
    kp[5] = [80.0, 80.0]    # l_shoulder
    kp[6] = [120.0, 80.0]   # r_shoulder
    kp[11] = [85.0, 150.0]  # l_hip
    kp[12] = [115.0, 150.0] # r_hip
    if both_horiz:
        kp[7] = [40.0, 80.0]
        kp[9] = [5.0, 80.0]
        kp[8] = [160.0, 80.0]
        kp[10] = [195.0, 80.0]
    elif right_raised:
        kp[7] = [75.0, 115.0]
        kp[9] = [75.0, 145.0]
        kp[8] = [145.0, 75.0]
        kp[10] = [145.0, 25.0]
    else:
        kp[7] = [75.0, 115.0]
        kp[9] = [75.0, 145.0]
        kp[8] = [125.0, 115.0]
        kp[10] = [125.0, 145.0]
    return kp, sc


def test_extract_ibjjf_features_parou_and_raised() -> None:
    kp_p, sc_p = _make_ref_kp133(both_horiz=True)
    fp = extract_ibjjf_rulebook_features(kp_p, sc_p)
    assert fp["parou_geom"] > 0.7

    kp_r, sc_r = _make_ref_kp133(right_raised=True)
    fr = extract_ibjjf_rulebook_features(kp_r, sc_r)
    assert fr["sig_arm_is_right"] == 1.0
    assert fr["sig_wr_above_sh"] > 0.5


def test_causal_gesture_head_detects_parou_and_points() -> None:
    head = CausalIBJJFGestureHead()
    kp_p, sc_p = _make_ref_kp133(both_horiz=True)
    fp = extract_ibjjf_rulebook_features(kp_p, sc_p)
    out = {}
    for _ in range(4):
        out = head.update(fp)
    assert out["top_class"] == "PAROU"
    assert out["confidence"] > 0.5


def test_coupled_state_machine_blocks_illegal_and_double_scores() -> None:
    fsm = CoupledMatchStateMachine()
    standing = PoseObservables(both_upright=True, top_athlete="none")
    ground_b = PoseObservables(both_upright=False, top_athlete="athlete_b")

    # Illegal +4 while STANDING is blocked
    assert fsm.step(1.0, standing, "4_PTS", 0.80, "right") is None
    assert fsm.pts_right == 0

    # Sweep +2 transitions to GUARD and scores 2
    t1 = fsm.step(5.0, ground_b, "2_PTS", 0.70, "right")
    assert t1 is not None and t1["event"] == "SWEEP" and fsm.pts_right == 2

    # Mount +4 transitions to MOUNT and scores 4 (total 6)
    t2 = fsm.step(8.0, ground_b, "4_PTS", 0.75, "right")
    assert t2 is not None and t2["event"] == "MOUNT" and fsm.pts_right == 6

    # Duplicate Mount +4 without escape is blocked by Art. 4 lock
    assert fsm.step(12.0, ground_b, "4_PTS", 0.85, "right") is None
    assert fsm.pts_right == 6

    # Point deduction reverts last +4
    fsm.step(15.0, ground_b, "POINT_DEDUCTION", 0.80, "right")
    assert fsm.pts_right == 2
    assert fsm.deduction_count == 1


def test_extract_athlete_pose_observables_top_detection() -> None:
    kp_top = np.zeros((17, 2), dtype=np.float32)
    kp_bot = np.zeros((17, 2), dtype=np.float32)
    sc = np.ones(17, dtype=np.float32) * 0.9
    kp_top[5:7] = [[100, 300], [140, 300]]
    kp_top[11:13] = [[105, 380], [135, 380]]
    kp_top[15:17] = [[105, 430], [135, 430]]
    kp_bot[5:7] = [[100, 420], [140, 420]]
    kp_bot[11:13] = [[105, 450], [135, 450]]
    kp_bot[15:17] = [[105, 470], [135, 470]]
    obs = extract_athlete_pose_observables({"athlete_a": (kp_bot, sc), "athlete_b": (kp_top, sc)}, frame_h=1080)
    assert obs.both_upright is False
    assert obs.top_athlete == "athlete_b"
