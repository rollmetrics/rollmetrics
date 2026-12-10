"""Unit tests for the 5-stage streaming CV + closed IBJJF v6.1 match-state cascade."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from rollmetrics.video.live_session import LiveRefereeSession
from rollmetrics.video.streaming_state_cascade import (
    LIFECYCLE_STATES,
    POSITION_STATES,
    CausalIBJJFGestureHead,
    CoupledMatchStateMachine,
    PoseObservables,
    extract_athlete_pose_observables,
    extract_ibjjf_rulebook_features,
    mask_opponent_pixels,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_ref_kp133(*, right_raised: bool = False, both_horiz: bool = False) -> tuple[np.ndarray, np.ndarray]:
    kp = np.zeros((133, 2), dtype=np.float32)
    sc = np.ones(133, dtype=np.float32) * 0.9
    kp[0] = [100.0, 50.0]
    kp[5] = [80.0, 80.0]
    kp[6] = [120.0, 80.0]
    kp[11] = [85.0, 150.0]
    kp[12] = [115.0, 150.0]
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


def test_causal_gesture_head_detects_parou() -> None:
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

    assert fsm.step(1.0, standing, "4_PTS", 0.80, "right") is None
    assert fsm.pts_right == 0

    t1 = fsm.step(5.0, ground_b, "2_PTS", 0.70, "right")
    assert t1 is not None and t1["event"] == "SWEEP" and fsm.pts_right == 2

    t2 = fsm.step(8.0, ground_b, "4_PTS", 0.75, "right")
    assert t2 is not None and t2["event"] == "MOUNT" and fsm.pts_right == 6

    # Duplicate Mount +4 without escape is blocked by Art. 4 lock
    assert fsm.step(12.0, ground_b, "4_PTS", 0.85, "right") is None
    assert fsm.pts_right == 6

    # Point deduction reverts last +4
    fsm.step(15.0, ground_b, "POINT_DEDUCTION", 0.80, "right")
    assert fsm.pts_right == 2
    assert fsm.deduction_count == 1


def test_closed_ibjjf_clocks_stabilization_and_stalling_cascade() -> None:
    assert {"TURTLE", "SCRAMBLE", "SUBMISSION_LOCKED", "DOUBLE_GUARD_PULL"}.issubset(POSITION_STATES)
    assert {"PAUSED_OOB", "PAUSED_GI_ADJUST", "ENDED_SUBMISSION", "ENDED_DQ"}.issubset(LIFECYCLE_STATES)

    fsm = CoupledMatchStateMachine()
    # Lost before 3.0s -> +1 Adv and SCRAMBLE
    assert fsm.tick_stabilization(1.5, target_pos="MOUNT", arm="right", held=True, t_sec=1.5) is None
    adv_tr = fsm.tick_stabilization(0.5, target_pos=None, arm="right", held=False, t_sec=2.0)
    assert adv_tr is not None and fsm.adv_right == 1 and fsm.position == "SCRAMBLE"

    # Held >= 3.0s -> commits +4 Mount
    assert fsm.tick_stabilization(1.5, target_pos="MOUNT", arm="right", held=True, t_sec=4.0) is None
    pts_tr = fsm.tick_stabilization(1.6, target_pos="MOUNT", arm="right", held=True, t_sec=5.6)
    assert pts_tr is not None and fsm.pts_right == 4 and fsm.position == "MOUNT"

    # 4-step Art. 7 stalling cascade: Warn -> +1 Adv -> +2 Pts -> DQ
    fsm.apply_penalty_cascade("left", 10.0)
    assert fsm.pen_left == 1 and fsm.adv_right == 1 and fsm.pts_right == 4
    fsm.apply_penalty_cascade("left", 30.0)
    assert fsm.pen_left == 2 and fsm.adv_right == 2
    fsm.apply_penalty_cascade("left", 50.0)
    assert fsm.pen_left == 3 and fsm.pts_right == 6
    fsm.apply_penalty_cascade("left", 70.0)
    assert fsm.pen_left == 4 and fsm.dq is True and fsm.lifecycle == "ENDED_DQ"


def test_mask_opponent_pixels_blanks_polygon() -> None:
    img = np.full((100, 100, 3), 255, dtype=np.uint8)
    poly = np.array([[20, 20], [60, 20], [60, 60], [20, 60]], dtype=np.float32)
    masked = mask_opponent_pixels(img, poly, fill_value=114)
    assert int(masked[40, 40, 0]) == 114
    assert int(masked[5, 5, 0]) == 255


def test_live_session_ingests_streaming_cv_step() -> None:
    from rollmetrics.rules.schema import AthleteId

    session = LiveRefereeSession(profile="local")
    ground = PoseObservables(both_upright=False, top_athlete="athlete_a")
    hud = session.ingest_streaming_cv_step(10.0, ground, "4_PTS", 0.85, "right")
    assert hud["model_used"] == "streaming_cv_cascade"
    assert session.engine.scores[AthleteId.ATHLETE_A].points == 4
    assert len(hud["recent_events"]) == 1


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


def test_benchmark_manifests_valid() -> None:
    micro = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/entangled_state_microbench.jsonl"
    held = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_heldout.jsonl"
    if not (micro.is_file() and held.is_file()):
        pytest.skip("Private scoreboard_v2 manifests not present in public checkout")
    micro_rows = [json.loads(line) for line in micro.read_text(encoding="utf-8").splitlines() if line.strip()]
    held_rows = [json.loads(line) for line in held.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(micro_rows) == 10
    assert len(held_rows) == 252
    assert all(r["split"] == "heldout" for r in held_rows)


def test_point_deduction_before_any_score_is_ignored() -> None:
    fsm = CoupledMatchStateMachine()
    fsm.position = "GUARD"
    assert fsm.step(10.0, PoseObservables(), "POINT_DEDUCTION", 0.9, "right") is None
    assert (fsm.pts_right, fsm.pts_left, fsm.deduction_count) == (0, 0, 0)
