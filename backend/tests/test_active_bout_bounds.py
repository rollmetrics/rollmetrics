"""Unit tests for scripts/detect_active_bout_bounds.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from detect_active_bout_bounds import (
    LOCKED_HELDOUT_STREAMS,
    SpendBudgetGuard,
    assert_strict_cal_masked_record,
    extract_primary_bout_window,
    filter_events_by_bout_bounds,
    plan_stage1_sample_times,
)


def _frame(
    t_sec: float,
    *,
    pw: float = 0.03,
    pe: float = 0.03,
    pa: float = 0.88,
    ref_vis: float = 1.0,
    both_pose: float = 1.0,
) -> dict:
    return {
        "t_sec": float(t_sec),
        "stage": "stage1a",
        "p_winner": float(pw),
        "p_empty": float(pe),
        "p_active": float(pa),
        "blocked": False,
        "fx2": {
            "both_pose_frac": float(both_pose),
            "both_upright_frac": 0.1,
            "ref_vis_frac": float(ref_vis),
        },
    }


def test_zero_leakage_and_masked_uri_guards() -> None:
    good = {
        "match_id": "fac_cbjj_hud_XYDpt34co0U_14060",
        "video_id": "XYDpt34co0U",
        "split": "calibration",
        "leakage_check_passed": True,
        "gcs_masked_uri": "gs://bucket/clips/fac_cbjj_hud_XYDpt34co0U_14060/masked_v2.mp4",
    }
    assert assert_strict_cal_masked_record(good) == good["gcs_masked_uri"]

    # Rejects heldout split
    with pytest.raises(ValueError):
        assert_strict_cal_masked_record({**good, "split": "heldout"})

    # Rejects every locked heldout stream
    for vid in LOCKED_HELDOUT_STREAMS:
        with pytest.raises(ValueError):
            assert_strict_cal_masked_record({**good, "video_id": vid})

    # Rejects raw.mp4 or unmasked URI
    with pytest.raises(ValueError):
        assert_strict_cal_masked_record(
            {**good, "gcs_masked_uri": "gs://bucket/clips/foo/raw.mp4"}
        )
    with pytest.raises(ValueError):
        assert_strict_cal_masked_record(
            {**good, "gcs_masked_uri": "gs://bucket/clips/foo/masked_raw.mp4"}
        )


def test_spend_budget_guard_enforces_hard_cap() -> None:
    with pytest.raises(ValueError):
        SpendBudgetGuard(max_budget_usd=0.65)

    guard = SpendBudgetGuard(max_budget_usd=0.01)
    guard.check_can_spend(0.0002)
    cost = guard.record(50_000)  # 50k tokens @ $0.10/1M = $0.005
    assert cost == pytest.approx(0.005, abs=1e-6)
    guard.record(50_000)  # total $0.010
    with pytest.raises(RuntimeError):
        guard.check_can_spend(0.0002)


def test_plan_stage1_sample_times_combines_uniform_early_and_fx2() -> None:
    t = np.arange(0.0, 120.0, 1.0 / 6.0)
    n = len(t)
    ahp = np.ones((n, 2), dtype=bool)
    rhp = np.ones((n,), dtype=bool)
    ab = np.zeros((n, 2, 4), dtype=np.float32)
    # Lying down default (aspect < 1)
    ab[:, :, 2] = 120.0
    ab[:, :, 3] = 60.0
    # Make both athletes upright between 70s and 85s
    up_mask = (t >= 70.0) & (t <= 85.0)
    ab[up_mask, :, 2] = 50.0
    ab[up_mask, :, 3] = 150.0

    fx2 = {"t": t, "ath_has_pose": ahp, "ref_has_kp": rhp, "ath_box": ab}
    ts = plan_stage1_sample_times(120.0, fx2)
    assert len(ts) >= 8
    assert ts == sorted(ts)
    assert all(ts[i + 1] - ts[i] >= 4.99 for i in range(len(ts) - 1))
    # Candidate zone around 76s should have dense midpoint coverage
    assert any(70.0 <= x <= 84.0 for x in ts)


def test_post_bout_winner_hand_raise_trims_second_match() -> None:
    # Primary bout active 4..42s, winner hand-raise at 47s, empty 55..100s, second match 115..165s
    frames = [
        _frame(4.0, pa=0.85),
        _frame(14.0, pa=0.90),
        _frame(28.0, pa=0.88),
        _frame(40.0, pa=0.82),
        _frame(47.0, pw=0.89, pe=0.15, pa=0.02),
        _frame(51.0, pw=0.78, pe=0.65, pa=0.01),
        _frame(65.0, pw=0.05, pe=0.95, pa=0.01, ref_vis=0.0, both_pose=0.0),
        _frame(120.0, pa=0.91),
        _frame(145.0, pa=0.92),
    ]
    res = extract_primary_bout_window(frames, duration_sec=180.0)
    assert res["trimmed_start"] is False
    assert res["trimmed_end"] is True
    assert res["end_reason"] == "post_bout_winner_hand_raise"
    assert res["t_bout_start"] == 0.0
    assert res["t_bout_end"] == 45.0

    evs = [
        {"timestamp_sec": 22.0, "athlete": "A", "points": 2},
        {"timestamp_sec": 129.0, "athlete": "A", "points": 2},
        {"timestamp_sec": 146.0, "athlete": "A", "points": 3},
    ]
    kept, dropped = filter_events_by_bout_bounds(evs, res["t_bout_start"], res["t_bout_end"])
    assert [e["timestamp_sec"] for e in kept] == [22.0]
    assert [e["timestamp_sec"] for e in dropped] == [129.0, 146.0]


def test_pre_bout_previous_match_winner_hand_raise_trims_early_tail() -> None:
    # Previous match ends at t=20s with hand-raise; main match runs 35..170s
    frames = [
        _frame(4.0, pa=0.82),
        _frame(12.0, pa=0.79),
        _frame(20.0, pw=0.92, pe=0.20, pa=0.02),
        _frame(24.0, pw=0.60, pe=0.82, pa=0.01),
        _frame(36.0, pa=0.85),
        _frame(60.0, pa=0.90),
        _frame(90.0, pa=0.88),
        _frame(130.0, pa=0.91),
        _frame(165.0, pa=0.87),
    ]
    res = extract_primary_bout_window(frames, duration_sec=172.0)
    assert res["trimmed_start"] is True
    assert res["start_reason"] == "pre_bout_winner_hand_raise"
    assert res["t_bout_start"] == 26.0
    assert res["trimmed_end"] is False
    assert res["t_bout_end"] == 172.0


def test_pre_bout_initial_empty_mat_lead_in() -> None:
    # Empty mat 4..95s, active bout 110..170s, winner hand raise at 176s
    frames = [
        _frame(4.0, pw=0.04, pe=0.94, pa=0.02, ref_vis=0.0),
        _frame(20.0, pw=0.05, pe=0.96, pa=0.01, ref_vis=0.0),
        _frame(50.0, pw=0.04, pe=0.95, pa=0.02, ref_vis=0.0),
        _frame(95.0, pw=0.06, pe=0.92, pa=0.03, ref_vis=0.5),
        _frame(110.0, pa=0.88),
        _frame(130.0, pa=0.90),
        _frame(150.0, pa=0.85),
        _frame(176.0, pw=0.93, pe=0.20, pa=0.01),
    ]
    res = extract_primary_bout_window(frames, duration_sec=182.0)
    assert res["trimmed_start"] is True
    assert res["start_reason"] == "pre_bout_empty_mat_gap"
    assert res["t_bout_start"] == 97.0
    assert res["trimmed_end"] is True
    assert res["end_reason"] == "post_bout_winner_hand_raise"
    assert res["t_bout_end"] == 174.0


def test_off_camera_edge_grappling_does_not_falsely_truncate() -> None:
    # Regression test for EMwRvVZX3Vg_12834: athletes roll below bottom edge (pe=0.88)
    # while referee stays on-mat watching (ref_vis=1.0, both_pose=0.96) and no winner hand-raise occurs.
    frames = [
        _frame(10.0, pa=0.90),
        _frame(50.0, pa=0.88),
        _frame(120.0, pa=0.91),
        _frame(200.0, pa=0.89),
        _frame(240.0, pw=0.10, pe=0.90, pa=0.08, ref_vis=0.95, both_pose=0.96),
        _frame(260.0, pw=0.12, pe=0.87, pa=0.12, ref_vis=1.00, both_pose=0.96),
        _frame(290.0, pw=0.15, pe=0.91, pa=0.07, ref_vis=1.00, both_pose=0.95),
        _frame(320.0, pw=0.11, pe=0.80, pa=0.20, ref_vis=1.00, both_pose=1.00),
    ]
    res = extract_primary_bout_window(frames, duration_sec=338.0)
    assert res["trimmed_end"] is False
    assert res["t_bout_end"] == 338.0


def test_mid_match_single_frame_spike_never_truncates_active_bout() -> None:
    # Single noisy p_winner=0.78 frame immediately surrounded by active grappling
    frames = [
        _frame(10.0, pa=0.90),
        _frame(30.0, pa=0.88),
        _frame(60.0, pw=0.78, pe=0.10, pa=0.20),
        _frame(64.0, pa=0.91),
        _frame(80.0, pa=0.89),
        _frame(120.0, pa=0.92),
    ]
    res = extract_primary_bout_window(frames, duration_sec=140.0)
    assert res["trimmed_start"] is False
    assert res["trimmed_end"] is False
    assert res["t_bout_start"] == 0.0
    assert res["t_bout_end"] == 140.0


def test_post_bout_vacant_mat_with_departed_referee_trims_cleanly() -> None:
    # Active match 10..60s, then completely empty mat 70..105s with referee gone (ref_vis=0.0)
    frames = [
        _frame(10.0, pa=0.88),
        _frame(30.0, pa=0.91),
        _frame(55.0, pa=0.85),
        _frame(70.0, pw=0.05, pe=0.96, pa=0.01, ref_vis=0.0, both_pose=0.0),
        _frame(85.0, pw=0.04, pe=0.97, pa=0.01, ref_vis=0.0, both_pose=0.0),
        _frame(100.0, pw=0.03, pe=0.95, pa=0.02, ref_vis=0.1, both_pose=0.0),
        _frame(130.0, pa=0.89),
    ]
    res = extract_primary_bout_window(frames, duration_sec=150.0)
    assert res["trimmed_end"] is True
    assert res["end_reason"] == "post_bout_empty_mat_gap"
    assert res["t_bout_end"] == 69.0


def test_mid_match_reset_pause_resuming_within_45s_never_truncates() -> None:
    # Regression guard for xrGlt61mQpU_01464 & XYDpt34co0U_18328: single high p_winner frame
    # during a mid-match reset pause where active grappling resumes within 35s.
    frames = [
        _frame(10.0, pa=0.88),
        _frame(40.0, pa=0.90),
        _frame(180.0, pa=0.85),
        _frame(204.0, pw=0.85, pe=0.87, pa=0.01),
        _frame(208.0, pw=0.02, pe=0.70, pa=0.01),
        _frame(240.0, pa=0.89),
        _frame(320.0, pa=0.92),
        _frame(450.0, pa=0.87),
    ]
    res = extract_primary_bout_window(frames, duration_sec=500.0)
    assert res["trimmed_end"] is False
    assert res["t_bout_end"] == 500.0

