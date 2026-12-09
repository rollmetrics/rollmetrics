"""Unit tests for upstream fx2 referee tracking, hand-tile outlier suppression, and raise-arm gating."""

from __future__ import annotations

import numpy as np
import pytest
from rollmetrics.video.feature_cache import ActiveMatRoleTracker
from rollmetrics.video.feature_extractor import candidate_raise_arms
from rollmetrics.video.hand_student import HAND_SPAN_SCALE, StudentHandVote, hand_center_and_span


def _make_ref_kp133() -> tuple[np.ndarray, np.ndarray]:
    """Builds a 133-keypoint referee skeleton with right arm raised and 7 clean hand keypoints."""
    kp = np.zeros((133, 2), dtype=np.float32)
    sc = np.full(133, 0.9, dtype=np.float32)
    kp[0] = [100.0, 50.0]
    kp[5], kp[6] = [80.0, 80.0], [120.0, 80.0]
    kp[11], kp[12] = [85.0, 150.0], [115.0, 150.0]
    kp[7], kp[9] = [75.0, 115.0], [75.0, 145.0]
    kp[8], kp[10] = [145.0, 75.0], [145.0, 25.0]  # right forearm = 50 px
    sc[91:133] = 0.0
    offsets = [(-6, -2), (-4, -8), (-2, -12), (0, -14), (2, -12), (4, -8), (6, -4)]
    for j, (dx, dy) in enumerate(offsets):
        kp[112 + j] = [145.0 + dx, 20.0 + dy]
        sc[112 + j] = 0.9
    return kp, sc


def test_role_tracker_holds_foreground_ref_at_mat_edge_against_background_ref() -> None:
    """When athletes grapple near the right mat edge, the foreground referee must stay locked over a distant mat ref."""
    w, h = 1920, 1080
    tr = ActiveMatRoleTracker()

    # Phase 1: establish foreground center-mat lock (athletes near cx=0.72, foreground ref tid=3201, tiny bg ref tid=3050)
    boxes_init = np.array([
        [1360.0, 200.0, 1540.0, 610.0],  # tid 3201: fg ref, area=0.0356, asp=2.28, cx=0.755, foot=0.565
        [1180.0, 420.0, 1460.0, 640.0],  # tid 200: grappling pair, area=0.0297, asp=0.79, cx=0.688, foot=0.593
        [940.0, 260.0, 1020.0, 495.0],   # tid 3050: distant bg mat ref, area=0.0091, asp=2.94, cx=0.510, foot=0.458
    ], dtype=float)
    for _ in range(18):
        ref_tid, _ = tr.step([3201, 200, 3050], boxes_init, [0.56, 0.20, 0.58], w, h)
    assert ref_tid == 3201

    # Phase 2: athletes roll to the right edge (cx=0.95) and foreground ref stands beside them at cx=0.88
    boxes_edge = np.array([
        [1600.0, 210.0, 1780.0, 605.0],  # tid 3201: fg ref, area=0.0343, cx=0.880, foot=0.560
        [1730.0, 440.0, 1915.0, 650.0],  # tid 200: athletes at right edge, cx=0.949, foot=0.602
        [940.0, 260.0, 1020.0, 495.0],   # tid 3050: distant bg mat ref, area=0.0091, cx=0.510, foot=0.458
    ], dtype=float)
    for _ in range(25):
        ref_tid, roles = tr.step([3201, 200, 3050], boxes_edge, [0.56, 0.20, 0.58], w, h)
        assert ref_tid == 3201
        assert roles[3201] == "referee"


def test_role_tracker_recovers_after_crouch_against_background_bystander() -> None:
    """An established foreground referee who crouches and stands back up should retain lock over a smaller bystander."""
    w, h = 1920, 1080
    tr = ActiveMatRoleTracker()

    # Phase 1: established foreground referee (tid=5) standing next to athletes
    boxes_stand = np.array([
        [1050.0, 340.0, 1185.0, 655.0],  # tid 5: fg ref, area=0.0205, asp=2.33, cx=0.582, foot=0.606
        [1040.0, 560.0, 1240.0, 690.0],  # tid 9: grappling pair, area=0.0125, asp=0.65, cx=0.594, foot=0.639
        [970.0, 410.0, 1038.0, 595.0],   # tid 1341: distant bystander, area=0.0061, asp=2.72, cx=0.523, foot=0.551
    ], dtype=float)
    for _ in range(20):
        ref_tid, _ = tr.step([5, 9, 1341], boxes_stand, [0.42, 0.22, 0.34], w, h)
    assert ref_tid == 5

    # Phase 2: foreground referee crouches for 3 seconds (18 frames)
    boxes_crouch = np.array([
        [1060.0, 460.0, 1255.0, 650.0],  # tid 5: crouching fg ref, area=0.0179, asp=0.97, cx=0.603, foot=0.602
        [1040.0, 560.0, 1240.0, 690.0],  # tid 9: grappling pair
        [970.0, 410.0, 1038.0, 595.0],   # tid 1341: distant bystander
    ], dtype=float)
    for _ in range(18):
        tr.step([5, 9, 1341], boxes_crouch, [0.38, 0.22, 0.34], w, h)

    # Phase 3: foreground referee stands back up and must recover lock within 1 second (6 frames)
    recovered_frames = 0
    for _ in range(6):
        ref_tid, _ = tr.step([5, 9, 1341], boxes_stand, [0.44, 0.22, 0.34], w, h)
        if ref_tid == 5:
            recovered_frames += 1
    assert recovered_frames >= 5


def test_role_tracker_preserves_wide_shot_center_referee() -> None:
    """Wide-shot referees (0.005 frame area) must remain unaffected by foreground scale suppression."""
    w, h = 1280, 720
    tr = ActiveMatRoleTracker()
    boxes = np.array([
        [554.0, 220.0, 600.0, 332.0],   # tid 10: center wide-shot ref (area 0.0056)
        [495.0, 330.0, 605.0, 390.0],   # tid 11: center athletes (area 0.0072)
        [1200.0, 210.0, 1265.0, 440.0],  # tid 99: far-edge adjacent-mat ref
    ], dtype=float)
    for _ in range(25):
        ref_tid, roles = tr.step([10, 11, 99], boxes, [0.44, 0.20, 0.42], w, h)
    assert ref_tid == 10
    assert roles[10] == "referee"
    assert roles[11] == "athlete_a"


def test_hand_center_and_span_rejects_outlier_keypoint_blowup() -> None:
    """A stray RTMW hand keypoint far from the wrist must be trimmed while clean hands stay bit-exact."""
    kp_clean, sc_clean = _make_ref_kp133()
    c_clean, s_clean = hand_center_and_span(kp_clean, sc_clean, "right")
    assert c_clean is not None and s_clean == pytest.approx(12.0)
    assert c_clean[0] == pytest.approx(145.0)

    # Inject a stray outlier hand keypoint 220 px away from the wrist (mimics W08/W10/W18 400+ px blowups)
    kp_noisy, sc_noisy = kp_clean.copy(), sc_clean.copy()
    kp_noisy[119] = [365.0, 220.0]
    sc_noisy[119] = 0.85
    c_noisy, s_noisy = hand_center_and_span(kp_noisy, sc_noisy, "right")
    assert c_noisy is not None and s_noisy is not None
    assert s_noisy == pytest.approx(12.0)
    assert c_noisy[0] == pytest.approx(145.0)
    assert c_noisy[1] == pytest.approx(c_clean[1])


def test_hand_center_and_span_caps_span_and_stabilizes_student_vote() -> None:
    """Verifies physical forearm cap, foreshortened-forearm radial trim, and StudentHandVote tile stability."""
    kp, sc = _make_ref_kp133()
    # Spread all hand keypoints mildly beyond forearm limit (forearm=50 px -> cap 1.30 * 50 = 65 px)
    kp[112] = [110.0, 20.0]
    kp[118] = [195.0, 20.0]
    _, s_capped = hand_center_and_span(kp, sc, "right")
    assert s_capped is not None and s_capped <= 65.0 + 1e-4

    # Foreshortened forearm (<= 5 px) with one extreme radial outlier > 90 px away
    kp_short, sc_short = _make_ref_kp133()
    kp_short[8] = kp_short[10] + np.array([1.0, 1.0], dtype=np.float32)  # forearm ~1.4 px
    kp_short[119] = [320.0, 20.0]
    sc_short[119] = 0.9
    c_short, s_short = hand_center_and_span(kp_short, sc_short, "right")
    assert c_short is not None and s_short is not None
    assert s_short == pytest.approx(12.0)

    # End-to-end StudentHandVote.hand_tile_geometry remains compact when noisy frame starts an episode
    vote = StudentHandVote()
    geom = vote.hand_tile_geometry(kp_short, sc_short, "right", 10.0)
    assert geom is not None
    _center, side = geom
    assert side == pytest.approx(HAND_SPAN_SCALE * 12.0)


def test_candidate_raise_arms_gating_invariants() -> None:
    """Confirms candidate_raise_arms accepts strict, angled, and bent raises while rejecting resting arms."""
    kp, sc = _make_ref_kp133()
    assert candidate_raise_arms(kp, sc, 200, 200) == [("right", True)]

    # Resting arms at sides produce zero candidates
    kp_rest = kp.copy()
    kp_rest[8], kp_rest[10] = [125.0, 115.0], [125.0, 148.0]
    assert candidate_raise_arms(kp_rest, sc, 200, 200) == []

    # Bent-elbow chest/collarbone raise within dy >= -0.10*th is captured as non-strict candidate
    kp_bent = kp_rest.copy()
    kp_bent[7], kp_bent[9] = [60.0, 110.0], [56.0, 82.0]  # elbow below shoulder, wrist near shoulder height
    assert candidate_raise_arms(kp_bent, sc, 200, 200) == [("left", False)]
