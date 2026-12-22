from __future__ import annotations

import numpy as np
from rollmetrics.rules.schema import AthleteId, EventKind, RawObservedEvent
from rollmetrics.video.analyzer import MatchAnalyzer
from rollmetrics.video.cv_batch_job import (
    aggregate_shard_results,
    compact_shard_summary,
    evaluate_bout_result,
)
from rollmetrics.video.cv_referee_cascade import (
    CascadedRefEvent,
    extract_frame_match_state,
    filter_and_tally_ibjjf_events,
    isolate_center_referee_coco17,
)
from rollmetrics.video.ref_gesture_detector import (
    RefGestureKind,
    detect_cv_vlm_disagreements,
    format_cv_gesture_anchors_for_gemini,
)


def _make_coco17(cx: float, sh_y: float, hip_y: float, ank_y: float, *, standing: bool = True) -> np.ndarray:
    kp = np.zeros((17, 2), dtype=np.float32)
    dx = 25.0 if standing else 95.0
    kp[0] = [cx, sh_y - 30.0]
    kp[5] = [cx - 22.0, sh_y]
    kp[6] = [cx + 22.0, sh_y]
    kp[11] = [cx - 18.0 + dx * 0.2, hip_y]
    kp[12] = [cx + 18.0 + dx * 0.2, hip_y]
    kp[15] = [cx - 18.0 + dx, ank_y]
    kp[16] = [cx + 18.0 + dx, ank_y]
    return kp


def test_frame_match_state_and_nogi_pair_isolation() -> None:
    w, h = 1280, 720
    # Two dark-rashguard No-Gi standing athletes tightly paired near left-center, plus isolated ref on right
    boxes = np.array(
        [
            [360.0, 180.0, 460.0, 560.0],
            [405.0, 185.0, 505.0, 565.0],
            [860.0, 160.0, 960.0, 580.0],
        ],
        dtype=np.float32,
    )
    kpts = np.stack(
        [
            _make_coco17(410.0, 250.0, 390.0, 540.0, standing=True),
            _make_coco17(455.0, 255.0, 395.0, 545.0, standing=True),
            _make_coco17(910.0, 240.0, 390.0, 560.0, standing=True),
        ]
    )
    kconf = np.ones((3, 17), dtype=np.float32) * 0.9
    bconf = np.array([0.92, 0.91, 0.90], dtype=np.float32)

    picked = isolate_center_referee_coco17(
        boxes, kpts, kconf, w, h, frame_bgr=None, boxes_conf=bconf, require_dark_attire=False
    )
    assert picked is not None
    assert picked[0] == 2

    st = extract_frame_match_state(
        10.5, boxes, kpts, kconf, w, h, ref_idx=picked[0], ref_box=picked[1], boxes_conf=bconf
    )
    assert st.phase == "active_standing"
    assert st.athlete_posture == "standing"
    assert st.isolated_ref is True
    assert st.pair_centroid_norm is not None

    # Grounded engagement transitions phase to active_ground
    g_boxes = np.array(
        [
            [320.0, 440.0, 580.0, 580.0],
            [360.0, 450.0, 620.0, 590.0],
            [860.0, 160.0, 960.0, 580.0],
        ],
        dtype=np.float32,
    )
    g_kpts = np.stack(
        [
            _make_coco17(450.0, 480.0, 505.0, 550.0, standing=False),
            _make_coco17(490.0, 485.0, 510.0, 555.0, standing=False),
            _make_coco17(910.0, 240.0, 390.0, 560.0, standing=True),
        ]
    )
    st_g = extract_frame_match_state(
        25.0, g_boxes, g_kpts, kconf, w, h, ref_idx=2, ref_box=(860.0, 160.0, 960.0, 580.0), boxes_conf=bconf
    )
    assert st_g.phase == "active_ground"
    assert st_g.athlete_posture == "grounded"


def test_timeline_uncertainty_flags_and_neon_disagreement() -> None:
    raw_states = [
        extract_frame_match_state(
            2.0,
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, 17, 2), dtype=np.float32),
            np.zeros((0, 17), dtype=np.float32),
            1280,
            720,
        ),
    ]
    st_active = raw_states[0].model_copy(
        update={"t_sec": 12.0, "phase": "active_ground", "athlete_posture": "grounded", "ref_center_norm": (0.7, 0.5)}
    )
    st_parou = raw_states[0].model_copy(
        update={"t_sec": 30.5, "phase": "active_standing", "athlete_posture": "standing", "ref_center_norm": (0.7, 0.5)}
    )
    st_post = raw_states[0].model_copy(
        update={"t_sec": 55.0, "phase": "active_standing", "athlete_posture": "standing", "ref_center_norm": (0.7, 0.5)}
    )

    events = [
        CascadedRefEvent(
            t_start=11.5,
            t_end=13.0,
            duration_sec=1.5,
            kind=RefGestureKind.TWO_FINGERS_VERTICAL.value,
            arm="right",
            wristband_detected=False,
            low_hand_resolution=True,
            uncertainty_flags=["low_hand_resolution", "ref_back_turned_or_occluded"],
        ),
        CascadedRefEvent(
            t_start=30.0,
            t_end=31.0,
            duration_sec=1.0,
            kind=RefGestureKind.PAROU_STOP.value,
            arm="both",
        ),
        CascadedRefEvent(
            t_start=50.0,
            t_end=51.5,
            duration_sec=1.5,
            kind=RefGestureKind.MATCH_END_X_ARMS.value,
            arm="both",
        ),
    ]
    tally = filter_and_tally_ibjjf_events(
        events,
        wristband_arm_observed="right",
        ref_visible_pct=28.0,
        frames_processed=100,
        rtmw_calls=20,
        frame_states=[raw_states[0], st_active, st_parou, st_post],
    )
    assert set(tally.uncertainty_codes) == {
        "low_ref_visibility",
        "low_hand_resolution",
        "wristband_unconfirmed",
        "ref_back_turned_or_occluded",
    }
    phases = [st.phase for st in tally.frame_states]
    assert "parou_reset" in phases
    assert "post_match" in phases
    assert tally.frame_states[1].cum_pts_right == 2

    prompt_txt = format_cv_gesture_anchors_for_gemini(
        tally.events,
        frame_states=tally.frame_states,
        state_transitions=tally.state_transitions,
        uncertainty_codes=tally.uncertainty_codes,
    )
    assert "STAGE-1 MATCH & ATHLETE STATE TIMELINE" in prompt_txt
    assert "CV UNCERTAINTY ADVISORIES" in prompt_txt

    vlm_events = [
        RawObservedEvent(
            timestamp_sec=12.2,
            actor=AthleteId.ATHLETE_A,
            kind=EventKind.GUARD_PASS,
            hold_duration_sec=3.5,
            in_bounds=True,
            confidence=0.9,
        )
    ]
    dis = detect_cv_vlm_disagreements(tally.events, vlm_events)
    assert len(dis) >= 1
    assert dis[0]["code"] == "cv_vlm_disagreement"
    assert dis[0]["timestamp_sec"] == 12.25

    analyzer = MatchAnalyzer()
    _, rec_meta = analyzer.reconcile_cv_tally_with_events(vlm_events, tally)
    assert "cv_vlm_disagreement" in rec_meta["uncertainty_codes"]
    assert len(rec_meta["state_transitions"]) >= 2

    shard = evaluate_bout_result(
        {"match_id": "m_test", "hud_template": "ibjjf_hud", "uniform": "nogi", "duration_sec": 60.0, "ground_truth": {"points_a": 2, "points_b": 0}},
        tally,
        wall_sec=10.0,
        target_fps=24.0,
        coarse_to_fine=True,
    )
    comp = compact_shard_summary(shard)
    assert "events" not in comp and "frame_states" not in comp
    assert set(comp["uncertainty_codes"]) == set(tally.uncertainty_codes)
    agg = aggregate_shard_results([comp])
    assert agg["overall"]["uncertainty_flag_counts"]["low_ref_visibility"] == 1


def test_v21_false_xarms_prematch_point_deduction_and_lanczos_crop() -> None:
    from rollmetrics.video.cv_referee_cascade import extract_zoomed_hand_rgb

    # 1. Mid-match false match_end_x_arms (t=37s & t=269s after parou) bypassed when active states & scoring resume
    st_active1 = extract_frame_match_state(
        10.0,
        np.array([[360.0, 440.0, 560.0, 580.0], [400.0, 450.0, 600.0, 590.0]], dtype=np.float32),
        np.stack([_make_coco17(460.0, 480.0, 505.0, 550.0, standing=False), _make_coco17(500.0, 485.0, 510.0, 555.0, standing=False)]),
        np.ones((2, 17), dtype=np.float32) * 0.9,
        1280,
        720,
    )
    st_active_late = [st_active1.model_copy(update={"t_sec": t_val}) for t_val in (290.0, 295.0, 300.0, 450.0)]

    events = [
        # Pre-match FP at t=0.8s before first_active_t=10.0s
        CascadedRefEvent(
            t_start=0.8,
            t_end=1.3,
            duration_sec=0.5,
            kind=RefGestureKind.FOUR_FINGERS_VERTICAL.value,
            arm="right",
            votes={"four_fingers_vertical": 5},
        ),
        # False mid-match X-arms right after parou at t=268.8s
        CascadedRefEvent(t_start=267.6, t_end=268.5, duration_sec=0.9, kind=RefGestureKind.PAROU_STOP.value, arm="both"),
        CascadedRefEvent(t_start=268.8, t_end=269.2, duration_sec=0.4, kind=RefGestureKind.MATCH_END_X_ARMS.value, arm="both"),
        # Real +4 at t=415.6s followed 0.33s later by lowering-phase false point_deduction
        CascadedRefEvent(
            t_start=415.6,
            t_end=416.55,
            duration_sec=0.95,
            kind=RefGestureKind.FOUR_FINGERS_VERTICAL.value,
            arm="right",
            votes={"four_fingers_vertical": 6},
            wristband_detected=True,
        ),
        CascadedRefEvent(
            t_start=416.88,
            t_end=417.32,
            duration_sec=0.44,
            kind=RefGestureKind.POINT_DEDUCTION.value,
            arm="right",
            votes={"point_deduction": 5, "four_fingers_vertical": 1},
            wristband_detected=True,
        ),
    ]
    tally = filter_and_tally_ibjjf_events(events, frame_states=[st_active1, *st_active_late])
    assert tally.dq is False
    assert tally.pts_right == 4
    assert tally.deduction_count == 0

    # 2. Multi-scale Lanczos hand crop with contrast normalization on low-contrast patch
    crop_bgr = np.full((180, 180, 3), 60, dtype=np.uint8)
    crop_bgr[40:70, 50:80] = 95
    kp133 = np.zeros((133, 2), dtype=np.float32)
    kp133[112:133, 0] = np.linspace(50.0, 80.0, 21)
    kp133[112:133, 1] = np.linspace(40.0, 70.0, 21)
    zoomed = extract_zoomed_hand_rgb(crop_bgr, kp133, "right", pad_scale=0.45, contrast_norm=True)
    assert zoomed is not None
    assert min(zoomed.shape[:2]) >= 224
    assert int(zoomed.max()) - int(zoomed.min()) >= 200


def test_v23_wide_angle_ref_distant_4pt_and_wristband_back_swap() -> None:
    from rollmetrics.video.cv_referee_cascade import classify_hand_ibjjf

    # 1. Wide-angle 1080p arena referee (bh/h=0.217, tdy/h=0.060, y2/h=0.64) is isolated cleanly
    w, h = 1920, 1080
    frame = np.full((h, w, 3), 130, dtype=np.uint8)
    frame[455:690, 1150:1240] = 22  # dark referee polo & slacks
    boxes = np.array([[1150.0, 455.0, 1240.0, 690.0]], dtype=np.float32)
    kp = np.zeros((1, 17, 2), dtype=np.float32)
    kp[0, 5], kp[0, 6] = [1180.0, 505.0], [1210.0, 505.0]
    kp[0, 11], kp[0, 12] = [1182.0, 570.0], [1208.0, 570.0]  # tdy = 65px = 0.060*h
    kp[0, 15], kp[0, 16] = [1182.0, 680.0], [1208.0, 680.0]  # full standing legs
    kconf = np.ones((1, 17), dtype=np.float32) * 0.95
    bconf = np.array([0.78], dtype=np.float32)
    picked = isolate_center_referee_coco17(boxes, kp, kconf, w, h, frame_bgr=frame, boxes_conf=bconf)
    assert picked is not None and picked[0] == 0

    # 2. Distant compressed 4-finger raise (spread/palm_len ~ 0.21, hand_span_px=24) stays +4
    pts_4 = [(0.50, 0.85)] * 21
    pts_4[0] = (0.50, 0.85)
    pts_4[1], pts_4[2], pts_4[3], pts_4[4] = (0.44, 0.80), (0.40, 0.74), (0.37, 0.68), (0.44, 0.68)
    for idx_f, (mcp, pip, dip, tip) in enumerate(((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))):
        xf = 0.43 + idx_f * 0.045  # spread=0.045, palm_len=0.21 -> ratio=0.214
        pts_4[mcp], pts_4[pip], pts_4[dip], pts_4[tip] = (xf, 0.64), (xf, 0.54), (xf, 0.43), (xf, 0.30)
    assert classify_hand_ibjjf(pts_4)[0] == "point_deduction"
    assert classify_hand_ibjjf(pts_4, hand_span_px=24.0)[0] == "four_fingers_vertical"

    # 3. Back-turned COCO arm swap + full-length 3rd-penalty non-synthesis keeps score 0-6 instead of 4-4
    evs = [
        CascadedRefEvent(
            t_start=12.0,
            t_end=13.2,
            duration_sec=1.2,
            kind=RefGestureKind.PENALTY_FIST.value,
            arm="right",
            wristband_detected=True,
        ),
        CascadedRefEvent(
            t_start=88.0,
            t_end=89.4,
            duration_sec=1.4,
            kind=RefGestureKind.TWO_FINGERS_VERTICAL.value,
            arm="right",
            wristband_detected=False,
            uncertainty_flags=["ref_back_turned_or_occluded"],
        ),
        CascadedRefEvent(
            t_start=150.0,
            t_end=151.8,
            duration_sec=1.8,
            kind=RefGestureKind.FOUR_FINGERS_VERTICAL.value,
            arm="left",
            wristband_detected=False,
        ),
        CascadedRefEvent(t_start=200.0, t_end=201.2, duration_sec=1.2, kind=RefGestureKind.PENALTY_FIST.value, arm="left"),
        CascadedRefEvent(t_start=220.0, t_end=221.2, duration_sec=1.2, kind=RefGestureKind.PENALTY_FIST.value, arm="left"),
        CascadedRefEvent(t_start=240.0, t_end=241.2, duration_sec=1.2, kind=RefGestureKind.PENALTY_FIST.value, arm="left"),
    ]
    tally = filter_and_tally_ibjjf_events(evs, wristband_arm_observed="right")
    assert tally.pts_right == 0
    assert tally.pts_left == 6


def test_v24_chroma_safe_dark_attire_and_tail_winner_raise() -> None:
    from rollmetrics.video.cv_referee_cascade import compute_referee_attire_ratios

    # Cool-lit black polo reflecting blue tatami (BGR=(44, 32, 21) -> V=44, S=133) counts as dark suit, not blue gi
    cool_black = np.full((24, 24, 3), (44, 32, 21), dtype=np.uint8)
    dark_r, white_r, blue_r = compute_referee_attire_ratios(cool_black)
    assert dark_r > 0.90 and blue_r == 0.0 and white_r == 0.0

    # Real royal blue gi (BGR=(155, 65, 22) -> V=155, S=219) still counts as blue gi
    royal_blue = np.full((24, 24, 3), (155, 65, 22), dtype=np.uint8)
    d_b, _, b_b = compute_referee_attire_ratios(royal_blue)
    assert b_b > 0.90 and d_b == 0.0

    # Standing post-match winner raise in final 26s (no later ground phase) is suppressed
    st_g = extract_frame_match_state(
        180.0,
        np.array([[360.0, 440.0, 560.0, 580.0], [400.0, 450.0, 600.0, 590.0]], dtype=np.float32),
        np.stack([_make_coco17(460.0, 480.0, 505.0, 550.0, standing=False), _make_coco17(500.0, 485.0, 510.0, 555.0, standing=False)]),
        np.ones((2, 17), dtype=np.float32) * 0.9,
        1280,
        720,
    )
    st_end = st_g.model_copy(update={"t_sec": 612.0, "phase": "active_standing", "athlete_posture": "standing"})
    evs = [
        CascadedRefEvent(
            t_start=182.0,
            t_end=184.0,
            duration_sec=2.0,
            kind=RefGestureKind.TWO_FINGERS_VERTICAL.value,
            arm="right",
            votes={"two_fingers_vertical": 9},
        ),
        CascadedRefEvent(
            t_start=610.0,
            t_end=611.2,
            duration_sec=1.2,
            kind=RefGestureKind.THREE_FINGERS_VERTICAL.value,
            arm="left",
            votes={"three_fingers_vertical": 6},
        ),
    ]
    t_res = filter_and_tally_ibjjf_events(evs, frame_states=[st_g, st_end])
    assert t_res.pts_right == 2
    assert t_res.pts_left == 0

    t_frozen = filter_and_tally_ibjjf_events([], frames_processed=60, ref_visible_pct=99.0, frozen_camera_feed=True)
    assert "frozen_camera_feed" in t_frozen.uncertainty_codes



