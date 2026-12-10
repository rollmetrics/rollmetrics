"""Unit tests for the Pure-CV Temporal IBJJF State-Graph Gesture Classifier & DP Score Decoder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from rollmetrics.video.cv_batch_job import evaluate_bout_result
from rollmetrics.video.feature_cache import BoutFeatureBuilder, BoutFeatures
from rollmetrics.video.temporal_match_decoder import (
    CORE_FEAT_DIM,
    P4_BOUT_DELTA_DIM,
    P4_FEAT_DIM,
    P4_HEAD_DIM,
    P4_SEQ_CHANNELS,
    P4_VAL_DIM,
    P6_FEAT_DIM,
    P7_FEAT_DIM,
    P7_INV4_DIM,
    SEQ_BASE_CHANNELS,
    SEQ_CHANNELS,
    SG_FEAT_DIM,
    VAL_FEAT_DIM,
    NumpyTemporalEnsemble,
    NumpyTemporalEpisodeClassifier,
    SoftIBJJFStateGraph,
    TemporalDecoderSettings,
    apply_cross_arm_cooccurrence_potentials,
    apply_pillar7_coverage_guard,
    apply_soft_state_graph_potentials,
    build_bout_p4_head_inputs,
    build_bout_p7_head_inputs,
    cluster_arm_episodes,
    compute_pillar4_kinematics,
    compute_pillar7_coverage,
    conv1d_dilated_np,
    decode_joint_order_bayes,
    exact_dp_arm_posterior,
    extract_candidate_episodes,
    extract_occluded_position_episodes,
    legal_median,
    score_bout_with_temporal_decoder,
)


def _make_ref_pose(
    *,
    right_up: bool = False,
    left_up: bool = False,
    parou_t_pose: bool = False,
    frontal: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Builds a synthetic 133-keypoint RTMW skeleton inside a 240x400 referee crop."""
    kp = np.zeros((133, 2), dtype=np.float32)
    sc = np.full(133, 0.85, dtype=np.float32)
    kp[0] = [120.0, 60.0]  # nose
    # Facing camera: left shoulder (5) at x=150, right shoulder (6) at x=90
    kp[5] = [150.0, 110.0] if frontal else [121.0, 110.0]
    kp[6] = [90.0, 110.0] if frontal else [119.0, 110.0]
    kp[11] = [145.0, 220.0]
    kp[12] = [95.0, 220.0]
    kp[15] = [145.0, 360.0]
    kp[16] = [95.0, 360.0]

    # Default neutral arms down
    kp[7] = [160.0, 165.0]
    kp[9] = [162.0, 215.0]
    kp[8] = [80.0, 165.0]
    kp[10] = [78.0, 215.0]

    if parou_t_pose:
        kp[7] = [185.0, 112.0]
        kp[9] = [225.0, 112.0]
        kp[8] = [55.0, 112.0]
        kp[10] = [15.0, 112.0]
    else:
        if right_up:
            kp[8] = [75.0, 95.0]
            kp[10] = [72.0, 35.0]
        if left_up:
            kp[7] = [165.0, 95.0]
            kp[9] = [168.0, 35.0]

    # Hand keypoints clustered around wrists
    for idx in range(91, 112):
        kp[idx] = kp[9] + np.array([(idx - 100) * 0.6, -4.0], dtype=np.float32)
    for idx in range(112, 133):
        kp[idx] = kp[10] + np.array([(idx - 122) * 0.6, -4.0], dtype=np.float32)
    return kp, sc


def _make_athlete_pose(center_x: float, top_y: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    kp = np.zeros((17, 2), dtype=np.float32)
    sc = np.full(17, 0.80, dtype=np.float32)
    kp[5] = [center_x - 25.0, top_y + 0.15 * height]
    kp[6] = [center_x + 25.0, top_y + 0.15 * height]
    kp[11] = [center_x - 20.0, top_y + 0.55 * height]
    kp[12] = [center_x + 20.0, top_y + 0.55 * height]
    kp[15] = [center_x - 20.0, top_y + 0.95 * height]
    kp[16] = [center_x + 20.0, top_y + 0.95 * height]
    return kp, sc


def _build_synthetic_bout() -> BoutFeatures:
    """Builds a 90-frame (15s at 6 fps) synthetic bout with grappling, stabilization, a raise, and Parou."""
    builder = BoutFeatureBuilder()
    w, h = 1280, 720
    thumb = np.zeros((18, 32, 3), dtype=np.uint8)

    for k in range(90):
        t_sec = round(k / 6.0, 4)
        # Frames 0..11: standing apart (PRE_MATCH -> STANDING)
        # Frames 12..55: entangled ground grappling (stabilizes >= 3.0s)
        # Frames 36..44: foreground referee raises RIGHT arm with +3 student signal
        # Frames 56..63: Parou T-pose stoppage
        # Frames 72..75: distant tiny adjacent-mat referee track raises left arm (Pillar 6 outlier)
        if k < 12:
            box_a = [380.0, 220.0, 500.0, 560.0]
            box_b = [740.0, 220.0, 860.0, 560.0]
            pose_a = _make_athlete_pose(440.0, 220.0, 340.0)
            pose_b = _make_athlete_pose(800.0, 220.0, 340.0)
        else:
            # Ground side-control entanglement; frames 48..51 drop athlete pose to test belief carry-forward
            box_a = [480.0, 380.0, 740.0, 540.0]
            box_b = [500.0, 420.0, 770.0, 565.0]
            has_p = not (48 <= k <= 51)
            pose_a = _make_athlete_pose(600.0, 390.0, 120.0) if has_p else None
            pose_b = _make_athlete_pose(625.0, 435.0, 110.0) if has_p else None

        is_fg_raise = 36 <= k <= 44
        is_parou = 56 <= k <= 61
        is_bg_outlier = 72 <= k <= 75

        if is_bg_outlier:
            # Tiny distant adjacent-mat referee box while a larger foreground dark track exists in dets
            ref_tid = 99
            rbox = [1080.0, 120.0, 1120.0, 200.0]
            rcrop = [1060, 100, 1140, 220]
            kp, sc = _make_ref_pose(left_up=True)
            kp = kp * np.array([80.0 / 240.0, 120.0 / 400.0], dtype=np.float32)
            dets = [
                {"xyxy": rbox, "tid": 99, "conf": 0.85, "dark": 0.45},
                {"xyxy": [520.0, 160.0, 680.0, 560.0], "tid": 1, "conf": 0.94, "dark": 0.48},
                {"xyxy": box_a, "tid": 2, "conf": 0.90, "dark": 0.10},
                {"xyxy": box_b, "tid": 3, "conf": 0.90, "dark": 0.12},
            ]
        else:
            ref_tid = 1
            rbox = [520.0, 160.0, 680.0, 560.0]
            rcrop = [480, 140, 720, 540]
            # Frame 40 simulates a 1-frame side-profile turn to test frontal-weighted arm resolution
            kp, sc = _make_ref_pose(
                right_up=is_fg_raise,
                parou_t_pose=is_parou,
                frontal=(k != 40),
            )
            dets = [
                {"xyxy": rbox, "tid": 1, "conf": 0.95, "dark": 0.48},
                {"xyxy": box_a, "tid": 2, "conf": 0.91, "dark": 0.10},
                {"xyxy": box_b, "tid": 3, "conf": 0.90, "dark": 0.12},
            ]

        raises = []
        if is_fg_raise:
            raises.append({
                "arm": "left" if k == 40 else "right",
                "zoom_ok": True,
                "mp_lms": None,
                "tile_ok": True,
                "tile_center": (552.0, 175.0),
                "tile_side": 72.0,
                "pv": np.array([0.05, 0.88, 0.07], dtype=np.float32),
                "ps": np.array([0.86, 0.04, 0.02, 0.04, 0.04], dtype=np.float32),
                "emb": np.ones(768, dtype=np.float16) * 0.05,
            })
        elif is_bg_outlier:
            raises.append({
                "arm": "left",
                "zoom_ok": True,
                "mp_lms": None,
                "tile_ok": True,
                "tile_center": (1095.0, 130.0),
                "tile_side": 22.0,
                "pv": np.array([0.80, 0.10, 0.10], dtype=np.float32),
                "ps": np.array([0.65, 0.10, 0.05, 0.10, 0.10], dtype=np.float32),
                "emb": np.zeros(768, dtype=np.float16),
            })

        builder.add_frame({
            "t": t_sec,
            "fi": k * 5,
            "cut_score": 0.01,
            "thumb": thumb,
            "dets": dets,
            "ref_tid": ref_tid,
            "ath": {
                "athlete_a": {"tid": 2, "box": box_a, "src": 1, "pose": pose_a},
                "athlete_b": {"tid": 3, "box": box_b, "src": 1, "pose": pose_b},
            },
            "sam_used": 20 <= k <= 45,
            "ref": {"box": rbox, "crop": rcrop, "lbox": [40.0, 20.0, 200.0, 380.0], "kp": kp, "sc": sc},
            "raises": raises,
        })

    return builder.build({"match_id": "test_bout_01", "fps": 6.0, "frame_hw": [h, w]})


def _make_dummy_classifier() -> NumpyTemporalEpisodeClassifier:
    tab_dim = CORE_FEAT_DIM + P6_FEAT_DIM + SG_FEAT_DIM
    rng = np.random.default_rng(7)
    conv1_w = (rng.standard_normal((24, SEQ_CHANNELS, 3)) * 0.05).astype(np.float32)
    conv2_w = (rng.standard_normal((24, 24, 3)) * 0.05).astype(np.float32)
    conv3_w = (rng.standard_normal((16, 24, 3)) * 0.05).astype(np.float32)
    fc1_w = np.zeros((32, tab_dim + 32), dtype=np.float32)
    # Route core_feats[7] (ps_mean[0]) strongly positively and p6_feats[10] (alt_fg_dark_frac) negatively
    fc1_w[0, 7] = 3.5
    fc1_w[0, CORE_FEAT_DIM + 10] = -4.0
    fc1_b = np.zeros(32, dtype=np.float32)
    fc_det_w = np.zeros((1, 32), dtype=np.float32)
    fc_det_w[0, 0] = 2.2
    fc_det_b = np.array([-1.2], dtype=np.float32)

    weights = {
        "tab_mu": np.zeros((1, tab_dim), dtype=np.float32),
        "tab_sd": np.ones((1, tab_dim), dtype=np.float32),
        "conv1_w": conv1_w,
        "conv1_b": np.zeros(24, dtype=np.float32),
        "conv2_w": conv2_w,
        "conv2_b": np.zeros(24, dtype=np.float32),
        "conv3_w": conv3_w,
        "conv3_b": np.zeros(16, dtype=np.float32),
        "fc1_w": fc1_w,
        "fc1_b": fc1_b,
        "fc_det_w": fc_det_w,
        "fc_det_b": fc_det_b,
        "fc_val_w": np.zeros((3, VAL_FEAT_DIM), dtype=np.float32),
        "fc_val_b": np.zeros(3, dtype=np.float32),
    }
    meta = {
        "model": "temporal_decoder_v1_test",
        "use_p6": True,
        "use_sg": True,
        "use_tcn": True,
        "emb_dim": 0,
        "cal_alpha": 1.2,
        "cal_beta": 0.0,
        "q_floor": 0.10,
        "event_threshold": 0.40,
        "decoder": "joint_bayes",
    }
    return NumpyTemporalEpisodeClassifier(weights=weights, meta=meta)


def test_soft_ibjjf_state_graph_lifecycle_stabilization_and_pose_dropout() -> None:
    bf = _build_synthetic_bout()
    sg = SoftIBJJFStateGraph.run_on_arrays(bf.arrays, bf.frame_hw, fps=6.0)

    assert sg.lifecycle.shape == (bf.n_frames, 4)
    assert sg.position.shape == (bf.n_frames, 9)
    assert np.allclose(np.sum(sg.lifecycle, axis=1), 1.0, atol=1e-4)
    assert np.allclose(np.sum(sg.position, axis=1), 1.0, atol=1e-4)

    # Opening frames favor STANDING; mid-bout entangled frames accumulate >= 3.0s IBJJF stabilization
    assert sg.dominant_position_at(4) == "STANDING"
    assert float(np.max(sg.stab_sec[30:46])) >= 3.0

    # Pose dropout frames (48..51) retain ground belief rather than resetting to STANDING
    assert float(sg.position[50, 0]) < 0.25

    # Parou T-pose window (56..61) triggers Parou count and raises reset_evidence_between
    assert sg.parou_count >= 1
    assert sg.reset_evidence_between(6.0, 11.0) > 0.55

    # Empty BoutFeatures handled cleanly
    empty_bf = BoutFeatureBuilder().build({"fps": 6.0, "frame_hw": [720, 1280]})
    empty_sg = SoftIBJJFStateGraph.run_on_arrays(empty_bf.arrays, empty_bf.frame_hw, fps=6.0)
    assert len(empty_sg.lifecycle) == 0
    assert empty_sg.dominant_position_at(0) == "STANDING"


def test_pillar6_multimat_detection_and_frontal_arm_resolution() -> None:
    bf = _build_synthetic_bout()
    episodes, _ = extract_candidate_episodes(bf.arrays, bf.frame_hw, fps=6.0, merge_gap_sec=1.8)
    # Frame 40's 1-frame left-arm flicker merges or resolves cleanly; foreground episode resolves to right
    fg_eps = [ep for ep in episodes if ep.t0 < 10.0 and ep.n_r >= 4]
    bg_eps = [ep for ep in episodes if ep.t0 > 11.5]
    assert len(fg_eps) == 1
    assert fg_eps[0].arm == "right"
    assert not fg_eps[0].p6_outlier
    assert len(bg_eps) == 1
    assert bg_eps[0].p6_outlier


def test_exact_dp_legal_support_and_joint_order_bayes_optimality() -> None:
    clusters = cluster_arm_episodes([
        (0, 10.0, np.array([0.30, 0.50, 0.10, 0.10])),
        (1, 12.0, np.array([0.40, 0.45, 0.10, 0.05])),  # within 4.5s refractory window -> merged into 1 cluster
        (2, 35.0, np.array([0.20, 0.10, 0.60, 0.10])),
    ])
    assert len(clusters) == 2
    dist = exact_dp_arm_posterior(clusters, max_pts=24)
    assert abs(float(np.sum(dist)) - 1.0) < 1e-9
    assert dist[1] == 0.0  # 1 point is impossible under IBJJF rules

    # Symmetric uncertain case: P_R(0)=0.6, P_R(2)=0.4 and P_L(0)=0.6, P_L(2)=0.4
    p_r = np.zeros(10, dtype=np.float64)
    p_l = np.zeros(10, dtype=np.float64)
    p_r[0], p_r[2] = 0.60, 0.40
    p_l[0], p_l[2] = 0.60, 0.40
    assert (legal_median(p_r), legal_median(p_l)) == (0, 0)

    jr, jl = decode_joint_order_bayes(p_r, p_l)
    assert sorted((jr, jl)) == [0, 2]

    def _expected_best_side_mae(a: int, b: int) -> float:
        tot = 0.0
        for r in range(len(p_r)):
            for l_s in range(len(p_l)):
                loss = 0.5 * min(abs(a - r) + abs(b - l_s), abs(a - l_s) + abs(b - r))
                tot += float(p_r[r] * p_l[l_s]) * loss
        return tot

    assert _expected_best_side_mae(jr, jl) < _expected_best_side_mae(0, 0) - 0.25


def test_soft_state_graph_potentials_discount_unreset_duplicate_pins() -> None:
    bf = _build_synthetic_bout()
    episodes, sg = extract_candidate_episodes(bf.arrays, bf.frame_hw, fps=6.0)
    ep0 = episodes[0]
    # Duplicate +3 cluster 6s later during continuous ground hold without Parou (t=6.0 -> t=7.0)
    ep_dup = extract_candidate_episodes(bf.arrays, bf.frame_hw, fps=6.0)[0][0]
    ep_dup.t0 = ep0.t0 + 1.0
    ep_list = [ep0, ep_dup]
    raw_cls = [
        {"best_ei": 0, "t0": ep0.t0, "p4": np.array([0.25, 0.05, 0.65, 0.05])},
        {"best_ei": 1, "t0": ep_dup.t0, "p4": np.array([0.30, 0.05, 0.60, 0.05])},
    ]
    adj = apply_soft_state_graph_potentials(raw_cls, ep_list, sg, dup_pin_discount=0.40)
    # Second unreset +3 pin is softly discounted but not hard-zeroed
    assert 0.05 < (1.0 - float(adj[1]["p4"][0])) < (1.0 - float(raw_cls[1]["p4"][0]))


def test_numpy_classifier_save_load_and_end_to_end_scoring(tmp_path: Path) -> None:
    x = np.ones((2, 4, 8), dtype=np.float32)
    w = np.ones((3, 4, 3), dtype=np.float32) * 0.25
    b = np.array([0.1, -0.1, 0.2], dtype=np.float32)
    y = conv1d_dilated_np(x, w, b, dilation=2)
    assert y.shape == (2, 3, 8)

    clf = _make_dummy_classifier()
    ckpt = tmp_path / "temporal_test.npz"
    clf.save(ckpt)
    loaded = NumpyTemporalEpisodeClassifier.load(ckpt)

    bf = _build_synthetic_bout()
    tally, extras = score_bout_with_temporal_decoder(
        bf, loaded, TemporalDecoderSettings(decoder="joint_bayes", event_threshold=0.40)
    )
    assert tally.pts_right == 3
    assert tally.pts_left == 0
    assert tally.parou_count >= 1
    assert extras["n_episodes"] >= 2

    # Point transitions carry integer pts while Parou transition omits pts so eval_event_level --tally stays clean
    pt_trs = [tr for tr in tally.state_transitions if "pts" in tr]
    parou_trs = [tr for tr in tally.state_transitions if tr.get("event") == "PAROU"]
    assert len(pt_trs) == 1
    assert pt_trs[0]["pts"] == 3
    assert pt_trs[0]["event"] == "GUARD_PASS"
    assert len(parou_trs) >= 1
    assert "pts" not in parou_trs[0]

    shard_rec = evaluate_bout_result(
        {"match_id": "test_bout_01", "hud_template": "ibjjf_hud", "duration_sec": 15.0, "ground_truth": {"points_a": 3, "points_b": 0}},
        tally,
        wall_sec=0.01,
        target_fps=6.0,
        coarse_to_fine=False,
    )
    assert shard_rec["exact_pts"] is True
    assert shard_rec["pts_mae_best_side"] == 0.0


def test_fx2_dual_arm_episodes_and_wide_shot_non_outlier() -> None:
    builder = BoutFeatureBuilder()
    w, h = 1280, 720
    thumb = np.zeros((18, 32, 3), dtype=np.uint8)
    kp_dual, sc_dual = _make_ref_pose(right_up=True, left_up=True)
    # Scale skeleton down into an 80x130 wide-shot referee crop
    kp_wide = kp_dual * np.array([80.0 / 240.0, 130.0 / 400.0], dtype=np.float32)

    for k in range(18):
        t_sec = round(k / 6.0, 4)
        # Wide-shot active mat: athletes ~0.0065 area, referee ~0.0058 area right next to them
        box_a = [510.0, 330.0, 610.0, 390.0]
        box_b = [535.0, 345.0, 635.0, 405.0]
        rbox = [550.0, 235.0, 598.0, 347.0]  # 48x112 -> area = 0.00583 (< 0.0085), rh_vs_ath > 0.85
        rcrop = [535, 225, 615, 355]
        raises = []
        if 6 <= k <= 12:
            raises.extend([
                {
                    "arm": "left",
                    "strict": True,
                    "zoom_ok": True,
                    "mp_lms": None,
                    "tile_ok": True,
                    "tile_center": (585.0, 245.0),
                    "tile_side": 44.0,
                    "pv": np.array([0.85, 0.10, 0.05], dtype=np.float32),
                    "ps": np.array([0.88, 0.03, 0.03, 0.03, 0.03], dtype=np.float32),
                    "emb": np.zeros(768, dtype=np.float16),
                },
                {
                    "arm": "right",
                    "strict": True,
                    "zoom_ok": True,
                    "mp_lms": None,
                    "tile_ok": True,
                    "tile_center": (558.0, 245.0),
                    "tile_side": 44.0,
                    "pv": np.array([0.10, 0.10, 0.80], dtype=np.float32),
                    "ps": np.array([0.12, 0.68, 0.05, 0.05, 0.10], dtype=np.float32),
                    "emb": np.zeros(768, dtype=np.float16),
                },
            ])
        builder.add_frame({
            "t": t_sec,
            "fi": k * 5,
            "cut_score": 0.01,
            "thumb": thumb,
            "dets": [
                {"xyxy": rbox, "tid": 1, "conf": 0.90, "dark": 0.45},
                {"xyxy": box_a, "tid": 2, "conf": 0.88, "dark": 0.10},
                {"xyxy": box_b, "tid": 3, "conf": 0.87, "dark": 0.15},
            ],
            "ref_tid": 1,
            "ath": {
                "athlete_a": {"tid": 2, "box": box_a, "src": 1, "pose": None},
                "athlete_b": {"tid": 3, "box": box_b, "src": 1, "pose": None},
            },
            "sam_used": False,
            "ref": {"box": rbox, "crop": rcrop, "lbox": [15.0, 10.0, 63.0, 122.0], "kp": kp_wide, "sc": sc_dual},
            "raises": raises,
        })

    bf = builder.build({"match_id": "wide_dual_01", "fps": 6.0, "frame_hw": [h, w]})
    episodes, _ = extract_candidate_episodes(bf.arrays, bf.frame_hw, fps=6.0)
    assert len(episodes) == 2
    by_arm = {ep.arm: ep for ep in episodes}
    assert set(by_arm) == {"left", "right"}
    assert by_arm["left"].n_r == 7 and by_arm["right"].n_r == 7
    assert by_arm["left"].p_pts_mean > 0.80 and by_arm["right"].p_pts_mean < 0.20
    # Commensurate wide-shot active-mat referee is NOT flagged as a background multi-mat outlier
    assert not by_arm["left"].p6_outlier
    assert not by_arm["right"].p6_outlier
    # Simultaneous dual-arm strict features are populated cleanly
    assert by_arm["left"].strict_frac == 1.0
    assert by_arm["left"].dual_strict_frac == 1.0
    assert by_arm["left"].core_feats.shape == (CORE_FEAT_DIM,)
    assert by_arm["left"].seq.shape[0] == SEQ_CHANNELS


def test_active_raise_trimming_and_multi_peak_valley_splitting() -> None:
    builder = BoutFeatureBuilder()
    w, h = 1280, 720
    thumb = np.zeros((18, 32, 3), dtype=np.uint8)
    kp_r, sc_r = _make_ref_pose(right_up=True)

    for k in range(66):
        t_sec = round(k / 6.0, 4)
        box_a = [480.0, 380.0, 740.0, 540.0]
        box_b = [500.0, 420.0, 770.0, 565.0]
        rbox = [520.0, 160.0, 680.0, 560.0]
        rcrop = [480, 140, 720, 540]
        raises = []
        # Continuous 9.0s episode (frames 6..60 = 1.0s..10.0s):
        #   6..11 (1.0..1.83s): loose hover pre-tail (strict=False, p_pts=0.03)
        #  12..18 (2.0..3.0s):  Peak 1 (+2 Sweep, strict=True, p_pts=0.88)
        #  19..28 (3.17..4.67s): loose bent-forearm valley (strict=False, p_pts=0.02)
        #  29..36 (4.83..6.0s): Peak 2 (+4 Mount, strict=True, p_pts=0.91)
        #  37..59 (6.17..9.83s): loose trailing hover tail (strict=False, p_pts=0.03)
        if 6 <= k <= 59:
            if 12 <= k <= 18:
                is_strict = True
                pv = np.array([0.90, 0.05, 0.05], dtype=np.float32)
                ps = np.array([0.88, 0.03, 0.03, 0.03, 0.03], dtype=np.float32)
            elif 29 <= k <= 36:
                is_strict = True
                pv = np.array([0.05, 0.05, 0.90], dtype=np.float32)
                ps = np.array([0.91, 0.03, 0.02, 0.02, 0.02], dtype=np.float32)
            else:
                is_strict = False
                pv = np.array([0.34, 0.33, 0.33], dtype=np.float32)
                ps = np.array([0.03, 0.25, 0.02, 0.50, 0.20], dtype=np.float32)
            raises.append({
                "arm": "right",
                "strict": is_strict,
                "zoom_ok": True,
                "mp_lms": None,
                "tile_ok": True,
                "tile_center": (552.0, 175.0),
                "tile_side": 70.0,
                "pv": pv,
                "ps": ps,
                "emb": np.zeros(768, dtype=np.float16),
            })

        builder.add_frame({
            "t": t_sec,
            "fi": k * 5,
            "cut_score": 0.01,
            "thumb": thumb,
            "dets": [
                {"xyxy": rbox, "tid": 1, "conf": 0.95, "dark": 0.48},
                {"xyxy": box_a, "tid": 2, "conf": 0.90, "dark": 0.10},
                {"xyxy": box_b, "tid": 3, "conf": 0.90, "dark": 0.12},
            ],
            "ref_tid": 1,
            "ath": {
                "athlete_a": {"tid": 2, "box": box_a, "src": 1, "pose": None},
                "athlete_b": {"tid": 3, "box": box_b, "src": 1, "pose": None},
            },
            "sam_used": True,
            "ref": {"box": rbox, "crop": rcrop, "lbox": [40.0, 20.0, 200.0, 380.0], "kp": kp_r, "sc": sc_r},
            "raises": raises,
        })

    bf = builder.build({"match_id": "trim_split_01", "fps": 6.0, "frame_hw": [h, w]})
    episodes, _ = extract_candidate_episodes(bf.arrays, bf.frame_hw, fps=6.0)
    assert len(episodes) == 2
    ep_sweep, ep_mount = episodes[0], episodes[1]
    assert 1.8 <= ep_sweep.t_award <= 3.1
    assert 4.7 <= ep_mount.t_award <= 6.1
    assert ep_sweep.t1 < 4.0 and ep_mount.t1 < 7.0  # long dead trailing tail trimmed away
    assert float(ep_sweep.pv_wmean[0]) > 0.80
    assert float(ep_mount.pv_wmean[2]) > 0.80
    assert ep_sweep.p_pts_top3 > 0.85 and ep_mount.p_pts_top3 > 0.88


def test_value_aware_peak_nms_preserves_ibjjf_combo_and_prevents_flicker_chaining() -> None:
    # 1) Low-prob flicker at t=12.5s between strong same-value peaks at t=10.0s and t=14.8s must NOT chain them
    chained_test = cluster_arm_episodes(
        [
            (0, 10.0, np.array([0.15, 0.75, 0.05, 0.05])),
            (1, 12.5, np.array([0.95, 0.03, 0.01, 0.01])),
            (2, 14.8, np.array([0.18, 0.72, 0.05, 0.05])),
        ],
        refractory_sec=3.6,
        diff_val_refractory_sec=2.6,
    )
    assert [c["best_ei"] for c in chained_test] == [0, 2]

    # 2) Rapid IBJJF positional progression (+2 Sweep at t=20.0s -> +4 Mount at t=23.1s, dt=3.1s >= 2.6s) is kept,
    #    while a duplicate +2 echo at t=22.0s (dt=2.0s < 3.6s) is suppressed
    combo_test = cluster_arm_episodes(
        [
            (0, 20.0, np.array([0.12, 0.78, 0.05, 0.05])),
            (1, 22.0, np.array([0.45, 0.45, 0.05, 0.05])),
            (2, 23.1, np.array([0.10, 0.04, 0.06, 0.80])),
        ],
        refractory_sec=3.6,
        diff_val_refractory_sec=2.6,
    )
    assert [c["best_ei"] for c in combo_test] == [0, 2]
    dist = exact_dp_arm_posterior(combo_test, max_pts=12)
    assert legal_median(dist) == 6


def test_cross_arm_cooccurrence_potentials_suppress_weaker_simultaneous_arm() -> None:
    r_cl = [
        {"best_ei": 0, "t0": 30.0, "p4": np.array([0.18, 0.70, 0.07, 0.05])},
    ]
    l_cl = [
        {"best_ei": 1, "t0": 30.4, "p4": np.array([0.42, 0.48, 0.05, 0.05])},
        {"best_ei": 2, "t0": 48.0, "p4": np.array([0.25, 0.10, 0.60, 0.05])},
    ]
    r_adj, l_adj = apply_cross_arm_cooccurrence_potentials(r_cl, l_cl, cooccur_sec=2.0, suppress_strength=0.72)
    # Dominant right arm at t=30.0 and isolated left arm at t=48.0 remain untouched
    assert np.allclose(r_adj[0]["p4"], r_cl[0]["p4"])
    assert np.allclose(l_adj[1]["p4"], l_cl[1]["p4"])
    # Simultaneous weaker left arm at t=30.4 has its point mass strongly discounted
    q_before = 1.0 - float(l_cl[0]["p4"][0])
    q_after = 1.0 - float(l_adj[0]["p4"][0])
    assert 0.05 < q_after < 0.55 * q_before
    assert abs(float(np.sum(l_adj[0]["p4"])) - 1.0) < 1e-9


def test_supervised_emb_projection_inference_in_numpy_classifier(tmp_path: Path) -> None:
    emb_dim = 8
    tab_dim = CORE_FEAT_DIM + P6_FEAT_DIM + SG_FEAT_DIM
    rng = np.random.default_rng(19)
    weights = {
        "tab_mu": np.zeros((1, tab_dim), dtype=np.float32),
        "tab_sd": np.ones((1, tab_dim), dtype=np.float32),
        "conv1_w": (rng.standard_normal((24, SEQ_CHANNELS, 3)) * 0.05).astype(np.float32),
        "conv1_b": np.zeros(24, dtype=np.float32),
        "conv2_w": (rng.standard_normal((24, 24, 3)) * 0.05).astype(np.float32),
        "conv2_b": np.zeros(24, dtype=np.float32),
        "conv3_w": (rng.standard_normal((16, 24, 3)) * 0.05).astype(np.float32),
        "conv3_b": np.zeros(16, dtype=np.float32),
        "fc1_w": (rng.standard_normal((32, tab_dim + 32 + emb_dim)) * 0.05).astype(np.float32),
        "fc1_b": np.zeros(32, dtype=np.float32),
        "fc_det_w": (rng.standard_normal((1, 32)) * 0.1).astype(np.float32),
        "fc_det_b": np.array([0.2], dtype=np.float32),
        "fc_val_w": (rng.standard_normal((3, VAL_FEAT_DIM + emb_dim)) * 0.05).astype(np.float32),
        "fc_val_b": np.zeros(3, dtype=np.float32),
        "pca_mean": np.zeros((1, 768), dtype=np.float32),
        "pca_comp": (rng.standard_normal((768, emb_dim)) * 0.05).astype(np.float32),
    }
    meta = {
        "model": "temporal_decoder_v2_emb_test",
        "use_p6": True,
        "use_sg": True,
        "use_tcn": True,
        "emb_dim": emb_dim,
        "seq_base_channels": SEQ_BASE_CHANNELS,
        "val_residual_scale": 0.35,
        "cal_alpha": 1.05,
        "cal_beta": 0.0,
        "q_floor": 0.08,
        "event_threshold": 0.42,
        "decoder": "joint_bayes",
    }
    clf = NumpyTemporalEpisodeClassifier(weights=weights, meta=meta)
    ckpt = tmp_path / "temporal_v2_emb8.npz"
    clf.save(ckpt)
    loaded = NumpyTemporalEpisodeClassifier.load(ckpt)

    bf = _build_synthetic_bout()
    episodes, _ = extract_candidate_episodes(bf.arrays, bf.frame_hw, fps=6.0)
    assert len(episodes) >= 2
    # Exercise both has_tile=True and has_tile=False branches with emb_dim > 0
    episodes[-1].has_tile = False
    preds = loaded.predict_episodes(episodes)
    assert len(preds) == len(episodes)
    for p4 in preds:
        assert p4.shape == (4,)
        assert np.all(p4 >= 0.0)
        assert abs(float(np.sum(p4)) - 1.0) < 1e-5


def test_pillar4_scale_invariant_kinematics_bystander_rejection_and_stabilization_clocks() -> None:
    def _build_kin_bout(scale: float) -> BoutFeatures:
        builder = BoutFeatureBuilder()
        w, h = int(1280 * scale), int(720 * scale)
        thumb = np.full((18, 32, 3), 90, dtype=np.uint8)
        for k in range(132):  # 22.0s at 6 fps
            t_sec = round(k / 6.0, 4)
            if k < 24:
                # 0..4s: Both standing upright apart
                box_a = [380.0 * scale, 220.0 * scale, 500.0 * scale, 560.0 * scale]
                box_b = [680.0 * scale, 220.0 * scale, 800.0 * scale, 560.0 * scale]
                pa = _make_athlete_pose(440.0 * scale, 220.0 * scale, 340.0 * scale)
                pb = _make_athlete_pose(740.0 * scale, 220.0 * scale, 340.0 * scale)
                pa = (
                    np.array([[415.0, 270.0], [465.0, 270.0]] * 8 + [[440.0, 540.0]], dtype=np.float32)[:17] * 0 + pa[0],
                    pa[1],
                )
            elif k < 66:
                # 4..11s: Takedown into Athlete A top dominant Side Control / Back Control (>= 3.0s)
                box_a = [500.0 * scale, 360.0 * scale, 760.0 * scale, 500.0 * scale]
                box_b = [505.0 * scale, 420.0 * scale, 765.0 * scale, 560.0 * scale]
                kp_a, sc_a = _make_athlete_pose(620.0 * scale, 365.0 * scale, 120.0 * scale)
                kp_b, sc_b = _make_athlete_pose(625.0 * scale, 425.0 * scale, 120.0 * scale)
                # Scale shoulder/hip horizontal offsets proportionally so geometry is strictly zoom-scaled
                kp_a[5], kp_a[6] = [595.0 * scale, 385.0 * scale], [645.0 * scale, 385.0 * scale]
                kp_a[11], kp_a[12] = [600.0 * scale, 435.0 * scale], [640.0 * scale, 435.0 * scale]
                kp_b[5], kp_b[6] = [600.0 * scale, 445.0 * scale], [650.0 * scale, 445.0 * scale]
                kp_b[11], kp_b[12] = [605.0 * scale, 495.0 * scale], [645.0 * scale, 495.0 * scale]
                pa, pb = (kp_a, sc_a), (kp_b, sc_b)
            elif k < 108:
                # 11..18s: Sweep reversal -> Athlete B now on top with aligned back-control shoulders (>= 3.0s)
                box_a = [505.0 * scale, 430.0 * scale, 765.0 * scale, 565.0 * scale]
                box_b = [500.0 * scale, 355.0 * scale, 760.0 * scale, 495.0 * scale]
                kp_a, sc_a = _make_athlete_pose(625.0 * scale, 435.0 * scale, 120.0 * scale)
                kp_b, sc_b = _make_athlete_pose(620.0 * scale, 360.0 * scale, 120.0 * scale)
                kp_a[5], kp_a[6] = [600.0 * scale, 455.0 * scale], [650.0 * scale, 455.0 * scale]
                kp_a[11], kp_a[12] = [605.0 * scale, 505.0 * scale], [645.0 * scale, 505.0 * scale]
                kp_b[5], kp_b[6] = [595.0 * scale, 380.0 * scale], [645.0 * scale, 380.0 * scale]
                kp_b[11], kp_b[12] = [600.0 * scale, 430.0 * scale], [640.0 * scale, 430.0 * scale]
                pa, pb = (kp_a, sc_a), (kp_b, sc_b)
            else:
                # 18..22s: Merged wide ground box in slot A + distant upright bystander in slot B (zero contact)
                box_a = [480.0 * scale, 420.0 * scale, 780.0 * scale, 550.0 * scale]
                box_b = [1120.0 * scale, 160.0 * scale, 1210.0 * scale, 500.0 * scale]
                pa, pb = None, None

            if k < 24:
                kp_a, sc_a = pa
                kp_b, sc_b = pb
                kp_a[5], kp_a[6] = [415.0 * scale, 270.0 * scale], [465.0 * scale, 270.0 * scale]
                kp_a[11], kp_a[12] = [420.0 * scale, 405.0 * scale], [460.0 * scale, 405.0 * scale]
                kp_a[15], kp_a[16] = [420.0 * scale, 540.0 * scale], [460.0 * scale, 540.0 * scale]
                kp_b[5], kp_b[6] = [715.0 * scale, 270.0 * scale], [765.0 * scale, 270.0 * scale]
                kp_b[11], kp_b[12] = [720.0 * scale, 405.0 * scale], [760.0 * scale, 405.0 * scale]
                kp_b[15], kp_b[16] = [720.0 * scale, 540.0 * scale], [760.0 * scale, 540.0 * scale]
                pa, pb = (kp_a, sc_a), (kp_b, sc_b)

            # Referee is off-camera during frames 36..102 to test Pillar 4b occluded transition candidate extraction
            ref_vis = not (36 <= k <= 102)
            kp_r, sc_r = _make_ref_pose()
            builder.add_frame({
                "t": t_sec,
                "fi": k * 5,
                "cut_score": 0.004,
                "thumb": thumb,
                "dets": [],
                "ref_tid": 1 if ref_vis else -1,
                "ath": {
                    "athlete_a": {"tid": 2, "box": box_a, "src": 1, "pose": pa},
                    "athlete_b": {"tid": 3, "box": box_b, "src": 1, "pose": pb},
                },
                "sam_used": False,
                "ref": (
                    {"box": [540.0 * scale, 160.0 * scale, 700.0 * scale, 560.0 * scale], "crop": [500, 140, 740, 540], "lbox": [40.0, 20.0, 200.0, 380.0], "kp": kp_r, "sc": sc_r}
                    if ref_vis
                    else None
                ),
                "raises": [],
            })
        return builder.build({"match_id": f"kin_scale_{scale}", "fps": 6.0, "frame_hw": [h, w]})

    bf_half = _build_kin_bout(0.5)
    bf_double = _build_kin_bout(2.0)
    kin_half = compute_pillar4_kinematics(bf_half.arrays, bf_half.frame_hw, fps=6.0)
    kin_double = compute_pillar4_kinematics(bf_double.arrays, bf_double.frame_hw, fps=6.0)

    # Strict resolution / zoom invariance across 4x spatial scaling (0.5x vs 2.0x)
    assert np.allclose(kin_half.hip_dy, kin_double.hip_dy, atol=1e-4)
    assert np.allclose(kin_half.sh_cos, kin_double.sh_cos, atol=1e-4)
    assert np.allclose(kin_half.takedown_stab_sec, kin_double.takedown_stab_sec, atol=1e-4)
    assert np.allclose(kin_half.sweep_stab_sec, kin_double.sweep_stab_sec, atol=1e-4)
    assert np.allclose(kin_half.pass_pin_stab_sec, kin_double.pass_pin_stab_sec, atol=1e-4)
    assert np.array_equal(kin_half.bystander_pair, kin_double.bystander_pair)

    # Verify IBJJF 3.0s stabilization clocks and bystander rejection fire in expected phases
    assert float(np.max(kin_half.takedown_stab_sec[24:66])) >= 3.0
    assert float(np.max(kin_half.sweep_stab_sec[66:108])) >= 3.0
    assert float(np.max(kin_half.mount_back_stab_sec[30:108])) >= 3.0
    assert bool(np.any(kin_half.bystander_pair[120:]))

    # Verify Pillar 4b referee-occluded candidate extraction during ref_tid == -1
    sg = SoftIBJJFStateGraph.run_on_arrays(bf_half.arrays, bf_half.frame_hw, fps=6.0)
    cov = compute_pillar7_coverage(bf_half.arrays, bf_half.frame_hw, fps=6.0, p4_kin=kin_half)
    occ_eps = extract_occluded_position_episodes(bf_half.arrays, bf_half.frame_hw, 6.0, sg, kin_half, cov, [])
    assert len(occ_eps) >= 1
    assert all(ep.is_occluded_pos_candidate for ep in occ_eps)
    assert all(ep.p4_feats.shape == (P4_FEAT_DIM,) and ep.p4_val_feats.shape == (P4_VAL_DIM,) for ep in occ_eps)


def test_pillar7_shot_boundary_cutaway_replay_and_terminal_winner_guard() -> None:
    builder = BoutFeatureBuilder()
    w, h = 1280, 720
    # Base blue-gray mat thumbnail with HUD-masked black top strip
    base_mat = np.zeros((18, 32, 3), dtype=np.uint8)
    base_mat[3:, :] = np.array([135, 95, 70], dtype=np.uint8)

    def _fg_thumb(step_i: int) -> np.ndarray:
        th = base_mat.copy()
        c0 = 6 + (step_i % 14)
        r0 = 6 + ((step_i // 2) % 6)
        th[r0 : r0 + 4, c0 : c0 + 5] = np.array([25, 40, 235], dtype=np.uint8)
        th[r0 + 1 : r0 + 4, max(0, c0 - 3) : c0 + 1] = np.array([240, 240, 240], dtype=np.uint8)
        return th

    # 252 frames = 42.0s at 6 fps
    for k in range(252):
        t_sec = round(k / 6.0, 4)
        cut_sc = 0.003
        if k in (132, 156, 198, 222):
            cut_sc = 0.16  # Hard shot boundaries at 22s, 26s, 33s, 37s

        is_cutaway = 132 <= k < 156  # 22..26s: bright non-mat sponsor graphic card + zero athletes
        is_replay = 156 <= k < 198   # 26..33s: same-angle instant replay of frames 36..78 (6..13s)
        is_mid_td_raise = 48 <= k <= 54   # 8..9s: mid-match standing takedown raise (grappling resumes after!)
        is_term_win_raise = 232 <= k <= 242  # 38.7..40.3s: terminal still-standing winner hand raise

        if is_cutaway:
            th = np.full((18, 32, 3), 245, dtype=np.uint8)
            th[:3, :] = 0
            ath_a, ath_b = None, None
            ref_d = None
            ref_tid = -1
        else:
            src_k = (k - 156 + 36) if is_replay else k
            th = _fg_thumb(src_k)
            if k < 56 or k >= 222:
                # Standing separated athletes
                box_a = [390.0, 220.0, 500.0, 560.0]
                box_b = [760.0, 220.0, 870.0, 560.0]
                pa = _make_athlete_pose(445.0, 220.0, 340.0)
                pb = _make_athlete_pose(815.0, 220.0, 340.0)
            else:
                # Active ground grappling (56..131 and 198..221) so mid-match raise has resumed ground work
                box_a = [500.0, 390.0, 750.0, 535.0]
                box_b = [515.0, 425.0, 765.0, 565.0]
                pa = _make_athlete_pose(620.0, 395.0, 125.0)
                pb = _make_athlete_pose(635.0, 430.0, 120.0)
            ath_a = {"tid": 2, "box": box_a, "src": 1, "pose": pa}
            ath_b = {"tid": 3, "box": box_b, "src": 1, "pose": pb}
            # Referee stands between the two athletes; right wrist (kp[10] + crop_x = 72 + 440 = 512) sits next to Athlete A shoulder
            rbox = [530.0, 170.0, 690.0, 560.0]
            rcrop = [440, 150, 680, 550]
            kp_r, sc_r = _make_ref_pose(right_up=(is_mid_td_raise or is_term_win_raise or (168 <= k <= 174)))
            ref_d = {"box": rbox, "crop": rcrop, "lbox": [90.0, 20.0, 250.0, 390.0], "kp": kp_r, "sc": sc_r}
            ref_tid = 1

        raises = []
        if is_mid_td_raise or is_term_win_raise or (168 <= k <= 174):
            raises.append({
                "arm": "right",
                "strict": True,
                "zoom_ok": True,
                "mp_lms": None,
                "tile_ok": True,
                "tile_center": (512.0, 185.0),
                "tile_side": 70.0,
                "pv": np.array([0.88, 0.07, 0.05], dtype=np.float32),
                "ps": np.array([0.90, 0.03, 0.02, 0.02, 0.03], dtype=np.float32),
                "emb": np.zeros(768, dtype=np.float16),
            })

        builder.add_frame({
            "t": t_sec,
            "fi": k * 5,
            "cut_score": cut_sc,
            "thumb": th,
            "dets": [],
            "ref_tid": ref_tid,
            "ath": {"athlete_a": ath_a, "athlete_b": ath_b},
            "sam_used": False,
            "ref": ref_d,
            "raises": raises,
        })

    bf = builder.build({"match_id": "p7_guard_test", "fps": 6.0, "frame_hw": [h, w]})
    kin = compute_pillar4_kinematics(bf.arrays, bf.frame_hw, fps=6.0)
    cov = compute_pillar7_coverage(bf.arrays, bf.frame_hw, fps=6.0, p4_kin=kin)

    assert int(cov.shot_id[-1]) >= 4
    assert float(np.mean(cov.cutaway_score[134:154])) > 0.50
    assert float(np.max(cov.replay_score[158:196])) >= 0.75
    assert float(np.max(cov.winner_raise_cue[232:243])) >= 0.65

    episodes, _ = extract_candidate_episodes(bf.arrays, bf.frame_hw, fps=6.0, p4_kin=kin, p7_cov=cov)
    assert len(episodes) == 3
    ep_mid, ep_rep, ep_win = episodes[0], episodes[1], episodes[2]
    # Mid-match standing takedown raise (followed by ground grappling) MUST NOT be discounted!
    assert ep_mid.p7_guard_discount == 1.0
    # Replay raise and terminal post-match winner raise MUST both be strongly discounted!
    assert ep_rep.p7_guard_discount < 0.45
    assert ep_win.p7_guard_discount < 0.45

    raw_clusters = [
        {"best_ei": 0, "t0": ep_mid.t0, "p4": np.array([0.15, 0.75, 0.05, 0.05])},
        {"best_ei": 1, "t0": ep_rep.t0, "p4": np.array([0.15, 0.75, 0.05, 0.05])},
        {"best_ei": 2, "t0": ep_win.t0, "p4": np.array([0.15, 0.75, 0.05, 0.05])},
    ]
    guarded = apply_pillar7_coverage_guard(raw_clusters, episodes, guard_strength=0.85)
    assert np.allclose(guarded[0]["p4"], raw_clusters[0]["p4"])
    assert (1.0 - float(guarded[1]["p4"][0])) < 0.35
    assert (1.0 - float(guarded[2]["p4"][0])) < 0.35


def test_pillar8_multi_member_numpy_ensemble_logit_and_prob_averaging(tmp_path: Path) -> None:
    emb_dim = 8
    p4_hd = P4_HEAD_DIM
    p7_hd = 2
    tab_dim = CORE_FEAT_DIM + P6_FEAT_DIM + SG_FEAT_DIM
    rng = np.random.default_rng(123)

    weights: dict[str, np.ndarray] = {
        "tab_mu": np.zeros((1, tab_dim), dtype=np.float32),
        "tab_sd": np.ones((1, tab_dim), dtype=np.float32),
        "pca_mean": np.zeros((1, 768), dtype=np.float32),
        "pca_comp": (rng.standard_normal((768, emb_dim)) * 0.05).astype(np.float32),
        "p4_head_mu": np.zeros((1, 66), dtype=np.float32),
        "p4_head_sd": np.ones((1, 66), dtype=np.float32),
        "p4_head_w": (rng.standard_normal((66, p4_hd)) * 0.08).astype(np.float32),
        "p7_head_mu": np.zeros((1, P7_FEAT_DIM), dtype=np.float32),
        "p7_head_sd": np.ones((1, P7_FEAT_DIM), dtype=np.float32),
        "p7_head_w": (rng.standard_normal((P7_FEAT_DIM, p7_hd)) * 0.08).astype(np.float32),
        "occ_w": np.ones((1, p4_hd + P4_FEAT_DIM), dtype=np.float32) * 0.15,
        "occ_b": np.array([-0.5], dtype=np.float32),
    }
    fc1_in = tab_dim + 32 + p4_hd + p7_hd + emb_dim
    val_in = VAL_FEAT_DIM + p4_hd + emb_dim
    for m_idx in range(3):
        pref = f"m{m_idx}_"
        weights.update({
            f"{pref}conv1_w": (rng.standard_normal((24, SEQ_CHANNELS, 3)) * 0.05).astype(np.float32),
            f"{pref}conv1_b": np.zeros(24, dtype=np.float32),
            f"{pref}conv2_w": (rng.standard_normal((24, 24, 3)) * 0.05).astype(np.float32),
            f"{pref}conv2_b": np.zeros(24, dtype=np.float32),
            f"{pref}conv3_w": (rng.standard_normal((16, 24, 3)) * 0.05).astype(np.float32),
            f"{pref}conv3_b": np.zeros(16, dtype=np.float32),
            f"{pref}fc1_w": (rng.standard_normal((32, fc1_in)) * 0.06).astype(np.float32),
            f"{pref}fc1_b": np.zeros(32, dtype=np.float32),
            f"{pref}fc_det_w": (rng.standard_normal((1, 32)) * 0.25).astype(np.float32),
            f"{pref}fc_det_b": np.array([-0.2 + 0.3 * m_idx], dtype=np.float32),
            f"{pref}fc_val_w": (rng.standard_normal((3, val_in)) * 0.05).astype(np.float32),
            f"{pref}fc_val_b": np.zeros(3, dtype=np.float32),
        })

    base_meta = {
        "model": "temporal_decoder_v3_ens_test",
        "use_p6": True,
        "use_sg": True,
        "use_p4": True,
        "p4_head_dim": p4_hd,
        "use_p7": True,
        "p7_head_dim": p7_hd,
        "p7_guard_strength": 0.75,
        "use_p4_occluded": True,
        "occ_q_scale": 0.55,
        "use_tcn": True,
        "n_members": 3,
        "member_dilations": [[1, 2, 4], [1, 2, 3], [1, 2, 4]],
        "emb_dim": emb_dim,
        "seq_base_channels": SEQ_BASE_CHANNELS,
        "P4_SEQ_CHANNELS": P4_SEQ_CHANNELS,
        "val_residual_scale": 0.55,
        "cal_alpha": 1.05,
        "cal_beta": 0.0,
        "q_floor": 0.08,
        "event_threshold": 0.42,
        "decoder": "joint_bayes",
    }
    ens_logit = NumpyTemporalEnsemble(weights=weights, meta={**base_meta, "ensemble_avg_mode": "logit"})
    ens_prob = NumpyTemporalEnsemble(weights=weights, meta={**base_meta, "ensemble_avg_mode": "prob"})

    ckpt = tmp_path / "temporal_v3_ens3.npz"
    ens_logit.save(ckpt)
    loaded = NumpyTemporalEnsemble.load(ckpt)

    bf = _build_synthetic_bout()
    episodes, _ = extract_candidate_episodes(bf.arrays, bf.frame_hw, fps=6.0)
    # Mark last episode as an occluded positional candidate to test the dedicated occ_w/occ_b branch too
    episodes[-1].is_occluded_pos_candidate = True

    p_logit = loaded.predict_raw_episodes(episodes)
    p_prob = ens_prob.predict_raw_episodes(episodes)
    assert len(p_logit) == len(episodes) and len(p_prob) == len(episodes)
    for pl, pp in zip(p_logit, p_prob, strict=True):
        assert pl.shape == (4,) and pp.shape == (4,)
        assert abs(float(np.sum(pl)) - 1.0) < 1e-5
        assert abs(float(np.sum(pp)) - 1.0) < 1e-5
    # Logit vs prob averaging differ slightly on non-occluded episodes and agree on occluded branch
    assert not np.allclose(p_logit[0], p_prob[0])
    assert np.allclose(p_logit[-1], p_prob[-1])

    tally, extras = score_bout_with_temporal_decoder(bf, loaded)
    assert tally.pts_right >= 0 and tally.pts_left >= 0
    assert extras["n_episodes"] >= 2

    # Also test 28-d hold-centered P4, 4-d invariant P7, per-member projection weights, median & postcal_median
    p4_in = build_bout_p4_head_inputs(episodes)
    p7_in = build_bout_p7_head_inputs(episodes)
    assert p4_in.shape == (len(episodes), P4_BOUT_DELTA_DIM)
    assert p7_in.shape == (len(episodes), P7_INV4_DIM)

    weights_delta = dict(weights)
    weights_delta["p4_head_mu"] = np.zeros((1, P4_BOUT_DELTA_DIM), dtype=np.float32)
    weights_delta["p4_head_sd"] = np.ones((1, P4_BOUT_DELTA_DIM), dtype=np.float32)
    weights_delta["p4_head_w"] = (rng.standard_normal((P4_BOUT_DELTA_DIM, p4_hd)) * 0.08).astype(np.float32)
    weights_delta["p7_head_mu"] = np.zeros((1, P7_INV4_DIM), dtype=np.float32)
    weights_delta["p7_head_sd"] = np.ones((1, P7_INV4_DIM), dtype=np.float32)
    weights_delta["p7_head_w"] = (rng.standard_normal((P7_INV4_DIM, p7_hd)) * 0.08).astype(np.float32)
    for m_idx in range(3):
        pref = f"m{m_idx}_"
        weights_delta[f"{pref}pca_mean"] = np.zeros((1, 768), dtype=np.float32)
        weights_delta[f"{pref}pca_comp"] = (rng.standard_normal((768, emb_dim)) * 0.05).astype(np.float32)
        weights_delta[f"{pref}p4_head_mu"] = weights_delta["p4_head_mu"]
        weights_delta[f"{pref}p4_head_sd"] = weights_delta["p4_head_sd"]
        weights_delta[f"{pref}p4_head_w"] = (rng.standard_normal((P4_BOUT_DELTA_DIM, p4_hd)) * 0.08).astype(np.float32)
        weights_delta[f"{pref}p7_head_mu"] = weights_delta["p7_head_mu"]
        weights_delta[f"{pref}p7_head_sd"] = weights_delta["p7_head_sd"]
        weights_delta[f"{pref}p7_head_w"] = (rng.standard_normal((P7_INV4_DIM, p7_hd)) * 0.08).astype(np.float32)

    ens_med = NumpyTemporalEnsemble(weights=weights_delta, meta={**base_meta, "ensemble_avg_mode": "median"})
    ens_post = NumpyTemporalEnsemble(
        weights=weights_delta,
        meta={
            **base_meta,
            "ensemble_avg_mode": "postcal_median",
            "member_cals": [[1.05, 0.0, 0.08], [1.10, -0.1, 0.08], [0.95, 0.1, 0.08]],
        },
    )
    p_med = ens_med.predict_episodes(episodes)
    p_post = ens_post.predict_episodes(episodes)
    assert len(p_med) == len(episodes) and len(p_post) == len(episodes)
    for pm, ppo in zip(p_med, p_post, strict=True):
        assert abs(float(np.sum(pm)) - 1.0) < 1e-5
        assert abs(float(np.sum(ppo)) - 1.0) < 1e-5


def test_ascending_value_transition_splits_continuous_combo_and_ignores_descending_wobble() -> None:
    """Continuous arm raise +3 -> +4 with constant p_pts=0.92 splits into 2 episodes; +4 -> +2 stays 1."""
    builder = BoutFeatureBuilder()
    w, h = 1280, 720
    thumb = np.zeros((18, 32, 3), dtype=np.uint8)
    rbox = [520.0, 160.0, 680.0, 560.0]
    rcrop = [480, 140, 720, 540]
    for k in range(120):
        t_sec = round(k / 6.0, 4)
        box_a = [460.0, 390.0, 700.0, 620.0]
        box_b = [490.0, 420.0, 720.0, 640.0]
        pose_a = _make_athlete_pose(580.0, 390.0, 230.0)
        pose_b = _make_athlete_pose(605.0, 420.0, 220.0)
        in_asc = 12 <= k <= 35   # 4.0s continuous right-arm raise: +3 (frames 12..23) -> +4 (frames 24..35)
        in_desc = 72 <= k <= 95  # 4.0s continuous left-arm raise: +4 (frames 72..83) -> +2 (frames 84..95)
        ref_kp, ref_sc = _make_ref_pose(right_up=in_asc, left_up=in_desc)
        raises = []
        if in_asc:
            pv = np.array([0.02, 0.95, 0.03], dtype=np.float32) if k < 24 else np.array([0.02, 0.03, 0.95], dtype=np.float32)
            raises.append({
                "arm": "right",
                "strict": True,
                "zoom_ok": True,
                "mp_lms": None,
                "tile_ok": True,
                "tile_center": (552.0, 175.0),
                "tile_side": 72.0,
                "pv": pv,
                "ps": np.array([0.92, 0.02, 0.02, 0.02, 0.02], dtype=np.float32),
                "emb": np.zeros(768, dtype=np.float16),
            })
        if in_desc:
            pv = np.array([0.02, 0.03, 0.95], dtype=np.float32) if k < 84 else np.array([0.95, 0.03, 0.02], dtype=np.float32)
            raises.append({
                "arm": "left",
                "strict": True,
                "zoom_ok": True,
                "mp_lms": None,
                "tile_ok": True,
                "tile_center": (648.0, 175.0),
                "tile_side": 72.0,
                "pv": pv,
                "ps": np.array([0.92, 0.02, 0.02, 0.02, 0.02], dtype=np.float32),
                "emb": np.zeros(768, dtype=np.float16),
            })
        builder.add_frame({
            "t": t_sec,
            "fi": k * 5,
            "cut_score": 0.01,
            "thumb": thumb,
            "dets": [
                {"xyxy": rbox, "tid": 1, "conf": 0.95, "dark": 0.48},
                {"xyxy": box_a, "tid": 2, "conf": 0.91, "dark": 0.10},
                {"xyxy": box_b, "tid": 3, "conf": 0.90, "dark": 0.12},
            ],
            "ref_tid": 1,
            "ath": {
                "athlete_a": {"tid": 2, "box": box_a, "src": 1, "pose": pose_a},
                "athlete_b": {"tid": 3, "box": box_b, "src": 1, "pose": pose_b},
            },
            "sam_used": False,
            "ref": {"box": rbox, "crop": rcrop, "lbox": [40.0, 20.0, 200.0, 380.0], "kp": ref_kp, "sc": ref_sc},
            "raises": raises,
        })
    bf = builder.build({"match_id": "test_combo_split", "fps": 6.0, "frame_hw": [h, w]})
    eps, _ = extract_candidate_episodes(bf.arrays, bf.frame_hw, fps=6.0)
    r_eps = [e for e in eps if e.arm == "right"]
    l_eps = [e for e in eps if e.arm == "left"]
    assert len(r_eps) == 2
    assert int(np.argmax(r_eps[0].pv_wmean)) == 1  # +3
    assert int(np.argmax(r_eps[1].pv_wmean)) == 2  # +4
    assert len(l_eps) == 1  # descending +4 -> +2 stays merged


def test_cluster_arm_episodes_ascending_combo_refractory_and_mount_to_back_legality() -> None:
    # Ascending +3 (t=10.0) -> +4 (t=11.8, dt=1.8s >= 1.4s) kept; descending +4 (t=30.0) -> +2 (t=31.8, dt=1.8s < 2.6s) suppressed
    asc_cls = cluster_arm_episodes(
        [
            (0, 10.0, np.array([0.08, 0.04, 0.84, 0.04])),
            (1, 11.8, np.array([0.06, 0.03, 0.04, 0.87])),
        ],
        refractory_sec=3.6,
        diff_val_refractory_sec=2.6,
        ascending_combo_refractory_sec=1.4,
    )
    assert [c["best_ei"] for c in asc_cls] == [0, 1]
    assert legal_median(exact_dp_arm_posterior(asc_cls, max_pts=12)) == 7

    desc_cls = cluster_arm_episodes(
        [
            (0, 30.0, np.array([0.06, 0.03, 0.04, 0.87])),
            (1, 31.8, np.array([0.12, 0.80, 0.04, 0.04])),
        ],
        refractory_sec=3.6,
        diff_val_refractory_sec=2.6,
        ascending_combo_refractory_sec=1.4,
    )
    assert [c["best_ei"] for c in desc_cls] == [0]

    # Legal Mount (+4) -> Back Control (+4) without guard reset is preserved by soft state-graph potentials
    bf = _build_synthetic_bout()
    episodes, sg = extract_candidate_episodes(bf.arrays, bf.frame_hw, fps=6.0)
    ep0 = episodes[0]
    ep_back = extract_candidate_episodes(bf.arrays, bf.frame_hw, fps=6.0)[0][0]
    ep_back.t0 = ep0.t0 + 4.0
    raw_mount_back = [
        {"best_ei": 0, "t0": ep0.t0, "p4": np.array([0.10, 0.03, 0.04, 0.83])},
        {"best_ei": 1, "t0": ep_back.t0, "p4": np.array([0.18, 0.03, 0.04, 0.75])},
    ]
    adj_mb = apply_soft_state_graph_potentials(raw_mount_back, [ep0, ep_back], sg, dup_pin_discount=0.40)
    assert np.allclose(adj_mb[1]["p4"], raw_mount_back[1]["p4"], atol=1e-6)


def test_state_context_features_and_classifier_backward_compat() -> None:
    from rollmetrics.video.temporal_match_decoder import (
        STATE_CTX_FEAT_DIM,
        STATE_CTX_VAL_DIM,
        attach_state_context_to_episodes,
        compute_episode_state_context_features,
        extract_blind_state_changes_from_decoded_frames,
    )

    # Strictly blind keyframe filtering must drop GT-anchored pre_score/at_score frames
    decoded_mixed = [
        {"t_sec": 5.0, "reason": "match_start", "state": "standing", "top_side": "neutral_or_standing", "confidence": 0.90},
        {"t_sec": 30.0, "reason": "pre_score", "state": "open_guard", "top_side": "right_athlete", "confidence": 0.95},
        {"t_sec": 33.0, "reason": "at_score", "state": "mount", "top_side": "right_athlete", "confidence": 0.99},
        {"t_sec": 50.0, "reason": "fx2_change_point", "state": "side_control", "top_side": "right_athlete", "confidence": 0.85},
        {"t_sec": 80.0, "reason": "quiet_interval_fill", "state": "standing", "top_side": "neutral_or_standing", "confidence": 0.88},
    ]
    blind_trs = extract_blind_state_changes_from_decoded_frames(decoded_mixed)
    assert len(blind_trs) == 2
    assert blind_trs[0]["transition_type"] == "takedown"  # standing -> side_control (skipping pre_score/at_score!)
    assert blind_trs[0]["t_sec"] == 50.0
    assert blind_trs[1]["transition_type"] == "reset"
    assert blind_trs[1]["t_sec"] == 80.0
    assert all(tr["reason"] not in ("pre_score", "at_score") for tr in blind_trs)

    state_changes = [
        {"t_sec": 88.0, "transition_type": "takedown", "confidence": 0.91},
        {"t_sec": 95.0, "transition_type": "guard_pass", "confidence": 0.82},
        {"t_sec": 103.5, "transition_type": "mount_entry", "confidence": 0.77},
        {"t_sec": 115.0, "transition_type": "back_take", "confidence": 0.99},  # outside [88, 105]
    ]
    vec = compute_episode_state_context_features(
        100.0,
        102.0,
        state_changes,
        resolution_height=720,
        age_group="kids",
        camera_angle_bucket="elevated_wide",
    )
    assert vec.shape == (STATE_CTX_FEAT_DIM,)
    assert vec[0] == 1.0  # has_takedown_near (100 - 12 = 88.0)
    assert vec[1] == 0.0  # has_sweep_near
    assert vec[2] == 1.0  # has_guard_pass_near
    assert vec[3] == 1.0  # has_mount_near (102 + 3 = 105.0 >= 103.5)
    assert vec[4] == 0.0  # has_back_take_near (115.0 outside window)
    assert vec[5] == 0.0  # has_reset_near
    assert vec[6] == 1.0  # is_720p
    assert vec[7] == 1.0  # is_kids
    assert vec[8] == 1.0  # is_elevated_wide
    assert abs(float(vec[9]) - 0.91) < 1e-5

    empty_vec = compute_episode_state_context_features(10.0, 11.0, None, resolution_height=1080, age_group="adult_master")
    assert np.allclose(empty_vec, np.zeros(STATE_CTX_FEAT_DIM, dtype=np.float32))

    # End-to-end backward compatibility (use_state_ctx=False) and forward compatibility (use_state_ctx=True)
    bf = _build_synthetic_bout()
    episodes, _ = extract_candidate_episodes(bf.arrays, bf.frame_hw, fps=6.0)
    attach_state_context_to_episodes(
        episodes,
        [{"t_sec": float(episodes[0].t0) - 2.0, "transition_type": "sweep", "confidence": 0.88}],
        resolution_height=720,
        age_group="kids",
        camera_angle_bucket="matside_low",
    )
    assert episodes[0].state_ctx_feats[1] == 1.0
    assert episodes[0].state_ctx_feats[6] == 1.0
    assert episodes[0].state_ctx_feats[7] == 1.0

    base_clf = _make_dummy_classifier()
    p_base = base_clf.predict_episodes(episodes)
    assert len(p_base) == len(episodes)

    # Expand classifier weights to include state_ctx_feats in tab and val heads
    w = {k: v.copy() for k, v in base_clf.weights.items()}
    old_tab_dim = w["tab_mu"].shape[-1]
    w["tab_mu"] = np.concatenate([w["tab_mu"], np.zeros((1, STATE_CTX_FEAT_DIM), dtype=np.float32)], axis=1)
    w["tab_sd"] = np.concatenate([w["tab_sd"], np.ones((1, STATE_CTX_FEAT_DIM), dtype=np.float32)], axis=1)
    h_dim = w["fc1_w"].shape[0]
    w["fc1_w"] = np.concatenate(
        [w["fc1_w"][:, :old_tab_dim], np.zeros((h_dim, STATE_CTX_FEAT_DIM), dtype=np.float32), w["fc1_w"][:, old_tab_dim:]],
        axis=1,
    )
    w["fc_val_w"] = np.concatenate([w["fc_val_w"], np.zeros((3, STATE_CTX_VAL_DIM), dtype=np.float32)], axis=1)
    meta = dict(base_clf.meta)
    meta["use_state_ctx"] = True
    meta["use_state_ctx_val"] = True
    ctx_clf = NumpyTemporalEpisodeClassifier(weights=w, meta=meta)
    p_ctx = ctx_clf.predict_episodes(episodes)
    assert len(p_ctx) == len(episodes)
    for a, b in zip(p_base, p_ctx):
        assert np.allclose(a, b, atol=1e-5)

    tally, extras = score_bout_with_temporal_decoder(
        bf,
        ctx_clf,
        state_context={
            "state_changes": [{"t_sec": 3.0, "transition_type": "takedown", "confidence": 0.85}],
            "resolution_height": 720,
            "age_group": "kids",
            "camera_angle_bucket": "elevated_wide",
        },
    )
    assert tally.frames_processed == bf.n_frames
    assert extras["n_episodes"] == len(episodes)
