"""Unit tests for the Pure-CV Temporal IBJJF State-Graph Gesture Classifier & DP Score Decoder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from rollmetrics.video.cv_batch_job import evaluate_bout_result
from rollmetrics.video.feature_cache import BoutFeatureBuilder, BoutFeatures
from rollmetrics.video.temporal_match_decoder import (
    CORE_FEAT_DIM,
    P6_FEAT_DIM,
    SEQ_BASE_CHANNELS,
    SEQ_CHANNELS,
    SG_FEAT_DIM,
    VAL_FEAT_DIM,
    NumpyTemporalEpisodeClassifier,
    SoftIBJJFStateGraph,
    TemporalDecoderSettings,
    apply_cross_arm_cooccurrence_potentials,
    apply_soft_state_graph_potentials,
    cluster_arm_episodes,
    conv1d_dilated_np,
    decode_joint_order_bayes,
    exact_dp_arm_posterior,
    extract_candidate_episodes,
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
