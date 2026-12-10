"""Unit tests for Track B IBJJF Advantage/Penalty scorer, Poisson-Binomial decoder, and Decision-1 verifier."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from rollmetrics.video.adv_pen_scorer import (
    ADV_PEN_EMB_FEATURE_NAMES,
    ADV_PEN_FEATURE_NAMES,
    ADV_PEN_V2_EXTRA_FEATURE_NAMES,
    ADV_PEN_V7_STATE_CONTEXT_FEATURE_NAMES,
    DEC10_LOCKED_HELDOUT_STREAMS,
    DECISION1_BLOCK_FEATURE_NAMES,
    SIGNAL_COL_ADVANTAGE,
    SIGNAL_COL_PENALTY,
    SIGNAL_COL_POINTS,
    AdvPenCandidate,
    PoissonBinomialCountModel,
    V7AdvPenModelArtifact,
    VerificationBurst,
    apply_ibjjf_penalty_cascade,
    assert_no_dec10_heldout_leakage,
    blend_pmfs,
    build_decision1_feature_block,
    build_hybrid_episode_features,
    build_v2_cv_features,
    build_v7_cv_features,
    build_v7_state_context_features,
    call_decision1_adv_pen_burst,
    decode_bayes_l1_count,
    decode_bayes_l1_from_pmf,
    enrich_candidates_v2,
    evaluate_ibjjf_tiebreak_winners,
    evaluate_score_dimension,
    extract_adv_pen_candidates,
    extract_blind_state_context,
    fit_multiclass_embedding_probes,
    ibjjf_pmf_tiebreak_winner,
    ibjjf_probabilistic_tiebreak_winner,
    ibjjf_scoreboard_winner,
    load_v7_model_artifact,
    make_pair_row,
    match_verdict_to_candidate,
    pmf_pair_win_probs,
    poisson_binomial_pmf,
    poisson_binomial_win_probs,
    predict_match_v7,
    save_v7_model_artifact,
    select_verification_bursts,
)
from rollmetrics.video.cv_neon_hybrid import BudgetExceededError, BudgetGuard
from rollmetrics.video.feature_cache import BoutFeatures


def _make_synthetic_bout_features(
    *,
    n_frames: int = 180,
    fps: float = 6.0,
    adv_right_frames: list[int] | None = None,
    pen_left_frames: list[int] | None = None,
    horiz_left_frames: list[int] | None = None,
    replay_frames: list[int] | None = None,
) -> BoutFeatures:
    """Builds a minimal valid `BoutFeatures` instance for deterministic unit tests."""
    h, w = 720, 1280
    t = np.arange(n_frames, dtype=np.float64) / fps
    rng = np.random.default_rng(123)
    thumb = rng.integers(60, 120, size=(n_frames, 18, 32, 3), dtype=np.uint8)
    cut_score = np.full(n_frames, 2.5, dtype=np.float32)

    ath_box = np.zeros((n_frames, 2, 4), dtype=np.float32)
    ath_box[:, 0] = [420, 320, 620, 560]
    ath_box[:, 1] = [560, 330, 760, 570]
    ath_kp = np.zeros((n_frames, 2, 17, 2), dtype=np.float32)
    ath_sc = np.zeros((n_frames, 2, 17), dtype=np.float32)
    ath_has_pose = np.zeros((n_frames, 2), dtype=bool)
    sam_used = np.zeros(n_frames, dtype=bool)

    ref_box = np.tile(np.array([200, 150, 340, 550], dtype=np.float32), (n_frames, 1))
    ref_crop = np.tile(np.array([150, 100, 400, 600], dtype=np.int32), (n_frames, 1))
    ref_kp = np.zeros((n_frames, 133, 2), dtype=np.float32)
    ref_sc = np.full((n_frames, 133), 0.9, dtype=np.float32)
    ref_has_kp = np.ones(n_frames, dtype=bool)

    # Neutral standing referee pose inside crop
    ref_kp[:, 0] = [125, 60]  # nose
    ref_kp[:, 5] = [100, 110]  # left shoulder
    ref_kp[:, 6] = [150, 110]  # right shoulder
    ref_kp[:, 7] = [95, 165]  # left elbow
    ref_kp[:, 8] = [155, 165]  # right elbow
    ref_kp[:, 9] = [92, 220]  # left wrist (down)
    ref_kp[:, 10] = [158, 220]  # right wrist (down)
    ref_kp[:, 11] = [105, 240]  # left hip
    ref_kp[:, 12] = [145, 240]  # right hip

    if horiz_left_frames:
        for k in horiz_left_frames:
            # Straight left arm extended horizontally outward
            ref_kp[k, 7] = [55, 110]
            ref_kp[k, 9] = [10, 110]

    if replay_frames:
        for k in replay_frames:
            thumb[k] = 240
            cut_score[k] = 45.0

    r_frames: list[int] = []
    r_arms: list[int] = []
    r_ps_list: list[list[float]] = []
    r_centers: list[list[float]] = []
    r_sides: list[float] = []

    for k in adv_right_frames or []:
        # Extend right arm horizontally
        ref_kp[k, 8] = [195, 110]
        ref_kp[k, 10] = [245, 110]
        r_frames.append(k)
        r_arms.append(1)  # right -> Athlete A
        r_ps_list.append([0.05, 0.85, 0.03, 0.05, 0.02])
        r_centers.append([395.0, 210.0])
        r_sides.append(80.0)

    for k in pen_left_frames or []:
        # Raise left arm with bent elbow (clenched fist)
        ref_kp[k, 7] = [80, 100]
        ref_kp[k, 9] = [85, 45]
        r_frames.append(k)
        r_arms.append(0)  # left -> Athlete B
        r_ps_list.append([0.06, 0.04, 0.82, 0.05, 0.03])
        r_centers.append([235.0, 145.0])
        r_sides.append(75.0)

    n_r = len(r_frames)
    arrays: dict[str, np.ndarray] = {
        "t": t,
        "thumb": thumb,
        "cut_score": cut_score,
        "ath_box": ath_box,
        "ath_kp": ath_kp,
        "ath_sc": ath_sc,
        "ath_has_pose": ath_has_pose,
        "sam_used": sam_used,
        "ref_box": ref_box,
        "ref_crop": ref_crop,
        "ref_kp": ref_kp,
        "ref_sc": ref_sc,
        "ref_has_kp": ref_has_kp,
        "ref_tid": np.ones(n_frames, dtype=np.int32),
        "r_frame": np.array(r_frames, dtype=np.int32),
        "r_arm": np.array(r_arms, dtype=np.int8),
        "r_strict": np.ones(n_r, dtype=bool),
        "r_tile_ok": np.ones(n_r, dtype=bool),
        "r_ps": np.array(r_ps_list, dtype=np.float32) if n_r else np.zeros((0, 5), dtype=np.float32),
        "r_pv": np.full((n_r, 3), 1.0 / 3.0, dtype=np.float32),
        "r_mp_found": np.zeros(n_r, dtype=bool),
        "r_mp_lms": np.zeros((n_r, 21, 3), dtype=np.float32),
        "r_tile_center": np.array(r_centers, dtype=np.float32) if n_r else np.zeros((0, 2), dtype=np.float32),
        "r_tile_side": np.array(r_sides, dtype=np.float32) if n_r else np.zeros(0, dtype=np.float32),
        "dr_t": np.zeros(0, dtype=np.float64),
        "dr_arm": np.zeros(0, dtype=np.int8),
        "dr_tile_ok": np.zeros(0, dtype=bool),
        "dr_ps": np.zeros((0, 5), dtype=np.float32),
    }
    return BoutFeatures(meta={"match_id": "test_m1", "frame_hw": [h, w], "fps": fps}, arrays=arrays)


def test_poisson_binomial_pmf_and_bayes_l1_median() -> None:
    assert np.allclose(poisson_binomial_pmf([]), [1.0])
    assert np.allclose(poisson_binomial_pmf([0.5, 0.5]), [0.25, 0.50, 0.25])
    assert np.allclose(poisson_binomial_pmf([1.0, 0.0, 0.8]), [0.0, 0.2, 0.8, 0.0])

    # Verify decode_bayes_l1_count minimizes exact expected L1 loss on random vectors
    rng = np.random.default_rng(42)
    for _ in range(30):
        probs = rng.uniform(0.05, 0.95, size=int(rng.integers(1, 9)))
        pmf = poisson_binomial_pmf(probs)
        vals = np.arange(len(pmf), dtype=np.float64)
        l1_losses = [float(np.sum(pmf * np.abs(vals - k))) for k in range(len(pmf))]
        pred_k = decode_bayes_l1_count(probs, quantile=0.50)
        assert l1_losses[pred_k] <= min(l1_losses) + 1e-9


def test_poisson_binomial_model_fit_and_monotonicity() -> None:
    rng = np.random.default_rng(7)
    bags: list[tuple[np.ndarray, int]] = []
    for _ in range(60):
        n_pos = int(rng.integers(0, 3))
        n_neg = int(rng.integers(1, 4))
        x_pos = rng.normal(loc=2.2, scale=0.4, size=(n_pos, 3))
        x_neg = rng.normal(loc=-2.0, scale=0.4, size=(n_neg, 3))
        x = np.concatenate([x_pos, x_neg], axis=0) if n_pos > 0 else x_neg
        bags.append((x, n_pos))

    model = PoissonBinomialCountModel.fit(bags, l2=2.0)
    p_hi = model.predict_probs(np.array([[2.5, 2.5, 2.5]]))[0]
    p_lo = model.predict_probs(np.array([[-2.5, -2.5, -2.5]]))[0]
    assert p_hi > 0.85
    assert p_lo < 0.15

    cnt, _ = model.predict_count(np.array([[2.5, 2.5, 2.5], [2.4, 2.3, 2.6], [-2.5, -2.5, -2.5]]))
    assert cnt == 2


def test_extract_adv_pen_candidates_and_deduplication() -> None:
    bf = _make_synthetic_bout_features(
        adv_right_frames=[30, 31, 32, 33],
        pen_left_frames=[90, 91, 92, 93],
        horiz_left_frames=[130, 131, 132, 133, 134],
    )
    adv_cands, pen_cands = extract_adv_pen_candidates(bf, "test_m1")

    # Right student advantage + left horizontal-arm pose advantage
    assert len(adv_cands) == 2
    stu_adv = [c for c in adv_cands if c.is_student]
    hz_adv = [c for c in adv_cands if not c.is_student]
    assert len(stu_adv) == 1
    assert stu_adv[0].arm == "right"
    assert stu_adv[0].athlete == "A"
    assert stu_adv[0].max_p == pytest.approx(0.85, abs=1e-3)
    assert len(stu_adv[0].features) == len(ADV_PEN_FEATURE_NAMES)
    assert len(hz_adv) == 1
    assert hz_adv[0].arm == "left"
    assert hz_adv[0].athlete == "B"

    # Left student penalty
    assert len(pen_cands) == 1
    assert pen_cands[0].arm == "left"
    assert pen_cands[0].athlete == "B"
    assert pen_cands[0].max_p == pytest.approx(0.82, abs=1e-3)

    # Deduplicate overlapping adv & pen on the same arm into ONE VerificationBurst
    f_zero = np.zeros(len(ADV_PEN_FEATURE_NAMES), dtype=np.float64)
    c_adv = AdvPenCandidate(
        match_id="m_ov", kind="advantage", arm_id=1, arm="right", athlete="A",
        t_start=50.0, t_end=51.5, t_mid=50.75, duration_sec=1.5, is_student=True,
        max_p=0.55, top3_p=0.52, n_frames=5, features=f_zero,
    )
    c_pen = AdvPenCandidate(
        match_id="m_ov", kind="penalty", arm_id=1, arm="right", athlete="A",
        t_start=51.0, t_end=52.5, t_mid=51.75, duration_sec=1.5, is_student=True,
        max_p=0.48, top3_p=0.45, n_frames=5, features=f_zero,
    )
    bursts = select_verification_bursts("m_ov", (720, 1280), [c_adv], [c_pen])
    assert len(bursts) == 1
    assert bursts[0].adv_cand_idx == 0
    assert bursts[0].pen_cand_idx == 0
    assert bursts[0].reason == "adv_student+pen_student"


def test_call_decision1_adv_pen_burst_mock_and_budget_guard() -> None:
    burst = VerificationBurst(
        burst_key="m1__right__00500",
        match_id="m1",
        arm_id=1,
        arm="right",
        athlete="A",
        t_start=49.0,
        t_end=51.0,
        t_mid=50.0,
        frame_hw=(720, 1280),
        hand_anchors=[(50.0, 300.0, 200.0, 120.0)],
        adv_cand_idx=0,
        reason="adv_student",
    )

    class _FakeDecisions:
        def __init__(self, fail_safety: bool = False) -> None:
            self.fail_safety = fail_safety
            self.last_kwargs: dict[str, Any] = {}

        def create(self, **kwargs: Any) -> Any:
            self.last_kwargs = kwargs
            if self.fail_safety:
                raise RuntimeError("PROHIBITED_CONTENT: input blocked")
            return SimpleNamespace(
                usage=SimpleNamespace(total_input_tokens=2000),
                answers={
                    "signal_class": SimpleNamespace(
                        choice="advantage",
                        probabilities={
                            "advantage": 0.84,
                            "penalty": 0.04,
                            "points": 0.05,
                            "other": 0.05,
                            "unusable": 0.02,
                        },
                    ),
                    "is_advantage_noul": SimpleNamespace(noul=0.88),
                    "is_penalty_noul": SimpleNamespace(noul=0.06),
                    "is_double_penalty_noul": SimpleNamespace(noul=0.03),
                },
            )

    fake_client = SimpleNamespace(decisions=_FakeDecisions())
    guard = BudgetGuard(max_budget_usd=0.75)
    verdict = call_decision1_adv_pen_burst(
        fake_client,
        burst,
        clip_mp4_bytes=b"fake_mp4",
        t0=47.0,
        clip_dur=6.0,
        hand_strip_jpeg=b"fake_jpg",
        n_strip_frames=5,
        budget_guard=guard,
    )
    assert verdict["blocked"] is False
    assert verdict["sig_choice"] == "advantage"
    assert verdict["sig_probs"]["advantage"] == pytest.approx(0.84)
    assert verdict["p_adv_noul"] == pytest.approx(0.88)
    assert verdict["input_tokens"] == 2000
    assert verdict["cost_usd"] == pytest.approx(0.0002, abs=1e-6)
    assert guard.call_count == 1
    assert len(fake_client.decisions.last_kwargs["input"]) == 4  # text + video + strip text + strip image

    # Safety-blocked fallback returns clean non-crashing verdict
    blocked_client = SimpleNamespace(decisions=_FakeDecisions(fail_safety=True))
    v_blk = call_decision1_adv_pen_burst(
        blocked_client, burst, clip_mp4_bytes=b"fake_mp4", t0=47.0, clip_dur=6.0
    )
    assert v_blk["blocked"] is True
    assert v_blk["sig_choice"] == "unusable"

    # BudgetGuard hard cap enforcement
    tiny_guard = BudgetGuard(max_budget_usd=0.001)
    with pytest.raises(BudgetExceededError):
        call_decision1_adv_pen_burst(
            fake_client, burst, clip_mp4_bytes=b"fake_mp4", t0=47.0, clip_dur=6.0, budget_guard=tiny_guard
        )


def test_hybrid_features_penalty_cascade_and_tiebreak_winner() -> None:
    # Signal column indices match hand_student.SIGNAL_CLASSES
    assert (SIGNAL_COL_POINTS, SIGNAL_COL_ADVANTAGE, SIGNAL_COL_PENALTY) == (0, 1, 2)

    f_zero = np.zeros(len(ADV_PEN_FEATURE_NAMES), dtype=np.float64)
    cand = AdvPenCandidate(
        match_id="m1", kind="advantage", arm_id=1, arm="right", athlete="A",
        t_start=10.0, t_end=11.5, t_mid=10.75, duration_sec=1.5, is_student=True,
        max_p=0.70, top3_p=0.65, n_frames=5, features=f_zero,
    )
    v = {
        "arm": "right",
        "t_start": 10.2,
        "t_end": 11.4,
        "t_mid": 10.8,
        "blocked": False,
        "sig_probs": {"advantage": 0.85, "penalty": 0.03, "points": 0.04, "other": 0.06, "unusable": 0.02},
        "p_adv_noul": 0.90,
        "p_pen_noul": 0.05,
        "p_double_pen_noul": 0.02,
    }
    assert match_verdict_to_candidate(cand, [v]) is v
    hf_with = build_hybrid_episode_features(0.6, cand, v, kind="advantage")
    hf_none = build_hybrid_episode_features(0.6, cand, None, kind="advantage")
    assert hf_with.shape == (9,)
    assert hf_with[2] == 1.0 and hf_none[2] == 0.0
    assert hf_with[3] > 1.0 and hf_with[4] > 1.0

    # IBJJF Art. 7.2 Penalty Cascade: 2nd penalty awards >= 1 Advantage to opponent
    assert apply_ibjjf_penalty_cascade(0, 0, 2, 0) == (0, 1)
    assert apply_ibjjf_penalty_cascade(0, 0, 0, 2) == (1, 0)
    assert apply_ibjjf_penalty_cascade(2, 1, 2, 2) == (2, 1)

    # Deterministic IBJJF tie-break order: Points -> Advantages -> Fewer Penalties
    assert ibjjf_scoreboard_winner(4, 2, 0, 3, 2, 0) == "A"
    assert ibjjf_scoreboard_winner(2, 2, 1, 0, 2, 0) == "A"
    assert ibjjf_scoreboard_winner(2, 2, 1, 1, 0, 1) == "A"
    assert ibjjf_scoreboard_winner(2, 2, 1, 1, 2, 1) == "B"
    assert ibjjf_scoreboard_winner(0, 0, 0, 0, 0, 0) == "tie"

    # Tie-break cohort evaluator
    recs = [
        {
            "match_id": "m1",
            "video_id": "v1",
            "hud_template": "cbjj_hud",
            "ground_truth": {"points_a": 2, "points_b": 2, "adv_a": 1, "adv_b": 0, "pen_a": 0, "pen_b": 0, "method": "advantages", "winner": "A"},
        },
        {
            "match_id": "m2",
            "video_id": "v1",
            "hud_template": "cbjj_hud",
            "ground_truth": {"points_a": 4, "points_b": 0, "adv_a": 0, "adv_b": 0, "pen_a": 0, "pen_b": 0, "method": "points", "winner": "A"},
        },
    ]
    res = evaluate_ibjjf_tiebreak_winners(
        recs,
        pred_pts_by_id={"m1": (2, 2), "m2": (4, 0)},
        pred_adv_by_id={"m1": (1, 0), "m2": (0, 0)},
        pred_pen_by_id={"m1": (0, 0), "m2": (0, 0)},
    )
    assert res["non_sub_score_decided"]["exact_side_acc_pct"] == 100.0
    assert res["points_tied_decided_all"]["exact_side_acc_pct"] == 100.0

    # Bayesian Poisson-Binomial posterior tie-breaking resolves integer 0-0 ties cleanly
    pa_gt_b, pb_gt_a = poisson_binomial_win_probs([0.45], [0.05])
    assert pa_gt_b == pytest.approx(0.45 * 0.95)
    assert pb_gt_a == pytest.approx(0.55 * 0.05)
    assert ibjjf_probabilistic_tiebreak_winner(2, 2, [0.45], [0.05], [], []) == "A"
    assert ibjjf_probabilistic_tiebreak_winner(2, 2, [0.10], [0.10], [0.05], [0.45]) == "A"
    assert ibjjf_probabilistic_tiebreak_winner(2, 2, [0.10], [0.10], [0.45], [0.05]) == "B"
    assert ibjjf_probabilistic_tiebreak_winner(2, 2, [], [], [], []) == "tie"

    # Dimension summary metrics
    rows = [make_pair_row(recs[0], 1, 0, 1, 0), make_pair_row(recs[1], 0, 0, 0, 1)]
    dim = evaluate_score_dimension(rows)
    assert dim["n"] == 2
    assert dim["mean_mae_best"] == pytest.approx(0.25)
    assert dim["exact_match_pct"] == pytest.approx(50.0)


def test_v2_enrichment_embedding_probes_multi_domain_and_pmf_blend() -> None:
    bf = _make_synthetic_bout_features(
        adv_right_frames=[30, 31, 32, 33],
        pen_left_frames=[90, 91, 92, 93],
    )
    rng = np.random.default_rng(19)
    n_r = len(bf.arrays["r_frame"])
    emb = rng.normal(size=(n_r, 32)).astype(np.float32)
    emb[:4, 0] += 4.0  # adv signature
    emb[4:, 1] += 4.0  # pen signature
    bf.arrays["r_emb"] = emb

    adv_c, pen_c = extract_adv_pen_candidates(bf, "test_v2")
    enrich_candidates_v2(bf, adv_c, pen_c)
    assert len(adv_c) == 1 and len(pen_c) == 1
    assert adv_c[0].extra_features is not None
    assert adv_c[0].extra_features.shape == (len(ADV_PEN_V2_EXTRA_FEATURE_NAMES),)
    assert adv_c[0].emb is not None and np.linalg.norm(adv_c[0].emb) == pytest.approx(1.0, abs=1e-4)

    # Fit class-balanced multi-class Ridge embedding probes
    adv_pos = [np.eye(32, dtype=np.float32)[0] + 0.05 * rng.normal(size=32).astype(np.float32) for _ in range(8)]
    adv_neg = [np.eye(32, dtype=np.float32)[2] + 0.05 * rng.normal(size=32).astype(np.float32) for _ in range(12)]
    pen_pos = [np.eye(32, dtype=np.float32)[1] + 0.05 * rng.normal(size=32).astype(np.float32) for _ in range(6)]
    pen_neg = [np.eye(32, dtype=np.float32)[2] + 0.05 * rng.normal(size=32).astype(np.float32) for _ in range(12)]
    pts_pos = [np.eye(32, dtype=np.float32)[3] + 0.05 * rng.normal(size=32).astype(np.float32) for _ in range(10)]
    probes = fit_multiclass_embedding_probes(adv_pos, adv_neg, pen_pos, pen_neg, pts_pos, ridge=5.0)
    assert probes["adv"] is not None and probes["pen"] is not None and probes["pts"] is not None

    fv_adv = build_v2_cv_features(adv_c[0], probes)
    fv_pen = build_v2_cv_features(pen_c[0], probes)
    expected_dim = len(ADV_PEN_FEATURE_NAMES) + len(ADV_PEN_V2_EXTRA_FEATURE_NAMES) + len(ADV_PEN_EMB_FEATURE_NAMES)
    assert fv_adv.shape == (expected_dim,)
    # Advantage candidate aligns stronger with adv probe than penalty probe
    assert fv_adv[-4] > fv_adv[-3]
    assert fv_pen[-3] > fv_pen[-4]

    # Decision-1 8-dim block
    d1_none = build_decision1_feature_block(None, kind="advantage")
    assert d1_none.shape == (len(DECISION1_BLOCK_FEATURE_NAMES),) and np.all(d1_none == 0.0)
    d1_v = build_decision1_feature_block(
        {
            "sig_choice": "advantage",
            "sig_probs": {"advantage": 0.80, "penalty": 0.05, "points": 0.05, "other": 0.07, "unusable": 0.03},
            "p_adv_noul": 0.86,
            "p_pen_noul": 0.04,
            "p_double_pen_noul": 0.02,
        },
        kind="advantage",
    )
    assert d1_v[0] == 1.0 and d1_v[4] == 1.0 and d1_v[3] > 2.0

    # Multi-domain fit absorbs train_v1 base-rate shift while preserving cal slope + calibration
    cal_bags: list[tuple[np.ndarray, int]] = []
    tr_bags: list[tuple[np.ndarray, int]] = []
    for _ in range(50):
        x_pos = np.concatenate([rng.normal(2.0, 0.3, size=(1, 3)), np.array([[1.0, 2.0]])], axis=1)
        x_neg = np.concatenate([rng.normal(-2.0, 0.3, size=(2, 3)), np.array([[1.0, -2.0], [1.0, -2.0]])], axis=1)
        cal_bags.append((np.concatenate([x_pos, x_neg], axis=0), 1))
        # Train domain has zero-padded D1 cols and lower base rate (0 events on same negative features)
        tr_bags.append((np.concatenate([rng.normal(-1.5, 0.3, size=(2, 3)), np.zeros((2, 2))], axis=1), 0))
    m_md = PoissonBinomialCountModel.fit_multi_domain(cal_bags, tr_bags, d_cv=3, l2_cv=2.0, l2_d1=2.0, tr_weight=0.5)
    p_hi = m_md.predict_probs(np.array([[2.2, 2.0, 2.1, 1.0, 2.0]]))[0]
    p_lo = m_md.predict_probs(np.array([[-2.2, -2.0, -2.1, 1.0, -2.0]]))[0]
    assert p_hi > 0.80 and p_lo < 0.20

    # PMF blending & PMF-based Bayesian IBJJF tie-break winner
    blended = blend_pmfs(np.array([0.6, 0.4]), np.array([0.4, 0.5, 0.1]), weight_a=0.5)
    assert float(blended.sum()) == pytest.approx(1.0)
    assert decode_bayes_l1_from_pmf(blended) == 0
    pa_gt, pb_gt = pmf_pair_win_probs(np.array([0.55, 0.45]), np.array([0.95, 0.05]))
    assert pa_gt > pb_gt
    assert ibjjf_pmf_tiebreak_winner(
        2, 2, np.array([0.55, 0.45]), np.array([0.95, 0.05]), np.array([1.0]), np.array([1.0])
    ) == "A"
    recs_pmf = [
        {
            "match_id": "m1",
            "video_id": "v1",
            "hud_template": "cbjj_hud",
            "ground_truth": {"points_a": 2, "points_b": 2, "adv_a": 1, "adv_b": 0, "pen_a": 0, "pen_b": 0, "method": "advantages", "winner": "A"},
        },
        {
            "match_id": "m2",
            "video_id": "v1",
            "hud_template": "cbjj_hud",
            "ground_truth": {"points_a": 4, "points_b": 0, "adv_a": 0, "adv_b": 0, "pen_a": 0, "pen_b": 0, "method": "points", "winner": "A"},
        },
    ]
    res_pmf = evaluate_ibjjf_tiebreak_winners(
        recs_pmf,
        pred_pts_by_id={"m1": (2, 2), "m2": (4, 0)},
        pred_adv_by_id={"m1": (0, 0), "m2": (0, 0)},
        pred_pen_by_id={"m1": (0, 0), "m2": (0, 0)},
        adv_pmfs_by_id={
            "m1": (np.array([0.55, 0.45]), np.array([0.95, 0.05])),
            "m2": (np.array([1.0]), np.array([1.0])),
        },
        pen_pmfs_by_id={
            "m1": (np.array([1.0]), np.array([1.0])),
            "m2": (np.array([1.0]), np.array([1.0])),
        },
    )
    assert res_pmf["non_sub_score_decided"]["exact_side_acc_pct"] == 100.0


def test_v7_heldout_leakage_guard_and_blind_state_context() -> None:
    # Valid train_cal record passes
    ok_recs = [{"match_id": "m_ok", "video_id": "clean_vid_1", "split": "train_cal"}]
    assert_no_dec10_heldout_leakage(ok_recs)

    # split == "heldout" raises ValueError
    with pytest.raises(ValueError, match="split=heldout"):
        assert_no_dec10_heldout_leakage([{"match_id": "m_bad", "video_id": "clean_vid_1", "split": "heldout"}])

    # Locked heldout stream raises ValueError even if split is omitted
    locked_vid = next(iter(DEC10_LOCKED_HELDOUT_STREAMS))
    with pytest.raises(ValueError, match="Heldout stream leakage"):
        assert_no_dec10_heldout_leakage([{"match_id": "m_bad2", "video_id": locked_vid, "split": "train_cal"}])

    # Blind state extraction MUST ignore GT-sampled pre_score / at_score keyframes
    state_rec = {
        "camera_angle_bucket": "elevated_wide",
        "video_height": 720,
        "decoded_frames": [
            {"t_sec": 0.0, "reason": "match_start", "state": "standing", "top_side": "none"},
            {"t_sec": 12.0, "reason": "fx2_change_point", "state": "open_guard", "top_side": "left_athlete"},
            # Leaked GT keyframes that MUST be dropped:
            {"t_sec": 18.0, "reason": "pre_score", "state": "side_control", "top_side": "left_athlete"},
            {"t_sec": 19.0, "reason": "at_score", "state": "mount", "top_side": "left_athlete"},
            # Next blind keyframe:
            {"t_sec": 30.0, "reason": "fx2_change_point", "state": "side_control", "top_side": "left_athlete"},
            {"t_sec": 45.0, "reason": "quiet_interval_fill", "state": "open_guard", "top_side": "left_athlete"},
            {"t_sec": 60.0, "reason": "fx2_change_point", "state": "standing", "top_side": "none"},
        ],
    }
    match_rec = {"resolution_tier": "720p", "age_group": "kids"}
    ctx = extract_blind_state_context(state_rec, match_rec)
    assert ctx.is_720p == 1.0
    assert ctx.is_kids == 1.0
    assert ctx.is_elevated_wide == 1.0
    assert ctx.n_guard_pulls == 1
    assert ctx.n_escapes == 1
    assert ctx.n_resets == 1
    # Only the blind guard_pass at t=30.0 (not leaked 18.0 / 19.0!)
    assert ctx.scoring_trans_times == [30.0]
    assert ctx.guard_pull_times == [12.0]
    assert ctx.escape_times == [45.0]
    assert ctx.reset_times == [60.0]

    # v7 feature dimensions & backward compatibility with state_context=None
    f_zero = np.zeros(len(ADV_PEN_FEATURE_NAMES), dtype=np.float64)
    cand = AdvPenCandidate(
        match_id="m_v7", kind="advantage", arm_id=1, arm="right", athlete="A",
        t_start=44.0, t_end=46.0, t_mid=45.0, duration_sec=2.0, is_student=True,
        max_p=0.70, top3_p=0.65, n_frames=5, features=f_zero,
    )
    sc_none = build_v7_state_context_features(cand, None)
    assert sc_none.shape == (len(ADV_PEN_V7_STATE_CONTEXT_FEATURE_NAMES),)
    assert np.all(sc_none == 0.0)

    sc_vec = build_v7_state_context_features(cand, ctx)
    assert sc_vec.shape == (len(ADV_PEN_V7_STATE_CONTEXT_FEATURE_NAMES),)
    # Candidate t_mid=45.0 sits right on escape at 45.0 -> near_blind_escape == 1.0
    idx_near_esc = ADV_PEN_V7_STATE_CONTEXT_FEATURE_NAMES.index("near_blind_escape")
    assert sc_vec[idx_near_esc] == 1.0

    fv7 = build_v7_cv_features(cand, probes=None, state_context=ctx)
    expected_v7_dim = (
        len(ADV_PEN_FEATURE_NAMES)
        + len(ADV_PEN_V2_EXTRA_FEATURE_NAMES)
        + len(ADV_PEN_EMB_FEATURE_NAMES)
        + len(ADV_PEN_V7_STATE_CONTEXT_FEATURE_NAMES)
    )
    assert fv7.shape == (expected_v7_dim,)
    assert expected_v7_dim == 60


def test_v7_artifact_roundtrip_and_dec10_flat_schema_tiebreak(tmp_path: Path) -> None:
    bf = _make_synthetic_bout_features(
        adv_right_frames=[30, 31, 32, 33],
        pen_left_frames=[90, 91, 92, 93],
    )
    rng = np.random.default_rng(101)
    bf.arrays["r_emb"] = rng.normal(size=(len(bf.arrays["r_frame"]), 16)).astype(np.float32)
    adv_c, pen_c = extract_adv_pen_candidates(bf, "m_rt")
    enrich_candidates_v2(bf, adv_c, pen_c)

    dim = 60
    adv_model = PoissonBinomialCountModel(
        weights=rng.normal(scale=0.1, size=dim),
        bias=-0.5,
        feat_mean=np.zeros(dim),
        feat_std=np.ones(dim),
        l2=4.0,
    )
    pen_model = PoissonBinomialCountModel(
        weights=rng.normal(scale=0.1, size=dim),
        bias=-1.5,
        feat_mean=np.zeros(dim),
        feat_std=np.ones(dim),
        l2=6.0,
    )
    probes = {
        "adv": rng.normal(scale=0.2, size=16),
        "pen": rng.normal(scale=0.2, size=16),
        "pts": rng.normal(scale=0.2, size=16),
    }
    art = V7AdvPenModelArtifact(
        adv_model=adv_model,
        pen_model=pen_model,
        probes=probes,
        use_state_context=True,
        metadata={"trained_on": "train_cal_410"},
    )
    ctx = extract_blind_state_context(None, {"resolution_tier": "1080p", "age_group": "adult"})
    pred_before = predict_match_v7(art, adv_c, pen_c, state_context=ctx)

    npz_p, meta_p = save_v7_model_artifact(tmp_path / "model_v7.npz", art)
    assert npz_p.is_file() and meta_p.is_file()
    loaded = load_v7_model_artifact(npz_p)
    assert loaded.use_state_context is True
    assert loaded.metadata["trained_on"] == "train_cal_410"
    assert loaded.metadata["adv_feature_dim"] == 60
    pred_after = predict_match_v7(loaded, adv_c, pen_c, state_context=ctx)
    assert pred_before[0] == pred_after[0]
    assert pred_before[1] == pred_after[1]
    for a, b in zip(pred_before[2], pred_after[2], strict=True):
        assert np.allclose(a, b, atol=1e-12)
    for a, b in zip(pred_before[3], pred_after[3], strict=True):
        assert np.allclose(a, b, atol=1e-12)

    # Dec10_Data_Pin flat record schema support in evaluate_ibjjf_tiebreak_winners
    flat_recs = [
        {
            "match_id": "d1",
            "video_id": "v1",
            "hud_template": "ibjjf_hud",
            "final_points_a": 2,
            "final_points_b": 2,
            "final_adv_a": 1,
            "final_adv_b": 0,
            "final_pen_a": 0,
            "final_pen_b": 0,
            "end_method": "advantages",
            "winner_side": "A",
        },
        {
            "match_id": "d2",
            "video_id": "v1",
            "hud_template": "ibjjf_hud",
            "final_points_a": 0,
            "final_points_b": 0,
            "final_adv_a": 0,
            "final_adv_b": 0,
            "final_pen_a": 0,
            "final_pen_b": 1,
            "end_method": "penalties",
            "winner_side": "A",
        },
    ]
    res = evaluate_ibjjf_tiebreak_winners(
        flat_recs,
        pred_pts_by_id={"d1": (2, 2), "d2": (0, 0)},
        pred_adv_by_id={"d1": (1, 0), "d2": (0, 0)},
        pred_pen_by_id={"d1": (0, 0), "d2": (0, 1)},
    )
    assert res["non_sub_score_decided"]["n"] == 2
    assert res["non_sub_score_decided"]["exact_side_acc_pct"] == 100.0
    assert res["points_tied_decided_all"]["n"] == 2
    assert res["points_tied_decided_all"]["exact_side_acc_pct"] == 100.0


