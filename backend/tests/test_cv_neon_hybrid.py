"""Unit tests for CV (v4 + fx2) + Gemini 4 Neon Agentic Video Hybrid engine."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from rollmetrics.video.cv_neon_hybrid import (
    BROADCAST_FAMILIES,
    CARBON_MODEL_ID,
    PRECALL_FEATURE_NAMES,
    BudgetExceededError,
    BudgetGuard,
    CandidateRaiseCluster,
    CVMatchEvidence,
    Decision1VetoConfig,
    EventArbitrationConfig,
    aggregate_metrics,
    apply_decision1_dispute_veto,
    apply_whole_match_ibjjf_state_constraints,
    arbitrate_v5_and_neon_events,
    assert_masked_calibration_record,
    assert_masked_uri,
    assert_not_dec10_heldout,
    build_adaptive_highfps_var_prompt,
    build_agentic_highfps_var_prompt,
    build_chunked_var_prompt,
    build_decision1_dispute_questions,
    build_mode_b_prompt,
    build_mode_c_prompt,
    build_overlapping_chunk_schedule,
    build_tier3_carbon_forensic_prompt,
    call_decision1_dispute_clip,
    collect_disputed_events_for_decision1,
    compute_adaptive_window_budget,
    compute_chunked_var_priority,
    compute_cv_uncertainty_score,
    compute_match_score_metrics,
    compute_precall_rule_priority,
    compute_smooth_referee_crop_box,
    compute_tier3_escalation_priority,
    compute_tier4_causal_risk_score,
    compute_tier5_adaptive_risk_score,
    convolve_ibjjf_bernoulli_l1_median,
    deduplicate_chunked_seam_events,
    estimate_decision1_cost_usd,
    evaluate_confidence_gated_cascade,
    evaluate_oof_router_pareto,
    extract_identity_header_from_cache,
    extract_precall_cv_features,
    fit_predict_oof_depth2_tree,
    fit_predict_oof_logistic,
    fit_predict_oof_ridge,
    fuse_adaptive_highfps_var_with_stack,
    fuse_chunked_var_with_stack,
    fuse_cv_and_neon,
    fuse_highfps_var_with_stack,
    fuse_three_way_cv_neon_carbon,
    fuse_v5_and_neon_l1_marginal,
    load_cv_evidence,
    merge_adaptive_var_events,
    normalize_chunk_events_to_global,
    plan_adaptive_var_windows,
    propose_agentic_candidate_windows,
    run_adaptive_highfps_var,
    run_agentic_highfps_var,
    run_neon_agentic_video_call,
    run_single_match_chunked_var,
    run_single_match_tier3_carbon,
    sanitize_carbon_events,
    sanitize_neon_events,
    select_rapid_combo_windows,
    select_stratified_pilot_36,
    select_targeted_windows,
    sum_event_points,
)


def _sample_record(
    match_id: str = "fac_cbjj_hud_abc_00000",
    hud: str = "cbjj_hud",
    gt_a: int = 5,
    gt_b: int = 0,
    split: str = "calibration",
    leakage_ok: bool = True,
    uri: str = "gs://rollmetrics-ibjjf-vault/factory_clips_hd/fac_cbjj_hud_abc_00000/masked_v2.mp4",
) -> dict[str, Any]:
    return {
        "match_id": match_id,
        "video_id": "abc",
        "hud_template": hud,
        "uniform": "gi",
        "duration_sec": 300.0,
        "split": split,
        "leakage_check_passed": leakage_ok,
        "gold_hd_singlecam_ocr_clean": True,
        "mask_version": "v2",
        "gcs_masked_uri": uri,
        "in_clip_verified_points_a": gt_a,
        "in_clip_verified_points_b": gt_b,
    }


def _sample_cv_evidence() -> CVMatchEvidence:
    raises = [
        CandidateRaiseCluster(
            t_start=120.0,
            t_end=123.0,
            arm="right",
            athlete="A",
            n_frames=18,
            strict_frames=12,
            p_points_mean=0.91,
            p_points_max=0.97,
            p_adv_mean=0.04,
            p_pen_mean=0.01,
            p_2=0.05,
            p_3=0.90,
            p_4=0.05,
            pred_pts=3,
            v4_accepted=True,
            v4_pts=3,
            v4_confidence=0.96,
            is_uncertain=False,
        ),
        CandidateRaiseCluster(
            t_start=185.0,
            t_end=187.5,
            arm="right",
            athlete="A",
            n_frames=10,
            strict_frames=4,
            p_points_mean=0.45,
            p_points_max=0.62,
            p_adv_mean=0.20,
            p_pen_mean=0.05,
            p_2=0.70,
            p_3=0.20,
            p_4=0.10,
            pred_pts=2,
            v4_accepted=False,
            v4_pts=0,
            v4_confidence=0.0,
            is_uncertain=True,
        ),
    ]
    ev = CVMatchEvidence(
        match_id="fac_cbjj_hud_abc_00000",
        hud_template="cbjj_hud",
        uniform="gi",
        duration_sec=300.0,
        cv_pts_a=3,
        cv_pts_b=0,
        cv_adv_a=0,
        cv_adv_b=0,
        cv_pen_a=0,
        cv_pen_b=0,
        ref_visible_pct=96.0,
        n_episodes=14,
        posterior_mean_right=4.4,
        posterior_mean_left=0.1,
        p_zero_right=0.01,
        p_zero_left=0.98,
        v4_transitions=[
            {
                "t_sec": 121.0,
                "from_state": "GUARD",
                "to_state": "SIDE_CONTROL",
                "event": "GUARD_PASS",
                "pts": 3,
                "arm": "right",
                "confidence": 0.96,
            }
        ],
        candidate_raises=raises,
    )
    ev.uncertainty_score, ev.uncertainty_reasons = compute_cv_uncertainty_score(ev)
    return ev


def test_zero_leakage_guards_reject_raw_hud_and_heldout() -> None:
    good = _sample_record()
    assert assert_masked_calibration_record(good) == good["gcs_masked_uri"]

    with pytest.raises(ValueError, match="raw or HUD"):
        assert_masked_uri("gs://bucket/clip/raw.mp4")

    with pytest.raises(ValueError, match="raw or HUD"):
        assert_masked_uri("gs://bucket/clip/hud_card.jpg")

    with pytest.raises(ValueError, match="masked"):
        assert_masked_uri("gs://bucket/clip/video.mp4")

    with pytest.raises(ValueError, match="Zero-heldout"):
        assert_masked_calibration_record(_sample_record(split="heldout"))

    with pytest.raises(ValueError, match="leakage_check_passed"):
        assert_masked_calibration_record(_sample_record(leakage_ok=False))


def test_budget_guard_tracks_tokens_and_halts_at_cap() -> None:
    guard = BudgetGuard(max_budget_usd=0.50)
    guard.check_can_spend(reserve_usd=0.05)

    costs = guard.record_usage("gemini-4-neon", input_tokens=100_000, output_tokens=5_000, thought_tokens=3_000)
    assert costs["estimated_cost_usd"] == pytest.approx(0.375, abs=1e-4)
    assert costs["pricing_table_cost_usd"] == pytest.approx(0.20, abs=1e-4)

    with pytest.raises(BudgetExceededError):
        guard.check_can_spend(reserve_usd=0.15)

    snap = guard.snapshot()
    assert snap["call_count"] == 1
    assert snap["total_thought_tokens"] == 3_000


def test_stratified_pilot_36_selects_9_per_family_and_3_per_bucket() -> None:
    records: list[dict[str, Any]] = []
    idx = 0
    for fam in BROADCAST_FAMILIES:
        for gt_tot in (0, 0, 2, 2, 4, 5, 6, 7, 8, 10, 14, 18):
            idx += 1
            records.append(
                _sample_record(
                    match_id=f"fac_{fam}_v{idx:03d}_00000",
                    hud=fam,
                    gt_a=gt_tot,
                    gt_b=0,
                )
            )
    pilot = select_stratified_pilot_36(records)
    assert len(pilot) == 36
    for fam in BROADCAST_FAMILIES:
        sub = [r for r in pilot if r["hud_template"] == fam]
        assert len(sub) == 9
        low = sum(1 for r in sub if r["in_clip_verified_points_a"] <= 2)
        mid = sum(1 for r in sub if 3 <= r["in_clip_verified_points_a"] <= 7)
        hi = sum(1 for r in sub if r["in_clip_verified_points_a"] >= 8)
        assert (low, mid, hi) == (3, 3, 3)


def test_sanitize_neon_events_preserves_combos_and_dedups_echoes() -> None:
    parsed = {
        "wristband_arm": "right",
        "events": [
            # Illegal 1-point event must be dropped
            {"timestamp_sec": 20.0, "athlete": "A", "ref_arm": "right", "event_type": "sweep", "points": 1, "referee_confirmed": True, "confidence": 0.9, "evidence": "bad"},
            # Valid rapid 2 -> 3 -> 4 chain within 6s must ALL be preserved
            {"timestamp_sec": 100.0, "athlete": "A", "ref_arm": "right", "event_type": "sweep", "points": 2, "referee_confirmed": True, "confidence": 0.92, "evidence": "2 fingers right"},
            {"timestamp_sec": 102.5, "athlete": "A", "ref_arm": "right", "event_type": "guard_pass", "points": 3, "referee_confirmed": True, "confidence": 0.95, "evidence": "3 fingers right"},
            {"timestamp_sec": 105.0, "athlete": "A", "ref_arm": "right", "event_type": "mount", "points": 4, "referee_confirmed": True, "confidence": 0.96, "evidence": "4 fingers right"},
            # Duplicate echo of +4 mount within 2s must be deduped
            {"timestamp_sec": 106.5, "athlete": "A", "ref_arm": "right", "event_type": "mount", "points": 4, "referee_confirmed": True, "confidence": 0.80, "evidence": "still holding 4"},
            # Distinct mount -> back_control +4 after 2.5s must be preserved
            {"timestamp_sec": 108.0, "athlete": "A", "ref_arm": "right", "event_type": "back_control", "points": 4, "referee_confirmed": True, "confidence": 0.91, "evidence": "4 fingers back"},
            # End-of-match winner hand raise must be rejected
            {"timestamp_sec": 299.0, "athlete": "A", "ref_arm": "right", "event_type": "sweep", "points": 2, "referee_confirmed": False, "confidence": 0.70, "evidence": "winner hand raise"},
        ],
    }
    clean = sanitize_neon_events(parsed, duration_sec=300.0)
    assert [e["points"] for e in clean] == [2, 3, 4, 4]
    assert sum_event_points(clean) == (13, 0)


def test_fuse_cv_and_neon_agrees_corroborates_and_rescues() -> None:
    cv_ev = _sample_cv_evidence()
    # Neon detects the unaccepted sweep at 186s, misses the 0.96 high-conf CV guard pass at 121s
    neon_events = [
        {
            "timestamp_sec": 186.0,
            "athlete": "A",
            "ref_arm": "right",
            "event_type": "sweep",
            "points": 2,
            "referee_confirmed": True,
            "confidence": 0.88,
            "evidence": "2 fingers right arm",
        }
    ]
    pts_raw, _ = fuse_cv_and_neon(cv_ev, neon_events, mode="neon_raw")
    assert pts_raw == (2, 0)

    pts_fused, fused_evs = fuse_cv_and_neon(cv_ev, neon_events, mode="prob_fusion")
    assert pts_fused == (5, 0)
    assert any(e.get("fusion_source") == "cv_v4_rescue" for e in fused_evs)
    assert any(e.get("fusion_source") == "neon+fx2_raise" for e in fused_evs)


def test_cv_student_veto_drops_unconfirmed_end_of_bout_and_low_p_pts_false_positives() -> None:
    cv_ev = _sample_cv_evidence()
    # Add a low-p_pts unaccepted raise at 220s (advantage/non-points in 1080p student)
    cv_ev.candidate_raises.append(
        CandidateRaiseCluster(
            t_start=219.0,
            t_end=221.0,
            arm="right",
            athlete="A",
            n_frames=6,
            strict_frames=2,
            p_points_mean=0.14,
            p_points_max=0.22,
            p_adv_mean=0.65,
            p_pen_mean=0.05,
            p_2=0.5,
            p_3=0.3,
            p_4=0.2,
            pred_pts=2,
            v4_accepted=False,
            v4_pts=0,
            v4_confidence=0.0,
            is_uncertain=True,
        )
    )
    neon_events = [
        # Valid v4-accepted guard pass at 121s -> KEPT
        {"timestamp_sec": 121.0, "athlete": "A", "ref_arm": "right", "event_type": "guard_pass", "points": 3, "referee_confirmed": True, "confidence": 0.96, "evidence": "3 fingers"},
        # Uncorroborated (no fx2 raise at 60s, e.g. wide/occluded) ref-confirmed -> KEPT
        {"timestamp_sec": 60.0, "athlete": "B", "ref_arm": "left", "event_type": "takedown", "points": 2, "referee_confirmed": True, "confidence": 0.92, "evidence": "2 fingers"},
        # Grappling-only (referee_confirmed=False) -> DROPPED
        {"timestamp_sec": 150.0, "athlete": "A", "ref_arm": "right", "event_type": "mount", "points": 4, "referee_confirmed": False, "confidence": 0.90, "evidence": "grappling only"},
        # Aligns with unaccepted low-p_pts fx2 raise at 220s -> VETOED by 1080p student
        {"timestamp_sec": 220.0, "athlete": "A", "ref_arm": "right", "event_type": "sweep", "points": 2, "referee_confirmed": True, "confidence": 0.88, "evidence": "maybe sweep"},
        # End-of-clip artifact at 299.2s (dur=300s) -> DROPPED
        {"timestamp_sec": 299.2, "athlete": "B", "ref_arm": "left", "event_type": "sweep", "points": 2, "referee_confirmed": True, "confidence": 0.85, "evidence": "bell sweep"},
    ]
    pts_ref, _ = fuse_cv_and_neon(cv_ev, neon_events, mode="ref_confirmed")
    assert pts_ref == (5, 2)
    pts_veto, _ = fuse_cv_and_neon(cv_ev, neon_events, mode="cv_student_veto")
    assert pts_veto == (3, 2)


def test_load_cv_evidence_and_targeted_windows(tmp_path: Path) -> None:
    mid = "fac_cbjj_hud_abc_00000"
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    (shard_dir / f"{mid}.json").write_text(
        json.dumps(
            {
                "match_id": mid,
                "hud_template": "cbjj_hud",
                "uniform": "gi",
                "duration_sec": 300.0,
                "cv_pts": [3, 0],
                "cv_adv": [0, 0],
                "cv_pen": [0, 0],
                "ref_visible_pct": 95.0,
                "state_transitions": [
                    {"t_sec": 120.0, "pts": 3, "arm": "right", "event": "GUARD_PASS", "confidence": 0.95}
                ],
                "temporal_decoder": {
                    "n_episodes": 8,
                    "posterior_mean_right": 3.8,
                    "posterior_mean_left": 0.0,
                    "p_zero_right": 0.01,
                    "p_zero_left": 1.0,
                },
            }
        ),
        encoding="utf-8",
    )
    fx_dir = tmp_path / "fx2" / "hudmask_v2" / mid
    fx_dir.mkdir(parents=True)
    np.savez(
        fx_dir / "features.npz",
        t=np.linspace(0.0, 299.0, 300),
        r_frame=np.array([120, 121, 180, 181], dtype=np.int32),
        r_arm=np.array([1, 1, 0, 0], dtype=np.int8),
        r_strict=np.array([True, True, False, True], dtype=bool),
        r_pv=np.array([[0.1, 0.85, 0.05], [0.1, 0.85, 0.05], [0.7, 0.2, 0.1], [0.7, 0.2, 0.1]], dtype=np.float32),
        r_ps=np.array(
            [[0.92, 0.02, 0.01, 0.03, 0.02], [0.90, 0.02, 0.01, 0.05, 0.02], [0.55, 0.2, 0.05, 0.1, 0.1], [0.60, 0.2, 0.05, 0.1, 0.05]],
            dtype=np.float32,
        ),
    )
    ev = load_cv_evidence(_sample_record(match_id=mid), shard_dir, tmp_path / "fx2")
    assert ev.cv_pts_a == 3
    assert len(ev.candidate_raises) == 2
    assert ev.uncertainty_score > 0.0
    wins = select_targeted_windows(ev)
    assert len(wins) == 2
    assert "FAST CV DETECTOR SUMMARY" in build_mode_b_prompt(ev)
    assert "ORIGINAL MATCH SECONDS" in build_mode_c_prompt(
        ev,
        [{"reel_start": 0.0, "reel_end": 10.0, "match_start": 116.0, "match_end": 126.0, "reason": "v4"}],
    )


def test_run_neon_agentic_video_call_deletes_uploaded_file_in_finally(tmp_path: Path) -> None:
    dummy_mp4 = tmp_path / "masked.mp4"
    dummy_mp4.write_bytes(b"fake-mp4")

    deleted_names: list[str] = []

    class _FakeFiles:
        def upload(self, *, file: str) -> dict[str, Any]:
            return {"name": "files/test123", "uri": "https://generativelanguage.googleapis.com/v1beta/files/test123", "state": "ACTIVE"}

        def delete(self, *, name: str) -> None:
            deleted_names.append(name)

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> dict[str, Any]:
            assert kwargs["input"][0]["processing"] == "agentic"
            assert kwargs["background"] is True
            return {
                "id": "int-1",
                "status": "completed",
                "outputs": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "athlete_a_attire": "white gi",
                                "athlete_b_attire": "blue gi",
                                "wristband_arm": "right",
                                "events": [
                                    {
                                        "timestamp_sec": 95.0,
                                        "athlete": "A",
                                        "ref_arm": "right",
                                        "event_type": "takedown",
                                        "points": 2,
                                        "referee_confirmed": True,
                                        "confidence": 0.94,
                                        "evidence": "2 fingers right arm",
                                    }
                                ],
                                "points_a": 2,
                                "points_b": 0,
                                "winner": "A",
                                "method": "points",
                            }
                        ),
                    }
                ],
                "usage": {
                    "total_input_tokens": 12000,
                    "total_output_tokens": 400,
                    "total_thought_tokens": 800,
                    "total_tokens": 13200,
                },
            }

    class _FakeClient:
        files = _FakeFiles()
        interactions = _FakeInteractions()

    guard = BudgetGuard(max_budget_usd=5.0)
    res = run_neon_agentic_video_call(
        _FakeClient(),
        dummy_mp4,
        "test prompt",
        budget_guard=guard,
    )
    assert deleted_names == ["files/test123"]
    assert res["input_tokens"] == 12000
    assert res["output_tokens"] == 1200
    assert res["thought_tokens"] == 800
    assert res["parsed"]["points_a"] == 2
    assert guard.call_count == 1


def test_metrics_and_confidence_gated_cascade_pareto() -> None:
    cv_rows = []
    neon_by_id = {}
    for i in range(4):
        mid = f"m{i}"
        m_cv = compute_match_score_metrics(6 if i >= 2 else 0, 0, 2 if i >= 2 else 0, 0)
        cv_rows.append(
            {
                "match_id": mid,
                "video_id": f"v{i}",
                "hud_template": BROADCAST_FAMILIES[i],
                "uncertainty_score": float(i * 3.0),
                "latency_sec": 0.4,
                "estimated_cost_usd": 0.0,
                "pricing_table_cost_usd": 0.0,
                **m_cv,
            }
        )
        m_neon = compute_match_score_metrics(6 if i >= 2 else 0, 0, 6 if i >= 2 else 0, 0)
        neon_by_id[mid] = {
            "match_id": mid,
            "video_id": f"v{i}",
            "hud_template": BROADCAST_FAMILIES[i],
            "uncertainty_score": float(i * 3.0),
            "latency_sec": 45.0,
            "estimated_cost_usd": 0.08,
            "pricing_table_cost_usd": 0.04,
            **m_neon,
        }

    agg_cv = aggregate_metrics(cv_rows)
    assert agg_cv["mean_mae_best"] == pytest.approx(1.0)
    assert agg_cv["exact_match_pct"] == pytest.approx(50.0)

    curve = evaluate_confidence_gated_cascade(cv_rows, neon_by_id, escalation_fracs=(0.0, 0.5, 1.0))
    assert curve[0]["mean_mae_best"] == pytest.approx(1.0)
    assert curve[1]["mean_mae_best"] < curve[0]["mean_mae_best"]
    assert curve[2]["mean_mae_best"] == pytest.approx(0.0)


def test_precall_features_and_oof_router_zero_leakage() -> None:
    ev_zero = CVMatchEvidence(
        match_id="m_zero",
        hud_template="cbjj_hud",
        uniform="gi",
        duration_sec=180.0,
        cv_pts_a=0,
        cv_pts_b=0,
        cv_adv_a=0,
        cv_adv_b=0,
        cv_pen_a=0,
        cv_pen_b=0,
        ref_visible_pct=98.0,
        n_episodes=2,
        posterior_mean_right=0.0,
        posterior_mean_left=0.0,
        p_zero_right=1.0,
        p_zero_left=1.0,
    )
    ev_active = _sample_cv_evidence()
    f_zero = extract_precall_cv_features(_sample_record(match_id="m_zero", gt_a=0, gt_b=0), ev_zero)
    f_active = extract_precall_cv_features(_sample_record(match_id="m_active", gt_a=5, gt_b=0), ev_active)
    assert f_zero.is_zero_zero == 1.0
    assert f_active.is_zero_zero == 0.0
    assert len(f_active.to_vector(PRECALL_FEATURE_NAMES)) == len(PRECALL_FEATURE_NAMES)
    assert compute_precall_rule_priority(f_zero) < compute_precall_rule_priority(f_active)

    # Verify OOF Ridge, Logistic, Tree, and Pareto run cleanly with strict group separation
    rng = np.random.default_rng(42)
    x_mat = rng.normal(size=(24, len(PRECALL_FEATURE_NAMES)))
    y_gain = (x_mat[:, 0] * 1.5 + rng.normal(scale=0.2, size=24)).astype(np.float64)
    groups = [f"vid_{i // 6}" for i in range(24)]
    p_ridge = fit_predict_oof_ridge(x_mat, y_gain, groups, alpha=20.0)
    p_logit = fit_predict_oof_logistic(x_mat, y_gain, groups, l2_reg=10.0)
    p_tree = fit_predict_oof_depth2_tree(x_mat, y_gain, groups, min_leaf=4)
    assert p_ridge.shape == (24,)
    assert np.all((p_logit >= 0.0) & (p_logit <= 1.0))
    assert p_tree.shape == (24,)

    recs = [_sample_record(match_id=f"m{i}", hud=BROADCAST_FAMILIES[i % 4]) | {"video_id": groups[i]} for i in range(24)]
    cv_rows = {
        r["match_id"]: {
            "match_id": r["match_id"],
            "hud_template": r["hud_template"],
            "latency_sec": 0.4,
            "estimated_cost_usd": 0.0,
            "pricing_table_cost_usd": 0.0,
            **compute_match_score_metrics(4, 0, 2, 0),
        }
        for r in recs
    }
    l2_rows = {
        r["match_id"]: {
            "match_id": r["match_id"],
            "hud_template": r["hud_template"],
            "latency_sec": 60.0,
            "estimated_cost_usd": 0.06,
            "pricing_table_cost_usd": 0.04,
            **compute_match_score_metrics(4, 0, 4, 0),
        }
        for r in recs
    }
    pareto = evaluate_oof_router_pareto(recs, cv_rows, l2_rows, p_ridge, "video_id", escalation_fracs=(0.0, 0.5, 1.0))
    assert pareto[0]["mean_mae_best"] == pytest.approx(1.0)
    assert pareto[1]["mean_mae_best"] < pareto[0]["mean_mae_best"]
    assert pareto[2]["mean_mae_best"] == pytest.approx(0.0)


def test_arbitrate_v5_and_neon_events_veto_rescue_and_value_override() -> None:
    # Build synthetic bout combining:
    # - 30s agreed event where Neon says +4 (conf 0.92) but 1080p student says +3 (p3=0.88, v5_conf=0.99)
    # - 70s Neon-only hallucination where 1080p student saw non-points (p_pts=0.01, ref_vis=96%) -> vetoed
    # - 110s crisp v5-only +4 combo missed by Neon (v5_conf=0.99, fx2 p_pts=0.92) -> rescued
    raises = [
        CandidateRaiseCluster(29.0, 32.0, "right", "A", 12, 8, 0.92, 0.96, 0.02, 0.01, 0.05, 0.88, 0.07, 3, True, 3, 0.99, False),
        CandidateRaiseCluster(69.0, 71.0, "right", "A", 6, 1, 0.01, 0.01, 0.80, 0.05, 0.3, 0.3, 0.4, 4, False, 0, 0.0, False),
        CandidateRaiseCluster(109.0, 112.0, "right", "A", 14, 10, 0.88, 0.92, 0.03, 0.01, 0.02, 0.05, 0.93, 4, True, 4, 0.99, False),
    ]
    ev = CVMatchEvidence(
        match_id="m_arb",
        hud_template="ibjjf_hud",
        uniform="gi",
        duration_sec=240.0,
        cv_pts_a=7,
        cv_pts_b=0,
        cv_adv_a=0,
        cv_adv_b=0,
        cv_pen_a=0,
        cv_pen_b=0,
        ref_visible_pct=96.0,
        n_episodes=6,
        posterior_mean_right=7.1,
        posterior_mean_left=0.0,
        p_zero_right=0.0,
        p_zero_left=1.0,
        v4_transitions=[
            {"t_sec": 30.5, "pts": 3, "arm": "right", "event": "GUARD_PASS", "confidence": 0.99},
            {"t_sec": 110.5, "pts": 4, "arm": "right", "event": "MOUNT", "confidence": 0.99},
        ],
        candidate_raises=raises,
    )
    raw_neon = {
        "wristband_arm": "right",
        "events": [
            {"timestamp_sec": 30.0, "athlete": "A", "ref_arm": "right", "event_type": "mount", "points": 4, "referee_confirmed": True, "confidence": 0.92, "evidence": "4 fingers"},
            {"timestamp_sec": 70.0, "athlete": "A", "ref_arm": "right", "event_type": "back_control", "points": 4, "referee_confirmed": True, "confidence": 0.90, "evidence": "hallucinated back"},
        ],
    }
    (pa, pb), kept, stats = arbitrate_v5_and_neon_events(ev, raw_neon, EventArbitrationConfig())
    assert (pa, pb) == (7, 0)
    assert stats["student_val_override"] == 1
    assert stats["vetoed_fx2_low_p"] == 1
    assert stats["rescued_v5"] == 1
    assert len(kept) == 2


def test_whole_match_ibjjf_state_constraints_and_l1_marginal_legality() -> None:
    # Fake trajectory with zero standing/guard reset until t=150s and post-match lifecycle at t>=235s
    class _FakeTraj:
        def __init__(self) -> None:
            self.t = np.linspace(0.0, 240.0, 241)
            self.position = np.zeros((241, 9), dtype=np.float32)
            self.position[:, 5] = 0.90  # continuous side control / dominant pin (no reset)
            self.lifecycle = np.zeros((241, 4), dtype=np.float32)
            self.lifecycle[235:, 3] = 0.95  # post-match winner raise

    raises = [
        CandidateRaiseCluster(99.0, 103.5, "right", "A", 20, 12, 0.92, 0.95, 0.02, 0.01, 0.1, 0.8, 0.1, 3, True, 3, 0.98, False),
    ]
    ev = CVMatchEvidence(
        match_id="m_sg",
        hud_template="cbjj_hud",
        uniform="gi",
        duration_sec=240.0,
        cv_pts_a=3,
        cv_pts_b=0,
        cv_adv_a=0,
        cv_adv_b=0,
        cv_pen_a=0,
        cv_pen_b=0,
        ref_visible_pct=95.0,
        n_episodes=4,
        posterior_mean_right=3.0,
        posterior_mean_left=0.0,
        p_zero_right=0.0,
        p_zero_left=1.0,
        v4_transitions=[
            {"t_sec": 101.0, "pts": 3, "arm": "right", "event": "GUARD_PASS", "confidence": 0.98},
        ],
        candidate_raises=raises,
    )
    merged = [
        # Single-cluster split (100.0s +2 agreed + 102.0s +3 neon_only inside one v5 +3 cluster) -> collapses to +3
        {"timestamp_sec": 100.0, "athlete": "A", "event_type": "knee_on_belly", "points": 2, "arb_source": "agreed"},
        {"timestamp_sec": 102.0, "athlete": "A", "event_type": "guard_pass", "points": 3, "arb_source": "neon_only"},
        # Unagreed duplicate guard pass 12s later without positional reset -> suppressed
        {"timestamp_sec": 114.0, "athlete": "A", "event_type": "guard_pass", "points": 3, "arb_source": "v5_rescue"},
        # Post-match winner raise artifact at 238s -> suppressed
        {"timestamp_sec": 238.0, "athlete": "A", "event_type": "sweep", "points": 2, "arb_source": "neon_only"},
    ]
    (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(merged, ev, _FakeTraj())
    assert (pa, pb) == (3, 0)
    assert len(clean) == 1
    assert sup["single_cluster_split"] == 1
    assert sup["unagreed_rescore_no_reset"] == 1
    assert sup["post_match_lifecycle"] == 1

    # IBJJF legality check: convolve_ibjjf_bernoulli_l1_median must NEVER return 1
    for pr in (0.1, 0.45, 0.5, 0.55, 0.9):
        val = convolve_ibjjf_bernoulli_l1_median([(2, pr)])
        assert val != 1
    (la, lb), _ = fuse_v5_and_neon_l1_marginal(
        ev,
        {"wristband_arm": "right", "events": [{"timestamp_sec": 101.0, "athlete": "A", "ref_arm": "right", "event_type": "guard_pass", "points": 3, "referee_confirmed": True, "confidence": 0.95, "evidence": "3 fingers"}]},
    )
    assert (la, lb) == (3, 0)


def test_decision1_dispute_collection_call_and_v5_gated_veto() -> None:
    assert estimate_decision1_cost_usd(1000) == pytest.approx(0.0001)
    q_no_prior = build_decision1_dispute_questions(has_prior_25s=False)
    assert "ref_confirms_points" in q_no_prior and "is_resignal_duplicate" not in q_no_prior
    q_prior = build_decision1_dispute_questions(has_prior_25s=True)
    assert "is_resignal_duplicate" in q_prior

    ev = _sample_cv_evidence()
    kept = [
        {"timestamp_sec": 121.0, "athlete": "A", "event_type": "guard_pass", "points": 3, "confidence": 0.95, "arb_source": "agreed"},
        {"timestamp_sec": 140.0, "athlete": "A", "event_type": "mount", "points": 4, "confidence": 0.90, "arb_source": "neon_only"},
    ]
    disps = collect_disputed_events_for_decision1(ev, kept, include_agreed_val_disagree=True)
    assert len(disps) == 1
    assert disps[0]["dispute_kind"] == "neon_only"
    assert disps[0]["has_prior_25s"] is True

    # Mock v1beta client.decisions.create
    class _FakeAns:
        def __init__(self, noul: float = 0.0, choice: str = "0", probs: dict[str, float] | None = None) -> None:
            self.noul = noul
            self.choice = choice
            self.probabilities = probs or {}

    class _FakeResp:
        def __init__(self) -> None:
            self.usage = type("_U", (), {"total_input_tokens": 1100})()
            self.answers = {
                "ref_confirms_points": _FakeAns(noul=0.31),
                "clip_points_choice": _FakeAns(choice="4", probs={"0": 0.35, "2": 0.05, "3": 0.10, "4": 0.50}),
                "is_resignal_duplicate": _FakeAns(noul=0.22),
            }

    class _FakeDecisions:
        def create(self, **kwargs: Any) -> Any:
            assert kwargs["model"] == "gemini-decision-1"
            assert "is_resignal_duplicate" in kwargs["questions"]
            return _FakeResp()

    class _FakeClient:
        decisions = _FakeDecisions()

    guard = BudgetGuard(max_budget_usd=0.50)
    verdict = call_decision1_dispute_clip(
        _FakeClient(), b"fake-mp4-bytes", disps[0], t0=136.0, clip_dur=8.0, budget_guard=guard
    )
    assert verdict["input_tokens"] == 1100
    assert verdict["cost_usd"] == pytest.approx(0.00011)
    assert guard.call_count == 1

    # Low-activity CV bout (v5_total_pts=3 <= 6) => D1 vetoes low-p_ref neon_only +4 -> (3, 0)
    d1_map = {disps[0]["dispute_key"]: verdict}
    d1_cfg = Decision1VetoConfig(neon_only_min_ref_p=0.40, neon_only_max_v5_tot=6)
    (pa_lo, pb_lo), evs_lo, st_lo = apply_decision1_dispute_veto(
        kept, disps, d1_map, config=d1_cfg, v5_total_pts=3
    )
    assert (pa_lo, pb_lo) == (3, 0)
    assert len(evs_lo) == 1
    assert st_lo["d1_vetoed_neon_only"] == 1

    # High-activity CV bout (v5_total_pts=8 > 6) => protects Neon's rapid-combo addition -> (7, 0)
    (pa_hi, pb_hi), evs_hi, st_hi = apply_decision1_dispute_veto(
        kept, disps, d1_map, config=d1_cfg, v5_total_pts=8
    )
    assert (pa_hi, pb_hi) == (7, 0)
    assert len(evs_hi) == 2
    assert st_hi["d1_vetoed_neon_only"] == 0


def test_tier3_carbon_priority_and_prompt_forensics() -> None:
    ev_calm = _sample_cv_evidence()
    neon_agree = [
        {"timestamp_sec": 120.5, "athlete": "A", "ref_arm": "right", "event_type": "guard_pass", "points": 3, "referee_confirmed": True, "confidence": 0.95, "evidence": "3 fingers"},
    ]
    p_calm, r_calm = compute_tier3_escalation_priority(ev_calm, neon_agree, (3, 0), [])
    assert r_calm == []

    # High disagreement + winner flip + low ref visibility + disputes must rank much higher
    ev_hard = CVMatchEvidence(
        match_id="fac_hard_01",
        hud_template="ibjjf_hud",
        duration_sec=360.0,
        uniform="gi",
        cv_pts_a=3,
        cv_pts_b=0,
        cv_adv_a=0,
        cv_adv_b=0,
        cv_pen_a=0,
        cv_pen_b=0,
        posterior_mean_right=3.5,
        posterior_mean_left=0.4,
        p_zero_right=0.05,
        p_zero_left=0.85,
        ref_visible_pct=55.0,
        n_episodes=14,
        v4_transitions=[{"t_sec": 120.0, "arm": "right", "pts": 3, "confidence": 0.85}],
        candidate_raises=[],
    )
    neon_flip = [
        {"timestamp_sec": 90.0, "athlete": "A", "ref_arm": "right", "event_type": "sweep", "points": 2, "referee_confirmed": True, "confidence": 0.90, "evidence": "2 fingers"},
        {"timestamp_sec": 180.0, "athlete": "B", "ref_arm": "left", "event_type": "mount", "points": 4, "referee_confirmed": True, "confidence": 0.92, "evidence": "4 fingers"},
        {"timestamp_sec": 210.0, "athlete": "B", "ref_arm": "left", "event_type": "back_control", "points": 4, "referee_confirmed": True, "confidence": 0.93, "evidence": "4 fingers"},
    ]
    disps = [
        {"dispute_kind": "neon_only", "timestamp_sec": 180.0, "athlete": "B", "proposed_points": 4},
        {"dispute_kind": "neon_only", "timestamp_sec": 210.0, "athlete": "B", "proposed_points": 4},
    ]
    p_hard, r_hard = compute_tier3_escalation_priority(ev_hard, neon_flip, (2, 8), disps)
    assert p_hard > p_calm + 15.0
    assert any("high_complexity" in r for r in r_hard)
    assert any("low_ref_vis" in r for r in r_hard)
    assert "winner_flip" in r_hard

    prompt = build_tier3_carbon_forensic_prompt(
        ev_hard,
        neon_flip,
        [
            {
                "timestamp_sec": 180.0,
                "athlete": "B",
                "dispute_kind": "neon_only",
                "proposed_points": 4,
                "p_ref_confirms_points": 0.72,
                "clip_points_probs": {"0": 0.10, "4": 0.85},
                "clip_points_choice": "4",
                "p_is_resignal_duplicate": 0.05,
            }
        ],
    )
    assert "ANATOMICAL RIGHT ARM" in prompt
    assert "RAPID BLOWOUT COMBO CHAINS" in prompt
    assert "is_resignal_reminder=true" in prompt
    assert "SYSTEM-1 DECISION-1 CLIP VERDICTS" in prompt


def test_tier3_carbon_sanitize_and_three_way_fusion() -> None:
    ev = _sample_cv_evidence()  # v5 has right +3 at t=120s
    neon_events = [
        {"timestamp_sec": 120.5, "athlete": "A", "ref_arm": "right", "event_type": "guard_pass", "points": 3, "referee_confirmed": True, "confidence": 0.92, "evidence": "3 fingers"},
        {"timestamp_sec": 210.0, "athlete": "A", "ref_arm": "right", "event_type": "sweep", "points": 2, "referee_confirmed": True, "confidence": 0.88, "evidence": "hallucinated"},
    ]
    carbon_parsed = {
        "wristband_arm": "right",
        "events": [
            {"timestamp_sec": 121.0, "athlete": "A", "ref_arm": "right", "event_type": "guard_pass", "points": 3, "referee_confirmed": True, "is_resignal_reminder": False, "confidence": 0.97, "evidence": "3 fingers"},
            {"timestamp_sec": 129.0, "athlete": "A", "ref_arm": "right", "event_type": "guard_pass", "points": 3, "referee_confirmed": True, "is_resignal_reminder": True, "confidence": 0.90, "evidence": "table reminder"},
            {"timestamp_sec": 165.0, "athlete": "B", "ref_arm": "left", "event_type": "mount", "points": 4, "referee_confirmed": True, "is_resignal_reminder": False, "confidence": 0.95, "evidence": "4 fingers missed by cv and neon"},
            {"timestamp_sec": 185.0, "athlete": "B", "ref_arm": "left", "event_type": "sweep", "points": 2, "referee_confirmed": False, "is_resignal_reminder": False, "confidence": 0.55, "evidence": "uncertain"},
        ],
    }
    san = sanitize_carbon_events(carbon_parsed, ev.duration_sec)
    assert len(san) == 3  # reminder echo stripped
    assert all(float(e["timestamp_sec"]) != 129.0 for e in san)

    (pa_dir, pb_dir), _, _ = fuse_three_way_cv_neon_carbon(ev, neon_events, carbon_parsed, mode="carbon_direct")
    assert (pa_dir, pb_dir) == (3, 6)

    (pa_ref, pb_ref), _, _ = fuse_three_way_cv_neon_carbon(ev, neon_events, carbon_parsed, mode="carbon_ref_only")
    assert (pa_ref, pb_ref) == (3, 4)

    (pa_3w, pb_3w), _, st_3w = fuse_three_way_cv_neon_carbon(ev, neon_events, carbon_parsed, mode="three_way_consensus")
    # Keeps 3-way agreed A +3, keeps high-conf carbon-only B +4, drops unconfirmed B +2 and neon-only A +2
    assert (pa_3w, pb_3w) == (3, 4)
    assert st_3w["majority_3way"] == 1
    assert st_3w["carbon_only_kept"] == 1
    assert st_3w["carbon_only_dropped"] == 1
    assert pa_3w != 1 and pb_3w != 1

    # carbon_override_stack Branch 1: 3-way unanimity (v5 == neon == carbon == (3, 0))
    neon_unanimous = [neon_events[0]]
    carbon_unanimous = {"wristband_arm": "right", "events": [carbon_parsed["events"][0]]}
    (pa_u, pb_u), _, st_u = fuse_three_way_cv_neon_carbon(
        ev, neon_unanimous, carbon_unanimous, mode="carbon_override_stack", d1_fallback_pts=(5, 0)
    )
    assert (pa_u, pb_u) == (3, 0)
    assert st_u["three_way_unanimous"] == 1

    # carbon_override_stack Branch 2: Carbon actively overrules Neon (carbon (3,6) != neon (5,0)) -> Layer 2A + State Graph
    (pa_ov, pb_ov), _, st_ov = fuse_three_way_cv_neon_carbon(
        ev, neon_events, carbon_parsed, mode="carbon_override_stack", d1_fallback_pts=(5, 0)
    )
    assert st_ov["carbon_active_override"] == 1
    assert pa_ov != 1 and pb_ov != 1

    # carbon_override_stack Branch 3: Carbon echoes Neon while v5 disagrees -> preserves audited D1 fallback
    carbon_echo = {
        "wristband_arm": "right",
        "events": [
            {**e, "is_resignal_reminder": False} for e in neon_events
        ],
    }
    (pa_ec, pb_ec), _, st_ec = fuse_three_way_cv_neon_carbon(
        ev, neon_events, carbon_echo, mode="carbon_override_stack", d1_fallback_pts=(3, 0)
    )
    assert (pa_ec, pb_ec) == (3, 0)
    assert st_ec["carbon_echo_keep_d1"] == 1


def test_run_single_match_tier3_carbon_mocked_and_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rollmetrics.video.cv_neon_hybrid as mod

    deleted_files: list[str] = []
    create_calls: list[dict[str, Any]] = []

    def _fake_dl(_uri: str, dest: Path) -> Path:
        dest.write_bytes(b"fake-masked-mp4")
        return dest

    def _fake_prep(src: Path, dest: Path, **_kwargs: Any) -> Path:
        dest.write_bytes(src.read_bytes())
        return dest

    class _FakeFiles:
        def upload(self, file: str) -> dict[str, Any]:
            assert Path(file).exists()
            return {"name": "files/t3_abc", "uri": "https://example.invalid/files/t3_abc", "state": "ACTIVE"}

        def get(self, name: str) -> dict[str, Any]:
            return {"name": name, "uri": "https://example.invalid/files/t3_abc", "state": "ACTIVE"}

        def delete(self, name: str) -> None:
            deleted_files.append(name)

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> dict[str, Any]:
            create_calls.append(kwargs)
            return {
                "id": "int_t3_1",
                "status": "completed",
                "usage": {"total_input_tokens": 3000, "total_output_tokens": 1500, "total_thought_tokens": 400},
                "outputs": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "athlete_a_attire": "white gi",
                                "athlete_b_attire": "blue gi",
                                "wristband_arm": "right",
                                "events": [
                                    {
                                        "timestamp_sec": 120.0,
                                        "athlete": "A",
                                        "ref_arm": "right",
                                        "event_type": "guard_pass",
                                        "points": 3,
                                        "referee_confirmed": True,
                                        "is_resignal_reminder": False,
                                        "confidence": 0.96,
                                        "evidence": "3 fingers right arm",
                                    }
                                ],
                                "points_a": 3,
                                "points_b": 0,
                                "advantages_a": 1,
                                "advantages_b": 0,
                                "penalties_a": 0,
                                "penalties_b": 0,
                                "winner": "A",
                                "method": "points",
                                "audit_notes": "Clean pass confirmed.",
                            }
                        ),
                    }
                ],
            }

    class _FakeClient:
        files = _FakeFiles()
        interactions = _FakeInteractions()

    monkeypatch.setattr(mod, "download_masked_gcs_video", _fake_dl)
    monkeypatch.setattr(mod, "prepare_mode_b_video", _fake_prep)

    # Zero-leakage check: heldout or raw.mp4 must raise immediately
    with pytest.raises(ValueError, match="heldout|calibration"):
        run_single_match_tier3_carbon(
            _sample_record(split="heldout"),
            _sample_cv_evidence(),
            [],
            [],
            cache_dir=tmp_path,
            client=_FakeClient(),
        )

    rec = _sample_record(match_id="fac_t3_mock_01")
    guard = BudgetGuard(max_budget_usd=10.0)
    res1 = run_single_match_tier3_carbon(
        rec,
        _sample_cv_evidence(),
        [],
        [],
        cache_dir=tmp_path,
        client=_FakeClient(),
        budget_guard=guard,
    )
    assert res1["from_cache"] is False
    assert res1["model"] == CARBON_MODEL_ID
    assert sum_event_points(res1["sanitized_events"]) == (3, 0)
    assert create_calls[0]["input"][0]["processing"] == "agentic"
    assert deleted_files == ["files/t3_abc"]
    assert guard.call_count == 1

    # Second call hits atomic cache with zero new API calls
    res2 = run_single_match_tier3_carbon(
        rec,
        _sample_cv_evidence(),
        [],
        [],
        cache_dir=tmp_path,
        client=_FakeClient(),
        budget_guard=guard,
    )
    assert res2["from_cache"] is True
    assert len(create_calls) == 1
    assert guard.call_count == 1


def test_chunked_var_schedule_identity_prompt_and_seam_dedup() -> None:
    # Short match -> single chunk
    assert build_overlapping_chunk_schedule(55.0) == [(0.0, 55.0)]
    # Tail within min_tail_sec -> merged cleanly into last chunk
    assert build_overlapping_chunk_schedule(68.0) == [(0.0, 68.0)]
    # 292s match -> overlapping 60s chunks with 50s stride (>=10s overlap) covering full [0, 292]
    sched = build_overlapping_chunk_schedule(292.0, chunk_sec=60.0, stride_sec=50.0)
    assert sched[0] == (0.0, 60.0)
    assert sched[-1][1] == pytest.approx(292.0)
    for (_, prev_end), (cur_start, _) in itertools.pairwise(sched):
        assert prev_end - cur_start >= 10.0 - 1e-6

    # Causal priority ranks high-scoring blowout well above calm bout
    ev_calm = _sample_cv_evidence()
    p_calm, _ = compute_chunked_var_priority(ev_calm, [], (3, 0), (3, 0))
    ev_blow = CVMatchEvidence(
        match_id="fac_blow_01",
        hud_template="ibjjf_hud",
        duration_sec=240.0,
        uniform="gi",
        cv_pts_a=16,
        cv_pts_b=0,
        cv_adv_a=0,
        cv_adv_b=0,
        cv_pen_a=0,
        cv_pen_b=0,
        posterior_mean_right=17.5,
        posterior_mean_left=0.2,
        p_zero_right=0.0,
        p_zero_left=0.95,
        ref_visible_pct=92.0,
        n_episodes=34,
        v4_transitions=[],
        candidate_raises=[],
    )
    p_blow, r_blow = compute_chunked_var_priority(ev_blow, [], (18, 0), (20, 0))
    assert p_blow > p_calm + 20.0
    assert any("blowout_tier" in r for r in r_blow)
    assert any("rapid_pace" in r for r in r_blow)

    # Identity header propagation into prompt
    hdr = extract_identity_header_from_cache(
        {
            "raw_parsed": {
                "athlete_a_attire": "White gi with blue belt",
                "athlete_b_attire": "Royal blue gi with blue belt",
                "wristband_arm": "right",
            }
        }
    )
    prompt = build_chunked_var_prompt(ev_calm, 100.0, 160.0, 2, 5, hdr)
    assert "White gi with blue belt" in prompt
    assert "Royal blue gi with blue belt" in prompt
    assert "CHUNK 3/5" in prompt
    assert "100.0s" in prompt

    # Local-timestamp safeguard: if model puts local ts=12.0 in timestamp_sec on chunk [100,160], remap -> 112.0
    norm = normalize_chunk_events_to_global(
        {
            "events": [
                {
                    "local_timestamp_sec": 12.0,
                    "timestamp_sec": 12.0,
                    "athlete": "A",
                    "ref_arm": "right",
                    "event_type": "guard_pass",
                    "points": 3,
                    "referee_confirmed": True,
                    "is_resignal_reminder": False,
                    "confidence": 0.94,
                    "evidence": "3 fingers",
                }
            ]
        },
        100.0,
        160.0,
        chunk_idx=2,
    )
    assert norm[0]["timestamp_sec"] == pytest.approx(112.0)

    # Overlap seam deduplication across Chunk 0 [0,60] and Chunk 1 [50,110] + rapid combo preservation
    chunk_outputs = [
        {
            "chunk_idx": 0,
            "chunk_t0": 0.0,
            "chunk_t1": 60.0,
            "raw_parsed": {
                "events": [
                    {
                        "local_timestamp_sec": 56.0,
                        "timestamp_sec": 56.0,
                        "athlete": "B",
                        "ref_arm": "left",
                        "event_type": "guard_pass",
                        "points": 3,
                        "referee_confirmed": True,
                        "is_resignal_reminder": False,
                        "confidence": 0.85,
                        "evidence": "edge of chunk 0",
                    }
                ]
            },
        },
        {
            "chunk_idx": 1,
            "chunk_t0": 50.0,
            "chunk_t1": 110.0,
            "raw_parsed": {
                "events": [
                    {
                        "local_timestamp_sec": 7.0,
                        "timestamp_sec": 57.0,
                        "athlete": "B",
                        "ref_arm": "left",
                        "event_type": "guard_pass",
                        "points": 3,
                        "referee_confirmed": True,
                        "is_resignal_reminder": False,
                        "confidence": 0.96,
                        "evidence": "interior of chunk 1",
                    },
                    {
                        "local_timestamp_sec": 10.5,
                        "timestamp_sec": 60.5,
                        "athlete": "B",
                        "ref_arm": "left",
                        "event_type": "mount",
                        "points": 4,
                        "referee_confirmed": True,
                        "is_resignal_reminder": False,
                        "confidence": 0.95,
                        "evidence": "rapid +3 -> +4 pass-to-mount combo",
                    },
                ]
            },
        },
    ]
    stitched, st = deduplicate_chunked_seam_events(chunk_outputs, 120.0)
    assert st["seam_deduped"] == 1
    assert len(stitched) == 2
    assert sum_event_points(stitched) == (0, 7)
    assert stitched[0]["evidence"] == "interior of chunk 1"

    # Fusion modes enforce IBJJF legality (S != 1)
    (pa_no, pb_no), _, _ = fuse_chunked_var_with_stack(ev_calm, (3, 0), [], stitched, mode="noop_keep_t3")
    assert (pa_no, pb_no) == (3, 0)
    (pa_dir, pb_dir), _, _ = fuse_chunked_var_with_stack(ev_calm, (3, 0), [], stitched, mode="chunked_direct")
    assert (pa_dir, pb_dir) == (0, 7)
    (pa_up, pb_up), _, st_up = fuse_chunked_var_with_stack(ev_calm, (0, 7), [], stitched, mode="chunked_blowout_upgrade")
    assert (pa_up, pb_up) == (0, 7)
    assert st_up["kept_t3_not_blowout_upgrade"] == 1
    (pa_un, pb_un), _, _ = fuse_chunked_var_with_stack(
        ev_calm,
        (3, 0),
        [{"timestamp_sec": 120.0, "athlete": "A", "event_type": "guard_pass", "points": 3, "confidence": 0.95, "referee_confirmed": True}],
        stitched,
        mode="chunked_union_with_t3",
    )
    assert (pa_un, pb_un) == (3, 7)
    assert pa_un != 1 and pb_un != 1

    # chunked_blowout_leader_union blocks trailing-athlete swap additions (t3_b=0 < 9)
    (_pa_bl_blk, pb_bl_blk), _, st_blk = fuse_chunked_var_with_stack(
        ev_calm,
        (12, 0),
        [{"timestamp_sec": 120.0, "athlete": "A", "event_type": "mount", "points": 4, "confidence": 0.95, "referee_confirmed": True}],
        stitched,
        mode="chunked_blowout_leader_union",
    )
    assert st_blk["chunked_union_added"] == 0
    assert pb_bl_blk == 0

    # chunked_blowout_leader_union appends high-conf (>=0.90) events for active blowout leader (t3_b=9 >= 9)
    (pa_bl_ok, pb_bl_ok), _, st_ok = fuse_chunked_var_with_stack(
        ev_calm,
        (3, 9),
        [{"timestamp_sec": 120.0, "athlete": "A", "event_type": "guard_pass", "points": 3, "confidence": 0.95, "referee_confirmed": True}],
        stitched,
        mode="chunked_blowout_leader_union",
    )
    assert st_ok["chunked_union_added"] == 2
    assert (pa_bl_ok, pb_bl_ok) == (3, 7)


def test_run_single_match_chunked_var_mocked_and_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rollmetrics.video.cv_neon_hybrid as mod

    deleted_files: list[str] = []
    create_calls: list[dict[str, Any]] = []

    def _fake_dl(_uri: str, dest: Path) -> Path:
        dest.write_bytes(b"fake-masked-mp4")
        return dest

    def _fake_slice(src: Path, dest: Path, _t0: float, _t1: float, **_kwargs: Any) -> Path:
        dest.write_bytes(src.read_bytes())
        return dest

    class _FakeFiles:
        def __init__(self) -> None:
            self.n = 0

        def upload(self, file: str) -> dict[str, Any]:
            assert Path(file).exists()
            self.n += 1
            return {"name": f"files/ch_{self.n}", "uri": f"https://example.invalid/files/ch_{self.n}", "state": "ACTIVE"}

        def get(self, name: str) -> dict[str, Any]:
            return {"name": name, "uri": f"https://example.invalid/{name}", "state": "ACTIVE"}

        def delete(self, name: str) -> None:
            deleted_files.append(name)

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> dict[str, Any]:
            create_calls.append(kwargs)
            return {
                "id": f"int_ch_{len(create_calls)}",
                "status": "completed",
                "usage": {"total_input_tokens": 1200, "total_output_tokens": 400, "total_thought_tokens": 100},
                "outputs": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "chunk_start_sec": 0.0,
                                "chunk_end_sec": 60.0,
                                "events": [
                                    {
                                        "local_timestamp_sec": 20.0,
                                        "timestamp_sec": 20.0,
                                        "athlete": "A",
                                        "ref_arm": "right",
                                        "event_type": "takedown",
                                        "points": 2,
                                        "referee_confirmed": True,
                                        "is_resignal_reminder": False,
                                        "confidence": 0.94,
                                        "evidence": "2 fingers right arm",
                                    }
                                ],
                                "chunk_notes": "Clean takedown.",
                            }
                        ),
                    }
                ],
            }

    class _FakeClient:
        files = _FakeFiles()
        interactions = _FakeInteractions()

    monkeypatch.setattr(mod, "download_masked_gcs_video", _fake_dl)
    monkeypatch.setattr(mod, "extract_chunk_video_2fps", _fake_slice)

    ev_short = _sample_cv_evidence()
    ev_short = CVMatchEvidence(**{**ev_short.__dict__, "duration_sec": 105.0})  # 2 overlapping chunks
    hdr = extract_identity_header_from_cache(None)

    with pytest.raises(ValueError, match="heldout|calibration"):
        run_single_match_chunked_var(
            _sample_record(split="heldout"),
            ev_short,
            hdr,
            cache_dir=tmp_path,
            client=_FakeClient(),
        )

    rec = _sample_record(match_id="fac_cvar_mock_01")
    guard = BudgetGuard(max_budget_usd=4.0)
    res1 = run_single_match_chunked_var(
        rec,
        ev_short,
        hdr,
        cache_dir=tmp_path,
        client=_FakeClient(),
        chunk_concurrency=2,
        budget_guard=guard,
    )
    assert res1["from_cache"] is False
    assert res1["n_chunks"] == 2
    assert len(create_calls) == 2
    assert all(c["input"][0]["processing"] == "agentic" for c in create_calls)
    assert len(deleted_files) == 2
    assert guard.call_count == 2

    res2 = run_single_match_chunked_var(
        rec,
        ev_short,
        hdr,
        cache_dir=tmp_path,
        client=_FakeClient(),
        budget_guard=guard,
    )
    assert res2["from_cache"] is True
    assert len(create_calls) == 2
    assert guard.call_count == 2


def test_tier4_causal_risk_score_and_occluded_union() -> None:
    from rollmetrics.video.cv_neon_hybrid import PreCallCVFeatures

    ev_calm = _sample_cv_evidence()
    pf_calm = PreCallCVFeatures(
        match_id=ev_calm.match_id,
        v5_pts_a=3,
        v5_pts_b=0,
        v5_tot=3.0,
        is_zero_zero=0.0,
        n_events=1.0,
        post_tot=3.0,
        post_gap=0.0,
        p_zero_right=0.05,
        p_zero_left=0.95,
        min_event_conf=0.95,
        mean_event_conf=0.95,
        event_entropy=0.2,
        n_uncertain_raises=0.0,
        n_34_ambig_raises=0.0,
        n_long_raises=0.0,
        n_episodes=4.0,
        ref_vis_frac=0.98,
        longest_ref_occlusion_sec=0.0,
        ground_grappling_frac=0.35,
        n_unmatched_active_windows=0.0,
        duration_sec=180.0,
    )
    r_calm, _ = compute_tier4_causal_risk_score(ev_calm, pf_calm, [], (3, 0))

    ev_occ = CVMatchEvidence(**{**ev_calm.__dict__, "cv_pts_a": 6, "ref_visible_pct": 55.0, "n_episodes": 32, "duration_sec": 360.0})
    pf_occ = PreCallCVFeatures(
        **{
            **pf_calm.__dict__,
            "ref_vis_frac": 0.55,
            "longest_ref_occlusion_sec": 55.0,
            "n_unmatched_active_windows": 5.0,
            "ground_grappling_frac": 0.80,
            "duration_sec": 360.0,
        }
    )
    neon_flip = [
        {"timestamp_sec": 120.0, "athlete": "B", "ref_arm": "left", "event_type": "mount", "points": 4, "referee_confirmed": True, "confidence": 0.90, "evidence": "4 fingers"},
        {"timestamp_sec": 200.0, "athlete": "B", "ref_arm": "left", "event_type": "guard_pass", "points": 3, "referee_confirmed": True, "confidence": 0.90, "evidence": "3 fingers"},
    ]
    r_occ, reasons = compute_tier4_causal_risk_score(ev_occ, pf_occ, neon_flip, (6, 0))
    assert r_occ > r_calm + 20.0
    assert "winner_flip" in reasons
    assert any("low_ref_vis" in s for s in reasons)
    assert any("ref_occ" in s for s in reasons)

    # Occluded-ref union accepts conf>=0.92 on active athlete (t3_a=6) when ref_visible_pct < 75%
    chunk_evs = [
        {"timestamp_sec": 210.0, "athlete": "A", "ref_arm": "right", "event_type": "guard_pass", "points": 3, "referee_confirmed": True, "confidence": 0.94, "evidence": "clear 3 fingers"},
    ]
    base_evs = [
        {"timestamp_sec": 80.0, "athlete": "A", "ref_arm": "right", "event_type": "sweep", "points": 2, "referee_confirmed": True, "confidence": 0.95},
        {"timestamp_sec": 140.0, "athlete": "A", "ref_arm": "right", "event_type": "mount", "points": 4, "referee_confirmed": True, "confidence": 0.95},
    ]
    (pa_bl, pb_bl), _, st_bl = fuse_chunked_var_with_stack(
        ev_occ, (6, 0), base_evs, chunk_evs, mode="chunked_blowout_leader_union"
    )
    assert st_bl["chunked_union_added"] == 0 and (pa_bl, pb_bl) == (6, 0)

    (pa_oc, pb_oc), _, st_oc = fuse_chunked_var_with_stack(
        ev_occ, (6, 0), base_evs, chunk_evs, mode="chunked_leader_or_occluded_union"
    )
    assert st_oc["chunked_union_added"] == 1 and (pa_oc, pb_oc) == (9, 0)

    # Combo-aware 2-way CV + Chunked corroboration rescues a rapid +2 -> +4 combo 3.4s apart
    ev_combo = CVMatchEvidence(
        **{
            **ev_calm.__dict__,
            "v4_transitions": [
                {"t_sec": 176.9, "arm": "left", "pts": 2, "confidence": 0.98},
                {"t_sec": 179.1, "arm": "left", "pts": 4, "confidence": 0.98},
            ],
        }
    )
    base_combo = [
        {"timestamp_sec": 175.6, "athlete": "B", "ref_arm": "left", "event_type": "sweep", "points": 2, "referee_confirmed": True, "confidence": 0.95},
    ]
    chunk_combo = [
        {"timestamp_sec": 176.5, "athlete": "B", "ref_arm": "left", "event_type": "sweep", "points": 2, "referee_confirmed": True, "confidence": 0.96},
        {"timestamp_sec": 179.0, "athlete": "B", "ref_arm": "left", "event_type": "mount", "points": 4, "referee_confirmed": True, "confidence": 0.96},
        # Uncorroborated trailing-athlete hallucination must still be blocked
        {"timestamp_sec": 210.0, "athlete": "A", "ref_arm": "right", "event_type": "guard_pass", "points": 3, "referee_confirmed": True, "confidence": 0.92},
    ]
    (pa_cc, pb_cc), _, st_cc = fuse_chunked_var_with_stack(
        ev_combo, (0, 2), base_combo, chunk_combo, mode="chunked_leader_or_cv_corroborated_union"
    )
    assert st_cc["chunked_union_added"] == 1
    assert (pa_cc, pb_cc) == (0, 6)


def test_agentic_highfps_windows_crop_prompt_and_fusion() -> None:
    # Hard Dec10 heldout lock guard
    with pytest.raises(ValueError, match="Blocked Dec10 heldout"):
        assert_not_dec10_heldout({"match_id": "fac_cbjj_hud_9HbgUSGukyQ_00100", "video_id": "9HbgUSGukyQ", "split": "calibration"})
    with pytest.raises(ValueError, match="Blocked Dec10 heldout"):
        assert_not_dec10_heldout({"match_id": "fac_test", "video_id": "abc", "split": "heldout"})

    ev = _sample_cv_evidence()
    neon_evs = [
        {"timestamp_sec": 122.0, "athlete": "A", "points": 3, "confidence": 0.92},
        {"timestamp_sec": 240.0, "athlete": "B", "points": 4, "confidence": 0.95},
    ]
    state_changes = [
        {"t_sec": 124.0, "transition_type": "guard_pass", "to_state": "side_control", "confidence": 0.6},
        {"t_sec": 241.0, "transition_type": "mount_entry", "to_state": "mount", "confidence": 0.7},
    ]
    wins = propose_agentic_candidate_windows(
        ev, neon_evs, state_changes=state_changes, max_windows=6, max_total_sec=72.0
    )
    assert 1 <= len(wins) <= 6
    assert sum(w["t1"] - w["t0"] for w in wins) <= 72.0 + 1e-6
    for w_prev, w_cur in itertools.pairwise(wins):
        assert w_cur["t0"] >= w_prev["t1"] - 1e-6

    # Upward-biased smooth referee crop preserves top frame border for raised fingers
    box, ema = compute_smooth_referee_crop_box(1280, 720, np.array([400.0, 40.0, 560.0, 420.0], dtype=np.float32), None)
    x0, y0, x1, y1 = box
    assert 0 <= x0 < x1 <= 1280
    assert y0 == 0  # reaches top of frame so raised hands are never clipped
    assert (x1 - x0) == (y1 - y0)
    assert ema is not None

    reel_map = [{"window_idx": w["window_idx"], "global_t0": w["t0"], "global_t1": w["t1"], "reel_t0": 0.0, "reel_t1": 12.0} for w in wins]
    prompt = build_agentic_highfps_var_prompt(ev, wins, reel_map, extract_identity_header_from_cache(None), neon_evs, fps=5)
    assert "5 fps" in prompt
    assert "LEFT PANEL" in prompt and "RIGHT PANEL" in prompt
    assert "MANDATORY 4-STEP VERIFICATION" in prompt

    # High-FPS rapid +3 -> +4 pass-to-mount combo rescue (3.0s apart)
    base_evs = [{"timestamp_sec": 240.6, "athlete": "B", "ref_arm": "left", "event_type": "mount", "points": 4, "referee_confirmed": True, "confidence": 0.95}]
    hf_evs = [
        {"timestamp_sec": 237.6, "athlete": "B", "ref_arm": "left", "event_type": "guard_pass", "points": 3, "referee_confirmed": True, "confidence": 0.94},
        {"timestamp_sec": 240.6, "athlete": "B", "ref_arm": "left", "event_type": "mount", "points": 4, "referee_confirmed": True, "confidence": 0.97},
    ]
    (pa_hf, pb_hf), _, st_hf = fuse_highfps_var_with_stack(
        ev, (0, 9), base_evs, hf_evs, mode="highfps_leader_or_cv_combo_union"
    )
    assert st_hf["highfps_union_added"] == 1
    assert (pa_hf, pb_hf) == (0, 7)
    assert pa_hf != 1 and pb_hf != 1

    # Dual-VAR combo rescue: rescues +3 -> +4 rapid combo when BOTH 2fps and 5fps see 2 distinct events
    ch_evs = [
        {"timestamp_sec": 238.0, "athlete": "B", "ref_arm": "left", "event_type": "guard_pass", "points": 3, "referee_confirmed": True, "confidence": 0.90},
        {"timestamp_sec": 241.0, "athlete": "B", "ref_arm": "left", "event_type": "mount", "points": 4, "referee_confirmed": True, "confidence": 0.96},
    ]
    (pa_dv, pb_dv), _, st_dv = fuse_highfps_var_with_stack(
        ev, (0, 4), base_evs, hf_evs, mode="highfps_dual_var_combo_rescue", chunked_events=ch_evs
    )
    assert st_dv["dual_var_combo_added"] == 1
    assert (pa_dv, pb_dv) == (0, 7)

    # Without 2fps corroboration of a 2nd distinct event in the band, dual-VAR rescue adds 0
    (pa_no2, pb_no2), _, st_no2 = fuse_highfps_var_with_stack(
        ev, (0, 4), base_evs, hf_evs, mode="highfps_dual_var_combo_rescue", chunked_events=[ch_evs[1]]
    )
    assert st_no2["dual_var_combo_added"] == 0
    assert (pa_no2, pb_no2) == (0, 4)


def test_run_agentic_highfps_var_interactions_and_video_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rollmetrics.video.cv_neon_hybrid as mod

    deleted_files: list[str] = []
    inter_calls: list[dict[str, Any]] = []
    gc_calls: list[dict[str, Any]] = []

    def _fake_dl(_uri: str, dest: Path) -> Path:
        dest.write_bytes(b"fake-masked-mp4")
        return dest

    def _fake_reel(_src: Path, dest: Path, windows: list[dict[str, Any]], _rt: Any, **_kw: Any) -> dict[str, Any]:
        dest.write_bytes(b"fake-5fps-reel")
        return {
            "fps": 5,
            "width": 1280,
            "height": 512,
            "total_frames": 60,
            "reel_duration_sec": 12.0,
            "reel_bytes": 15,
            "window_reel_map": [
                {"window_idx": w["window_idx"], "global_t0": w["t0"], "global_t1": w["t1"], "reel_t0": 0.0, "reel_t1": 12.0, "n_frames": 60}
                for w in windows
            ],
        }

    class _FakeFiles:
        def upload(self, file: str) -> dict[str, Any]:
            assert Path(file).exists()
            return {"name": "files/hf5_1", "uri": "https://example.invalid/files/hf5_1", "state": "ACTIVE"}

        def get(self, name: str) -> dict[str, Any]:
            return {"name": name, "uri": "https://example.invalid/files/hf5_1", "state": "ACTIVE"}

        def delete(self, name: str) -> None:
            deleted_files.append(name)

    payload_json = json.dumps(
        {
            "events": [
                {
                    "window_idx": 0,
                    "timestamp_sec": 120.2,
                    "athlete": "A",
                    "ref_arm": "right",
                    "event_type": "guard_pass",
                    "points": 3,
                    "position_transition": "half_guard->side_control",
                    "fingers_seen": "3 fingers right arm",
                    "referee_confirmed": True,
                    "is_resignal_reminder": False,
                    "confidence": 0.96,
                    "evidence": "Clear 3 fingers at 5fps.",
                }
            ],
            "points_a": 3,
            "points_b": 0,
            "audit_notes": "Verified at 5fps.",
        }
    )

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> dict[str, Any]:
            inter_calls.append(kwargs)
            return {
                "id": "int_hf5_1",
                "status": "completed",
                "usage": {"total_input_tokens": 16455, "total_output_tokens": 2000, "total_thought_tokens": 1700},
                "outputs": [{"type": "text", "text": payload_json}],
            }

    class _FakeModels:
        def generate_content(self, **kwargs: Any) -> Any:
            gc_calls.append(kwargs)
            um = type("_U", (), {"prompt_token_count": 16455, "candidates_token_count": 300, "thoughts_token_count": 1700})()
            return type("_R", (), {"text": payload_json, "usage_metadata": um})()

    class _FakeClient:
        files = _FakeFiles()
        interactions = _FakeInteractions()
        models = _FakeModels()

    monkeypatch.setattr(mod, "download_masked_gcs_video", _fake_dl)
    monkeypatch.setattr(mod, "render_composite_refzoom_reel_5fps", _fake_reel)

    rec = _sample_record(match_id="fac_hf5_mock_01")
    ev = _sample_cv_evidence()
    hdr = extract_identity_header_from_cache(None)
    guard = BudgetGuard(max_budget_usd=10.0)

    # 1. Interactions static fps=5 + resolution=high + thinking_level=high
    res_i = run_agentic_highfps_var(
        rec,
        ev,
        hdr,
        [],
        fx_dir=tmp_path,
        cache_dir=tmp_path / "c1",
        client=_FakeClient(),
        fps=5,
        media_resolution="high",
        thinking_level="high",
        api_mode="interactions_static_fps",
        budget_guard=guard,
    )
    assert res_i["input_tokens"] == 16455
    assert inter_calls[0]["input"][0]["processing"] == {"fps": 5.0, "content_layers": ["frames"]}
    assert inter_calls[0]["input"][0]["resolution"] == "high"
    assert inter_calls[0]["generation_config"]["thinking_level"] == "high"
    assert sum_event_points(res_i["sanitized_events"]) == (3, 0)
    assert deleted_files == ["files/hf5_1"]

    # 2. generate_content with explicit types.VideoMetadata(fps=5.0)
    res_g = run_agentic_highfps_var(
        rec,
        ev,
        hdr,
        [],
        fx_dir=tmp_path,
        cache_dir=tmp_path / "c2",
        client=_FakeClient(),
        fps=5,
        media_resolution="high",
        thinking_level="high",
        api_mode="generate_content_video_metadata",
        budget_guard=guard,
    )
    assert res_g["input_tokens"] == 16455
    assert gc_calls[0]["contents"][0].video_metadata.fps == pytest.approx(5.0)
    assert len(deleted_files) == 2

    # 3. Heldout blocked by default; opt-in allow_heldout still enforces masked + leakage_check_passed
    ho_rec = {**_sample_record(match_id="fac_cbjj_hud_9HbgUSGukyQ_00100"), "video_id": "9HbgUSGukyQ", "split": "heldout"}
    with pytest.raises(ValueError, match="Blocked Dec10 heldout"):
        run_agentic_highfps_var(
            ho_rec, ev, hdr, [], fx_dir=tmp_path, cache_dir=tmp_path / "c3", client=_FakeClient(), budget_guard=guard
        )
    with pytest.raises(ValueError, match="Zero-leakage"):
        run_agentic_highfps_var(
            {**ho_rec, "leakage_check_passed": False},
            ev,
            hdr,
            [],
            fx_dir=tmp_path,
            cache_dir=tmp_path / "c3",
            client=_FakeClient(),
            budget_guard=guard,
            allow_heldout=True,
        )
    res_ho = run_agentic_highfps_var(
        ho_rec,
        ev,
        hdr,
        [],
        fx_dir=tmp_path,
        cache_dir=tmp_path / "c3",
        client=_FakeClient(),
        fps=5,
        media_resolution="medium",
        thinking_level="high",
        budget_guard=guard,
        allow_heldout=True,
    )
    assert res_ho["input_tokens"] == 16455
    assert len(deleted_files) == 3


def test_v71_adaptive_budget_8fps_combos_and_widened_router(tmp_path: Path) -> None:
    # 1. Normal low-scoring bout stays at 6-window / 72s budget
    ev_norm = _sample_cv_evidence()
    b_norm = compute_adaptive_window_budget(ev_norm, [{"timestamp_sec": 120.5, "athlete": "A", "points": 3, "confidence": 0.92}])
    assert b_norm["is_blowout_budget"] is False
    assert b_norm["max_windows"] == 6
    assert b_norm["max_total_sec"] == 72.0

    # 2. High-scoring blowout with 10 spread events + 18s prolonged raise expands to 14w / 168s
    raises = [
        CandidateRaiseCluster(
            t_start=float(20 + i * 35),
            t_end=float(22 + i * 35),
            arm="left",
            athlete="B",
            n_frames=12,
            strict_frames=8,
            p_points_mean=0.80,
            p_points_max=0.92,
            p_adv_mean=0.02,
            p_pen_mean=0.01,
            p_2=0.85,
            p_3=0.10,
            p_4=0.05,
            pred_pts=2,
            v4_accepted=True,
            v4_pts=2,
            v4_confidence=0.95,
        )
        for i in range(9)
    ]
    # Add an 18.3s continuous prolonged raise (like chfbGb6-kEg_06468)
    raises.append(
        CandidateRaiseCluster(
            t_start=360.0,
            t_end=378.3,
            arm="left",
            athlete="B",
            n_frames=110,
            strict_frames=95,
            p_points_mean=0.88,
            p_points_max=0.95,
            p_adv_mean=0.03,
            p_pen_mean=0.01,
            p_2=0.70,
            p_3=0.20,
            p_4=0.10,
            pred_pts=2,
            v4_accepted=True,
            v4_pts=2,
            v4_confidence=0.99,
        )
    )
    ev_blow = CVMatchEvidence(
        match_id="fac_cbjj_hud_blowout_01",
        hud_template="cbjj_hud",
        duration_sec=420.0,
        uniform="gi",
        cv_pts_a=0,
        cv_pts_b=10,
        cv_adv_a=0,
        cv_adv_b=0,
        cv_pen_a=0,
        cv_pen_b=0,
        posterior_mean_right=0.0,
        posterior_mean_left=10.5,
        p_zero_right=0.99,
        p_zero_left=0.01,
        ref_visible_pct=94.0,
        n_episodes=32,
        v4_transitions=[
            {"t_sec": 21.0, "arm": "left", "pts": 2, "confidence": 0.99},
            {"t_sec": 24.5, "arm": "left", "pts": 4, "confidence": 0.99},
            {"t_sec": 91.0, "arm": "left", "pts": 2, "confidence": 0.98},
            {"t_sec": 370.0, "arm": "left", "pts": 2, "confidence": 0.99},
        ],
        candidate_raises=raises,
    )
    neon_blow = [
        {"timestamp_sec": 20.5, "athlete": "B", "points": 2, "confidence": 0.95, "referee_confirmed": True},
        {"timestamp_sec": 24.0, "athlete": "B", "points": 4, "confidence": 0.95, "referee_confirmed": True},
        {"timestamp_sec": 90.5, "athlete": "B", "points": 3, "confidence": 0.92, "referee_confirmed": True},
        {"timestamp_sec": 369.5, "athlete": "B", "points": 3, "confidence": 0.92, "referee_confirmed": True},
    ]
    b_blow = compute_adaptive_window_budget(ev_blow, neon_blow)
    assert b_blow["is_blowout_budget"] is True
    assert b_blow["max_windows"] == 14
    assert b_blow["n_prolonged_raises"] == 1
    assert len(b_blow["windows"]) >= 9  # exceeds old 6-window cap
    # Verify prolonged raise [360.0, 378.3] is fully covered without clipping either end
    assert any(w["t0"] <= 360.0 and w["t1"] >= 367.0 for w in b_blow["windows"])
    assert any(w["t0"] <= 370.0 and w["t1"] >= 378.0 for w in b_blow["windows"])

    # 3. Rapid combo selection flags both the 3.5s rapid pair (21.0->24.5) and the 18.3s prolonged raise
    combos = select_rapid_combo_windows(ev_blow, neon_blow, b_blow["windows"])
    assert len(combos) >= 2
    assert any(c["combo_reason"] in ("rapid_pair", "pair+prolonged") for c in combos)
    assert any(c["combo_reason"] in ("prolonged", "pair+prolonged") for c in combos)

    # 4. Widened causal blowout router boosts prolonged raises + value disagreements + long active bouts
    pf_blow = extract_precall_cv_features(_sample_record(match_id="fac_cbjj_hud_blowout_01"), ev_blow, tmp_path)
    base_r, _ = compute_tier4_causal_risk_score(ev_blow, pf_blow, neon_blow, (0, 10))
    wide_r, wide_reasons = compute_tier5_adaptive_risk_score(
        ev_blow,
        pf_blow,
        neon_blow,
        (0, 10),
        disputes=[{"dispute_kind": "agreed_val_disagree"}],
        state_changes=[{"t_sec": 20.0, "transition_type": "sweep"}] * 3,
    )
    assert wide_r > base_r + 10.0
    assert any("prolonged_raise" in r for r in wide_reasons)
    assert any("val_disagree" in r for r in wide_reasons)
    assert any("long_active_ep" in r for r in wide_reasons)

    # 5. Merge + adaptive fusion: 8fps supersedes 5fps inside combo windows and rescues rapid chain
    prior_evs = [{"timestamp_sec": 369.5, "athlete": "B", "points": 2, "referee_confirmed": True, "confidence": 0.90}]
    new_8fps_evs = [
        {"timestamp_sec": 362.0, "athlete": "B", "event_type": "guard_pass", "points": 3, "referee_confirmed": True, "confidence": 0.96},
        {"timestamp_sec": 368.0, "athlete": "B", "event_type": "mount", "points": 4, "referee_confirmed": True, "confidence": 0.97},
        {"timestamp_sec": 374.5, "athlete": "B", "event_type": "back_control", "points": 4, "referee_confirmed": True, "confidence": 0.95},
    ]
    merged = merge_adaptive_var_events(
        prior_evs,
        new_8fps_evs,
        [{"window_idx": 0, "t0": 355.0, "t1": 382.0}],
        new_fps=8,
        prior_fps=5,
    )
    assert sum_event_points(merged) == (0, 11)
    assert all(e["var_fps"] == 8 for e in merged)

    (pa_f, pb_f), _, st_f = fuse_adaptive_highfps_var_with_stack(
        ev_blow,
        (0, 6),
        [{"timestamp_sec": 20.5, "athlete": "B", "event_type": "sweep", "points": 2, "referee_confirmed": True, "confidence": 0.95},
         {"timestamp_sec": 24.0, "athlete": "B", "event_type": "mount", "points": 4, "referee_confirmed": True, "confidence": 0.95}],
        {"sanitized_events": merged, "n_all_windows": 10, "used_8fps": True, "fps": 8},
        mode="adaptive_uncapped_combo_union",
    )
    assert st_f["adaptive_added"] == 3
    assert (pa_f, pb_f) == (0, 17)
    assert pa_f != 1 and pb_f != 1

    # 6. Anti-double-count monotonicity guard: when 8fps total <= base total, never append extra points
    (pa_m, pb_m), _, st_m = fuse_adaptive_highfps_var_with_stack(
        ev_blow,
        (0, 13),
        [{"timestamp_sec": 20.5, "athlete": "B", "event_type": "sweep", "points": 2, "referee_confirmed": True, "confidence": 0.95}],
        {"sanitized_events": merged, "n_all_windows": 10, "used_8fps": True, "fps": 8},
        mode="adaptive_uncapped_combo_union",
    )
    assert st_m["adaptive_added"] == 0
    assert (pa_m, pb_m) == (0, 13)


def test_run_adaptive_highfps_var_reuse_and_8fps_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rollmetrics.video.cv_neon_hybrid as mod

    deleted_files: list[str] = []
    inter_calls: list[dict[str, Any]] = []

    def _fake_dl(_uri: str, dest: Path) -> Path:
        dest.write_bytes(b"fake-masked-mp4")
        return dest

    def _fake_reel(_src: Path, dest: Path, windows: list[dict[str, Any]], _rt: Any, **kw: Any) -> dict[str, Any]:
        fps = int(kw.get("fps", 5))
        dest.write_bytes(b"fake-adaptive-reel")
        return {
            "fps": fps,
            "width": 1280,
            "height": 512,
            "total_frames": 64,
            "reel_duration_sec": 8.0,
            "reel_bytes": 18,
            "window_reel_map": [
                {"window_idx": w["window_idx"], "global_t0": w["t0"], "global_t1": w["t1"], "reel_t0": 0.0, "reel_t1": 8.0, "n_frames": 64}
                for w in windows
            ],
        }

    class _FakeFiles:
        def upload(self, file: str) -> dict[str, Any]:
            assert Path(file).exists()
            return {"name": "files/av_8fps", "uri": "https://example.invalid/files/av_8fps", "state": "ACTIVE"}

        def get(self, name: str) -> dict[str, Any]:
            return {"name": name, "uri": "https://example.invalid/files/av_8fps", "state": "ACTIVE"}

        def delete(self, name: str) -> None:
            deleted_files.append(name)

    payload_json = json.dumps(
        {
            "events": [
                {
                    "window_idx": 0,
                    "timestamp_sec": 120.5,
                    "athlete": "A",
                    "ref_arm": "right",
                    "event_type": "guard_pass",
                    "points": 3,
                    "position_transition": "half->side",
                    "fingers_seen": "3",
                    "referee_confirmed": True,
                    "is_resignal_reminder": False,
                    "confidence": 0.96,
                    "evidence": "3 fingers at 8fps",
                },
                {
                    "window_idx": 0,
                    "timestamp_sec": 124.2,
                    "athlete": "A",
                    "ref_arm": "right",
                    "event_type": "mount",
                    "points": 4,
                    "position_transition": "side->mount",
                    "fingers_seen": "4",
                    "referee_confirmed": True,
                    "is_resignal_reminder": False,
                    "confidence": 0.97,
                    "evidence": "4 fingers at 8fps",
                },
            ],
            "points_a": 7,
            "points_b": 0,
            "audit_notes": "8fps combo split",
        }
    )

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> dict[str, Any]:
            inter_calls.append(kwargs)
            return {
                "id": "int_av_8",
                "status": "completed",
                "usage": {"total_input_tokens": 6000, "total_output_tokens": 3000, "total_thought_tokens": 2700},
                "outputs": [{"type": "text", "text": payload_json}],
            }

    class _FakeClient:
        files = _FakeFiles()
        interactions = _FakeInteractions()

    monkeypatch.setattr(mod, "download_masked_gcs_video", _fake_dl)
    monkeypatch.setattr(mod, "render_composite_refzoom_reel_5fps", _fake_reel)

    rec = _sample_record(match_id="fac_av_combo_01")
    ev = _sample_cv_evidence()
    # Add a rapid 3.5s combo on v4_transitions to trigger 8fps micro-zoom
    ev.v4_transitions.append({"t_sec": 124.0, "arm": "right", "pts": 4, "confidence": 0.95})
    ev.cv_pts_a = 10
    hdr = extract_identity_header_from_cache(None)
    prior_dir = tmp_path / "prior_hf5"
    prior_dir.mkdir()
    (prior_dir / "fac_av_combo_01.json").write_text(
        json.dumps(
            {
                "match_id": "fac_av_combo_01",
                "fps": 5,
                "windows": [
                    {"window_idx": 0, "t0": 115.0, "t1": 130.0},
                    {"window_idx": 1, "t0": 175.0, "t1": 200.0},
                ],
                "sanitized_events": [
                    {"timestamp_sec": 120.5, "athlete": "A", "event_type": "guard_pass", "points": 3, "referee_confirmed": True, "confidence": 0.92}
                ],
                "pricing_table_cost_usd": 0.10,
                "estimated_cost_usd": 0.16,
            }
        ),
        encoding="utf-8",
    )

    # Plan must select 8fps combo micro-zoom
    plan = plan_adaptive_var_windows(
        ev,
        [{"timestamp_sec": 120.5, "athlete": "A", "points": 3, "confidence": 0.92}],
        prior_cached=json.loads((prior_dir / "fac_av_combo_01.json").read_text(encoding="utf-8")),
    )
    assert plan["needs_api_call"] is True
    assert plan["chosen_fps"] == 8
    assert plan["plan_kind"] == "combo_8fps_only"

    prompt = build_adaptive_highfps_var_prompt(
        ev,
        plan["target_windows"],
        [{"window_idx": 0, "global_t0": 115.0, "global_t1": 130.0, "reel_t0": 0.0, "reel_t1": 15.0}],
        hdr,
        [],
        fps=8,
        combo_window_idxs={0},
    )
    assert "8 fps" in prompt and "125ms frame spacing" in prompt
    assert "HIGH-PRIORITY RAPID-COMBO" in prompt

    guard = BudgetGuard(max_budget_usd=5.0, basis="pricing_table")
    res = run_adaptive_highfps_var(
        rec,
        ev,
        hdr,
        [{"timestamp_sec": 120.5, "athlete": "A", "points": 3, "confidence": 0.92}],
        fx_dir=tmp_path,
        cache_dir=tmp_path / "v71_cache",
        prior_hf5_cache_dir=prior_dir,
        client=_FakeClient(),
        budget_guard=guard,
    )
    assert res["used_8fps"] is True
    assert res["fps"] == 8
    assert inter_calls[0]["input"][0]["processing"] == {"fps": 8.0, "content_layers": ["frames"]}
    assert sum_event_points(res["sanitized_events"]) == (7, 0)
    assert res["incremental_cost_pricing_table_usd"] > 0.0
    assert deleted_files == ["files/av_8fps"]

    # Zero-cost cache reuse on a calm match with no delta and no combo
    ev_calm = _sample_cv_evidence()
    rec_calm = _sample_record(match_id="fac_av_calm_01")
    (prior_dir / "fac_av_calm_01.json").write_text(
        json.dumps(
            {
                "match_id": "fac_av_calm_01",
                "fps": 5,
                "windows": [{"window_idx": 0, "t0": 115.0, "t1": 126.0}],
                "sanitized_events": [{"timestamp_sec": 120.5, "athlete": "A", "points": 3, "referee_confirmed": True, "confidence": 0.92}],
                "pricing_table_cost_usd": 0.10,
                "estimated_cost_usd": 0.16,
            }
        ),
        encoding="utf-8",
    )
    res_reuse = run_adaptive_highfps_var(
        rec_calm,
        ev_calm,
        hdr,
        [{"timestamp_sec": 120.5, "athlete": "A", "points": 3, "confidence": 0.92}],
        fx_dir=tmp_path,
        cache_dir=tmp_path / "v71_cache",
        prior_hf5_cache_dir=prior_dir,
        client=_FakeClient(),
        budget_guard=guard,
    )
    assert res_reuse["reused_prior_cache"] is True
    assert res_reuse["incremental_cost_pricing_table_usd"] == 0.0
    assert len(inter_calls) == 1  # zero extra API calls!

    # Pricing-table budget circuit breaker blocks when cap is reached
    tight_guard = BudgetGuard(max_budget_usd=0.05, basis="pricing_table")
    tight_guard.spent_pricing_table_usd = 0.04
    with pytest.raises(BudgetExceededError, match="pricing_table"):
        tight_guard.check_can_spend(reserve_usd=0.02)
