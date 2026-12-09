"""Unit tests for CV (v4 + fx2) + Gemini 4 Neon Agentic Video Hybrid engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from rollmetrics.video.cv_neon_hybrid import (
    BROADCAST_FAMILIES,
    BudgetExceededError,
    BudgetGuard,
    CandidateRaiseCluster,
    CVMatchEvidence,
    aggregate_metrics,
    assert_masked_calibration_record,
    assert_masked_uri,
    build_mode_b_prompt,
    build_mode_c_prompt,
    compute_cv_uncertainty_score,
    compute_match_score_metrics,
    evaluate_confidence_gated_cascade,
    fuse_cv_and_neon,
    load_cv_evidence,
    run_neon_agentic_video_call,
    sanitize_neon_events,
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
