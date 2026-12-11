"""Unit tests for rollmetrics.video.event_meta_combiner."""

from __future__ import annotations

import numpy as np
import pytest
from rollmetrics.video.event_meta_combiner import (
    REGIME_AWARE_FEATURE_NAMES,
    RESIDUAL_FEATURE_NAMES,
    STANDALONE_FEATURE_NAMES,
    MatchVoterBundle,
    NestedEventMetaArbitrator,
    NestedHybridShrinkageCombiner,
    RegimeAwareEventCombiner,
    VoterEvent,
    attach_cluster_context,
    classify_error_root_cause,
    classify_recoverability_tier,
    cluster_multi_voter_events,
    compute_bucket_breakdown,
    compute_full_slice_breakdown,
    compute_multi_voter_oracles,
    extract_cluster_features,
    extract_regime_aware_features,
    label_clusters_from_gt_timeline,
    predict_cluster_points,
    project_ibjjf_legal_pair,
    project_ibjjf_legal_score,
)


def test_project_ibjjf_legal_score_enforces_zero_or_ge_two() -> None:
    assert project_ibjjf_legal_score(-3.0) == 0
    assert project_ibjjf_legal_score(0.0) == 0
    assert project_ibjjf_legal_score(0.99) == 0
    assert project_ibjjf_legal_score(1.0) == 2
    assert project_ibjjf_legal_score(1.5) == 2
    assert project_ibjjf_legal_score(2.4) == 2
    assert project_ibjjf_legal_score(2.6) == 3
    assert project_ibjjf_legal_score(float("nan")) == 0
    assert project_ibjjf_legal_pair(1.2, 6.6) == (2, 7)


def test_cluster_multi_voter_events_merges_cross_voter_and_preserves_combos() -> None:
    events = {
        "v5": [
            VoterEvent("v5", 100.0, "A", 2, 0.95),
            VoterEvent("v5", 103.0, "A", 3, 0.96),
        ],
        "mode_b": [
            VoterEvent("mode_b", 100.5, "A", 2, 0.98),
            VoterEvent("mode_b", 103.4, "A", 3, 0.97),
            VoterEvent("mode_b", 100.5, "B", 4, 0.90),
        ],
        "v7": [
            VoterEvent("v7", 101.0, "A", 2, 0.92),
        ],
    }
    clusters = cluster_multi_voter_events(events, dt_tol_sec=6.0)
    # Rapid +2 and +3 from v5 must stay in 2 distinct clusters on A, plus 1 cluster on B
    assert len(clusters) == 3
    a_clusters = [c for c in clusters if c.athlete == "A"]
    b_clusters = [c for c in clusters if c.athlete == "B"]
    assert len(a_clusters) == 2
    assert len(b_clusters) == 1
    assert set(a_clusters[0].voters.keys()) == {"v5", "mode_b", "v7"}
    assert set(a_clusters[1].voters.keys()) == {"v5", "mode_b"}


def test_predict_cluster_points_respects_anchor_and_zoom8_override() -> None:
    events = {
        "v5": [VoterEvent("v5", 50.0, "A", 2, 0.9)],
        "mode_b": [VoterEvent("mode_b", 50.5, "A", 3, 0.95)],
        "zoom8": [VoterEvent("zoom8", 50.2, "A", 4, 0.96)],
    }
    cl = cluster_multi_voter_events(events)[0]
    assert predict_cluster_points(cl, anchor_voter=None) == 4

    events_with_anchor = dict(events)
    events_with_anchor["m1"] = [VoterEvent("m1", 50.3, "A", 3, 0.9)]
    cl_anchor = cluster_multi_voter_events(events_with_anchor)[0]
    assert predict_cluster_points(cl_anchor, anchor_voter="m1") == 3


def test_label_clusters_from_gt_timeline_handles_batched_ocr_and_zero_sides() -> None:
    events = {
        "v5": [
            VoterEvent("v5", 80.0, "A", 2, 0.95),
            VoterEvent("v5", 85.0, "A", 4, 0.95),
            VoterEvent("v5", 200.0, "A", 2, 0.80),
            VoterEvent("v5", 120.0, "B", 2, 0.80),
        ],
        "mode_b": [
            VoterEvent("mode_b", 80.5, "A", 2, 0.98),
            VoterEvent("mode_b", 85.2, "A", 4, 0.97),
        ],
    }
    clusters = cluster_multi_voter_events(events)
    for cl in clusters:
        cl.pred_points = predict_cluster_points(cl)

    timeline = [{"video_sec": 1090.0, "athlete": "A", "pts_delta": 6}]
    labels = label_clusters_from_gt_timeline(
        clusters,
        gt_a=6,
        gt_b=0,
        timeline_events=timeline,
        start_sec=1000.0,
        ref_pts_a=8,
        ref_pts_b=2,
        anchor_voter=None,
    )
    # Only the two events around 80s and 85s summing to +6 on A should be positive
    pos_ts = sorted(round(clusters[i].timestamp_sec, 1) for i, y in enumerate(labels) if y == 1)
    assert pos_ts == [80.2, 85.1]
    assert all(
        labels[i] == 0 for i, cl in enumerate(clusters) if cl.athlete == "B"
    )


def test_extract_cluster_features_auto_ingests_wmrz2_and_is_finite() -> None:
    bundle = MatchVoterBundle(
        match_id="m_test",
        video_id="vid1",
        hud_template="ibjjf_hud",
        hd_height=1080,
        duration_sec=300.0,
        start_sec=0.0,
        ref_visible_pct=92.0,
        events_by_voter={
            "v5": [VoterEvent("v5", 40.0, "A", 2, 0.9)],
            "v7": [VoterEvent("v7", 40.2, "A", 2, 0.9)],
            "v8": [VoterEvent("v8", 40.1, "A", 2, 0.9)],
            "mode_b": [VoterEvent("mode_b", 40.3, "A", 2, 0.95)],
            "wmrz2": [VoterEvent("wmrz2", 40.4, "A", 2, 0.96)],
            "base_v71": [VoterEvent("base_v71", 40.2, "A", 2, 0.95)],
            "m1": [VoterEvent("m1", 40.2, "A", 2, 0.95)],
        },
        match_points_by_voter={
            "v5": (2, 0),
            "v7": (2, 0),
            "v8": (2, 0),
            "mode_b": (2, 0),
            "wmrz2": (2, 0),
            "base_v71": (2, 0),
            "m1": (2, 0),
        },
        available_voters={"v5", "v7", "v8", "mode_b", "wmrz2", "base_v71", "m1"},
        m1_points=(2, 0),
        base_v71_points=(2, 0),
        track2_points=(2, 0),
    )
    clusters = attach_cluster_context(bundle)
    assert len(clusters) == 1
    f_std = extract_cluster_features(clusters[0], bundle, mode="standalone")
    f_res = extract_cluster_features(clusters[0], bundle, mode="residual")
    assert f_std.shape == (len(STANDALONE_FEATURE_NAMES),)
    assert f_res.shape == (len(RESIDUAL_FEATURE_NAMES),)
    assert np.all(np.isfinite(f_std))
    assert np.all(np.isfinite(f_res))
    assert f_std[STANDALONE_FEATURE_NAMES.index("wmrz2_yes")] == pytest.approx(1.0)


def _make_synthetic_bundle(
    match_id: str,
    video_id: str,
    hud_template: str,
    gt_a: int,
    has_fp: bool,
) -> tuple[MatchVoterBundle, tuple[int, int], list[dict[str, object]]]:
    ebv: dict[str, list[VoterEvent]] = {
        "v5": [],
        "v7": [],
        "v8": [],
        "mode_b": [],
        "base_v71": [],
        "m1": [],
    }
    timeline: list[dict[str, object]] = []
    if gt_a >= 2:
        for vn, evs in ebv.items():
            evs.append(VoterEvent(vn, 60.0, "A", 2, 0.95))
        timeline.append({"video_sec": 62.0, "athlete": "A", "pts_delta": 2})
    if gt_a >= 5:
        for vn, evs in ebv.items():
            evs.append(VoterEvent(vn, 120.0, "A", 3, 0.95))
        timeline.append({"video_sec": 122.0, "athlete": "A", "pts_delta": 3})
    if has_fp:
        ebv["mode_b"].append(VoterEvent("mode_b", 200.0, "B", 2, 0.85))
    mpv = {
        vn: (
            sum(e.points for e in evs if e.athlete == "A"),
            sum(e.points for e in evs if e.athlete == "B"),
        )
        for vn, evs in ebv.items()
    }
    b = MatchVoterBundle(
        match_id=match_id,
        video_id=video_id,
        hud_template=hud_template,
        hd_height=1080,
        duration_sec=300.0,
        start_sec=0.0,
        ref_visible_pct=95.0,
        events_by_voter=ebv,
        match_points_by_voter=mpv,
        available_voters=set(ebv.keys()),
        m1_points=mpv["m1"],
        base_v71_points=mpv["base_v71"],
        track2_points=mpv["m1"],
    )
    attach_cluster_context(b)
    return b, (gt_a, 0), timeline


def test_oracles_and_nested_combiners_end_to_end() -> None:
    bundles: list[MatchVoterBundle] = []
    gt_by_id: dict[str, tuple[int, int]] = {}
    timelines: dict[str, list[dict[str, object]]] = {}

    huds = ("cbjj_hud", "ibjjf_hud", "smoothcomp_pbjjf", "smoothcomp_sauevents")
    for idx in range(16):
        mid = f"m_{idx:02d}"
        vid = f"vid_{idx % 4}"
        hud = huds[idx % 4]
        gt_a = 5 if (idx % 3 == 0) else (2 if idx % 3 == 1 else 0)
        b, gt, tl = _make_synthetic_bundle(mid, vid, hud, gt_a, has_fp=(idx % 2 == 0))
        bundles.append(b)
        gt_by_id[mid] = gt
        timelines[mid] = tl

    oracles = compute_multi_voter_oracles(bundles, gt_by_id)
    assert oracles["match_level_oracle_raw"]["mean_mae_best"] == pytest.approx(0.0)
    assert oracles["event_level_oracle_proposed_val"]["mean_mae_best"] == pytest.approx(0.0)

    arb = NestedEventMetaArbitrator(mode="residual", anchor_voter="m1")
    res_lovo = arb.evaluate_nested(bundles, gt_by_id, timelines, group_key="video_id")
    res_lofo = arb.evaluate_nested(bundles, gt_by_id, timelines, group_key="hud_template")
    assert len(res_lovo["oof_preds"]) == 16
    assert len(res_lofo["oof_preds"]) == 16
    for mid, (pa, pb) in res_lovo["oof_preds"].items():
        assert pa != 1 and pb != 1
        assert (pa, pb) == gt_by_id[mid]

    m3 = NestedHybridShrinkageCombiner()
    res_m3 = m3.evaluate_nested(
        bundles,
        gt_by_id,
        res_lovo["oof_preds"],
        res_lovo["oof_expected"],
        group_key="video_id",
    )
    assert len(res_m3["oof_preds"]) == 16
    for mid, (pa, pb) in res_m3["oof_preds"].items():
        assert pa != 1 and pb != 1
        assert (pa, pb) == gt_by_id[mid]


def test_root_cause_classifier_and_bucket_breakdown() -> None:
    b, _, _ = _make_synthetic_bundle("m_rc", "v1", "cbjj_hud", 2, has_fp=False)
    assert classify_error_root_cause(b, (0, 0), (2, 0)) == "false_positive"

    b_off = MatchVoterBundle(**{**b.__dict__, "ref_visible_pct": 65.0})
    assert classify_error_root_cause(b_off, (6, 0), (2, 0)) == "off_camera"

    b_blow = MatchVoterBundle(**{**b.__dict__, "ref_visible_pct": 95.0})
    assert classify_error_root_cause(b_blow, (18, 0), (10, 0)) == "blowout_under_count"
    assert classify_error_root_cause(b_blow, (8, 0), (4, 0)) == "missing_highfps"

    buckets = compute_bucket_breakdown(
        [
            {
                "gt_pts": [0, 2],
                "pred_pts": [0, 2],
                "hd_height": 1080,
                "err_best": 0.0,
                "err_exact": 0.0,
                "err_swapped": 2.0,
                "exact_match_best": True,
                "exact_match_exact_side": True,
                "side_consistent": True,
            },
            {
                "gt_pts": [16, 0],
                "pred_pts": [10, 0],
                "hd_height": 720,
                "err_best": 3.0,
                "err_exact": 3.0,
                "err_swapped": 13.0,
                "exact_match_best": False,
                "exact_match_exact_side": False,
                "side_consistent": True,
            },
        ]
    )
    assert buckets["low_0_2"]["mean_mae_best"] == 0.0
    assert buckets["blowout_15p"]["mean_mae_best"] == 3.0
    assert buckets["res_720p"]["n"] == 1

    slices = compute_full_slice_breakdown(
        [
            {
                "gt_pts": [0, 2],
                "pred_pts": [0, 2],
                "hd_height": 1080,
                "age_group": "kids",
                "hud_template": "cbjj_hud",
                "err_best": 0.0,
                "err_exact": 0.0,
                "err_swapped": 2.0,
                "exact_match_best": True,
                "exact_match_exact_side": True,
                "side_consistent": True,
            },
            {
                "gt_pts": [16, 0],
                "pred_pts": [10, 0],
                "hd_height": 720,
                "age_group": "adult_master",
                "hud_template": "ibjjf_hud",
                "err_best": 3.0,
                "err_exact": 3.0,
                "err_swapped": 13.0,
                "exact_match_best": False,
                "exact_match_exact_side": False,
                "side_consistent": True,
            },
        ]
    )
    assert slices["age_kids"]["mean_mae_best"] == 0.0
    assert slices["age_adult_master"]["mean_mae_best"] == 3.0
    assert slices["hud_cbjj_hud"]["mean_mae_best"] == 0.0
    assert slices["hud_ibjjf_hud"]["mean_mae_best"] == 3.0


def test_regime_aware_combiner_and_recoverability_tiers() -> None:
    bundles: list[MatchVoterBundle] = []
    gt_by_id: dict[str, tuple[int, int]] = {}
    timelines: dict[str, list[dict[str, object]]] = {}
    c2_preds: dict[str, tuple[int, int]] = {}
    c2_evs: dict[str, list[dict[str, object]]] = {}
    arb8_by_mid: dict[str, list[dict[str, object]]] = {}

    huds = ("cbjj_hud", "ibjjf_hud", "smoothcomp_pbjjf", "smoothcomp_sauevents")
    for idx in range(16):
        mid = f"mr_{idx:02d}"
        vid = f"vid_{idx % 4}"
        hud = huds[idx % 4]
        gt_a = 5 if (idx % 3 == 0) else (2 if idx % 3 == 1 else 0)
        b, gt, tl = _make_synthetic_bundle(mid, vid, hud, gt_a, has_fp=(idx % 2 == 0))
        bundles.append(b)
        gt_by_id[mid] = gt
        timelines[mid] = tl
        c2_preds[mid] = gt
        c2_evs[mid] = [
            {"timestamp_sec": e.timestamp_sec, "athlete": e.athlete, "points": e.points}
            for e in b.events_by_voter["m1"]
        ]
        if idx % 2 == 0:
            arb8_by_mid[mid] = [
                {
                    "timestamp_sec": 200.0,
                    "athlete_expected": "B",
                    "verdict": "no_gesture_visible",
                    "points": 0,
                    "confidence": 0.95,
                }
            ]

    f0 = extract_regime_aware_features(
        bundles[0].clusters[0], 0, bundles[0], arb8_by_mid.get(bundles[0].match_id, [None])[0]
    )
    assert f0.shape == (len(REGIME_AWARE_FEATURE_NAMES),)
    assert np.all(np.isfinite(f0))

    comb = RegimeAwareEventCombiner()
    res = comb.evaluate_nested(
        bundles, gt_by_id, timelines, arb8_by_mid, c2_preds, c2_evs, group_key="video_id"
    )
    assert len(res["c3_oof_preds"]) == 16
    assert len(res["c4_oof_preds"]) == 16
    for mid, (pa, pb) in res["c4_oof_preds"].items():
        assert pa != 1 and pb != 1
        assert (pa, pb) == gt_by_id[mid]

    b0 = bundles[0]
    assert classify_recoverability_tier(b0, (10, 0), (6, 0), event_oracle_err=0.0) == "recoverable_arbiter_split"
    assert classify_recoverability_tier(b0, (10, 0), (6, 0), event_oracle_err=2.0) == "recoverable_missing_voter"
    b_off = MatchVoterBundle(**{**b0.__dict__, "ref_visible_pct": 60.0, "available_voters": {"v5", "wmrz2"}})
    assert classify_recoverability_tier(b_off, (12, 0), (6, 0), event_oracle_err=3.0) == "irreducible_off_camera"
    b_all = MatchVoterBundle(**{**b0.__dict__, "ref_visible_pct": 95.0, "available_voters": {"v5", "wmrz2", "v71"}})
    assert classify_recoverability_tier(b_all, (0, 0), (5, 0), event_oracle_err=2.5) == "irreducible_unanimous_hud_disagree"
