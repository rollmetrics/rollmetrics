"""Unit tests for `scripts/diagnose_combo_tail.py` forensic tail decomposition."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

import diagnose_combo_tail as dct
from rollmetrics.video.temporal_match_decoder import CandidateRaiseEpisode


def _make_ep(
    arm: str,
    t0: float,
    t1: float,
    t_award: float | None = None,
) -> CandidateRaiseEpisode:
    return CandidateRaiseEpisode(
        t0=t0,
        t1=t1,
        dur=round(t1 - t0 + (1.0 / 6.0), 3),
        n_r=6,
        arm=arm,
        has_tile=True,
        p6_outlier=False,
        core_feats=np.zeros(10, dtype=np.float32),
        p6_feats=np.zeros(4, dtype=np.float32),
        sg_feats=np.zeros(4, dtype=np.float32),
        val_feats=np.zeros(8, dtype=np.float32),
        seq=np.zeros((16, 8), dtype=np.float32),
        emb=np.zeros(768, dtype=np.float32),
        pv_wmean=np.array([0.34, 0.33, 0.33], dtype=np.float32),
        p_pts_mean=0.5,
        stab_sec_peak=3.0,
        standing_during=0.0,
        paused_or_ended=0.0,
        from_state="GUARD",
        inferred_events_by_pts={2: ("SWEEP", "GUARD"), 3: ("GUARD_PASS", "SIDE_CONTROL"), 4: ("MOUNT", "MOUNT")},
        strength=0.5,
        t_award=t_award if t_award is not None else 0.5 * (t0 + t1),
    )


def test_compute_error_distribution_exact_stats() -> None:
    errs = [0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    d = dct.compute_error_distribution(errs)
    assert d["count"] == 8
    assert d["median"] == 1.25
    assert d["exact_count"] == 2
    assert d["exact_pct"] == 25.0
    assert d["le_1pt_count"] == 4
    assert d["le_1pt_pct"] == 50.0
    assert d["le_2pt_count"] == 6
    assert d["le_2pt_pct"] == 75.0
    assert d["mean_mae"] == round(sum(errs) / len(errs), 4)


def test_load_clean_v24_rows_refuses_heldout(tmp_path: Path) -> None:
    ds = tmp_path / "bad.jsonl"
    ds.write_text(
        json.dumps({"match_id": "m_heldout", "split": "heldout", "gold_hd_singlecam_ocr_clean": True}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Refusing non-calibration row"):
        dct.load_clean_v24_rows(ds)


def test_match_events_closest_prefers_primary_window_and_closest_lead() -> None:
    gt = [{"t": 100.0, "side": "A", "value": 2}, {"t": 115.0, "side": "A", "value": 3}]
    cv = [{"t": 98.5, "arm": "right", "value": 2}, {"t": 113.5, "arm": "right", "value": 3}]
    m = dct.match_events_closest(gt, cv, lo=-25.0, hi=3.0, primary_lo=-12.0)
    assert m == {0: 0, 1: 1}


def test_classify_match_events_all_five_mutually_exclusive_causes() -> None:
    gt_evs = [
        {"t": 20.0, "side": "A", "value": 2, "merged": False},   # exact_tp
        {"t": 50.0, "side": "A", "value": 4, "merged": False},   # (d) wrong finger value (emitted +2)
        {"t": 90.0, "side": "A", "value": 3, "merged": False},   # (a) no hand crop in [-25, +3]
        {"t": 140.0, "side": "A", "value": 2, "merged": False},  # exact_tp (consumed ep[2])
        {"t": 143.0, "side": "A", "value": 4, "merged": False},  # (b) merged into ep[2] (same episode + value transition)
        {"t": 200.0, "side": "B", "value": 3, "merged": False},  # (c) below DP threshold (own unconsumed ep[3])
        {"t": 260.0, "side": "A", "value": 7, "merged": True},   # (e) merged HUD dump (>= +5)
    ]
    cv_evs = [
        {"t": 19.0, "t_end": 20.0, "dur": 1.5, "value": 2, "arm": "right", "confidence": 0.95},
        {"t": 49.0, "t_end": 50.0, "dur": 1.5, "value": 2, "arm": "right", "confidence": 0.90},
        {"t": 140.0, "t_end": 143.5, "dur": 5.0, "value": 2, "arm": "right", "confidence": 0.96},
    ]

    # Build synthetic r_frame timestamps and student_v2 scores
    r_times = [
        18.5, 19.0, 19.5,                                          # ep[0] exact_tp
        48.5, 49.0, 49.5,                                          # ep[1] wrong_val
        138.5, 139.0, 139.5, 141.5, 142.0, 142.5, 143.0,          # ep[2] merged 2->4 transition
        198.5, 199.0, 199.5,                                       # ep[3] below threshold
    ]
    r_t = np.array(r_times, dtype=np.float64)
    r_ps = np.zeros((len(r_t), 5), dtype=np.float32)
    r_pv = np.zeros((len(r_t), 3), dtype=np.float32)
    r_tok = np.ones(len(r_t), dtype=bool)
    r_ps[:, 0] = 0.88
    # ep[0]: +2, ep[1]: +4, ep[2]: first 3 frames +2 then 4 frames +4, ep[3]: +3
    r_pv[0:3] = [0.90, 0.05, 0.05]
    r_pv[3:6] = [0.05, 0.05, 0.90]
    r_pv[6:9] = [0.90, 0.05, 0.05]
    r_pv[9:13] = [0.02, 0.03, 0.95]
    r_pv[13:16] = [0.05, 0.85, 0.10]

    episodes = [
        _make_ep("right", 18.5, 19.5, 19.0),
        _make_ep("right", 48.5, 49.5, 49.0),
        _make_ep("right", 138.5, 143.0, 140.0),
        _make_ep("left", 198.5, 199.5, 199.0),
    ]
    p4_list = [
        np.array([0.05, 0.90, 0.03, 0.02], dtype=np.float32),
        np.array([0.08, 0.70, 0.12, 0.10], dtype=np.float32),
        np.array([0.03, 0.50, 0.07, 0.40], dtype=np.float32),
        np.array([0.72, 0.03, 0.22, 0.03], dtype=np.float32),
    ]
    kept_eis = {0, 1, 2, 3}
    post_p4 = {i: p4_list[i] for i in range(len(episodes))}

    rows = dct.classify_match_events(
        match_id="test_bout_01",
        hud_template="ibjjf_hud",
        gt_evs=gt_evs,
        cv_evs=cv_evs,
        r_t=r_t,
        r_ps=r_ps,
        r_pv=r_pv,
        r_tok=r_tok,
        dr_t=np.zeros(0, dtype=np.float64),
        dr_ps=np.zeros((0, 5), dtype=np.float32),
        dr_pv=np.zeros((0, 3), dtype=np.float32),
        dr_tok=np.zeros(0, dtype=bool),
        episodes=episodes,
        p4_list=p4_list,
        kept_eis=kept_eis,
        post_p4_by_ei=post_p4,
    )

    assert [r["root_cause"] for r in rows] == [
        "exact_tp",
        "d_wrong_finger_value",
        "a_no_hand_crop",
        "exact_tp",
        "b_merged_or_refractory",
        "c_below_dp_threshold",
        "e_merged_hud_dump",
    ]
    assert rows[1]["pts_deficit"] == 2
    assert rows[2]["pts_deficit"] == 3
    assert rows[4]["sub_cause"] == "b_single_episode_value_transition"
    assert rows[5]["p_points"] == pytest.approx(0.88, abs=1e-3)
    assert rows[5]["q_val"] == pytest.approx(0.28, abs=1e-3)
    assert rows[5]["pred_value"] == 3
    assert rows[6]["pts_deficit"] == 7
    assert rows[6]["sub_cause"] == "e_no_hand_crop"


def test_render_markdown_has_no_em_dashes() -> None:
    dist = dct.compute_error_distribution([0.0, 1.0, 3.0])
    report = {
        "protocol": "strict_calibration_only",
        "shards_dir": "shards",
        "feature_cache_dir": "cache",
        "distributions": {
            "all_clean_216": dist,
            "top_30_tail": dist,
            "remaining_186": dist,
            "high_scoring_ge_10pts": dist,
            "low_mid_scoring_lt_10pts": dist,
            "by_family": {"ibjjf_hud": dist},
        },
        "tail_error_share": {
            "total_mae_sum_all_216": 4.0,
            "total_mae_sum_top_30": 3.0,
            "top_30_share_of_total_mae_pct": 75.0,
            "undercount_matches_in_top_30": 1,
            "overcount_matches_in_top_30": 0,
        },
        "event_totals_top_30": {
            "total_gt_events": 2,
            "exact_tp_events": 1,
            "missed_or_mismatched_events": 1,
            "total_pts_deficit": 3,
            "phantom_cv_events": 0,
            "phantom_cv_pts": 0,
        },
        "root_causes": {
            k: {
                "label": dct.ROOT_CAUSE_LABELS[k],
                "event_count": 1 if k == "c_below_dp_threshold" else 0,
                "event_pct_of_errors": 100.0 if k == "c_below_dp_threshold" else 0.0,
                "pts_deficit": 3 if k == "c_below_dp_threshold" else 0,
                "pts_deficit_pct": 100.0 if k == "c_below_dp_threshold" else 0.0,
                "sub_causes": {},
            }
            for k in dct.ROOT_CAUSE_KEYS
        },
        "actionable_combo_leverage": {
            "b_plus_c_pts_deficit": 3,
            "b_plus_c_pct_of_deficit": 100.0,
            "e_merged_combo_episode_pts": 0,
            "e_no_hand_crop_pts": 0,
            "b_plus_c_plus_e_combo_pts": 3,
            "b_plus_c_plus_e_combo_pct": 100.0,
        },
        "top_30_matches": [],
        "events": [],
    }
    md = dct.render_markdown(report)
    assert "\u2014" not in md
    assert "Median" in md and "p90" in md and "Mean MAE" in md
