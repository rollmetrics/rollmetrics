"""Unit tests for Track C cb092ca re-extraction runner safety and A/B evaluator metrics."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

import eval_cb092ca_reextract as ev_mod
from rollmetrics.video.feature_cache import ActiveMatRoleTracker, BoutFeatures
from rollmetrics.video.hand_student import hand_center_and_span


def test_load_clean_cal216_rejects_heldout_and_raw_uris(tmp_path: Path) -> None:
    bad_split = tmp_path / "bad_split.jsonl"
    bad_split.write_text(
        json.dumps({
            "match_id": "m1",
            "split": "heldout",
            "gold_hd_singlecam_ocr_clean": True,
            "gcs_masked_uri": "gs://b/m1/masked_v2.mp4",
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-calibration"):
        ev_mod.load_clean_cal216(bad_split)

    bad_uri = tmp_path / "bad_uri.jsonl"
    bad_uri.write_text(
        json.dumps({
            "match_id": "m2",
            "split": "calibration",
            "gold_hd_singlecam_ocr_clean": True,
            "gcs_masked_uri": "gs://b/m2/raw.mp4",
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsafe URI"):
        ev_mod.load_clean_cal216(bad_uri)


def test_compute_bout_perception_stats_counts_switches_blowups_and_gt_coverage() -> None:
    n_f = 6
    ref_kp = np.zeros((n_f, 133, 2), dtype=np.float32)
    # Right elbow (8) -> wrist (10) forearm length = 40 px
    ref_kp[:, 8] = [100.0, 100.0]
    ref_kp[:, 10] = [100.0, 60.0]

    bf = BoutFeatures(
        arrays={
            "t": np.array([0.0, 1.0, 2.0, 10.0, 11.0, 12.0], dtype=np.float64),
            "ref_tid": np.array([10, 10, 11, -1, 11, 12], dtype=np.int32),  # 2 switches (10->11, 11->12), 5/6 visible
            "r_frame": np.array([1, 4], dtype=np.int32),
            "r_arm": np.array([1, 1], dtype=np.int8),
            "r_tile_ok": np.array([True, True], dtype=bool),
            "r_tile_side": np.array([80.0, 240.0], dtype=np.float32),  # 2.0x forearm vs 6.0x forearm blowup
            "r_ps": np.array([[0.85, 0.05, 0.03, 0.04, 0.03], [0.10, 0.05, 0.05, 0.10, 0.70]], dtype=np.float32),
            "ref_kp": ref_kp,
        },
        meta={"match_id": "m_test", "frame_hw": [1080, 1920]},
    )
    gt_events = [
        {"t": 5.0, "side": "A", "value": 2},    # covered by r_frame at t=1.0 (p=0.85 >= 0.40)
        {"t": 60.0, "side": "B", "value": 4},   # uncovered
    ]
    st = ev_mod.compute_bout_perception_stats(bf, gt_events)
    assert st["ref_switches"] == 2
    assert st["ref_visible_frames"] == 5
    assert st["n_side_gt_3_5x_forearm"] == 1
    assert st["n_side_gt_220px"] == 1
    assert st["gt_covered_any"] == 1
    assert st["gt_covered_p_ge40"] == 1


def test_score_metrics_and_event_arm_side_consistency() -> None:
    m = ev_mod.compute_match_score_metrics(gt_a=6, gt_b=2, pred_right=2, pred_left=6)
    assert m["err_best"] == 0.0
    assert m["exact_match_best"] is True
    assert m["side_consistent"] is False  # swapped orientation wins

    preds = [
        SimpleNamespace(t_start=12.0, kind="two_fingers_vertical", arm="left"),
        SimpleNamespace(t_start=32.0, kind="four_fingers_vertical", arm="left"),
        SimpleNamespace(t_start=52.0, kind="two_fingers_vertical", arm="right"),
    ]
    gts = [
        {"t": 15.0, "side": "A", "value": 2},
        {"t": 35.0, "side": "A", "value": 4},
        {"t": 55.0, "side": "B", "value": 2},
    ]
    ok, tot = ev_mod.compute_event_arm_side_consistency(preds, gts)
    assert (ok, tot) == (3, 3)


def test_runner_script_dry_run_and_isolation_guards() -> None:
    manifest = REPO / "knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl"
    if not manifest.is_file():
        pytest.skip("Private scoreboard_v2 manifest not tracked in public checkout")
    script = REPO / "scripts/run_reextract_cal216_cb092ca.sh"
    res = subprocess.run(
        ["bash", str(script), "unit_test_tag", "--stage", "all", "--dry-run"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "validated 216 clean calibration masked HD rows" in res.stdout
    assert "fx2-cb092ca-v2-6fps" in res.stdout
    assert "fx2-student-v2-6fps" not in res.stdout


def test_proximity_gate_blocks_large_foreground_edge_bystander_lock_in() -> None:
    """A large foreground bystander far from the active athletes must not hijack the lock via bg_scale_w."""
    w, h = 1920, 1080
    tr = ActiveMatRoleTracker()

    # Phase 1: center-mat referee (tid=548) starts closer to camera (area ~0.032) beside center athletes (cx=0.64)
    boxes_close = np.array([
        [1180.0, 260.0, 1340.0, 680.0],  # tid 548: true center ref, area=0.0324, cx=0.656, foot=0.630
        [1100.0, 460.0, 1320.0, 610.0],  # tid 101: center grappling pair, area=0.0159, cx=0.630, foot=0.565
        [30.0, 320.0, 185.0, 615.0],     # tid 698: large edge bystander/adjacent-mat ref, area=0.0220, cx=0.056, foot=0.569
    ], dtype=float)
    for _ in range(18):
        ref_tid, _ = tr.step([548, 101, 698], boxes_close, [0.56, 0.20, 0.58], w, h)
    assert ref_tid == 548
    assert tr.ref_area > 0.020

    # Phase 2: true referee walks slightly deeper on the same mat (area=0.0085 < 0.45 * ref_area, dist <= 0.10),
    # while a large adjacent-mat grappling pair + bystander sit on the far left edge (cx=0.06..0.12).
    boxes_deep = np.array([
        [1235.0, 325.0, 1315.0, 545.0],  # tid 548: true ref beside active athletes, area=0.0085, cx=0.664, foot=0.505
        [1130.0, 445.0, 1310.0, 560.0],  # tid 101: active center athletes, area=0.0100, cx=0.635, foot=0.519
        [40.0, 320.0, 195.0, 615.0],     # tid 698: large edge bystander, area=0.0220, cx=0.061, foot=0.569
        [10.0, 465.0, 290.0, 635.0],     # tid 700: large far-left adjacent-mat grappling pair, area=0.0229, cx=0.078
    ], dtype=float)
    for _ in range(30):
        ref_tid, roles = tr.step([548, 101, 698, 700], boxes_deep, [0.56, 0.20, 0.58, 0.18], w, h)
        assert ref_tid == 548
        assert roles[548] == "referee"
        assert tr.mat_cx > 0.50


def test_proximity_gate_preserves_true_referee_lock_and_mad_hand_trim() -> None:
    """True referee near active athletes retains lock against distant refs and MAD hand trim strips stray keypoints."""
    w, h = 1920, 1080
    tr = ActiveMatRoleTracker()

    # Establish foreground lock near right half, then roll continuously to right edge (cx=0.95)
    boxes_init = np.array([
        [1360.0, 200.0, 1540.0, 610.0],  # tid 3201: foreground ref, area=0.0356, cx=0.755, foot=0.565
        [1180.0, 420.0, 1460.0, 640.0],  # tid 200: active athletes, area=0.0297, cx=0.688, foot=0.593
        [940.0, 260.0, 1020.0, 495.0],   # tid 3050: distant background-mat ref, area=0.0091, cx=0.510, foot=0.458
    ], dtype=float)
    for _ in range(18):
        ref_tid, _ = tr.step([3201, 200, 3050], boxes_init, [0.56, 0.20, 0.58], w, h)
    assert ref_tid == 3201

    boxes_edge = np.array([
        [1600.0, 210.0, 1780.0, 605.0],  # tid 3201: foreground ref beside athletes, cx=0.880
        [1730.0, 440.0, 1915.0, 650.0],  # tid 200: active athletes at right edge, cx=0.949
        [940.0, 260.0, 1020.0, 495.0],   # tid 3050: distant adjacent-mat ref, cx=0.510
    ], dtype=float)
    for _ in range(25):
        ref_tid, roles = tr.step([3201, 200, 3050], boxes_edge, [0.56, 0.20, 0.58], w, h)
        assert ref_tid == 3201
        assert roles[3201] == "referee"

    # Verify MAD hand-crop span trim still strips extreme stray keypoints while preserving clean span
    kp = np.zeros((133, 2), dtype=np.float32)
    sc = np.full(133, 0.9, dtype=np.float32)
    kp[8], kp[10] = [145.0, 75.0], [145.0, 25.0]  # forearm = 50 px
    sc[91:133] = 0.0
    for j, (dx, dy) in enumerate([(-6, -2), (-4, -8), (-2, -12), (0, -14), (2, -12), (4, -8), (6, -4)]):
        kp[112 + j] = [145.0 + dx, 20.0 + dy]
        sc[112 + j] = 0.9
    kp[119] = [380.0, 240.0]  # stray outlier keypoint > 200 px away
    sc[119] = 0.9
    center, span = hand_center_and_span(kp, sc, "right")
    assert center is not None and span is not None
    assert span == pytest.approx(12.0)
    assert center[0] == pytest.approx(145.0)

