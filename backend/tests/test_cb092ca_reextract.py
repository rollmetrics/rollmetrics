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
from rollmetrics.video.feature_cache import BoutFeatures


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
