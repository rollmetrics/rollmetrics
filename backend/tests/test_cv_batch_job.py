"""Unit tests for sharded CV referee batch runner (Local & Cloud Run Jobs)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rollmetrics.video.cv_batch_job import (
    aggregate_shard_results,
    evaluate_bout_result,
    load_split_bouts,
    select_shard_items,
)
from rollmetrics.video.cv_referee_cascade import CascadedMatchTally, CascadedRefEvent


def test_select_shard_items_round_robin() -> None:
    items = [{"match_id": f"m{i}"} for i in range(10)]
    s0 = select_shard_items(items, task_index=0, task_count=3)
    s1 = select_shard_items(items, task_index=1, task_count=3)
    s2 = select_shard_items(items, task_index=2, task_count=3)
    assert [x["match_id"] for x in s0] == ["m0", "m3", "m6", "m9"]
    assert [x["match_id"] for x in s1] == ["m1", "m4", "m7"]
    assert [x["match_id"] for x in s2] == ["m2", "m5", "m8"]

    with pytest.raises(ValueError):
        select_shard_items(items, task_index=0, task_count=0)
    with pytest.raises(ValueError):
        select_shard_items(items, task_index=3, task_count=3)


def test_load_split_bouts_with_and_without_splits_json(tmp_path: Path) -> None:
    ds = tmp_path / "dataset.jsonl"
    rows = [
        {"match_id": "a1", "split": "calibration", "hud_template": "ibjjf_hud"},
        {"match_id": "a2", "split": "calibration", "hud_template": "cbjj_hud"},
        {"match_id": "b1", "split": "heldout", "hud_template": "ibjjf_hud"},
    ]
    ds.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Filter using row split + hud filter
    res = load_split_bouts(ds, split_name="calibration", hud_templates={"ibjjf_hud"})
    assert [r["match_id"] for r in res] == ["a1"]

    # Filter using explicit splits.json + max_bouts
    sp = tmp_path / "splits.json"
    sp.write_text(json.dumps({"calibration_match_ids": ["a1", "b1"]}), encoding="utf-8")
    res2 = load_split_bouts(ds, splits_path=sp, split_name="calibration", max_bouts=1)
    assert [r["match_id"] for r in res2] == ["a1"]


def test_evaluate_bout_result_and_aggregate() -> None:
    row1 = {
        "match_id": "m1",
        "video_id": "v1",
        "hud_template": "ibjjf_hud",
        "uniform": "gi",
        "duration_sec": 120.0,
        "ground_truth": {"points_a": 2, "points_b": 0},
    }
    tally1 = CascadedMatchTally(
        pts_right=0,
        pts_left=2,
        ref_visible_pct=88.0,
        frames_processed=300,
        rtmw_calls=40,
        events=[CascadedRefEvent(t_start=10.0, t_end=11.5, duration_sec=1.5, kind="two_fingers_vertical", arm="left")],
    )
    rec1 = evaluate_bout_result(row1, tally1, wall_sec=12.0, target_fps=24.0, coarse_to_fine=True)
    assert rec1["pts_mae_best_side"] == 0.0
    assert rec1["exact_pts"] is True
    assert rec1["sec_per_video_min"] == 6.0

    row2 = {
        "match_id": "m2",
        "video_id": "v2",
        "hud_template": "cbjj_hud",
        "uniform": "nogi",
        "duration_sec": 180.0,
        "ground_truth": {"points_a": 4, "points_b": 0},
    }
    tally2 = CascadedMatchTally(pts_right=2, pts_left=0, ref_visible_pct=70.0, frames_processed=400, rtmw_calls=50)
    rec2 = evaluate_bout_result(row2, tally2, wall_sec=18.0, target_fps=24.0, coarse_to_fine=True)
    assert rec2["pts_mae_best_side"] == 1.0
    assert rec2["exact_pts"] is False

    agg = aggregate_shard_results([rec1, rec2])
    assert agg["overall"]["bouts"] == 2
    assert agg["overall"]["points_mae"] == 0.5
    assert agg["overall"]["exact_pts_count"] == "1/2"
    assert agg["overall"]["api_cost_usd"] == 0.0
    assert sorted(agg["by_family"].keys()) == ["cbjj_hud", "ibjjf_hud"]
