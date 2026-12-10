"""Unit tests for scripts/audit_extreme_jump_bouts.py (audit-60 forensic HUD auditor)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_extreme_jump_bouts as audit60


def _make_row(
    match_id: str,
    *,
    points_a: int = 0,
    points_b: int = 0,
    deltas: list[tuple[str, int, int]] | None = None,
    duration_sec: float = 240.0,
    split: str = "calibration",
    winner: str = "A",
) -> dict:
    events = []
    for idx, (side, d, after) in enumerate(deltas or []):
        sa = {"pts_a": after, "pts_b": 0} if side == "A" else {"pts_a": 0, "pts_b": after}
        events.append(
            {
                "athlete": side,
                "side": side,
                "pts_delta": d,
                "point_delta": d,
                "adv_delta": 0,
                "pen_delta": 0,
                "score_after": sa,
                "video_sec": 100.0 + idx * 20.0,
            }
        )
    return {
        "match_id": match_id,
        "split": split,
        "hud_template": "smoothcomp_sauevents",
        "uniform": "nogi",
        "duration_sec": duration_sec,
        "ground_truth": {
            "points_a": points_a,
            "points_b": points_b,
            "winner": winner,
            "timeline_events": events,
        },
    }


def test_zero_leakage_refuses_heldout() -> None:
    heldout_row = _make_row("fac_test_heldout_01", points_a=10, split="heldout")
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        audit60.assert_no_heldout([heldout_row])
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        audit60.audit_bout_record(heldout_row)


def test_is_outlier_bout_thresholds() -> None:
    clean = _make_row("m_clean", points_a=6, points_b=4, deltas=[("A", 2, 2), ("A", 4, 6), ("B", 4, 4)])
    jump7 = _make_row("m_jump7", points_a=7, points_b=0, deltas=[("A", 7, 7)])
    high15 = _make_row("m_high15", points_a=11, points_b=4, deltas=[("A", 3, 3), ("A", 4, 7), ("A", 4, 11), ("B", 4, 4)])
    assert not audit60.is_outlier_bout(clean)
    assert audit60.is_outlier_bout(jump7)
    assert audit60.is_outlier_bout(high15)


def test_audit_bout_record_detects_bucket_a1_mid_match_start() -> None:
    row = _make_row(
        "m_midstart",
        points_a=0,
        points_b=24,
        deltas=[("B", 16, 16), ("B", 8, 24)],
        duration_sec=232.0,
        winner="B",
    )
    shard = {"match_id": "m_midstart", "cv_pts": [3, 2], "pts_mae_best_side": 11.5}
    el8 = [
        {"kind": "points", "value": 16, "hud_t": 60.0, "refined": False, "split_from": None},
        {"kind": "points", "value": 4, "hud_t": 168.0, "refined": True, "split_from": 8},
        {"kind": "points", "value": 4, "hud_t": 172.0, "refined": True, "split_from": 8},
    ]
    raw_scan = {
        "first_clock": [4.0, 243],
        "first_score": [8.0, 0, 9, None],
        "last_score": [228.0, 0, 24, 37],
        "clock_resets": [],
        "clock_skips": [],
        "score_jumps": [],
    }
    rec = audit60.audit_bout_record(row, shard=shard, event_labels_8fps=el8, raw_scan=raw_scan)
    assert rec["bucket"] == audit60.BUCKET_A
    assert rec["subtype"] == "A1_mid_match_start"
    assert rec["verified_in_clip_gt"] == [0, 15]
    assert rec["verified_mae"] == 7.0
    assert rec["digit_jump_suspicion"] is True
    assert rec["reocr_8fps_mismatch"] is True
    assert rec["bout_spillover_clock_reset"] is True
    reject, reasons = audit60.should_filter_train_bout(rec)
    assert reject is True
    assert any("A1_mid_match_start" in r for r in reasons)


def test_audit_bout_record_detects_bucket_a2_multi_bout_splice() -> None:
    row = _make_row("m_splice", points_a=14, points_b=0, deltas=[("A", 14, 14)], duration_sec=400.0, winner="A")
    raw_scan = {
        "first_clock": [0.0, 180],
        "first_score": [0.0, 0, 0, 180],
        "last_score": [396.0, 14, 0, 145],
        "clock_resets": [{"t0": 248.0, "c0": 100, "t1": 260.0, "c1": 240}],
        "clock_skips": [],
        "score_jumps": [],
    }
    wc = {"found_official_result": True, "official_winner_side": "B"}
    rec = audit60.audit_bout_record(row, raw_scan=raw_scan, web_crossval=wc)
    assert rec["bucket"] == audit60.BUCKET_A
    assert rec["subtype"] == "A2_multi_bout_splice"
    assert rec["web_crossval_winner_mismatch"] is True
    reject, reasons = audit60.should_filter_train_bout(rec)
    assert reject is True
    assert "web_crossval_winner_mismatch" in reasons


def test_audit_bout_record_detects_bucket_d_stream_skip() -> None:
    row = _make_row("m_skip", points_a=13, points_b=0, deltas=[("A", 13, 13)], duration_sec=148.0)
    raw_scan = {
        "first_clock": [4.0, 180],
        "first_score": [4.0, 0, 0, 180],
        "last_score": [144.0, 13, 0, 0],
        "clock_resets": [],
        "clock_skips": [{"t0": 92.0, "c0": 146, "t1": 100.0, "c1": 40, "missing_sec": 98.0}],
        "score_jumps": [],
    }
    rec = audit60.audit_bout_record(row, raw_scan=raw_scan)
    assert rec["bucket"] == audit60.BUCKET_D
    assert rec["subtype"] == "D_stream_jump_cut"
    reject, _ = audit60.should_filter_train_bout(rec)
    assert reject is True


def test_audit_bout_record_detects_bucket_b_and_bucket_c() -> None:
    # Bucket B: intact single bout with tight <=4s +7 jump
    row_b = _make_row("m_dump", points_a=14, points_b=0, deltas=[("A", 7, 7), ("A", 7, 14)])
    scan_b = {
        "first_clock": [0.0, 240],
        "first_score": [0.0, 0, 0, 240],
        "last_score": [236.0, 14, 0, 0],
        "clock_resets": [],
        "clock_skips": [],
        "score_jumps": [{"t0": 100.0, "t1": 104.0, "dt": 4.0, "from": [7, 0], "to": [14, 0], "da": 7, "db": 0}],
    }
    rec_b = audit60.audit_bout_record(row_b, raw_scan=scan_b)
    assert rec_b["bucket"] == audit60.BUCKET_B
    reject_b, _ = audit60.should_filter_train_bout(rec_b)
    assert reject_b is False

    # Bucket C: intact single bout where coarse OCR merged legal 2/3/4 steps
    row_c = _make_row("m_clean_high", points_a=18, points_b=0, deltas=[("A", 10, 10), ("A", 8, 18)])
    scan_c = {
        "first_clock": [0.0, 300],
        "first_score": [0.0, 0, 0, 300],
        "last_score": [296.0, 18, 0, 0],
        "clock_resets": [],
        "clock_skips": [],
        "score_jumps": [
            {"t0": 40.0, "t1": 44.0, "dt": 4.0, "from": [0, 0], "to": [4, 0], "da": 4, "db": 0},
            {"t0": 80.0, "t1": 84.0, "dt": 4.0, "from": [4, 0], "to": [8, 0], "da": 4, "db": 0},
        ],
    }
    rec_c = audit60.audit_bout_record(row_c, raw_scan=scan_c)
    assert rec_c["bucket"] == audit60.BUCKET_C
    reject_c, _ = audit60.should_filter_train_bout(rec_c)
    assert reject_c is False


def test_generated_audit_60_report_invariants() -> None:
    report_json = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/audit_60_report.json"
    report_md = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/audit_60_report.md"
    if not (report_json.exists() and report_md.exists()):
        pytest.skip("Private scoreboard_v2 manifests not present in public checkout")

    data = json.loads(report_json.read_text())
    assert data["heldout_accessed"] is False
    assert data["total_calibration_bouts"] == 254
    assert data["outlier_count"] == 60
    assert data["clean_count"] == 194
    assert data["train_v1_reject_count"] == 16

    bs = data["bucket_summary"]
    assert bs[audit60.BUCKET_A]["count"] == 13
    assert bs[audit60.BUCKET_B]["count"] == 7
    assert bs[audit60.BUCKET_C]["count"] == 37
    assert bs[audit60.BUCKET_D]["count"] == 3
    assert sum(bs[k]["count"] for k in bs) == 60

    top1 = data["bouts"][0]
    assert top1["match_id"] == "fac_smoothcomp_sauev_k7OEkJf1aVM_27394"
    assert top1["bucket"] == audit60.BUCKET_A
    assert top1["verified_in_clip_gt"] == [0, 15]
    assert top1["verified_mae"] == 7.0

    # Strict copy rule: zero em-dashes in script or generated reports
    assert "\u2014" not in (REPO_ROOT / "scripts/audit_extreme_jump_bouts.py").read_text()
    assert "\u2014" not in report_md.read_text()
    assert "\u2014" not in report_json.read_text()
