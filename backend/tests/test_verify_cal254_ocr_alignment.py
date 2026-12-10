"""Unit tests for scripts/verify_cal254_ocr_alignment.py (254-bout OCR & official URL verifier)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import verify_cal254_ocr_alignment as v254


def test_zero_leakage_refuses_heldout() -> None:
    heldout_row = {
        "match_id": "fac_test_heldout_01",
        "split": "heldout",
        "ground_truth": {"points_a": 4, "points_b": 0, "winner": "A"},
    }
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        v254.classify_bout_full254(
            heldout_row,
            shard={"cv_pts": [4, 0], "pts_mae_best_side": 0.0},
            audit60_map={},
            raw_scan_map={},
            multi_cam_map={},
            url_info={},
        )


def test_analyze_hud_readings_clean_bout_ignores_single_frame_spike() -> None:
    readings = [
        {"t_sec": 0.0, "clock_sec": 240, "pts_a": 0, "pts_b": 0, "is_winner_banner": False},
        {"t_sec": 1.0, "clock_sec": 239, "pts_a": 0, "pts_b": 0, "is_winner_banner": False},
        {"t_sec": 2.0, "clock_sec": 238, "pts_a": 0, "pts_b": 0, "is_winner_banner": False},
        {"t_sec": 40.0, "clock_sec": 200, "pts_a": 2, "pts_b": 0, "is_winner_banner": False},
        # Isolated single-frame OCR spike (12 instead of 2) surrounded by 2-0
        {"t_sec": 44.0, "clock_sec": 196, "pts_a": 12, "pts_b": 0, "is_winner_banner": False},
        {"t_sec": 48.0, "clock_sec": 192, "pts_a": 2, "pts_b": 0, "is_winner_banner": False},
        {"t_sec": 116.0, "clock_sec": 124, "pts_a": 6, "pts_b": 0, "is_winner_banner": False},
        {"t_sec": 118.0, "clock_sec": 122, "pts_a": 6, "pts_b": 0, "is_winner_banner": False},
        {"t_sec": 119.0, "clock_sec": 121, "pts_a": 6, "pts_b": 0, "is_winner_banner": False},
    ]
    res = v254.analyze_hud_readings(readings, duration_sec=120.0, gt_points_a=6, gt_points_b=0)
    assert res["start_score"] == [0, 0]
    assert res["end_score"] == [6, 0]
    assert res["start_score_nonzero"] is False
    assert res["multi_bout_clock_reset"] is False
    assert res["stream_jump_cut"] is False
    assert res["end_score_mismatch"] is False


def test_analyze_hud_readings_detects_all_four_ocr_defects() -> None:
    # 1. Mid-match start non-zero
    r_start = [
        {"t_sec": 0.0, "clock_sec": 240, "pts_a": 6, "pts_b": 0},
        {"t_sec": 1.0, "clock_sec": 239, "pts_a": 6, "pts_b": 0},
        {"t_sec": 60.0, "clock_sec": 180, "pts_a": 8, "pts_b": 0},
        {"t_sec": 118.0, "clock_sec": 122, "pts_a": 8, "pts_b": 0},
    ]
    out_start = v254.analyze_hud_readings(r_start, duration_sec=120.0, gt_points_a=8, gt_points_b=0)
    assert out_start["start_score_nonzero"] is True
    assert out_start["start_score"] == [6, 0]

    # 2. Multi-bout upward clock reset
    r_reset = [
        {"t_sec": 0.0, "clock_sec": 240, "pts_a": 0, "pts_b": 0},
        {"t_sec": 100.0, "clock_sec": 140, "pts_a": 4, "pts_b": 0},
        {"t_sec": 108.0, "clock_sec": 240, "pts_a": 0, "pts_b": 0},
        {"t_sec": 116.0, "clock_sec": 232, "pts_a": 0, "pts_b": 0},
        {"t_sec": 200.0, "clock_sec": 148, "pts_a": 0, "pts_b": 2},
    ]
    out_reset = v254.analyze_hud_readings(r_reset, duration_sec=204.0, gt_points_a=0, gt_points_b=2)
    assert out_reset["multi_bout_clock_reset"] is True
    assert len(out_reset["clock_resets"]) == 1

    # 3. Forward stream jump-cut (> 15s drop in <= 4s)
    r_jump = [
        {"t_sec": 0.0, "clock_sec": 300, "pts_a": 0, "pts_b": 0},
        {"t_sec": 72.0, "clock_sec": 286, "pts_a": 0, "pts_b": 0},
        {"t_sec": 76.0, "clock_sec": 259, "pts_a": 0, "pts_b": 0},
        {"t_sec": 80.0, "clock_sec": 255, "pts_a": 0, "pts_b": 0},
        {"t_sec": 118.0, "clock_sec": 217, "pts_a": 0, "pts_b": 0},
    ]
    out_jump = v254.analyze_hud_readings(r_jump, duration_sec=120.0, gt_points_a=0, gt_points_b=0)
    assert out_jump["stream_jump_cut"] is True
    assert out_jump["stream_jump_cuts"][0]["clock_drop"] == 27

    # 4. End score mismatch
    r_end = [
        {"t_sec": 0.0, "clock_sec": 240, "pts_a": 0, "pts_b": 0},
        {"t_sec": 116.0, "clock_sec": 4, "pts_a": 10, "pts_b": 0},
        {"t_sec": 119.0, "clock_sec": 0, "pts_a": 10, "pts_b": 0},
    ]
    out_end = v254.analyze_hud_readings(r_end, duration_sec=120.0, gt_points_a=6, gt_points_b=0)
    assert out_end["end_score_mismatch"] is True
    assert out_end["end_score"] == [10, 0]


def test_detect_multi_cam_flags(tmp_path: Path) -> None:
    single_dir = tmp_path / "hudmask_v2" / "m_single"
    single_dir.mkdir(parents=True)
    np.savez(single_dir / "features.npz", cut_score=np.array([0.01, 0.20, 0.02, 0.19], dtype=np.float32))

    multi_dir = tmp_path / "hudmask_v1" / "m_multi"
    multi_dir.mkdir(parents=True)
    np.savez(multi_dir / "features.npz", cut_score=np.array([0.16, 0.01, 0.22, 0.30], dtype=np.float32))

    flags = v254.detect_multi_cam_flags(["m_single", "m_multi"], fx2_cache_dir=tmp_path)
    assert flags["m_single"]["multi_cam"] is False
    assert flags["m_single"]["single_fixed_camera"] is True
    assert flags["m_multi"]["multi_cam"] is True
    assert flags["m_multi"]["single_fixed_camera"] is False
    assert flags["m_multi"]["cut_frames_gt_thresh"] == 3


def test_ibjjf_html_parse_and_url_triangulation(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_html = """
    <h3 class="category mt-4 mb-3">Male / Master 3 / Black / Middle (82.30kg)</h3>
    <table><tbody>
      <tr><td class='place'>1</td><td class='athlete-academy'><div class='athlete-name'>Carlos Eduardo Gomes B. Neri</div></td></tr>
      <tr><td class='place'>2</td><td class='athlete-academy'><div class='athlete-name'>Murilo Nogueira Cardoso</div></td></tr>
    </tbody></table>
    <h3 class="category mt-4 mb-3">Female / Pee-Wee 3 / Yellow / Feather (28.80kg)</h3>
    <table><tbody>
      <tr><td class='place'>1</td><td class='athlete-academy'><div class='athlete-name'>B. Aguiar</div></td></tr>
      <tr><td class='place'>2</td><td class='athlete-academy'><div class='athlete-name'>S. De Lima</div></td></tr>
    </tbody></table>
    """
    divs_gi = v254.parse_ibjjf_results_html(sample_html, "https://ibjjf.com/events/3386/results", "gi")
    divs_kids = v254.parse_ibjjf_results_html(sample_html, "https://ibjjf.com/events/3279/results", "kids_nogi")
    assert len(divs_gi) == 2
    podiums = {"cbjj_hud|Brasília IO 2026": divs_gi, "ibjjf_hud|European Kids No-Gi 2026": divs_kids}

    # Adult full-name match
    row_adult = {
        "match_id": "m_adult",
        "hud_template": "cbjj_hud",
        "event_name": "Brasília IO 2026",
        "uniform": "gi",
        "belt": "black",
        "athlete_a": "Carlos Eduardo Gomes B. Neri",
        "athlete_b": "Murilo Nogueira Cardoso",
        "ground_truth": {"points_a": 5, "points_b": 0, "winner": "A", "method": "points"},
    }
    res_a = v254.triangulate_bout_official_url(row_adult, podiums)
    assert res_a["url_verified_outcome"] is True
    assert res_a["official_winner_side"] == "A"
    assert res_a["url_winner_agrees"] is True
    assert res_a["url_score_agrees"] is None

    # Youth anonymized initial match
    row_kids = {
        "match_id": "m_kids",
        "hud_template": "ibjjf_hud",
        "event_name": "European Kids No-Gi 2026",
        "uniform": "nogi",
        "belt": "white",
        "athlete_a": "Siya Cezario De Lima",
        "athlete_b": "Bella Ramos Aguiar",
        "ground_truth": {"points_a": 2, "points_b": 0, "winner": "A", "method": "submission"},
    }
    res_k = v254.triangulate_bout_official_url(row_kids, podiums)
    assert res_k["url_verified_outcome"] is True
    assert res_k["official_winner_side"] == "B"
    assert res_k["url_winner_agrees"] is False

    # Smoothcomp Cloudflare 403 non-bypass handling
    monkeypatch.setitem(
        v254.SMOOTHCOMP_OFFICIAL_EVENT_URLS,
        ("smoothcomp_sauevents", "SUBMISSION ARTS UNITED: CHAMPIONNATS PROVINCIAUX DU QUEBEC, 4 OCTOBRE 2025"),
        ["https://events.example.com/en/event/25409/results"],
    )
    row_sc = {
        "match_id": "m_sc",
        "hud_template": "smoothcomp_sauevents",
        "event_name": "SUBMISSION ARTS UNITED: CHAMPIONNATS PROVINCIAUX DU QUEBEC, 4 OCTOBRE 2025",
        "uniform": "gi",
        "belt": "white",
        "athlete_a": "THIAGO BRANCO",
        "athlete_b": "STEVEN SEVERYN",
        "ground_truth": {"points_a": 2, "points_b": 0, "winner": "A", "method": "points"},
    }
    res_sc = v254.triangulate_bout_official_url(row_sc, podiums)
    assert res_sc["url_verified_outcome"] is False
    assert res_sc["url_verification_source"] == "smoothcomp_cloudflare_403_gated"
    assert any("25409" in u for u in res_sc["ground_truth_reference_urls"])


def test_generated_v24_manifest_and_audit_report_invariants() -> None:
    report_json = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/cal254_ocr_and_url_audit.json"
    report_md = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/cal254_ocr_and_url_audit.md"
    v24_jsonl = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl"
    v23_jsonl = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.3/dataset_hd_cal.jsonl"

    if not (report_json.exists() and report_md.exists() and v24_jsonl.exists() and v23_jsonl.exists()):
        pytest.skip("Private scoreboard_v2 manifests not present in public checkout")

    data = json.loads(report_json.read_text(encoding="utf-8"))
    assert data["heldout_accessed"] is False
    assert data["split"] == "calibration_only"
    assert data["total_calibration_bouts"] == 254
    assert data["audit_60_reused"] == 60
    assert data["remaining_scanned_raw_hud"] == 194
    assert data["ocr_verified_clean_count"] == 221
    assert data["ocr_defect_count"] == 33
    assert data["single_fixed_camera_count"] == 247
    assert data["multi_cam_count"] == 7
    assert data["gold_hd_singlecam_ocr_verified_count"] == 216

    mc = data["mae_comparison"]
    assert mc["raw_v23_all_254"]["n"] == 254
    assert mc["raw_v23_all_254"]["mae"] == 1.2264
    assert mc["v24_gold_hd_singlecam_ocr_verified"]["n"] == 216
    assert mc["v24_gold_hd_singlecam_ocr_verified"]["mae"] < mc["raw_v23_all_254"]["mae"]

    us = data["url_verification_summary"]
    assert us["event_url_attached_count"] == 254
    assert us["url_verified_outcome_count"] == 126
    assert us["url_numeric_score_verified_count"] == 0

    v24_rows = [json.loads(line) for line in v24_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(v24_rows) == 254
    assert all(r["split"] == "calibration" for r in v24_rows)
    assert sum(1 for r in v24_rows if r["ocr_verified_clean"]) == 221
    assert sum(1 for r in v24_rows if r["gold_hd_singlecam_ocr_clean"]) == 216
    assert sum(1 for r in v24_rows if r["url_verified_outcome"]) == 126
    assert all(isinstance(r["ground_truth_reference_urls"], list) and len(r["ground_truth_reference_urls"]) > 0 for r in v24_rows)

    # Strict copy rule: zero em-dashes across script, tests, reports, and v2.4 JSONL
    for p in (
        REPO_ROOT / "scripts/verify_cal254_ocr_alignment.py",
        REPO_ROOT / "backend/tests/test_verify_cal254_ocr_alignment.py",
        report_json,
        report_md,
        v24_jsonl,
    ):
        assert "\u2014" not in p.read_text(encoding="utf-8"), f"Found em-dash in {p}"
