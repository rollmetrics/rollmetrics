"""Unit tests for the Dec10_Data_Pin compiler (v2.1) and heldout HD upgrader helpers."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script_module(name: str, filename: str) -> types.ModuleType:
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pin_mod = _load_script_module("build_dec10_data_pin", "build_dec10_data_pin.py")
hd_mod = _load_script_module("upgrade_v22_heldout_to_hd", "upgrade_v22_heldout_to_hd.py")


def _sample_raw_match(
    match_id: str,
    video_id: str,
    *,
    split: str = "calibration",
    hud_template: str = "ibjjf_hud",
    event_name: str | None = None,
    hd_height: int | None = 1080,
    single_fixed_camera: bool | None = True,
    ocr_verified_clean: bool | None = True,
    ocr_audit_bucket: str | None = "CLEAN_ocr_verified",
    ocr_flags: dict[str, bool] | None = None,
    belt: str = "black",
    age_division: str | None = "adult",
    division: str | None = None,
    url_verification_note: str | None = None,
    points_a: int = 5,
    points_b: int = 2,
    adv_a: int = 1,
    adv_b: int = 0,
    pen_a: int = 0,
    pen_b: int = 1,
    method: str = "points",
    timeline_events: list[dict[str, Any]] | None = None,
    url_verification_source: str | None = None,
    url_winner_agrees: bool | None = None,
    url_score_agrees: bool | None = None,
    official_score_text: str | None = None,
    exclude_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "match_id": match_id,
        "split": split,
        "event_name": event_name or "Brasília IO 2026",
        "event_id": video_id,
        "video_id": video_id,
        "video_url": f"https://www.youtube.com/watch?v={video_id}",
        "hud_template": hud_template,
        "hud_family": hud_template,
        "footage_type": "broadcast_masked",
        "hd_height": hd_height,
        "single_fixed_camera": single_fixed_camera,
        "ocr_verified_clean": ocr_verified_clean,
        "ocr_audit_bucket": ocr_audit_bucket,
        "ocr_flags": ocr_flags or {},
        "exclude_reason": exclude_reason,
        "duration_sec": 300.0,
        "start_sec": 10.0,
        "end_sec": 310.0,
        "age_division": age_division,
        "division": division,
        "belt": belt,
        "uniform": "gi",
        "gcs_masked_uri": f"gs://rollmetrics-ibjjf-vault/factory_clips_hd/{match_id}/masked_v2.mp4",
        "gcs_raw_uri": f"gs://rollmetrics-ibjjf-vault/factory_clips/{match_id}/raw.mp4",
        "gcs_hud_card_uri": f"gs://rollmetrics-ibjjf-vault/factory_clips/{match_id}/hud_card.jpg",
        "mask_version": "v2",
        "leakage_check_passed": True,
        "url_verification_source": url_verification_source,
        "url_verification_note": url_verification_note,
        "url_winner_agrees": url_winner_agrees,
        "url_score_agrees": url_score_agrees,
        "official_score_text": official_score_text,
        "ground_truth_reference_urls": [f"https://ibjjf.com/events/{video_id}/results"],
        "ground_truth": {
            "points_a": points_a,
            "points_b": points_b,
            "adv_a": adv_a,
            "adv_b": adv_b,
            "pen_a": pen_a,
            "pen_b": pen_b,
            "winner": "A",
            "method": method,
            "timeline_events": timeline_events
            if timeline_events is not None
            else [
                {
                    "match_elapsed_sec": 45.0,
                    "video_sec": 55.0,
                    "match_clock_str": "4:15",
                    "side": "A",
                    "point_delta": 2,
                    "adv_delta": 1,
                    "pen_delta": 0,
                },
                {
                    "match_elapsed_sec": 120.0,
                    "video_sec": 130.0,
                    "match_clock_str": "3:00",
                    "side": "A",
                    "point_delta": 3,
                    "adv_delta": 0,
                    "pen_delta": 0,
                },
                {
                    "match_elapsed_sec": 200.0,
                    "video_sec": 210.0,
                    "match_clock_str": "1:40",
                    "side": "B",
                    "point_delta": 2,
                    "adv_delta": 0,
                    "pen_delta": 1,
                },
            ],
        },
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _write_feature_npz(
    path: Path,
    ref_tid: list[int],
    *,
    raise_times: list[float] | None = None,
    native_fps: float = 30.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(ref_tid)
    t_arr = np.arange(n, dtype=np.float64) * 1.0
    if raise_times:
        # Place raise timestamps directly in t_arr at the end so r_frame indices match exact times.
        extra = np.asarray(raise_times, dtype=np.float64)
        base_len = n
        t_full = np.concatenate([t_arr, extra])
        ref_full = np.concatenate([np.asarray(ref_tid, dtype=np.int32), np.ones(len(extra), dtype=np.int32)])
        r_frame = np.arange(base_len, base_len + len(extra), dtype=np.int32)
        r_ps = np.zeros((len(extra), 5), dtype=np.float32)
        r_ps[:, 1] = 0.9
    else:
        t_full = t_arr
        ref_full = np.asarray(ref_tid, dtype=np.int32)
        r_frame = np.asarray([], dtype=np.int32)
        r_ps = np.zeros((0, 5), dtype=np.float32)
    meta_bytes = np.frombuffer(
        json.dumps({"native_fps": native_fps, "fps": 6.0, "n_frames": int(ref_full.shape[0])}).encode("utf-8"),
        dtype=np.uint8,
    )
    np.savez(path, ref_tid=ref_full, t=t_full, r_frame=r_frame, r_ps=r_ps, meta_json=meta_bytes)


def test_schema_completeness_metadata_and_placeholder_invariants() -> None:
    raw = _sample_raw_match(
        "m_gold_1",
        "vid_1",
        event_name="Submission Arts Atlantic: Halifax July 5 2025",
        points_a=10,
        points_b=6,
        ocr_audit_bucket="B_operator_batch_dump",
    )
    row = pin_mod.compile_match_row(
        raw,
        legacy_split="calibration_v24",
        split="train_cal",
        audit_rec=None,
        refined_events=None,
        feat_rec={
            "features_calculated": True,
            "feature_pipeline": "a518b42_scaleaug_6fps",
            "feature_cache_uri": "gs://bucket/m_gold_1/features.npz",
            "has_ref": True,
            "ref_visible_pct": 80.0,
            "ref_switches": 3,
            "fps": 30.0,
            "frame_count": 1800,
            "raise_peaks": [42.0, 117.5, 198.0],
        },
        hud_family_map={"ibjjf_hud": "ibjjf_hud"},
        ref_urls_fallback=[],
    )
    assert set(row.keys()) == set(pin_mod.PIN_COLUMNS)
    assert row["pin_version"] == "Dec10_Data_Pin"
    assert row["youtube_start_url"] == "https://www.youtube.com/watch?v=vid_1&t=10s"
    assert row["venue_city_country"] == "Halifax, Canada"
    assert row["stream_publish_date"] == "2025-07-05"
    assert row["fps"] == 30.0
    assert row["frame_count"] == 1800
    assert row["match_clock_duration_sec"] == 300.0
    assert row["time_of_finish_sec"] == 300.0
    assert row["mean_ref_to_hud_lag_sec"] == pytest.approx(2.5, abs=0.01)
    assert row["scoring_moments"][0]["ref_to_hud_lag_sec"] == 3.0
    assert row["is_blowout_15plus"] is True
    assert row["has_operator_batch_dump"] is True
    assert row["is_ref_offscreen_heavy"] is True
    assert row["decided_by_adv_pen_tiebreak"] is False
    assert row["state_changes_status"] == "not_labeled_v1"
    assert row["n_state_changes"] is None
    assert row["state_changes"] is None
    pin_mod.validate_pin_rows([row])

    # Tie-break detection (tied points, non-submission, different advantages).
    raw_tb = _sample_raw_match("m_tb", "vid_tb", points_a=2, points_b=2, adv_a=2, adv_b=1, method="advantages")
    row_tb = pin_mod.compile_match_row(
        raw_tb,
        legacy_split="train_v1",
        split="train_cal",
        audit_rec=None,
        refined_events=None,
        feat_rec=None,
        hud_family_map={},
        ref_urls_fallback=[],
    )
    assert row_tb["decided_by_adv_pen_tiebreak"] is True
    assert row_tb["is_blowout_15plus"] is False
    assert row_tb["is_ref_offscreen_heavy"] is None

    bad_missing = dict(row)
    bad_missing.pop("venue_city_country")
    with pytest.raises(pin_mod.PinValidationError, match="missing columns"):
        pin_mod.validate_pin_rows([bad_missing])

    bad_state = dict(row, state_changes_status="unknown_v9")
    with pytest.raises(pin_mod.PinValidationError, match="state_changes_status"):
        pin_mod.validate_pin_rows([bad_state])

    bad_state_n = dict(row, n_state_changes=3)
    with pytest.raises(pin_mod.PinValidationError, match="state_changes placeholders"):
        pin_mod.validate_pin_rows([bad_state_n])


def test_strict_disjointness_and_zero_leakage_heldout_provenance() -> None:
    r_train = pin_mod.compile_match_row(
        _sample_raw_match("m_train_1", "vid_shared"),
        legacy_split="train_v1",
        split="train_cal",
        audit_rec=None,
        refined_events=None,
        feat_rec=None,
        hud_family_map={},
        ref_urls_fallback=[],
    )
    r_held_same_vid = pin_mod.compile_match_row(
        _sample_raw_match("m_held_1", "vid_shared"),
        legacy_split="heldout_v22",
        split="heldout",
        audit_rec=None,
        refined_events=None,
        feat_rec=None,
        hud_family_map={},
        ref_urls_fallback=[],
    )
    with pytest.raises(pin_mod.PinValidationError, match="video_id overlap"):
        pin_mod.validate_pin_rows([r_train, r_held_same_vid])

    leaked_cal = pin_mod.compile_match_row(
        _sample_raw_match("m_cal_leak", "vid_cal_1"),
        legacy_split="calibration_v24",
        split="heldout",
        audit_rec=None,
        refined_events=None,
        feat_rec=None,
        hud_family_map={},
        ref_urls_fallback=[],
    )
    with pytest.raises(pin_mod.PinValidationError, match="Zero-leakage violation"):
        pin_mod.validate_pin_rows([leaked_cal])

    dup_mid = pin_mod.compile_match_row(
        _sample_raw_match("m_train_1", "vid_other"),
        legacy_split="heldout_v22",
        split="heldout",
        audit_rec=None,
        refined_events=None,
        feat_rec=None,
        hud_family_map={},
        ref_urls_fallback=[],
    )
    with pytest.raises(pin_mod.PinValidationError, match="Duplicate match_id"):
        pin_mod.validate_pin_rows([r_train, dup_mid])


def test_kids_included_in_gold_with_clean_age_group_tagging() -> None:
    # Orange County adult blue belt must NOT be flagged as kids.
    oc_adult = _sample_raw_match(
        "m_oc",
        "v_oc",
        event_name="Orange County Fall IO 2026",
        belt="blue",
        age_division="adult",
        division="adult blue gi",
    )
    assert pin_mod.classify_age_group(oc_adult) == ("adult_master", False)

    # French kids division catches kids even if segmented age_division=='juvenile',
    # while preserving Juvenile 16-17 and MEIOPESADO adult divisions.
    raw_no_div = _sample_raw_match("m_fr_kid", "v_fr", belt="white", age_division=None, division=None)
    assert pin_mod.classify_age_group(
        raw_no_div,
        segmented_rec={"division": "ENFANTS (GARÇONS) GI / GRISE / PEE-WEE / -30 KG", "age_division": "juvenile"},
    ) == ("kids", False)
    assert pin_mod.classify_age_group(
        raw_no_div,
        segmented_rec={"division": "ADULTO / MASCULINO / BRANCA / MEIOPESADO", "age_division": "adult"},
    ) == ("adult_master", False)
    assert pin_mod.classify_age_group(
        raw_no_div,
        segmented_rec={"division": "JUVENILE GIRLS GI / 16 E 17 ANOS / BRANCA / -57 KG", "age_division": "juvenile"},
    ) == ("adult_master", True)

    # Clean HD single-cam OCR-verified Kids match IS included in gold pin with age_group='kids'!
    kids_event = _sample_raw_match(
        "m_ke",
        "v_ke",
        event_name="European Kids No-Gi 2026",
        belt="white",
        age_division=None,
        hd_height=1080,
    )
    row_kids = pin_mod.compile_match_row(
        kids_event,
        legacy_split="calibration_v24",
        split="train_cal",
        audit_rec=None,
        refined_events=None,
        feat_rec=None,
        hud_family_map={},
        ref_urls_fallback=[],
    )
    assert row_kids["age_group"] == "kids"
    assert row_kids["included_in_gold_pin"] is True
    assert row_kids["exclude_reason"] is None
    pin_mod.validate_pin_rows([row_kids])

    # Pending HD row uses 'pending_hd' token (not 'sub_720p_native'), even if legacy audit has 480p.
    raw_pending = _sample_raw_match("m_pend", "v_pend", hd_height=None)
    raw_pending["hd_backfill_pending"] = True
    row_pend = pin_mod.compile_match_row(
        raw_pending,
        legacy_split="heldout_v22",
        split="heldout",
        audit_rec={"hd_height": 480},
        refined_events=None,
        feat_rec=None,
        hud_family_map={},
        ref_urls_fallback=[],
    )
    assert row_pend["resolution_height"] is None
    assert row_pend["resolution_tier"] == "pending_hd"
    assert row_pend["included_in_gold_pin"] is False
    assert row_pend["exclude_reason"] == "pending_hd"

    # 480p native, multi-cam, and ocr-defect rows are still rejected from gold pin.
    row_480 = pin_mod.compile_match_row(
        _sample_raw_match("m_480", "v_480", hd_height=480, exclude_reason="sub_720p_native"),
        legacy_split="heldout_v22",
        split="train_cal",
        audit_rec=None,
        refined_events=None,
        feat_rec=None,
        hud_family_map={},
        ref_urls_fallback=[],
    )
    row_mc = pin_mod.compile_match_row(
        _sample_raw_match("m_mc", "v_mc", single_fixed_camera=False, ocr_flags={"multi_cam": True}),
        legacy_split="calibration_v24",
        split="train_cal",
        audit_rec=None,
        refined_events=None,
        feat_rec=None,
        hud_family_map={},
        ref_urls_fallback=[],
    )
    row_def = pin_mod.compile_match_row(
        _sample_raw_match(
            "m_def",
            "v_def",
            ocr_verified_clean=False,
            ocr_audit_bucket="A_ocr_corrupted_gt",
        ),
        legacy_split="calibration_v24",
        split="train_cal",
        audit_rec=None,
        refined_events=None,
        feat_rec=None,
        hud_family_map={},
        ref_urls_fallback=[],
    )
    assert not row_480["included_in_gold_pin"]
    assert not row_mc["included_in_gold_pin"]
    assert not row_def["included_in_gold_pin"]
    with pytest.raises(pin_mod.PinValidationError, match="resolution_height"):
        pin_mod.validate_pin_rows([dict(row_480, included_in_gold_pin=True)])
    with pytest.raises(pin_mod.PinValidationError, match="single_fixed_camera"):
        pin_mod.validate_pin_rows([dict(row_mc, included_in_gold_pin=True)])
    with pytest.raises(pin_mod.PinValidationError, match="ocr_verified_clean"):
        pin_mod.validate_pin_rows([dict(row_def, included_in_gold_pin=True)])


def test_deterministic_80_20_rebalancing_includes_age_group_5th_dimension() -> None:
    families = ("cbjj_hud", "ibjjf_hud", "smoothcomp_pbjjf", "smoothcomp_sauevents")
    rows: list[dict[str, Any]] = []

    for fi, fam in enumerate(families):
        for s_idx, legacy in enumerate(("train_v1", "calibration_v24")):
            vid = f"fixed_{fam}_{s_idx}"
            for b in range(8):
                is_kid = b % 4 == 0
                raw = _sample_raw_match(
                    f"{legacy}_{fam}_{b}",
                    vid,
                    hud_template=fam,
                    hd_height=1080 if (b + fi) % 3 != 0 else 720,
                    belt="yellow" if is_kid else "black",
                    age_division="kids" if is_kid else "adult",
                    points_a=(b * 3) % 16,
                    points_b=b % 3,
                    method="submission" if b % 2 == 0 else "points",
                )
                rows.append(
                    pin_mod.compile_match_row(
                        raw,
                        legacy_split=legacy,
                        split="train_cal",
                        audit_rec=None,
                        refined_events=None,
                        feat_rec=None,
                        hud_family_map={},
                        ref_urls_fallback=[],
                    )
                )

    for fi, fam in enumerate(families):
        for k, n_bouts in enumerate((5, 4)):
            vid = f"h22_{fam}_{k}"
            for b in range(n_bouts):
                is_kid = b == 0
                raw = _sample_raw_match(
                    f"h22_{fam}_{k}_{b}",
                    vid,
                    hud_template=fam,
                    hd_height=1080 if (b + fi) % 3 != 0 else 720,
                    belt="yellow" if is_kid else "black",
                    age_division="kids" if is_kid else "adult",
                    points_a=(b * 3) % 16,
                    points_b=b % 3,
                    method="submission" if b % 2 == 0 else "points",
                )
                rows.append(
                    pin_mod.compile_match_row(
                        raw,
                        legacy_split="heldout_v22",
                        split="train_cal",
                        audit_rec=None,
                        refined_events=None,
                        feat_rec=None,
                        hud_family_map={},
                        ref_urls_fallback=[],
                    )
                )

    chosen_1, rep_1 = pin_mod.select_stratified_heldout_streams(rows)
    chosen_2, rep_2 = pin_mod.select_stratified_heldout_streams(rows)
    assert chosen_1 == chosen_2
    assert rep_1 == rep_2
    assert rep_1["basis"] == "gold_only"
    assert rep_1["within_target_band"] is True
    assert 18.0 <= rep_1["heldout_share_pct"] <= 22.0
    assert rep_1["heldout_streams_all_legacy_heldout_v22"] is True
    assert rep_1["dimensions"]["age_group"]["active"] is True
    assert set(rep_1["dimensions"].keys()) == {
        "hud_family",
        "scoring_point_bucket",
        "resolution_tier",
        "finish_type",
        "age_group",
    }

    for r in rows:
        r["split"] = "heldout" if (r["legacy_split"] == "heldout_v22" and r["video_id"] in chosen_1) else "train_cal"
    invariants = pin_mod.validate_pin_rows(rows)
    assert invariants["video_id_split_overlap"] == 0
    assert invariants["heldout_non_v22_leakage_rows"] == 0


def test_moment_counting_timeline_fallback_and_refined_events() -> None:
    raw = _sample_raw_match("m_mom_1", "v_mom_1")
    row_tl = pin_mod.compile_match_row(
        raw,
        legacy_split="heldout_v22",
        split="heldout",
        audit_rec=None,
        refined_events=None,
        feat_rec=None,
        hud_family_map={},
        ref_urls_fallback=[],
    )
    assert row_tl["n_point_changes"] == 3
    assert row_tl["n_adv_changes"] == 1
    assert row_tl["n_pen_changes"] == 1
    assert row_tl["n_scoring_moments_total"] == 5
    assert row_tl["n_refined_events"] == 0

    refined = [
        {"hud_t": 44.5, "hud_t_coarse": 45.0, "side": "A", "kind": "points", "value": 2, "refined": True},
        {"hud_t": 45.0, "hud_t_coarse": 45.0, "side": "A", "kind": "advantage", "value": 1, "refined": False},
        {"hud_t": 119.25, "hud_t_coarse": 120.0, "side": "A", "kind": "points", "value": 3, "refined": True},
        {"hud_t": 200.0, "hud_t_coarse": 200.0, "side": "B", "kind": "penalty", "value": 1, "refined": False},
    ]
    row_ref = pin_mod.compile_match_row(
        raw,
        legacy_split="calibration_v24",
        split="train_cal",
        audit_rec=None,
        refined_events=refined,
        feat_rec=None,
        hud_family_map={},
        ref_urls_fallback=[],
    )
    assert row_ref["n_point_changes"] == 2
    assert row_ref["n_adv_changes"] == 1
    assert row_ref["n_pen_changes"] == 1
    assert row_ref["n_scoring_moments_total"] == 4
    assert row_ref["n_refined_events"] == 2


def test_compile_pin_real_parquet_state_enrichment_and_hand_labels_roundtrip(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb"
    fc_dir = tmp_path / "feature_cache"
    out_dir = tmp_path / "pin_out"
    cloud_labels = tmp_path / "cloud_consensus.jsonl"
    state_enrich = tmp_path / "cv_decision1_states.jsonl"

    _write_jsonl(
        kb_dir / "train_v1" / "dataset_train_v1_verified.jsonl",
        [
            _sample_raw_match("trn_1", "vid_t1", split="train", hud_template="ibjjf_hud", hd_height=1080),
            _sample_raw_match(
                "trn_2",
                "vid_t2",
                split="train",
                hud_template="cbjj_hud",
                hd_height=720,
                age_division="juvenile",
                belt="blue",
            ),
        ],
    )
    _write_jsonl(
        kb_dir / "train_v1" / "event_labels_train_v1.jsonl",
        [
            {
                "match_id": "trn_1",
                "hud_t": 44.75,
                "hud_t_coarse": 45.0,
                "side": "A",
                "kind": "points",
                "value": 2,
                "refined": True,
            },
        ],
    )
    _write_jsonl(
        kb_dir / "snapshots" / "v2.4" / "dataset_hd_cal_verified.jsonl",
        [
            _sample_raw_match(
                "cal_1",
                "vid_c1",
                hud_template="smoothcomp_pbjjf",
                event_name="PBJJF Baltimore Winter International Open 2026",
                hd_height=720,
                url_verification_source="smoothcomp_bracket_verified",
                url_winner_agrees=True,
                url_score_agrees=True,
                official_score_text="5-2",
            ),
            _sample_raw_match(
                "cal_kids",
                "vid_c2",
                hud_template="ibjjf_hud",
                event_name="European Kids No-Gi 2026",
                belt="white",
                age_division=None,
                hd_height=1080,
            ),
        ],
    )
    _write_jsonl(
        kb_dir / "snapshots" / "v2.4" / "dataset_hd_heldout.jsonl",
        [
            _sample_raw_match(
                "hld_gold_1",
                "vid_h1",
                split="heldout",
                hud_template="smoothcomp_sauevents",
                event_name="Lutando Series - Vaughan Toronto 2026",
                hd_height=1080,
            ),
            _sample_raw_match(
                "hld_480",
                "vid_h2",
                split="heldout",
                hud_template="cbjj_hud",
                hd_height=480,
                exclude_reason="sub_720p_native",
            ),
        ],
    )
    _write_jsonl(kb_dir / "train_v1" / "dataset_matside_1075.jsonl", [{"match_id": "ms_1"}, {"match_id": "ms_2"}])
    _write_jsonl(
        kb_dir / "factory_staging" / "segmented_labeled_bouts.jsonl",
        [
            {
                "match_id": "cal_1",
                "division": "ADULT / MALE / WHITE / FEATHER",
                "age_division": "adult",
                "belt": "white",
            },
        ],
    )
    sc_url_map = tmp_path / "dec10_smoothcomp_url_map.json"
    sc_url_map.write_text(
        json.dumps(
            {
                "by_video_id": {
                    "vid_c1": {
                        "results_url": "https://events.example.com/en/event/999/results",
                        "matchlist_url": "https://events.example.com/en/event/999/schedule/matchlist",
                    }
                },
                "events": {},
            }
        ),
        encoding="utf-8",
    )
    _write_jsonl(
        state_enrich,
        [
            {
                "match_id": "cal_1",
                "state_changes_status": "cv_decision1_v1",
                "state_changes": [{"t_sec": 12.0, "state": "guard_pull"}, {"t_sec": 45.0, "state": "pass"}],
                "athlete_a_gi_color": "white",
                "athlete_b_gi_color": "blue",
                "starting_side_lr": "A_left_B_right",
                "camera_angle_bucket": "elevated_corner",
                "masked_video_sha256": "deadbeef1234",
            }
        ],
    )

    _write_jsonl(
        kb_dir / "hand_burst_labels_v1.jsonl",
        [
            {
                "sample_id": "HB-1",
                "burst_id": "cal_1@0@left@10.00",
                "match_id": "cal_1",
                "venue": "vid_c1",
                "arm": "left",
                "win_type": "pos",
                "hud_value": 2,
                "rel_t_mean": 0.5,
                "t0": 10.0,
                "t1": 11.5,
                "n_frames": 8,
                "label": "two",
                "hand": "armband",
                "frames": ["cal_1/f0.jpg"],
                "labeled_at": "2026-12-07T07:00:00",
            },
            {
                "sample_id": "HB-ext",
                "burst_id": "ext_99@0@right@5.00",
                "match_id": "ext_99",
                "venue": "ext",
                "arm": "right",
                "win_type": "scan",
                "hud_value": 0,
                "rel_t_mean": None,
                "t0": 5.0,
                "t1": 6.0,
                "n_frames": 4,
                "label": "procedural",
                "frames": [],
                "labeled_at": "2026-12-07T08:00:00",
            },
        ],
    )
    _write_jsonl(
        cloud_labels,
        [
            {
                "sample_id": "HB-cloud-1",
                "burst_id": "cal_1@1@right@40.00",
                "match_id": "cal_1",
                "venue": "vid_c1",
                "arm": "right",
                "win_type": "pos",
                "hud_value": 3,
                "rel_t_mean": 0.8,
                "t0": 40.0,
                "t1": 41.0,
                "n_frames": 6,
                "label": "three",
                "hand": "no_armband",
                "annotators": ["alice@example.com", "bob@example.com"],
                "consensus_source": "unanimous",
                "frames": ["cal_1/f1.jpg"],
                "labeled_at": "2026-12-10T10:00:00Z",
            }
        ],
    )

    # trn_1 has 1 moment at 44.75s -> raise at 42.0s gives lag = 2.75s!
    _write_feature_npz(
        fc_dir / "fx2-train-v1-a518b42-scaleaug-6fps" / "hudmask_v2" / "trn_1" / "features.npz",
        [-1, 5, 5, 8],
        raise_times=[42.0],
    )
    _write_feature_npz(
        fc_dir / "fx2-cal-a518b42-scaleaug-6fps" / "hudmask_v2" / "cal_1" / "features.npz",
        [1, 1, 2, 2, 1],
        raise_times=[43.0, 118.0],
    )

    manifest = pin_mod.compile_pin(
        kb_dir=kb_dir,
        feature_cache_dir=fc_dir,
        out_dir=out_dir,
        cloud_labels_path=cloud_labels,
        smoothcomp_url_map_path=sc_url_map,
        state_enrichment_path=state_enrich,
    )

    assert manifest["parquet_status"] == "written_pyarrow"
    assert manifest["counts"]["total"]["total_rows"] == 6
    # Clean HD Kids (cal_kids) is NOW included in gold => 5 gold rows (4 adult + 1 kids)!
    assert manifest["counts"]["total"]["gold_rows"] == 5
    assert manifest["counts"]["total"]["gold_adult_master"] == 4
    assert manifest["counts"]["total"]["gold_kids"] == 1
    assert manifest["counts"]["total"]["excluded_rows"] == 1
    assert manifest["enrichment_sources"]["state_enriched_matches"] == 1

    expected_artifacts = {
        "matches.jsonl",
        "matches.csv",
        "matches.parquet",
        "matches_gold.jsonl",
        "matches_gold.csv",
        "matches_gold.parquet",
        "hand_burst_labels.jsonl",
        "hand_burst_labels.csv",
        "hand_burst_labels.parquet",
        "SUMMARY.md",
    }
    disk_manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert set(disk_manifest["artifacts"].keys()) == expected_artifacts
    for fname, meta in disk_manifest["artifacts"].items():
        fpath = out_dir / fname
        assert fpath.is_file()
        assert meta["bytes"] == fpath.stat().st_size
        assert meta["sha256"] == pin_mod.sha256_file(fpath)

    tbl_all = pq.read_table(str(out_dir / "matches.parquet"))
    tbl_gold = pq.read_table(str(out_dir / "matches_gold.parquet"))
    tbl_hand = pq.read_table(str(out_dir / "hand_burst_labels.parquet"))

    assert tbl_all.num_rows == 6
    assert tbl_all.column_names == list(pin_mod.PIN_COLUMNS)
    assert tbl_gold.num_rows == 5
    assert tbl_gold.column_names == list(pin_mod.PIN_COLUMNS)
    assert tbl_hand.num_rows == 3
    assert tbl_hand.column_names == list(pin_mod.HAND_LABEL_COLUMNS)

    gold_by_mid = {r["match_id"]: r for r in tbl_gold.to_pylist()}
    assert set(gold_by_mid.keys()) == {"trn_1", "trn_2", "cal_1", "cal_kids", "hld_gold_1"}
    assert "hld_480" not in gold_by_mid
    assert gold_by_mid["cal_kids"]["age_group"] == "kids"
    assert gold_by_mid["cal_1"]["venue_city_country"] == "Baltimore, USA"
    assert gold_by_mid["cal_1"]["state_changes_status"] == "cv_decision1_v1"
    assert gold_by_mid["cal_1"]["n_state_changes"] == 2
    assert len(json.loads(gold_by_mid["cal_1"]["state_changes"])) == 2
    assert gold_by_mid["cal_1"]["athlete_a_gi_color"] == "white"
    assert gold_by_mid["cal_1"]["athlete_b_gi_color"] == "blue"
    assert gold_by_mid["cal_1"]["starting_side_lr"] == "A_left_B_right"
    assert gold_by_mid["cal_1"]["camera_angle_bucket"] == "elevated_corner"
    assert gold_by_mid["cal_1"]["masked_video_sha256"] == "deadbeef1234"
    assert gold_by_mid["trn_1"]["state_changes_status"] == "not_labeled_v1"
    assert gold_by_mid["trn_1"]["state_changes"] is None
    assert gold_by_mid["trn_1"]["mean_ref_to_hud_lag_sec"] == 2.75
    assert gold_by_mid["trn_1"]["fps"] == 30.0
    assert gold_by_mid["hld_gold_1"]["venue_city_country"] == "Vaughan, Canada"

    cal1_urls = json.loads(gold_by_mid["cal_1"]["reference_urls"])
    assert "https://events.example.com/en/event/999/results" in cal1_urls
    assert "https://events.example.com/en/event/999/schedule/matchlist" in cal1_urls

    with (out_dir / "matches_gold.csv").open("r", encoding="utf-8", newline="") as fh:
        gold_csv_rows = list(csv.DictReader(fh))
    assert len(gold_csv_rows) == 5

    summary_text = (out_dir / "SUMMARY.md").read_text(encoding="utf-8")
    assert "\u2014" not in summary_text
    assert "\u2013" not in summary_text
    assert "Distribution Overlap & Balance Check" in summary_text
    assert "Metadata Coverage & Hard-Case Slice Tags" in summary_text


def test_heldout_upgrader_cookie_safety_and_sub720p_manifest_row(tmp_path: Path) -> None:
    master = tmp_path / "youtube_cookies_master.txt"
    master.write_text("# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tk\tv\n", encoding="utf-8")
    os.chmod(master, 0o400)

    worker_copy = tmp_path / "worker" / "cookies.txt"
    hd_mod.copy_cookies_writable(master, worker_copy)
    assert (master.stat().st_mode & 0o777) == 0o400
    assert (worker_copy.stat().st_mode & 0o777) == 0o600
    assert worker_copy.read_text(encoding="utf-8") == master.read_text(encoding="utf-8")

    orig = _sample_raw_match("hld_a", "vid_h", split="heldout", hd_height=None)
    orig["hd_backfill_pending"] = True
    orig["gcs_masked_uri"] = "gs://rollmetrics-ibjjf-vault/factory_clips/hld_a/masked.mp4"

    sub_row = hd_mod._build_manifest_row(
        orig,
        {"status": "sub_720p_native", "hd_height": 480},
    )
    assert sub_row["hd_available"] is False
    assert sub_row["hd_height"] == 480
    assert sub_row["hd_backfill_pending"] is False
    assert sub_row["exclude_reason"] == "sub_720p_native"
    assert sub_row["gcs_masked_uri"] == orig["gcs_masked_uri"]

    up_row = hd_mod._build_manifest_row(
        orig,
        {
            "status": "uploaded",
            "hd_height": 1080,
            "gcs_masked_uri": "gs://rollmetrics-ibjjf-vault/factory_clips_hd/hld_a/masked_v2.mp4",
            "gcs_hud_card_uri": "gs://rollmetrics-ibjjf-vault/factory_clips_hd/hld_a/hud_card.jpg",
            "frames_checked": 12,
        },
    )
    assert up_row["hd_available"] is True
    assert up_row["hd_height"] == 1080
    assert up_row["hd_backfill_pending"] is False
    assert up_row["mask_version"] == "v2"
    assert up_row["gcs_masked_uri_480p"] == orig["gcs_masked_uri"]
    assert up_row["gcs_masked_uri"].endswith("/masked_v2.mp4")
    assert up_row["verify_frames_checked"] == 12


def test_compile_match_row_smoothcomp_validated_csv_hydration() -> None:
    raw = _sample_raw_match("sc_1", "vid_sc1", split="calibration", hud_template="smoothcomp_pbjjf")
    raw["ground_truth"]["method"] = "advantages"
    raw["ground_truth"]["winner"] = "A"

    row = pin_mod.compile_match_row(
        raw,
        legacy_split="calibration_v24",
        audit_rec={"bucket": "CLEAN_ocr_verified"},
        refined_events=None,
        feat_rec=None,
        hud_family_map={"smoothcomp_pbjjf": "smoothcomp_pbjjf"},
        ref_urls_fallback=[],
        smoothcomp_val_rec={
            "match_id": "sc_1",
            "sc_status": "verified",
            "sc_winner": "A",
            "sc_method": "points",
            "sc_match_url": "https://events.example.com/en/event/1/bracket/42",
            "sc_notes": "matched_by=name; validation=verified",
            "sc_points_a": "",
            "sc_points_b": "",
        },
    )
    assert set(row.keys()) == set(pin_mod.PIN_COLUMNS)
    assert row["confirmed_online_source"] == "smoothcomp_matchlist_verified"
    assert row["confirmed_online_winner"] is True
    assert row["confirmed_smoothcomp_score"] is False
    assert row["online_official_winner_side"] == "A"
    assert row["online_official_method"] == "points"
    assert row["online_method_agrees"] is True
    assert row["online_bracket_url"] == "https://events.example.com/en/event/1/bracket/42"
    assert "https://events.example.com/en/event/1/bracket/42" in row["reference_urls"]

    flipped = pin_mod.compile_match_row(
        raw,
        legacy_split="calibration_v24",
        audit_rec={"bucket": "CLEAN_ocr_verified"},
        refined_events=None,
        feat_rec=None,
        hud_family_map={"smoothcomp_pbjjf": "smoothcomp_pbjjf"},
        ref_urls_fallback=[],
        smoothcomp_val_rec={
            "match_id": "sc_1",
            "sc_status": "verified",
            "sc_winner": "B",
            "sc_method": "submission",
            "sc_match_url": "https://events.example.com/en/event/1/bracket/42",
            "sc_notes": "matched_by=name; validation=mismatch",
        },
    )
    assert flipped["confirmed_online_winner"] is False
    assert flipped["online_official_winner_side"] == "B"
    assert flipped["online_method_agrees"] is False
