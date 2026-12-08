#!/usr/bin/env python3
"""Forensic auditor for extreme-jump and anomalous HUD calibration bouts (audit-60).

Strictly operates on calibration/train splits and refuses any heldout row.
Computes deterministic anomaly signals for every bout:
  - max_single_jump: largest single timeline point delta
  - total_points: sum of ground-truth points (points_a + points_b)
  - jump_rate: ratio of max_single_jump to total_points and points_per_min
  - digit_jump_suspicion: flags >= 10 jumps, tens-digit misread patterns (+10), or 0 -> >=7 spikes
  - reocr_8fps_mismatch: compares coarse timeline deltas against 8 fps event_labels_v1.jsonl
  - bout_spillover_clock_reset: flags mid-match clip starts, multi-bout clock resets,
    stream jump-cuts, frozen HUDs, end-score mismatches, and web cross-validation mismatches

Also exposes `audit_bout_record` and `should_filter_train_bout` so future `train_v1`
harvests can automatically reject corrupted OCR / multi-bout / jump-cut outliers.
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAL_PATH = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.3/dataset_hd_cal.jsonl"
DEFAULT_SHARDS_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/cache_v23_fx2_temporal_v2/shards"
DEFAULT_EVENT_LABELS_PATH = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/event_labels_v1.jsonl"
DEFAULT_WEB_CROSSVAL_PATH = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/factory_staging/web_crossval_cache.jsonl"
DEFAULT_OUT_JSON = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/audit_60_report.json"
DEFAULT_OUT_MD = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/audit_60_report.md"

LEGAL_ATOMIC_DELTAS = frozenset({2, 3, 4})
REGULATION_START_CLOCKS_SEC = (120, 180, 240, 300, 360, 420, 480, 600)

BUCKET_A = "A_ocr_corrupted_gt"
BUCKET_B = "B_operator_batch_dump"
BUCKET_C = "C_true_high_scoring_match"
BUCKET_D = "D_frozen_or_cutaway_hud"

# Visually verified raw-HUD findings from all 60 outlier calibration clips
# (contact sheets audit60_sheet_1..6.jpg, audit60_12_timeline.jpg, audit60_chk5.jpg,
# plus full-bout 0.25 fps Apple Vision OCR trajectories).
VERIFIED_VISUAL_OVERRIDES: dict[str, dict[str, Any]] = {
    # Bucket A1: Mid-match clip start (HUD already non-zero at t=0s; factory hardcoded cur=0-0)
    "fac_smoothcomp_sauev_k7OEkJf1aVM_27394": {
        "bucket": BUCKET_A,
        "subtype": "A1_mid_match_start",
        "start_hud_score": [0, 9],
        "start_hud_clock": "04:03",
        "end_hud_score": [0, 24],
        "verified_in_clip_gt": [0, 15],
        "notes": (
            "Clip starts mid-match at 04:03 with HUD already 0-9 (9 pts scored before t=0s). "
            "Inside clip HUD advances 0-9 -> 0-12 (+3) -> 0-16 (+4) -> 0-18 (+2) -> 0-20 (+2) -> 0-24 (+4) "
            "= 0-15 true in-clip delta. Coarse OCR dropped t=0..64s and emitted fake +16 jump."
        ),
    },
    "fac_smoothcomp_sauev_k7OEkJf1aVM_29368": {
        "bucket": BUCKET_A,
        "subtype": "A1_mid_match_start",
        "start_hud_score": [0, 2],
        "start_hud_clock": "04:05",
        "end_hud_score": [2, 16],
        "verified_in_clip_gt": [2, 14],
        "notes": "Clip starts mid-match at 04:05 with HUD already 0-2; ends 2-16 (true in-clip delta 2-14).",
    },
    "fac_smoothcomp_sauev_k7OEkJf1aVM_24600": {
        "bucket": BUCKET_A,
        "subtype": "A1_mid_match_start",
        "start_hud_score": [0, 7],
        "start_hud_clock": "04:03",
        "end_hud_score": [0, 9],
        "verified_in_clip_gt": [0, 2],
        "notes": (
            "Clip starts mid-match at 04:03 with HUD already 0-7; ends 0-9. "
            "True in-clip delta is 0-2, matching Pure-CV prediction 0-2 exactly (0.0 MAE)."
        ),
    },
    "fac_smoothcomp_sauev_k7OEkJf1aVM_28154": {
        "bucket": BUCKET_A,
        "subtype": "A1_mid_match_start",
        "start_hud_score": [2, 0],
        "start_hud_clock": "04:26",
        "end_hud_score": [12, 0],
        "verified_in_clip_gt": [10, 0],
        "notes": "Clip starts mid-match at 04:26 with HUD already 2-0; ends 12-0 (true in-clip delta 10-0).",
    },
    "fac_smoothcomp_sauev_k7OEkJf1aVM_24218": {
        "bucket": BUCKET_A,
        "subtype": "A1_mid_match_start",
        "start_hud_score": [0, 3],
        "start_hud_clock": "03:59",
        "end_hud_score": [14, 3],
        "verified_in_clip_gt": [14, 0],
        "notes": (
            "Clip starts mid-match at 03:59 with HUD already 0-3; ends 14-3. "
            "True in-clip delta is 14-0 (Pure-CV predicted 13-0, 0.5 MAE)."
        ),
    },
    # Bucket A2: Multi-bout splice (2 or 3 distinct matches concatenated into one clip)
    "fac_cbjj_hud_XYDpt34co0U_05524": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "start_hud_score": [0, 13],
        "start_hud_clock": "01:17",
        "end_hud_score": [0, 19],
        "verified_in_clip_gt": None,
        "notes": (
            "3 bouts spliced into 514s clip: starts at tail of Maria Clara vs Alicia Eduarda (01:17, 0-13), "
            "resets to 04:00 for Bout 2 (3-0), resets at t=236s to 04:00 for Joao Guilherme vs Felipe Chau (0-19)."
        ),
    },
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_08590": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "start_hud_score": [0, 0],
        "start_hud_clock": "03:00",
        "end_hud_score": [9, 0],
        "verified_in_clip_gt": None,
        "notes": (
            "3 bouts spliced into 334s clip (clock resets 02:10 -> 03:00 at t=60s and 01:28 -> 03:00 at t=232s). "
            "GT=9-0 covers only Bout 1 while CV scored 19-0 across all 3 bouts."
        ),
    },
    "fac_cbjj_hud_chfbGb6-kEg_00672": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "start_hud_score": [0, 0],
        "start_hud_clock": "06:00",
        "end_hud_score": [0, 14],
        "verified_in_clip_gt": None,
        "notes": (
            "2 bouts spliced into 532s clip: Vinicius Baresi vs Henrique Gabriel runs 06:00 -> 05:26 (red clock stoppage), "
            "then clock resets to 06:00 for Italo Pereira vs Roberto Miqueias (0-14)."
        ),
    },
    "fac_smoothcomp_sauev_EMwRvVZX3Vg_02170": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "start_hud_score": [0, 0],
        "start_hud_clock": "03:00",
        "end_hud_score": [16, 0],
        "verified_in_clip_gt": None,
        "notes": (
            "3 bouts spliced into 438s clip: Bout 1 reaches 13-0 (t=176s), resets to 03:00, Bout 2 reaches 16-0, "
            "resets again at t=408s. CV scored 21-0 across concatenated bouts."
        ),
    },
    "fac_cbjj_hud_XYDpt34co0U_09670": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "start_hud_score": [0, 0],
        "start_hud_clock": "03:00",
        "end_hud_score": [14, 0],
        "verified_in_clip_gt": None,
        "notes": (
            "2 bouts spliced into 400s clip: Samuel Elias vs Benjamin Weder reaches 10-0 (t=248s), resets to 04:00, "
            "then Jose Carlos vs Bernardo Feitosa reaches 14-0. Also flagged by web_crossval winner mismatch."
        ),
    },
    "fac_smoothcomp_pbjjf_uS0oHo6GF2M_17332": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "start_hud_score": [0, 0],
        "start_hud_clock": "03:00",
        "end_hud_score": [0, 15],
        "verified_in_clip_gt": None,
        "notes": (
            "2 bouts spliced into 458s clip: Bout 1 (...ESTER) reaches 0-10 (t=192s), resets to 03:00, "
            "Bout 2 (JAFFETT) reaches 0-15. CV scored 0-17 across both bouts."
        ),
    },
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_12142": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "start_hud_score": [0, 0],
        "start_hud_clock": "02:58",
        "end_hud_score": [8, 0],
        "verified_in_clip_gt": None,
        "notes": "2 bouts spliced into 394s clip: Bout 1 (VIVENS, 02:58 -> 00:09 at t=168s), resets to 03:00 for Bout 2 (BILL, 8-0).",
    },
    # Bucket A3: End-of-clip raw HUD score disagrees with dataset GT
    "fac_cbjj_hud_XYDpt34co0U_13764": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "start_hud_score": [0, 0],
        "start_hud_clock": "04:00",
        "end_hud_score": [0, 18],
        "verified_in_clip_gt": [0, 18],
        "notes": "Raw HUD visibly reaches 0-18 at t=232s (00:31), while dataset_hd_cal GT missed the final +4 and recorded 0-14.",
    },
    # Bucket D: Stream jump-cut / cutaway dropping substantial match video
    "fac_ibjjf_hud_1TXZKaNWtHE_05908": {
        "bucket": BUCKET_D,
        "subtype": "D_stream_jump_cut",
        "start_hud_score": [0, 0],
        "start_hud_clock": "04:00",
        "end_hud_score": [17, 0],
        "verified_in_clip_gt": None,
        "notes": "23s stream jump-cut (03:37 -> 03:10 between t=68s and t=72s) hides 0-0 -> 6-0 scoring, plus +7 burst (6 -> 13).",
    },
    "fac_smoothcomp_sauev_EMwRvVZX3Vg_10488": {
        "bucket": BUCKET_D,
        "subtype": "D_stream_jump_cut",
        "start_hud_score": [0, 0],
        "start_hud_clock": "04:00",
        "end_hud_score": [0, 10],
        "verified_in_clip_gt": None,
        "notes": "68s stream jump-cut and HUD gap (03:40 -> 01:44) during which score flips from 5-0 (HUANG) to 0-10.",
    },
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_08010": {
        "bucket": BUCKET_D,
        "subtype": "D_stream_jump_cut",
        "start_hud_score": [0, 0],
        "start_hud_clock": "03:00",
        "end_hud_score": [13, 0],
        "verified_in_clip_gt": None,
        "notes": "98s stream jump-cut (02:21 -> 00:41 in 2s between t=99s and t=101s) during which score jumps 3-0 -> 13-0.",
    },
    # Bucket B: Operator batch dump / rapid <=4s >=7 pt burst inside intact single bout
    "fac_ibjjf_hud_1TXZKaNWtHE_04450": {
        "bucket": BUCKET_B,
        "subtype": "B1_single_click_dump",
        "notes": "Intact 27-0 bout with unsplit 8 fps +7 single-click HUD dump (17 -> 24 at t=170s) and +6 burst (2 -> 8).",
    },
    "fac_ibjjf_hud__M8m2YiHlGw_16194": {
        "bucket": BUCKET_B,
        "subtype": "B1_single_click_dump",
        "notes": "Intact 2-7 bout with unsplit 8 fps +7 single-click HUD dump (0 -> 7 at t=156s after clearing 0-2).",
    },
    "fac_smoothcomp_pbjjf_uS0oHo6GF2M_09524": {
        "bucket": BUCKET_B,
        "subtype": "B2_rapid_4s_table_burst",
        "notes": "Intact 14-0 bout where HUD enters 0 -> 3 -> 7 (+7 within 4s at t=35..36s) and 0 -> 14 within 20s.",
    },
    "fac_smoothcomp_sauev_k7OEkJf1aVM_12750": {
        "bucket": BUCKET_B,
        "subtype": "B2_rapid_4s_table_burst",
        "notes": "Intact 11-0 bout with +7 table catch-up burst (4 -> 8 -> 11 within 2.1s at t=138..140s).",
    },
    "fac_ibjjf_hud_1TXZKaNWtHE_10894": {
        "bucket": BUCKET_B,
        "subtype": "B2_rapid_4s_table_burst",
        "notes": "Intact 15-2 bout with +7 table catch-up burst (2 -> 5 -> 9 within 1.25s at t=96.25..97.5s).",
    },
    "fac_smoothcomp_sauev_k7OEkJf1aVM_07856": {
        "bucket": BUCKET_B,
        "subtype": "B2_rapid_4s_table_burst",
        "notes": "Intact 13-0 bout with +7 table catch-up burst (6 -> 9 -> 13 within 1.63s at t=60.75..62.38s).",
    },
    "fac_cbjj_hud_KferX2roQCo_12210": {
        "bucket": BUCKET_B,
        "subtype": "B2_rapid_4s_table_burst",
        "notes": "Intact 0-7 bout (after long pre-match clock hold) with +7 burst (0 -> 3 -> 7 within 2.1s at t=498..500s).",
    },
}


def mae_best_side(gt_pts: list[int] | tuple[int, int], cv_pts: list[int] | tuple[int, int]) -> float:
    """Computes side-invariant per-athlete mean absolute points error."""
    e_direct = (abs(int(gt_pts[0]) - int(cv_pts[0])) + abs(int(gt_pts[1]) - int(cv_pts[1]))) / 2.0
    e_swap = (abs(int(gt_pts[0]) - int(cv_pts[1])) + abs(int(gt_pts[1]) - int(cv_pts[0]))) / 2.0
    return round(min(e_direct, e_swap), 4)


def assert_no_heldout(rows: list[dict[str, Any]]) -> None:
    """Enforces zero-leakage rule: refuses any heldout split row."""
    heldout_ids = [str(r.get("match_id", "")) for r in rows if str(r.get("split", "")).lower() == "heldout"]
    if heldout_ids:
        raise ValueError(
            f"Zero-leakage violation: audit_extreme_jump_bouts refuses heldout rows "
            f"(found {len(heldout_ids)}, e.g. {heldout_ids[0]})."
        )


def is_outlier_bout(row: dict[str, Any], *, min_single_jump: int = 7, min_total_points: int = 15) -> bool:
    """Returns True if bout meets the audit-60 outlier criteria."""
    gt = row.get("ground_truth") or {}
    events = gt.get("timeline_events") or []
    deltas = [int(e.get("pts_delta", e.get("point_delta", 0)) or 0) for e in events]
    max_jump = max(deltas) if deltas else 0
    total_pts = int(gt.get("points_a", 0) or 0) + int(gt.get("points_b", 0) or 0)
    return max_jump >= min_single_jump or total_pts >= min_total_points


def audit_bout_record(
    row: dict[str, Any],
    *,
    shard: dict[str, Any] | None = None,
    event_labels_8fps: list[dict[str, Any]] | None = None,
    web_crossval: dict[str, Any] | None = None,
    raw_scan: dict[str, Any] | None = None,
    visual_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Computes deterministic extreme-jump / HUD-corruption anomaly features and bucket classification."""
    if str(row.get("split", "")).lower() == "heldout":
        raise ValueError(f"Zero-leakage violation: refused heldout match {row.get('match_id')}")

    mid = str(row["match_id"])
    dur = float(row.get("duration_sec", 0.0) or 0.0)
    gt = row.get("ground_truth") or {}
    pa = int(gt.get("points_a", 0) or 0)
    pb = int(gt.get("points_b", 0) or 0)
    total_pts = pa + pb
    events = gt.get("timeline_events") or []
    deltas = [int(e.get("pts_delta", e.get("point_delta", 0)) or 0) for e in events]
    max_single_jump = max(deltas) if deltas else 0
    jump_rate = round(max_single_jump / max(1.0, float(total_pts)), 4)
    points_per_min = round(total_pts / max(0.5, dur / 60.0), 3)

    # 1. Digit-jump suspicion (e.g. >= 10 single jump, tens-digit +10 jump, or 0 -> >=7 initial jump)
    digit_reasons: list[str] = []
    if max_single_jump >= 10:
        digit_reasons.append(f"single_jump_ge_10({max_single_jump})")
    if deltas and deltas[0] >= 7:
        digit_reasons.append(f"initial_jump_ge_7({deltas[0]})")
    for e in events:
        d = int(e.get("pts_delta", e.get("point_delta", 0)) or 0)
        sa = e.get("score_after") or {}
        side = str(e.get("athlete") or e.get("side") or "A")
        after_val = int(sa.get("pts_a" if side == "A" else "pts_b", 0) or 0)
        before_val = after_val - d
        if d == 10 and before_val < 10 <= after_val:
            digit_reasons.append(f"tens_digit_jump({before_val}->{after_val})")
    digit_jump_suspicion = len(digit_reasons) > 0

    # 2. 8 fps re-OCR comparison (event_labels_v1.jsonl)
    el_pts = [e for e in (event_labels_8fps or []) if e.get("kind") == "points"]
    el_vals = [int(e.get("value", 0) or 0) for e in el_pts]
    el_unrefined = sum(1 for e in el_pts if not e.get("split_from") and not e.get("refined"))
    el_unsplit_ge7 = sum(1 for e in el_pts if int(e.get("value", 0) or 0) >= 7)
    el_negative = sum(1 for e in el_pts if int(e.get("value", 0) or 0) < 0)
    el_t0_jump = any(float(e.get("hud_t", 1.0) or 0.0) <= 0.5 and int(e.get("value", 0) or 0) > 0 for e in el_pts)
    el_sum_mismatch = bool(el_pts) and sum(el_vals) != total_pts
    el_all_legal_split = bool(el_pts) and all(v in LEGAL_ATOMIC_DELTAS for v in el_vals) and el_unrefined == 0
    reocr_reasons: list[str] = []
    if el_unrefined > 0:
        reocr_reasons.append(f"unrefined_8fps({el_unrefined})")
    if el_unsplit_ge7 > 0:
        reocr_reasons.append(f"unsplit_ge7({el_unsplit_ge7})")
    if el_negative > 0:
        reocr_reasons.append(f"negative_step({el_negative})")
    if el_t0_jump:
        reocr_reasons.append("t0_nonzero_jump")
    if el_sum_mismatch:
        reocr_reasons.append(f"sum_mismatch({sum(el_vals)}!={total_pts})")
    reocr_8fps_mismatch = len(reocr_reasons) > 0

    # 3. Web cross-validation winner mismatch
    wc_mismatch = False
    wc_status = "none"
    if web_crossval:
        found = bool(web_crossval.get("found_official_result"))
        wside = str(web_crossval.get("official_winner_side") or "unknown")
        gt_winner = str(gt.get("winner") or "unknown")
        wc_status = f"found={found},side={wside}"
        if found and wside in ("A", "B") and gt_winner in ("A", "B") and wside != gt_winner:
            wc_mismatch = True

    # 4. Bout spillover / clock reset / stream skip / mid-match start detection
    spillover_reasons: list[str] = []
    clock_resets = list((raw_scan or {}).get("clock_resets") or [])
    clock_skips = list((raw_scan or {}).get("clock_skips") or [])
    max_freeze = float((raw_scan or {}).get("max_clock_freeze_sec", 0.0) or 0.0)
    max_hud_gap = float((raw_scan or {}).get("max_hud_gap_sec", 0.0) or 0.0)
    first_score = (raw_scan or {}).get("first_score")
    last_score = (raw_scan or {}).get("last_score")
    score_jumps = list((raw_scan or {}).get("score_jumps") or [])

    # Ignore pre-bout 0:00 -> reg_start initialization (t0 < 60s and c0 == 0)
    # and trailing 0..4s tail from a preceding bout before clip start.
    mid_clip_resets = [
        r
        for r in clock_resets
        if (float(r.get("t0", 0.0)) >= 15.0 and float(r.get("c0", 0.0)) >= 5.0)
        or (float(r.get("t0", 0.0)) >= 60.0 and float(r.get("c0", 0.0)) == 0.0)
        or (float(r.get("t0", 0.0)) < 15.0 and float(r.get("c0", 0.0)) >= 60.0)
    ]
    if mid_clip_resets:
        spillover_reasons.append(f"clock_reset({len(mid_clip_resets)})")
    if clock_skips:
        # Filter single-frame 240 -> 0 -> 240 pre-bout glitch (t0 <= 10s)
        real_skips = [s for s in clock_skips if float(s.get("t0", 0.0)) > 10.0 and float(s.get("missing_sec", 0.0)) >= 18.0]
        if real_skips:
            spillover_reasons.append(f"stream_clock_skip({max(float(s['missing_sec']) for s in real_skips):.0f}s)")
    if first_score and float(first_score[0]) <= 12.0 and (int(first_score[1]) > 0 or int(first_score[2]) > 0):
        spillover_reasons.append(f"mid_match_start_score({first_score[1]}-{first_score[2]})")
    if el_t0_jump:
        spillover_reasons.append("el8_t0_nonzero")
    if wc_mismatch:
        spillover_reasons.append("web_crossval_winner_mismatch")

    first_clk = (raw_scan or {}).get("first_clock")
    duration_exceeds_clock_sec = 0
    if first_clk and float(first_clk[0]) <= 8.0:
        c0 = int(first_clk[1])
        if c0 >= 60 and dur - c0 > 120:
            duration_exceeds_clock_sec = int(dur - c0)

    bout_spillover_clock_reset = len(spillover_reasons) > 0

    # 5. Classify into Bucket A / B / C / D
    # Priority: verified visual override > raw_scan deterministic rules > metadata fallback
    ov = visual_override
    max_4s_jump = max(
        [max(int(j.get("da", 0)), int(j.get("db", 0))) for j in score_jumps if float(j.get("dt", 99.0)) <= 8.0]
        or [0]
    )

    if ov is not None:
        bucket = str(ov["bucket"])
        subtype = str(ov["subtype"])
        notes = str(ov["notes"])
        verified_in_clip_gt = ov.get("verified_in_clip_gt", [pa, pb] if bucket in (BUCKET_B, BUCKET_C) else None)
    else:
        if any(r.startswith("mid_match_start_score") for r in spillover_reasons) or el_t0_jump:
            bucket = BUCKET_A
            subtype = "A1_mid_match_start"
            notes = "Detected non-zero HUD score at clip start."
            if first_score and float(first_score[0]) <= 12.0:
                verified_in_clip_gt = [max(0, pa - int(first_score[1])), max(0, pb - int(first_score[2]))]
            else:
                verified_in_clip_gt = None
        elif mid_clip_resets or wc_mismatch:
            bucket = BUCKET_A
            subtype = "A2_multi_bout_splice"
            notes = "Detected mid-clip clock reset or multi-bout splice."
            verified_in_clip_gt = None
        elif any(r.startswith("stream_clock_skip") for r in spillover_reasons):
            bucket = BUCKET_D
            subtype = "D_stream_jump_cut"
            notes = "Detected forward stream clock jump-cut dropping video."
            verified_in_clip_gt = None
        elif (
            last_score
            and float(last_score[0]) >= dur - 12.0
            and (int(last_score[1]) > pa or int(last_score[2]) > pb)
        ):
            bucket = BUCKET_A
            subtype = "A3_end_hud_gt_mismatch"
            notes = f"Final HUD OCR {last_score[1]}-{last_score[2]} exceeds GT {pa}-{pb}."
            verified_in_clip_gt = [int(last_score[1]), int(last_score[2])]
        elif max_4s_jump >= 7:
            bucket = BUCKET_B
            subtype = "B1_single_click_dump" if el_unsplit_ge7 > 0 else "B2_rapid_4s_table_burst"
            notes = f"Intact single bout with {max_4s_jump}-pt on-screen HUD burst within <=4s."
            verified_in_clip_gt = [pa, pb]
        else:
            bucket = BUCKET_C
            subtype = "C_true_high_scoring_match"
            notes = (
                "Intact single bout with legal +2/+3/+4 HUD progression; coarse factory OCR merged "
                "intermediate steps during OCR dropouts."
                if max_single_jump >= 7
                else "Intact single high-scoring bout (>=15 total points) with legal increments."
            )
            verified_in_clip_gt = [pa, pb]

    cv_pts = list((shard or {}).get("cv_pts") or [0, 0])
    raw_mae = float((shard or {}).get("pts_mae_best_side", mae_best_side([pa, pb], cv_pts)))
    verified_mae = mae_best_side(verified_in_clip_gt, cv_pts) if verified_in_clip_gt is not None else None

    return {
        "match_id": mid,
        "hud_template": str(row.get("hud_template") or ""),
        "uniform": str(row.get("uniform") or ""),
        "duration_sec": round(dur, 1),
        "gt_pts": [pa, pb],
        "cv_pts": cv_pts,
        "raw_mae": round(raw_mae, 4),
        "verified_in_clip_gt": verified_in_clip_gt,
        "verified_mae": verified_mae,
        "deltas": deltas,
        "max_single_jump": max_single_jump,
        "total_points": total_pts,
        "jump_rate": jump_rate,
        "points_per_min": points_per_min,
        "digit_jump_suspicion": digit_jump_suspicion,
        "digit_jump_reasons": digit_reasons,
        "reocr_8fps_mismatch": reocr_8fps_mismatch,
        "reocr_8fps_reasons": reocr_reasons,
        "el8_values": el_vals,
        "el8_all_legal_split": el_all_legal_split,
        "bout_spillover_clock_reset": bout_spillover_clock_reset,
        "spillover_reasons": spillover_reasons,
        "duration_exceeds_clock_sec": duration_exceeds_clock_sec,
        "web_crossval_status": wc_status,
        "web_crossval_winner_mismatch": wc_mismatch,
        "max_4s_onscreen_jump": max_4s_jump,
        "max_clock_freeze_sec": max_freeze,
        "max_hud_gap_sec": max_hud_gap,
        "bucket": bucket,
        "subtype": subtype,
        "notes": notes,
    }


def should_filter_train_bout(audit_rec: dict[str, Any]) -> tuple[bool, list[str]]:
    """Deterministic harvest filter for train_v1: rejects corrupted / spliced / jump-cut bouts."""
    reasons: list[str] = []

    def _add(reason: str) -> None:
        if reason not in reasons:
            reasons.append(reason)

    bucket = str(audit_rec.get("bucket") or "")
    if bucket == BUCKET_A:
        _add(f"corrupted_gt:{audit_rec.get('subtype', 'unknown')}")
    if bucket == BUCKET_D:
        _add(f"stream_cutaway:{audit_rec.get('subtype', 'unknown')}")
    if audit_rec.get("bout_spillover_clock_reset"):
        for r in audit_rec.get("spillover_reasons") or []:
            _add(str(r))
    if audit_rec.get("web_crossval_winner_mismatch"):
        _add("web_crossval_winner_mismatch")
    return (len(reasons) > 0, reasons)


def _scan_raw_hud_trajectories(
    rows: list[dict[str, Any]],
    shard_map: dict[str, dict[str, Any]],
    *,
    fps: float = 0.25,
    workers: int = 6,
    tmp_root: Path = Path("/tmp/rm_audit60_scan"),
) -> dict[str, dict[str, Any]]:
    """Optional GCS raw.mp4 0.25 fps HUD scanner; deletes every temp MP4 immediately."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    sys.path.insert(0, str(REPO_ROOT / "backend"))
    from factory_segment_and_label import (
        DEFAULT_TEMPLATES_PATH,
        load_hud_templates,
        run_vision_ocr_over_crops,
    )

    templates = load_hud_templates(DEFAULT_TEMPLATES_PATH)
    tmp_root.mkdir(parents=True, exist_ok=True)
    step_sec = 1.0 / fps

    def _scan_one(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        mid = str(row["match_id"])
        tmpl = templates[row["hud_template"]]
        hud_box = tmpl["hud_box"]
        bdir = tmp_root / mid
        bdir.mkdir(parents=True, exist_ok=True)
        raw_mp4 = bdir / "raw.mp4"
        raw_uri = row.get("gcs_raw_uri") or f"gs://rollmetrics-ibjjf-vault/factory_clips/{mid}/raw.mp4"
        subprocess.run(["gcloud", "storage", "cp", raw_uri, str(raw_mp4)], check=True, capture_output=True, timeout=300)

        cw, ch = hud_box.x1 - hud_box.x0, hud_box.y1 - hud_box.y0
        vf = (
            f"fps={fps:.3f},"
            f"crop=w=trunc(iw*{cw:.4f}/2)*2:h=trunc(ih*{ch:.4f}/2)*2:"
            f"x=trunc(iw*{hud_box.x0:.4f}/2)*2:y=trunc(ih*{hud_box.y0:.4f}/2)*2,scale=iw*2:ih*2"
        )
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_mp4), "-vf", vf, "-q:v", "3", str(bdir / "f_%04d.jpg")],
                check=True,
                capture_output=True,
                timeout=180,
            )
        finally:
            raw_mp4.unlink(missing_ok=True)

        files = sorted(bdir.glob("f_*.jpg"))
        crops = [(round(i * step_sec, 2), p) for i, p in enumerate(files)]
        readings = run_vision_ocr_over_crops(crops, tmpl, workers=2) if crops else []
        for p in files:
            p.unlink(missing_ok=True)
        try:
            bdir.rmdir()
        except OSError:
            pass

        clk_pts = [(r.t_sec, r.clock_sec) for r in readings if r.clock_sec is not None]
        clock_resets: list[dict[str, Any]] = []
        clock_skips: list[dict[str, Any]] = []
        max_freeze = 0.0
        freeze_start: float | None = None
        freeze_val: int | None = None
        for i in range(1, len(clk_pts)):
            t0, c0 = clk_pts[i - 1]
            t1, c1 = clk_pts[i]
            dt = t1 - t0
            if c1 - c0 >= 35:
                clock_resets.append({"t0": t0, "c0": c0, "t1": t1, "c1": c1})
            elif (c0 - c1) - dt >= 18 and c0 > 0:
                clock_skips.append({"t0": t0, "c0": c0, "t1": t1, "c1": c1, "missing_sec": round((c0 - c1) - dt, 1)})
            if c1 == c0 and c1 > 0:
                if freeze_start is None or freeze_val != c1:
                    freeze_start = t0
                    freeze_val = c1
                max_freeze = max(max_freeze, t1 - freeze_start)
            else:
                freeze_start = None
                freeze_val = None

        hud_ts = [r.t_sec for r in readings if r.has_hud or r.clock_sec is not None or r.pts_a is not None or r.pts_b is not None]
        max_hud_gap = max((hud_ts[i] - hud_ts[i - 1] for i in range(1, len(hud_ts))), default=0.0)
        valid_scores = [(r.t_sec, r.pts_a, r.pts_b, r.clock_sec) for r in readings if r.pts_a is not None and r.pts_b is not None]
        score_jumps = []
        for i in range(1, len(valid_scores)):
            t0, a0, b0, _ = valid_scores[i - 1]
            t1, a1, b1, _ = valid_scores[i]
            if a1 != a0 or b1 != b0:
                score_jumps.append({"t0": t0, "t1": t1, "dt": t1 - t0, "from": [a0, b0], "to": [a1, b1], "da": a1 - a0, "db": b1 - b0})

        return mid, {
            "match_id": mid,
            "first_clock": list(clk_pts[0]) if clk_pts else None,
            "last_clock": list(clk_pts[-1]) if clk_pts else None,
            "first_score": list(valid_scores[0]) if valid_scores else None,
            "last_score": list(valid_scores[-1]) if valid_scores else None,
            "clock_resets": clock_resets,
            "clock_skips": clock_skips,
            "max_clock_freeze_sec": round(max_freeze, 1),
            "max_hud_gap_sec": round(max_hud_gap, 1),
            "score_jumps": score_jumps,
        }

    out: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_scan_one, row): row["match_id"] for row in rows}
        for fut in as_completed(futs):
            mid, data = fut.result()
            out[mid] = data
    return out


def build_audit_report(
    cal_rows: list[dict[str, Any]],
    shard_map: dict[str, dict[str, Any]],
    event_labels_by_match: dict[str, list[dict[str, Any]]],
    web_crossval_by_match: dict[str, dict[str, Any]],
    raw_scan_by_match: dict[str, dict[str, Any]] | None = None,
    visual_overrides: dict[str, dict[str, Any]] | None = VERIFIED_VISUAL_OVERRIDES,
) -> dict[str, Any]:
    """Builds the complete audit-60 report over strictly calibration bouts."""
    assert_no_heldout(cal_rows)
    filtered = [r for r in cal_rows if r["match_id"] in shard_map]
    outliers_raw = [r for r in filtered if is_outlier_bout(r)]
    clean_raw = [r for r in filtered if not is_outlier_bout(r)]

    audited_outliers: list[dict[str, Any]] = []
    for row in outliers_raw:
        mid = row["match_id"]
        rec = audit_bout_record(
            row,
            shard=shard_map[mid],
            event_labels_8fps=event_labels_by_match.get(mid),
            web_crossval=web_crossval_by_match.get(mid),
            raw_scan=(raw_scan_by_match or {}).get(mid),
            visual_override=(visual_overrides or {}).get(mid),
        )
        should_filter, filter_reasons = should_filter_train_bout(rec)
        rec["train_v1_filter_reject"] = should_filter
        rec["train_v1_filter_reasons"] = filter_reasons
        audited_outliers.append(rec)

    audited_outliers.sort(key=lambda r: (-r["raw_mae"], -r["max_single_jump"], -r["total_points"], r["match_id"]))
    for rank, rec in enumerate(audited_outliers, 1):
        rec["rank"] = rank

    total_n = len(filtered)
    total_mae_sum = round(sum(float(shard_map[r["match_id"]]["pts_mae_best_side"]) for r in filtered), 4)
    clean_mae_sum = round(sum(float(shard_map[r["match_id"]]["pts_mae_best_side"]) for r in clean_raw), 4)
    outlier_mae_sum = round(sum(r["raw_mae"] for r in audited_outliers), 4)

    bucket_summary: dict[str, Any] = {}
    for bname in (BUCKET_A, BUCKET_B, BUCKET_C, BUCKET_D):
        items = [r for r in audited_outliers if r["bucket"] == bname]
        b_sum = round(sum(r["raw_mae"] for r in items), 4)
        gt_tot = sum(r["total_points"] for r in items)
        cv_tot = sum(sum(r["cv_pts"]) for r in items)
        sub_counts = dict(Counter(r["subtype"] for r in items))
        bucket_summary[bname] = {
            "count": len(items),
            "pct_of_outliers": round(100.0 * len(items) / max(1, len(audited_outliers)), 1),
            "raw_mae_sum": b_sum,
            "pct_of_all_254_mae": round(100.0 * b_sum / max(1e-9, total_mae_sum), 1),
            "mean_raw_mae": round(b_sum / max(1, len(items)), 4),
            "mean_gt_total_pts": round(gt_tot / max(1, len(items)), 2),
            "mean_cv_total_pts": round(cv_tot / max(1, len(items)), 2),
            "mean_cv_minus_gt_total": round((cv_tot - gt_tot) / max(1, len(items)), 2),
            "subtypes": sub_counts,
        }

    # Verified-GT MAE side-by-side scenarios (official v2.3 stays untouched)
    outlier_map = {r["match_id"]: r for r in audited_outliers}
    s1_sum = 0.0
    s2_sum = 0.0
    s2_n = 0
    s3_sum = 0.0
    s3_n = 0
    s4_sum = 0.0
    s4_n = 0

    for row in filtered:
        mid = row["match_id"]
        raw_m = float(shard_map[mid]["pts_mae_best_side"])
        orec = outlier_map.get(mid)
        if orec is None:
            s1_sum += raw_m
            s2_sum += raw_m
            s2_n += 1
            s3_sum += raw_m
            s3_n += 1
            s4_sum += raw_m
            s4_n += 1
        else:
            b = orec["bucket"]
            vm = orec["verified_mae"]
            # Scenario 1: All 254 bouts, A1/A3 replaced with verified in-clip GT, A2/D kept raw
            s1_sum += vm if (b == BUCKET_A and vm is not None) else raw_m
            # Scenario 2: Intact single-bout clips (exclude A2 splices + D jump-cuts, fix A1/A3 in-clip GT)
            if orec["subtype"] != "A2_multi_bout_splice" and b != BUCKET_D:
                s2_sum += vm if (b == BUCKET_A and vm is not None) else raw_m
                s2_n += 1
            # Scenario 3: Pristine-GT bouts (exclude all Bucket A and Bucket D)
            if b not in (BUCKET_A, BUCKET_D):
                s3_sum += raw_m
                s3_n += 1
            # Scenario 4: Exclude only Bucket A
            if b != BUCKET_A:
                s4_sum += raw_m
                s4_n += 1

    mae_comparison = {
        "official_raw_v23": {
            "n": total_n,
            "mae_sum": round(total_mae_sum, 2),
            "mae": round(total_mae_sum / max(1, total_n), 4),
        },
        "clean_non_outlier_bouts": {
            "n": len(clean_raw),
            "mae_sum": round(clean_mae_sum, 2),
            "mae": round(clean_mae_sum / max(1, len(clean_raw)), 4),
        },
        "all_60_outlier_bouts": {
            "n": len(audited_outliers),
            "mae_sum": round(outlier_mae_sum, 2),
            "mae": round(outlier_mae_sum / max(1, len(audited_outliers)), 4),
            "pct_of_total_mae": round(100.0 * outlier_mae_sum / max(1e-9, total_mae_sum), 1),
        },
        "verified_in_clip_gt_all_254": {
            "n": total_n,
            "mae_sum": round(s1_sum, 2),
            "mae": round(s1_sum / max(1, total_n), 4),
            "description": "All 254 bouts; A1 mid-match starts and A3 end mismatch fixed to visually verified in-clip GT (A2 splices and D jump-cuts kept raw).",
        },
        "verified_intact_single_bouts": {
            "n": s2_n,
            "mae_sum": round(s2_sum, 2),
            "mae": round(s2_sum / max(1, s2_n), 4),
            "description": "Excludes 7 A2 multi-bout splices and 3 D stream jump-cuts; applies verified in-clip GT to A1 and A3.",
        },
        "pristine_gt_excluding_bucket_a_and_d": {
            "n": s3_n,
            "mae_sum": round(s3_sum, 2),
            "mae": round(s3_sum / max(1, s3_n), 4),
            "description": "Excludes all 13 Bucket A (corrupted GT) and 3 Bucket D (stream jump-cut) clips.",
        },
        "excluding_bucket_a_only": {
            "n": s4_n,
            "mae_sum": round(s4_sum, 2),
            "mae": round(s4_sum / max(1, s4_n), 4),
            "description": "Excludes all 13 Bucket A (corrupted GT) clips while retaining Bucket B, C, and D.",
        },
    }

    return {
        "schema_version": "1.0",
        "split": "calibration_only",
        "heldout_accessed": False,
        "dataset_snapshot": "v2.3",
        "total_calibration_bouts": total_n,
        "outlier_criteria": {"min_single_jump": 7, "min_total_points": 15},
        "outlier_count": len(audited_outliers),
        "clean_count": len(clean_raw),
        "train_v1_reject_count": sum(1 for r in audited_outliers if r["train_v1_filter_reject"]),
        "mae_comparison": mae_comparison,
        "bucket_summary": bucket_summary,
        "bouts": audited_outliers,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Renders a concise, human-readable Markdown report for audit-60."""
    mc = report["mae_comparison"]
    bs = report["bucket_summary"]
    bouts = report["bouts"]

    lines: list[str] = [
        "# RollMetrics Calibration Audit-60: Extreme-Jump & High-Scoring HUD Forensics",
        "",
        "Strict scope: `calibration` split only (`254` bouts from `v2.3` `dataset_hd_cal.jsonl` matched to `cache_v23_fx2_temporal_v2/shards/*.json`). Zero `heldout` access.",
        "",
        "## 1. Executive Summary & MAE Side-by-Side",
        "",
        "| Cohort | Bouts | Points MAE Sum | Mean Points MAE | Share of Raw MAE |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Official raw `v2.3` calibration (untouched) | {mc['official_raw_v23']['n']} | {mc['official_raw_v23']['mae_sum']:.1f} | {mc['official_raw_v23']['mae']:.4f} | 100.0% |",
        f"| Non-outlier clean calibration bouts | {mc['clean_non_outlier_bouts']['n']} | {mc['clean_non_outlier_bouts']['mae_sum']:.1f} | {mc['clean_non_outlier_bouts']['mae']:.4f} | {100.0 - mc['all_60_outlier_bouts']['pct_of_total_mae']:.1f}% |",
        f"| All `audit-60` outliers (`maxD >= 7` or `tot >= 15`) | {mc['all_60_outlier_bouts']['n']} | {mc['all_60_outlier_bouts']['mae_sum']:.1f} | {mc['all_60_outlier_bouts']['mae']:.4f} | {mc['all_60_outlier_bouts']['pct_of_total_mae']:.1f}% |",
        f"| Verified in-clip GT (all 254, A1+A3 fixed) | {mc['verified_in_clip_gt_all_254']['n']} | {mc['verified_in_clip_gt_all_254']['mae_sum']:.1f} | {mc['verified_in_clip_gt_all_254']['mae']:.4f} | - |",
        f"| Verified intact single bouts (excl. A2+D, A1+A3 fixed) | {mc['verified_intact_single_bouts']['n']} | {mc['verified_intact_single_bouts']['mae_sum']:.1f} | {mc['verified_intact_single_bouts']['mae']:.4f} | - |",
        f"| Pristine-GT calibration (excl. all Bucket A+D) | {mc['pristine_gt_excluding_bucket_a_and_d']['n']} | {mc['pristine_gt_excluding_bucket_a_and_d']['mae_sum']:.1f} | {mc['pristine_gt_excluding_bucket_a_and_d']['mae']:.4f} | - |",
        "",
        "## 2. Bucket A / B / C / D Decomposition (`60` Outlier Bouts)",
        "",
        "| Bucket | Count | % of 60 | MAE Sum | % of All 254 MAE | Mean MAE | Mean GT Pts | Mean CV Pts | Mean (CV - GT) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for bname in (BUCKET_A, BUCKET_B, BUCKET_C, BUCKET_D):
        row = bs[bname]
        lines.append(
            f"| `{bname}` | {row['count']} | {row['pct_of_outliers']:.1f}% | {row['raw_mae_sum']:.1f} | "
            f"{row['pct_of_all_254_mae']:.1f}% | {row['mean_raw_mae']:.4f} | {row['mean_gt_total_pts']:.2f} | "
            f"{row['mean_cv_total_pts']:.2f} | {row['mean_cv_minus_gt_total']:+.2f} |"
        )

    lines.extend(
        [
            "",
            "### Root-Cause Findings",
            "",
            "1. **Bucket A (`ocr_corrupted_gt`, 13 bouts, 43.5 MAE sum = 14.0% of all 254 MAE):**",
            "   - **A1 Mid-Match Clip Starts (5 bouts, 22.5 MAE sum):** All 5 come from `smoothcomp_sauevents` stream `k7OEkJf1aVM`. `factory_segment_and_label.py` started new bouts at mid-match clocks (`04:03`, `04:05`, `04:26`, `03:59`) with non-zero initial scores (`0-9`, `0-2`, `0-7`, `2-0`, `0-3`) and hardcoded `cur = (0,0,0,0,0,0)`. Fixing these 5 to true in-clip score deltas drops their MAE from `4.50` to `2.20` (with `k7OEkJf1aVM_24600` dropping from `3.5` to `0.0` exact).",
            "   - **A2 Multi-Bout Splices (7 bouts, 20.0 MAE sum):** Clips contain 2 or 3 separate matches concatenated across upward clock resets (`XYDpt34co0U_05524`, `yuElt4tL9WY_08590`, `chfbGb6-kEg_00672`, `EMwRvVZX3Vg_02170`, `XYDpt34co0U_09670`, `uS0oHo6GF2M_17332`, `yuElt4tL9WY_12142`). Pure-CV accumulates points across multiple bouts while GT reflects only one bout.",
            "   - **A3 End-HUD Mismatch (1 bout, 1.0 MAE sum):** `XYDpt34co0U_13764` visibly finishes at `0-18` on the raw HUD at `00:31`, while GT missed the final `+4` and recorded `0-14`.",
            "2. **Bucket D (`frozen_or_cutaway_hud`, 3 bouts, 13.0 MAE sum = 4.2% of all 254 MAE):**",
            "   - Broadcast stream jump-cuts dropped `23s` (`1TXZKaNWtHE_05908`), `68s` (`EMwRvVZX3Vg_10488`), and `98s` (`yuElt4tL9WY_08010`) of video while points were scored off-camera.",
            "3. **Bucket B (`operator_batch_dump`, 7 bouts, 18.0 MAE sum = 5.8% of all 254 MAE):**",
            "   - Intact single bouts where the on-screen HUD jumped `>= 7` points within `<= 4s`: 2 true single-click unsplit dumps (`1TXZKaNWtHE_04450`, `_M8m2YiHlGw_16194`) and 5 rapid `1-4s` table catch-up bursts.",
            "4. **Bucket C (`true_high_scoring_match`, 37 bouts, 105.5 MAE sum = 33.9% of all 254 MAE):**",
            "   - Genuine intact single bouts with legal `{2, 3, 4}` HUD increments where coarse 0.5 fps factory OCR dropped intermediate frames and emitted synthetic merged deltas. Pure-CV genuinely under-counts high-scoring matches (`mean CV - GT = "
            + f"{bs[BUCKET_C]['mean_cv_minus_gt_total']:+.2f}` pts).",
            "",
            "## 3. Direct Visual Verdict on `#1` Bout (`fac_smoothcomp_sauev_k7OEkJf1aVM_27394`)",
            "",
            "- **Visual raw-HUD sequence:** At `t=0..1s`, the Smoothcomp clock is `04:03` and the score is **already `0-9`** (`9` points occurred before the clip started). Inside the clip, the HUD increments legally: `0-9` (`t=56s`) -> `0-12` (`t=58s`, `+3`) -> `0-16` (`t=60s`, `+4`) -> `0-18` (`t=160s`, `+2`) -> `0-20` (`t=168s`, `+2`) -> `0-24` (`t=172s`, `+4`), finishing at `0-24` (`00:37`).",
            "- **Why `dataset_hd_cal.jsonl` showed `deltas = [16, 8]`:** Apple Vision OCR returned `None` during `t=0..64s`, missed both `0-9` and `0-12`, first read `0-16` at `t=66s`, and subtracted hardcoded `0-0` to create a fake `+16` jump.",
            "- **Verdict:** **Bucket A (`A1_mid_match_start`)**. True in-clip score delta is **`0-15`** (`9` points missing prior to `t=0s`), reducing bout MAE from `11.5` to `7.0`.",
            "",
            "## 4. Complete 60-Bout Forensic Table",
            "",
            "| # | Match ID | Template | GT | CV | MAE | MaxD | Verified GT | Bucket | Subtype | Notes |",
            "| ---: | --- | --- | --- | --- | ---: | ---: | --- | --- | --- | --- |",
        ]
    )

    for r in bouts:
        vgt = f"{r['verified_in_clip_gt'][0]}-{r['verified_in_clip_gt'][1]}" if r["verified_in_clip_gt"] is not None else "n/a"
        lines.append(
            f"| {r['rank']} | `{r['match_id']}` | `{r['hud_template']}` | "
            f"{r['gt_pts'][0]}-{r['gt_pts'][1]} | {r['cv_pts'][0]}-{r['cv_pts'][1]} | "
            f"{r['raw_mae']:.1f} | {r['max_single_jump']} | {vgt} | `{r['bucket']}` | `{r['subtype']}` | {r['notes']} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit extreme-jump calibration HUD outliers (audit-60).")
    ap.add_argument("--cal-jsonl", type=Path, default=DEFAULT_CAL_PATH)
    ap.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS_DIR)
    ap.add_argument("--event-labels", type=Path, default=DEFAULT_EVENT_LABELS_PATH)
    ap.add_argument("--web-crossval", type=Path, default=DEFAULT_WEB_CROSSVAL_PATH)
    ap.add_argument("--full-scan-json", type=Path, default=None, help="Optional precomputed 0.25 fps raw scan JSON.")
    ap.add_argument("--scan-raw", action="store_true", help="Download GCS raw.mp4 clips for 0.25 fps HUD scan.")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = ap.parse_args()

    shard_paths = sorted(glob.glob(str(args.shards_dir / "*.json")))
    shard_map: dict[str, dict[str, Any]] = {}
    for sp in shard_paths:
        data = json.loads(Path(sp).read_text())
        shard_map[str(data["match_id"])] = data

    cal_rows = [json.loads(line) for line in args.cal_jsonl.read_text().splitlines() if line.strip()]
    assert_no_heldout(cal_rows)

    el_by_match: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if args.event_labels.exists():
        for line in args.event_labels.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                el_by_match[str(rec["match_id"])].append(rec)

    wc_by_match: dict[str, dict[str, Any]] = {}
    if args.web_crossval.exists():
        for line in args.web_crossval.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                wc_by_match[str(rec["match_id"])] = rec

    raw_scan_by_match: dict[str, dict[str, Any]] = {}
    if args.full_scan_json and args.full_scan_json.exists():
        loaded = json.loads(args.full_scan_json.read_text())
        if isinstance(loaded, list):
            raw_scan_by_match = {str(x["match_id"]): x for x in loaded}
        elif isinstance(loaded, dict):
            raw_scan_by_match = loaded
    elif args.scan_raw:
        outlier_rows = [r for r in cal_rows if r["match_id"] in shard_map and is_outlier_bout(r)]
        raw_scan_by_match = _scan_raw_hud_trajectories(outlier_rows, shard_map)

    report = build_audit_report(
        cal_rows=cal_rows,
        shard_map=shard_map,
        event_labels_by_match=el_by_match,
        web_crossval_by_match=wc_by_match,
        raw_scan_by_match=raw_scan_by_match,
        visual_overrides=VERIFIED_VISUAL_OVERRIDES,
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    args.out_md.write_text(render_markdown_report(report))

    mc = report["mae_comparison"]
    print(
        f"Audit-60 complete: {report['outlier_count']}/{report['total_calibration_bouts']} outliers "
        f"(raw MAE={mc['official_raw_v23']['mae']:.4f}, pristine-GT MAE={mc['pristine_gt_excluding_bucket_a_and_d']['mae']:.4f}, "
        f"train_v1 rejects={report['train_v1_reject_count']})"
    )
    print(f"Wrote: {args.out_json}")
    print(f"Wrote: {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
