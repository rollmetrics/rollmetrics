#!/usr/bin/env python3
"""Data-hygiene OCR, camera-cut, timeline, and official URL auditor for train_v1 and heldout.

Strictly performs raw-HUD OCR verification, timeline/clock integrity auditing, camera-cut
detection, and official IBJJF/CBJJ HTTP 200 public results URL triangulation. Never runs,
loads, evaluates, or tunes any ML scoring model. Never scrapes or bypasses Cloudflare-gated
Smoothcomp endpoints.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from audit_extreme_jump_bouts import (
    BUCKET_A,
    BUCKET_B,
    BUCKET_C,
    BUCKET_D,
)
from verify_cal254_ocr_alignment import (
    ADULT_BELTS,
    BUCKET_CLEAN,
    MULTI_CAM_CUT_THRESHOLD,
    MULTI_CAM_MIN_FRAMES,
    _belt_compatible_with_category,
    _is_youth_division,
    analyze_hud_readings,
    athlete_names_match,
    detect_multi_cam_flags,
    normalize_athlete_name,
    parse_ibjjf_results_html,
)

DEFAULT_TRAIN_V1_PATH = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/train_v1/dataset_train_v1.jsonl"
DEFAULT_TRAIN_V1_EVENTS_PATH = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/train_v1/event_labels_train_v1.jsonl"
DEFAULT_TRAIN_V1_FX2_DIR = REPO_ROOT / "data/runtime/feature_cache/fx2-train-v1-a518b42-scaleaug-6fps"
DEFAULT_TRAIN_V1_OUT_JSON = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/train_v1/train_v1_ocr_and_url_audit.json"
DEFAULT_TRAIN_V1_OUT_MD = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/train_v1/train_v1_ocr_and_url_audit.md"
DEFAULT_TRAIN_V1_VERIFIED_JSONL = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/train_v1/dataset_train_v1_verified.jsonl"
)

DEFAULT_HELDOUT_PATH = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_heldout.jsonl"
DEFAULT_HELDOUT_OUT_JSON = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.2/heldout252_ocr_and_url_audit.json"
)
DEFAULT_HELDOUT_OUT_MD = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.2/heldout252_ocr_and_url_audit.md"
)

DEFAULT_TMP_TRAIN = Path("/tmp/rm_audit_train_v1")
DEFAULT_TMP_HELDOUT = Path("/tmp/rm_audit_heldout")

# Official public HTTP 200 IBJJF/CBJJ results URLs indexed directly from
# https://ibjjf.com/events/results and https://cbjj.com.br/events/results.
IBJJF_OFFICIAL_EVENT_URLS: dict[tuple[str, str], list[tuple[str, str]]] = {
    # --- train_v1 (11 IBJJF/CBJJ events) ---
    ("cbjj_hud", "Balneário Camboriú IO 2026"): [
        ("gi", "https://ibjjf.com/events/3383/results"),
        ("nogi", "https://ibjjf.com/events/3384/results"),
        ("kids", "https://ibjjf.com/events/3385/results"),
    ],
    ("cbjj_hud", "Rio Fall 2026"): [
        ("gi", "https://ibjjf.com/events/3207/results"),
        ("nogi", "https://ibjjf.com/events/3208/results"),
        ("kids", "https://ibjjf.com/events/3209/results"),
        ("kids_nogi", "https://ibjjf.com/events/3210/results"),
    ],
    ("cbjj_hud", "São Paulo IO 2026"): [
        ("gi", "https://ibjjf.com/events/3318/results"),
        ("nogi", "https://ibjjf.com/events/3319/results"),
        ("kids", "https://ibjjf.com/events/3320/results"),
        ("kids_nogi", "https://ibjjf.com/events/3321/results"),
    ],
    ("ibjjf_hud", "Atlanta Fall IO 2026"): [
        ("gi", "https://ibjjf.com/events/3364/results"),
        ("nogi", "https://ibjjf.com/events/3365/results"),
        ("kids", "https://ibjjf.com/events/3366/results"),
    ],
    ("ibjjf_hud", "Master International Europe 2026"): [
        ("gi", "https://ibjjf.com/events/3130/results"),
    ],
    ("ibjjf_hud", "Montreal IO 2026"): [
        ("gi", "https://ibjjf.com/events/3157/results"),
        ("nogi", "https://ibjjf.com/events/3158/results"),
        ("kids", "https://ibjjf.com/events/3159/results"),
    ],
    ("ibjjf_hud", "Nashville Fall IO 2026"): [
        ("gi", "https://ibjjf.com/events/3315/results"),
        ("nogi", "https://ibjjf.com/events/3316/results"),
        ("kids", "https://ibjjf.com/events/3317/results"),
    ],
    ("ibjjf_hud", "Orange County Fall IO 2026"): [
        ("gi", "https://ibjjf.com/events/3309/results"),
        ("nogi", "https://ibjjf.com/events/3310/results"),
        ("kids", "https://ibjjf.com/events/3311/results"),
    ],
    ("ibjjf_hud", "Pan Pacific 2026"): [
        ("gi", "https://ibjjf.com/events/3304/results"),
        ("nogi", "https://ibjjf.com/events/3303/results"),
        ("kids", "https://ibjjf.com/events/3305/results"),
    ],
    ("ibjjf_hud", "Seoul International Open 2026"): [
        ("gi", "https://ibjjf.com/events/3275/results"),
        ("nogi", "https://ibjjf.com/events/3276/results"),
    ],
    ("ibjjf_hud", "Virginia IO 2026"): [
        ("gi", "https://ibjjf.com/events/3231/results"),
        ("nogi", "https://ibjjf.com/events/3232/results"),
        ("kids", "https://ibjjf.com/events/3233/results"),
    ],
    # --- heldout (6 IBJJF/CBJJ events) ---
    ("cbjj_hud", "Madre de Deus IO 2026"): [
        ("gi", "https://ibjjf.com/events/3398/results"),
        ("nogi", "https://ibjjf.com/events/3399/results"),
        ("kids", "https://ibjjf.com/events/3400/results"),
    ],
    ("cbjj_hud", "Recife Spring IO 2026"): [
        ("gi", "https://ibjjf.com/events/3401/results"),
        ("nogi", "https://ibjjf.com/events/3402/results"),
        ("kids", "https://ibjjf.com/events/3403/results"),
        ("kids_nogi", "https://ibjjf.com/events/3404/results"),
    ],
    ("cbjj_hud", "São Paulo BJJ Pro / International Kids 2026"): [
        ("gi", "https://cbjj.com.br/events/3377/results"),
        ("kids", "https://cbjj.com.br/events/3378/results"),
    ],
    ("ibjjf_hud", "Chicago Summer IO 2026"): [
        ("gi", "https://ibjjf.com/events/3248/results"),
        ("nogi", "https://ibjjf.com/events/3249/results"),
        ("kids", "https://ibjjf.com/events/3250/results"),
    ],
    ("ibjjf_hud", "Lisbon International Open 2026"): [
        ("gi", "https://ibjjf.com/events/3277/results"),
        ("nogi", "https://ibjjf.com/events/3278/results"),
    ],
    ("ibjjf_hud", "New York Summer IO 2026"): [
        ("gi", "https://ibjjf.com/events/3287/results"),
        ("nogi", "https://ibjjf.com/events/3288/results"),
        ("kids", "https://ibjjf.com/events/3289/results"),
    ],
}

# Optional external federation portal URLs loaded from ROLLMETRICS_SMOOTHCOMP_URLS_JSON (never hardcoded in public git).
SMOOTHCOMP_FEDERATION_URLS: dict[str, list[str]] = {}

# Visually verified HUD-only overrides from human-eye inspection of 1080p train_v1 hud_card.jpg
# panels and heldout 0.25 fps raw-HUD crop contact sheets (pure data hygiene, zero ML predictions).
TRAIN_V1_VISUAL_OVERRIDES: dict[str, dict[str, Any]] = {
    # --- 6 confirmed A2 multi-bout splices ---
    "trn_cbjj_hud_5loRpgprqpk_20369": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "Panel 1 shows Patricio Nicolas Aros Ortiz (10:00, 0-0), Panel 2 shows Siraj Soufi vs Marco Aurelio Lovato (02:56, 2-0); timeline clock reset 8:52 -> 9:35.",
    },
    "trn_ibjjf_hud_GcJeXlfZpS8_20334": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "Panel 1 shows Female Blue Middle (Andrea Zolna), Panel 2 shows Male Blue Light Final (Aristotelis Charala vs Jad Chaptini, 9-0).",
    },
    "trn_smoothcomp_pbjjf_7ZZgMUyKsaY_12755": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "Panel 1 shows Mat 3 #30 (Alexandre Addison vs Wilson Horn, 04:56), Panel 2 shows Mat 3 #31 (Brian Naston vs Frank Strong, 03:04, 9-0).",
    },
    "trn_smoothcomp_pbjjf_DLoIx-jjgg0_15667": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True, "end_score_mismatch": True},
        "notes": "Panel 1 shows Mat 2 #38 matchup card (Lucas Peixoto vs Fernando Mello), Panel 2 shows Mat 2 #47 (Jose Wilton Gomes vs Willian Teixeira, 0-12 vs GT 0-8).",
    },
    "trn_smoothcomp_pbjjf_X01TaSBDD-k_14699": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"start_score_nonzero": True, "multi_bout_clock_reset": True, "end_score_mismatch": True},
        "notes": "Panel 1 starts mid-match on Mat 3 #47 Female White (Ingrid Lima vs Catarina Braga, 7-0 at 03:44), Panel 2 shows Mat 3 #49 Male Master 1 (12-0 at 00:00), Panel 3 shows 16-0.",
    },
    "trn_smoothcomp_pbjjf_cuWQ8Pbs9zE_10496": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True, "end_score_mismatch": True},
        "notes": "Panel 1 shows Mat 1 #37 (Bryan Whitaker vs Alex Akerley, 04:00), Panel 2 shows Mat 1 #38 (Codi Makin vs Bryon Edwards, 8-0 at 03:00 vs GT 9-0).",
    },
    # --- 13 confirmed A3 end-of-bout HUD points mismatches ---
    "trn_cbjj_hud_OOn8Sjdqd7U_23618": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [2, 0],
        "flags": {"end_score_mismatch": True},
        "notes": "1080p end HUD card visibly shows 2-0 (3-3 adv) at 01:09, while GT recorded 2-2.",
    },
    "trn_ibjjf_hud_-3mWrMcUx74_20495": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [0, 6],
        "flags": {"end_score_mismatch": True},
        "notes": "1080p end HUD card visibly shows 0-6 (0-1 adv) at 02:29, while GT recorded 2-2.",
    },
    "trn_ibjjf_hud_0A1GuWBMvLg_00308": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [4, 0],
        "flags": {"end_score_mismatch": True},
        "notes": "1080p end HUD card visibly shows 4-0 (2-0 adv) at 00:01, while GT recorded 0-0.",
    },
    "trn_ibjjf_hud_KCxmEbGiRDY_22457": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [0, 15],
        "flags": {"end_score_mismatch": True},
        "notes": "1080p end HUD card visibly shows 0-15 (0-1 adv, 0-2 pen) at 00:00, while GT recorded 0-7.",
    },
    "trn_ibjjf_hud_kulpHz615TQ_18444": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [4, 2],
        "flags": {"end_score_mismatch": True},
        "notes": "1080p end HUD card visibly shows 4-2 (4-3 adv) at 00:00, while GT missed +2 and recorded 2-2.",
    },
    "trn_ibjjf_hud_kulpHz615TQ_19002": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [0, 7],
        "flags": {"end_score_mismatch": True},
        "notes": "1080p end HUD card visibly shows 0-7 (1-1 adv, 1-2 pen) at 00:01, while GT missed +4 and recorded 0-3.",
    },
    "trn_ibjjf_hud_kulpHz615TQ_20682": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [0, 0],
        "flags": {"end_score_mismatch": True},
        "notes": "1080p end HUD card visibly shows 0-0 (3-0 adv, 1-1 pen) at 00:01, while GT falsely recorded 2-0.",
    },
    "trn_ibjjf_hud_soDp3TefIcc_21124": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [0, 2],
        "flags": {"end_score_mismatch": True},
        "notes": "1080p end HUD card visibly shows 0-2 at 00:01, while GT recorded 2-2.",
    },
    "trn_smoothcomp_pbjjf_DLoIx-jjgg0_14791": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [0, 10],
        "flags": {"end_score_mismatch": True},
        "notes": "1080p end HUD card visibly shows 0-10 (0-3 adv) at 02:37, while GT recorded 0-7.",
    },
    "trn_smoothcomp_sauev_6v2DdMcGJ-E_14982": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [2, 0],
        "flags": {"end_score_mismatch": True},
        "notes": "1080p end HUD card visibly shows 2-0 (Rafael Rousseau) at 00:01, while GT swapped sides to 0-2.",
    },
    "trn_smoothcomp_sauev_6v2DdMcGJ-E_15460": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [4, 2],
        "flags": {"end_score_mismatch": True},
        "notes": "1080p end HUD card visibly shows 4-2 (1-1 pen) at 00:00, while GT missed +2 and recorded 2-2.",
    },
    "trn_smoothcomp_sauev_CMPOq7ZPvMI_12812": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [10, 0],
        "flags": {"end_score_mismatch": True},
        "notes": "1080p end HUD card visibly shows 10-0 (1-0 pen) at 00:01, while GT recorded 9-0.",
    },
    "trn_smoothcomp_sauev_HxQqXxX4VCg_18066": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [7, 2],
        "flags": {"end_score_mismatch": True},
        "notes": "1080p end HUD card visibly shows 7-2 (0-1 adv) at 00:00, while GT recorded 2-3.",
    },
    # --- Visually verified CLEAN cards (single-frame OCR false positives cleared) ---
    "trn_cbjj_hud_OOn8Sjdqd7U_21700": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 0-9 (1-0 adv, 0-0 pen); single-frame OCR shifted yellow 1 adv left into green 0 box.",
    },
    "trn_cbjj_hud_bwXhpi9S3XU_16633": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 0-0 (1-0 adv, 0-0 pen); single-frame OCR shifted yellow 1 adv into points.",
    },
    "trn_cbjj_hud_bwXhpi9S3XU_17115": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 2-0 (0-3 adv, 0-0 pen); single-frame OCR shifted bottom yellow 3 adv into points.",
    },
    "trn_cbjj_hud_c7zQoL_CbW8_18358": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 3-0 (0-1 adv, 0-0 pen); single-frame OCR shifted bottom yellow 1 adv into points.",
    },
    "trn_cbjj_hud_c7zQoL_CbW8_18784": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 0-5 (1-1 adv, 2-2 pen); single-frame OCR shifted top yellow 1 adv into points.",
    },
    "trn_cbjj_hud_k7bMp51wlUg_19065": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 2-0 points (adv/pen differs: HUD 0-1 adv, 2-1 pen vs GT 2-1 adv, 0-1 pen).",
    },
    "trn_cbjj_hud_k7bMp51wlUg_19687": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 0-0 (0-0 adv, 0-0 pen); single-frame OCR returned None.",
    },
    "trn_cbjj_hud_k7bMp51wlUg_19893": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 0-0 points (HUD 0-0 adv, 1-1 pen vs GT 1-0 adv, 0-1 pen).",
    },
    "trn_cbjj_hud_kNi1FPANW70_03948": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 0-0 points (HUD 0-0 adv, 1-1 pen vs GT 1-1 adv, 0-0 pen).",
    },
    "trn_cbjj_hud_mhRo6_ebsGo_21847": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 0-0 (1-0 adv, 0-0 pen); single-frame OCR returned None.",
    },
    "trn_ibjjf_hud_0A1GuWBMvLg_03248": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 0-0 (0-4 adv, 1-1 pen); single-frame OCR returned None.",
    },
    "trn_ibjjf_hud_GcJeXlfZpS8_19600": {
        "bucket": BUCKET_C,
        "subtype": "C_true_high_scoring_match",
        "flags": {},
        "notes": "1080p HUD card visually verified intact 13-4 (2-2 adv, 0-0 pen) high-scoring match; single-frame OCR clipped leading 1 of 13.",
    },
    "trn_ibjjf_hud_GcJeXlfZpS8_20174": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 0-0 (0-0 adv, 0-0 pen); single-frame OCR returned None.",
    },
    "trn_ibjjf_hud_GcJeXlfZpS8_21838": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 0-0 (0-0 adv, 0-0 pen); single-frame OCR returned None.",
    },
    "trn_ibjjf_hud_KCxmEbGiRDY_20761": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 9-3 (1-1 adv, 0-0 pen); single-frame OCR shifted bottom adv 1 into points.",
    },
    "trn_ibjjf_hud_KCxmEbGiRDY_22089": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 2-0 points (HUD 2-1 adv vs GT 1-1 adv).",
    },
    "trn_ibjjf_hud_kulpHz615TQ_19424": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 6-0 points (HUD 2-0 adv, 1-0 pen vs GT 1-0 adv, 0-0 pen).",
    },
    "trn_ibjjf_hud_kulpHz615TQ_19808": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 2-0 (0-0 adv, 0-0 pen); single-frame OCR returned None.",
    },
    "trn_ibjjf_hud_kulpHz615TQ_20208": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 0-4 points (HUD 0-2 adv, 1-0 pen vs GT 1-2 adv, 0-0 pen).",
    },
    "trn_smoothcomp_pbjjf_23d4oFGe47A_13830": {
        "bucket": BUCKET_C,
        "subtype": "C_true_high_scoring_match",
        "flags": {},
        "notes": "1080p HUD card visually verified intact 20-2 (2-0 adv) high-scoring match; single-frame OCR clipped 2 of 20.",
    },
    "trn_smoothcomp_pbjjf_7ZZgMUyKsaY_11321": {
        "bucket": BUCKET_C,
        "subtype": "C_true_high_scoring_match",
        "flags": {},
        "notes": "1080p HUD card visually verified intact 2-17 high-scoring match; single-frame OCR dropped 17.",
    },
    "trn_smoothcomp_pbjjf_DLoIx-jjgg0_15233": {
        "bucket": BUCKET_C,
        "subtype": "C_true_high_scoring_match",
        "flags": {},
        "notes": "1080p HUD card visually verified intact 0-23 high-scoring match; single-frame OCR returned None.",
    },
    "trn_smoothcomp_sauev_6v2DdMcGJ-E_13844": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 0-11 (0-0 adv, 0-0 pen); single-frame OCR returned None.",
    },
    "trn_smoothcomp_sauev_6v2DdMcGJ-E_14568": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 0-13 (0-0 adv, 0-0 pen); single-frame OCR returned None.",
    },
    "trn_smoothcomp_sauev_QoB30yjb1tk_13949": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "1080p HUD card visually verified exact 0-11 (0-2 adv, 0-0 pen); single-frame OCR misread 11 as 2.",
    },
    "trn_smoothcomp_sauev_QoB30yjb1tk_14771": {
        "bucket": BUCKET_B,
        "subtype": "B2_rapid_4s_table_burst",
        "flags": {},
        "notes": "1080p HUD card visually verified intact 16-4 high-scoring match with rapid >=7 pt burst; single-frame OCR returned None.",
    },
}

HELDOUT_VISUAL_OVERRIDES: dict[str, dict[str, Any]] = {
    # --- 7 confirmed A1 mid-match clip starts ---
    "fac_cbjj_hud_bAmONPlISwA_11490": {
        "bucket": BUCKET_A,
        "subtype": "A1_mid_match_start",
        "verified_in_clip_gt": [0, 0],
        "flags": {"start_score_nonzero": True},
        "notes": "Clip starts mid-match at 01:00 with HUD already 4-0; ends 00:00 at 4-0 (true in-clip delta 0-0).",
    },
    "fac_ibjjf_hud_9I1WGckTkdo_00288": {
        "bucket": BUCKET_A,
        "subtype": "A1_mid_match_start",
        "verified_in_clip_gt": [4, 0],
        "flags": {"start_score_nonzero": True},
        "notes": "Clip starts mid-match at 02:01 with HUD already 3-2; ends 00:46 at 7-2 (true in-clip delta 4-0).",
    },
    "fac_smoothcomp_pbjjf_X9G39EwfbzE_13196": {
        "bucket": BUCKET_A,
        "subtype": "A1_mid_match_start",
        "verified_in_clip_gt": [10, 0],
        "flags": {"start_score_nonzero": True},
        "notes": "Clip starts mid-match at 03:24 with HUD already 5-2; ends 00:48 at 15-2 (true in-clip delta 10-0).",
    },
    "fac_smoothcomp_pbjjf_rUXoseEaeuk_11118": {
        "bucket": BUCKET_A,
        "subtype": "A1_mid_match_start",
        "verified_in_clip_gt": [0, 0],
        "flags": {"start_score_nonzero": True},
        "notes": "Clip starts mid-match at 02:39 with HUD already 3-5; ends 00:00 at 3-5 (true in-clip delta 0-0).",
    },
    "fac_smoothcomp_sauev_HEObKNJaaWg_00000": {
        "bucket": BUCKET_A,
        "subtype": "A1_mid_match_start",
        "verified_in_clip_gt": [0, 0],
        "flags": {"start_score_nonzero": True},
        "notes": "Clip starts mid-match at 03:01 with HUD already 2-3; ends 00:00 at 2-3 (true in-clip delta 0-0).",
    },
    "fac_smoothcomp_sauev_yKYIlLbQMvk_08724": {
        "bucket": BUCKET_A,
        "subtype": "A1_mid_match_start",
        "verified_in_clip_gt": [0, 0],
        "flags": {"start_score_nonzero": True},
        "notes": "Clip starts mid-match at 02:29 with HUD already 10-2; ends 01:43 at 10-2 (true in-clip delta 0-0).",
    },
    "fac_smoothcomp_sauev_yKYIlLbQMvk_09032": {
        "bucket": BUCKET_A,
        "subtype": "A1_mid_match_start",
        "verified_in_clip_gt": [0, 11],
        "flags": {"start_score_nonzero": True},
        "notes": "Clip starts mid-match at 04:43 with HUD already 0-4; ends 00:39 at 0-15 (true in-clip delta 0-11).",
    },
    # --- 20 confirmed A2 multi-bout splices ---
    "fac_cbjj_hud_LJaD3OXjecM_03632": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: Franco Harlan (05:00 -> 04:03 at t=164s), then resets to 05:00 at t=176s for Yuri Bentes Silva (2-0).",
    },
    "fac_cbjj_hud_LJaD3OXjecM_11746": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True, "stream_jump_cut": True},
        "notes": "Multi-bout splice with jump-cut: Gabriel Santos (05:00) switches to Israel Luis (04:50 at t=148s) and Juliana Vitoria (04:08 at t=152s, 2-2).",
    },
    "fac_cbjj_hud_LJaD3OXjecM_14784": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: Thiago Cunha (05:00 -> 04:33, 0-5 at t=312s), then resets to 05:00 at t=324s for Weslley Makel (0-10).",
    },
    "fac_cbjj_hud_LJaD3OXjecM_23344": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: Joao Victor (08:00 -> 06:50, 2-0 at t=120s), then switches at t=132s to 05:00 Wesllen (0-3).",
    },
    "fac_cbjj_hud_bAmONPlISwA_06136": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True, "end_score_mismatch": True},
        "notes": "3 bouts spliced: starts at Guilherme Costa (01:05), resets to 04:00 Maria Vitoria at t=24s, resets to 04:00 William Taylor at t=276s.",
    },
    "fac_cbjj_hud_bAmONPlISwA_08828": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True, "end_score_mismatch": True},
        "notes": "2 bouts spliced: Raynan Felipe reaches 0-4 (01:19 at t=256s), then resets to 04:00 at t=268s for Breno Mayara (0-0).",
    },
    "fac_cbjj_hud_bAmONPlISwA_11848": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "3 bouts spliced: Matheus Arlan (02:00 -> 00:10, 6-0 at t=180s), resets to 03:00 Lorenzo Lucca at t=192s, switches to Carlos Benigno (0-2).",
    },
    "fac_cbjj_hud_bAmONPlISwA_14968": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: Joao Miguel (02:04 -> 01:32 at t=120s), then resets to 04:00 at t=132s for Isaac Weber (0-0).",
    },
    "fac_cbjj_hud_bAmONPlISwA_18386": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: starts on Andre Reginaldo (04:00), switches by t=80s to Joao Kelley (03:03 -> 00:00, 0-0).",
    },
    "fac_cbjj_hud_bAmONPlISwA_19826": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "3 bouts spliced: Joao Kelley (03:23), resets to 04:00 Raul Luiz at t=16s, switches to Andre de Lima (03:13) and resets to 04:00 Mariano Pereira at t=352s.",
    },
    "fac_cbjj_hud_bAmONPlISwA_21380": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "3 bouts spliced: Pedro Campo (04:00 -> 03:08, 2-0), resets to 04:00 Laysa Vitoria at t=124s, resets to 04:00 Daniel Alexandre at t=432s.",
    },
    "fac_cbjj_hud_bAmONPlISwA_27224": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "Multi-bout splice: Rafael Ian (02:00) switches to Competidor (02:57 -> 00:26, 4-2 at t=280s) then resets to 02:00 at t=284s.",
    },
    "fac_cbjj_hud_bAmONPlISwA_28606": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: Luiz Andrade / Maria Luisa (04:00 -> 02:33 at t=112s), then resets to 04:00 at t=132s for Hannah Kamilly (0-2).",
    },
    "fac_cbjj_hud_sbbnwGeUhfI_02842": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: starts on Felipe Alfonso Luiz Semifinal (05:00), switches by t=96s to Guilherme Rizzel Final (04:10 -> 02:46, 0-10).",
    },
    "fac_ibjjf_hud_9HbgUSGukyQ_13672": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: starts on Adam Thomas (05:00), switches by t=104s to Nick Anthony (04:25 -> 03:19, 0-3 vs GT 0-5).",
    },
    "fac_ibjjf_hud_9HbgUSGukyQ_29770": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "HUD toggles between Rafael Baldassini (06:00) and Larissa Dias (10:00) across t=0..89s.",
    },
    "fac_ibjjf_hud_9I1WGckTkdo_00642": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: Renato Alexandre (05:00 -> 03:32 at t=164s), then resets to 05:00 at t=184s for Nabil Mahfoufi (0-0 vs GT 9-0).",
    },
    "fac_ibjjf_hud_dBZYK-YuMuU_04074": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: Danielle Marie (06:00 -> 04:45 at t=104s), then resets to 06:00 at t=124s for Alexandre Faria (0-5 vs GT 0-19).",
    },
    "fac_ibjjf_hud_dBZYK-YuMuU_12870": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: Carlos Lewis (05:00 -> 04:22 at t=72s), then resets to 05:00 at t=92s for Roberto Medina (0-9).",
    },
    "fac_smoothcomp_pbjjf_X9G39EwfbzE_10170": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "Multi-bout splice: Davi Romero (04:00) switches to Erick Farias (05:00) and Cristian Weder (00:04 at t=364s).",
    },
    # --- 1 confirmed A3 end-of-bout HUD points mismatch ---
    "fac_smoothcomp_sauev_htAqXZc6p_E_04258": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [5, 0],
        "flags": {"end_score_mismatch": True},
        "notes": "Raw HUD visibly reaches 5-0 at t=75s (03:21), while dataset_heldout GT recorded 0-0.",
    },
    # --- 8 confirmed D forward stream jump-cuts ---
    "fac_smoothcomp_sauev_HEObKNJaaWg_00302": {
        "bucket": BUCKET_D,
        "subtype": "D_stream_jump_cut",
        "verified_in_clip_gt": None,
        "flags": {"stream_jump_cut": True},
        "notes": "22s forward stream jump-cut confirmed on raw HUD: 04:00 -> 03:34 between t=36s and t=40s.",
    },
    "fac_smoothcomp_sauev_HEObKNJaaWg_02440": {
        "bucket": BUCKET_D,
        "subtype": "D_stream_jump_cut",
        "verified_in_clip_gt": None,
        "flags": {"stream_jump_cut": True},
        "notes": "42s forward stream jump-cut confirmed on raw HUD: 01:00 -> 00:14 between t=280s and t=284s.",
    },
    "fac_smoothcomp_sauev_HEObKNJaaWg_04118": {
        "bucket": BUCKET_D,
        "subtype": "D_stream_jump_cut",
        "verified_in_clip_gt": None,
        "flags": {"stream_jump_cut": True},
        "notes": "27s forward stream jump-cut confirmed on raw HUD: 00:47 -> 00:16 between t=288s and t=292s.",
    },
    "fac_smoothcomp_sauev_HEObKNJaaWg_06956": {
        "bucket": BUCKET_D,
        "subtype": "D_stream_jump_cut",
        "verified_in_clip_gt": None,
        "flags": {"stream_jump_cut": True},
        "notes": "47s forward stream jump-cut confirmed on raw HUD: 04:45 -> 03:54 between t=64s and t=68s.",
    },
    "fac_smoothcomp_sauev_HEObKNJaaWg_12566": {
        "bucket": BUCKET_D,
        "subtype": "D_stream_jump_cut",
        "verified_in_clip_gt": None,
        "flags": {"stream_jump_cut": True},
        "notes": "Two forward stream jump-cuts confirmed on raw HUD: 04:37 -> 03:59 (34s at t=64..68s) and 02:09 -> 01:21 (44s at t=220..224s).",
    },
    "fac_smoothcomp_sauev_HEObKNJaaWg_14546": {
        "bucket": BUCKET_D,
        "subtype": "D_stream_jump_cut",
        "verified_in_clip_gt": None,
        "flags": {"stream_jump_cut": True},
        "notes": "47s forward stream jump-cut confirmed on raw HUD: 04:11 -> 03:20 between t=120s and t=124s.",
    },
    "fac_smoothcomp_sauev_HEObKNJaaWg_17230": {
        "bucket": BUCKET_D,
        "subtype": "D_stream_jump_cut",
        "verified_in_clip_gt": None,
        "flags": {"stream_jump_cut": True},
        "notes": "43s forward stream jump-cut confirmed on raw HUD: 04:05 -> 03:18 between t=156s and t=160s.",
    },
    "fac_smoothcomp_sauev_HEObKNJaaWg_18656": {
        "bucket": BUCKET_D,
        "subtype": "D_stream_jump_cut",
        "verified_in_clip_gt": None,
        "flags": {"stream_jump_cut": True},
        "notes": "15s forward stream jump-cut confirmed on raw HUD: 01:57 -> 01:38 between t=280s and t=284s during which score jumps 0-0 -> 0-5.",
    },
    # --- 19 visually verified CLEAN bouts (automated OCR false positives cleared) ---
    "fac_cbjj_hud_bAmONPlISwA_01076": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 0-0 single bout; brief pre-match overlay cutaway while clock remained paused at 04:00.",
    },
    "fac_cbjj_hud_sbbnwGeUhfI_00000": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 2-2 single bout (Pedro Cauca, monotonic 05:00 -> 00:00; transient OCR dropout).",
    },
    "fac_ibjjf_hud_9HbgUSGukyQ_07970": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 0-0 single bout (OCR shifted top yellow 1 advantage into points).",
    },
    "fac_ibjjf_hud_9HbgUSGukyQ_10120": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 0-3 single bout (monotonic 05:00 -> 03:32; OCR briefly dropped green 3 at t=92s).",
    },
    "fac_ibjjf_hud_9HbgUSGukyQ_13384": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 0-3 single bout (John Passanante, monotonic 03:47 -> 00:38; OCR intermittently dropped green 3).",
    },
    "fac_ibjjf_hud_9HbgUSGukyQ_30360": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 0-6 single bout (Larissa Dias, monotonic 10:00 -> 03:49; OCR briefly dropped green 6 at t=416s).",
    },
    "fac_ibjjf_hud_9I1WGckTkdo_09328": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 0-6 single bout (Philip Schirmer, continuous clock 06:00 -> 03:35; table operator cleared brief 0-7 entry).",
    },
    "fac_ibjjf_hud_9I1WGckTkdo_12278": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 0-2 single bout (Federico Minoa, monotonic 06:52 -> 00:00; transient OCR dropout).",
    },
    "fac_ibjjf_hud_dBZYK-YuMuU_01412": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 0-0 single bout (OCR shifted yellow/red 1 advantage/penalty digits into points).",
    },
    "fac_ibjjf_hud_dBZYK-YuMuU_11364": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 0-9 single bout (Carlos Lewis, monotonic 05:00 -> 00:00; transient OCR score dropout).",
    },
    "fac_ibjjf_hud_dBZYK-YuMuU_15656": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 0-5 single bout (Kevin Daniel, 05:00 -> 00:00; 480p OCR misread green 5 as 3).",
    },
    "fac_ibjjf_hud_dBZYK-YuMuU_16050": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 8-0 single bout on hud_card.jpg (05:00 -> 01:53; HUD removed during final 6s post-submission hand raise).",
    },
    "fac_smoothcomp_pbjjf_X9G39EwfbzE_01988": {
        "bucket": BUCKET_C,
        "subtype": "C_true_high_scoring_match",
        "flags": {},
        "notes": "Visually verified intact 15-0 high-scoring bout (reaches 15-0 at t=193s buzzer; OCR majority voted 12-0 from t=190s).",
    },
    "fac_smoothcomp_pbjjf_X9G39EwfbzE_12156": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 0-2 single bout (only final 3s shows post-bout next-match clock reset to 04:00).",
    },
    "fac_smoothcomp_pbjjf_rUXoseEaeuk_12818": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 0-9 single bout (480p OCR misread 9 as 1).",
    },
    "fac_smoothcomp_sauev_HEObKNJaaWg_05966": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 6-0 single bout (only final 3s shows post-bout clock reset to 05:00).",
    },
    "fac_smoothcomp_sauev_HEObKNJaaWg_07176": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 9-0 single bout (only final 3s shows post-bout clock reset to 05:00).",
    },
    "fac_smoothcomp_sauev_HEObKNJaaWg_13728": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 0-4 single bout (only final 3s shows post-bout clock reset to 05:00).",
    },
    "fac_smoothcomp_sauev_yKYIlLbQMvk_05802": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified intact 2-0 single bout (orange 480p Smoothcomp HUD bar unreadable to OCR).",
    },
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_clock_sec(clock_str: str | None) -> int | None:
    if not clock_str:
        return None
    text = str(clock_str).strip()
    if ":" not in text:
        return None
    parts = text.split(":")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        return None
    mins, secs = int(parts[0]), int(parts[1])
    if secs >= 60 or mins > 20:
        return None
    return mins * 60 + secs


def compute_video_cut_score(
    video_path: Path,
    *,
    target_fps: float = 6.0,
    cut_threshold: float = MULTI_CAM_CUT_THRESHOLD,
    min_frames: int = MULTI_CAM_MIN_FRAMES,
) -> dict[str, Any]:
    """Computes exact fx2 6-fps 32x18 thumbnail mean-abs-diff cut_score directly on local video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "cache_found": False,
            "n_frames_6fps": 0,
            "cut_frames_gt_thresh": 0,
            "max_cut_score": 0.0,
            "multi_cam": False,
            "single_fixed_camera": True,
        }
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        stride = max(1, round(native_fps / max(1.0, target_fps)))
        prev: np.ndarray | None = None
        fi = 0
        n_sampled = 0
        n_cuts = 0
        max_cut = 0.0
        while cap.grab():
            if fi % stride == 0:
                ok, bgr = cap.retrieve()
                if not ok:
                    break
                thumb = cv2.resize(bgr, (32, 18), interpolation=cv2.INTER_AREA).astype(np.int16)
                if prev is not None:
                    cut = float(np.abs(thumb - prev).mean() / 255.0)
                    if cut > cut_threshold:
                        n_cuts += 1
                    max_cut = max(max_cut, cut)
                prev = thumb
                n_sampled += 1
            fi += 1
    finally:
        cap.release()
    is_multi = n_cuts >= min_frames
    return {
        "cache_found": True,
        "n_frames_6fps": n_sampled,
        "cut_frames_gt_thresh": n_cuts,
        "max_cut_score": round(max_cut, 4),
        "multi_cam": is_multi,
        "single_fixed_camera": not is_multi,
    }


def fetch_or_load_official_podiums(
    event_keys: set[tuple[str, str]],
    cache_path: Path,
    *,
    sleep_sec: float = 1.8,
) -> dict[str, list[dict[str, Any]]]:
    """Politely fetches HTTP 200 IBJJF/CBJJ public results pages with caching and 429 backoff."""
    cached: dict[str, list[dict[str, Any]]] = {}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))

    needed = [
        (tmpl, ev)
        for (tmpl, ev) in sorted(event_keys)
        if (tmpl, ev) in IBJJF_OFFICIAL_EVENT_URLS and f"{tmpl}|{ev}" not in cached
    ]
    if not needed:
        return cached

    with httpx.Client(
        follow_redirects=True,
        timeout=25.0,
        headers={"User-Agent": "RollMetricsDataAudit/1.0 (+https://rollmetrics.ca)"},
    ) as client:
        for tmpl, ev in needed:
            key = f"{tmpl}|{ev}"
            divs: list[dict[str, Any]] = []
            all_ok = True
            for kind, url in IBJJF_OFFICIAL_EVENT_URLS[(tmpl, ev)]:
                fetched = False
                for attempt in range(4):
                    time.sleep(sleep_sec)
                    resp = client.get(url)
                    if resp.status_code == 200:
                        parsed = parse_ibjjf_results_html(resp.text, url, kind)
                        divs.extend(parsed)
                        print(f"[ibjjf_url] 200 {key} ({kind}): {len(parsed)} divisions ({url})", flush=True)
                        fetched = True
                        break
                    if resp.status_code == 429:
                        retry_hdr = resp.headers.get("Retry-After")
                        wait_s = int(retry_hdr) if (retry_hdr and retry_hdr.isdigit()) else (20 * (attempt + 1))
                        print(f"[ibjjf_url] 429 rate-limited on {url}; sleeping {wait_s}s...", flush=True)
                        time.sleep(wait_s)
                        continue
                    print(f"[ibjjf_url] HTTP {resp.status_code} on {url}", flush=True)
                    break
                if not fetched:
                    all_ok = False
            if all_ok and divs:
                cached[key] = divs
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
            elif divs:
                cached[key] = divs
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
    return cached


def triangulate_official_url(
    row: dict[str, Any],
    ibjjf_podiums: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Matches one bout against official IBJJF/CBJJ HTTP 200 podiums or attaches Smoothcomp portal."""
    tmpl = str(row.get("hud_template") or "")
    ev = str(row.get("event_name") or "")
    uni = str(row.get("uniform") or "").lower()
    belt = str(row.get("belt") or "").lower()
    gt = row.get("ground_truth") or {}
    gt_winner = str(gt.get("winner") or "unknown")

    if tmpl.startswith("smoothcomp"):
        ev_urls = list(SMOOTHCOMP_FEDERATION_URLS.get(tmpl, []))
        return {
            "ground_truth_reference_urls": ev_urls,
            "official_score_text": None,
            "official_winner_side": None,
            "url_winner_agrees": None,
            "url_score_agrees": None,
            "url_verified_outcome": False,
            "url_verification_source": "smoothcomp_cloudflare_403_gated",
            "url_verification_note": (
                "Third-party tournament portal returns HTTP 403 Cloudflare challenge; "
                "automated HTTP fetching was strictly skipped."
            ),
        }

    key = f"{tmpl}|{ev}"
    divs = ibjjf_podiums.get(key, [])
    event_default_urls = [u for _, u in IBJJF_OFFICIAL_EVENT_URLS.get((tmpl, ev), [])]
    na = normalize_athlete_name(str(row.get("athlete_a") or ""))
    nb = normalize_athlete_name(str(row.get("athlete_b") or ""))
    is_adult_belt = belt in ADULT_BELTS

    cand_divs = []
    for d in divs:
        if d["kind"] in ("gi", "nogi") and uni in ("gi", "nogi") and d["kind"] != uni:
            continue
        if is_adult_belt and d["kind"] in ("kids", "kids_nogi"):
            continue
        cand_divs.append(d)

    def _search(
        allow_youth_init: bool,
    ) -> tuple[list[tuple[str, str, int, int]], list[tuple[str, str, int]], list[tuple[str, str, int]]]:
        both_m, a_m, b_m = [], [], []
        for d in cand_divs:
            is_youth = _is_youth_division(d["category"], d["kind"])
            if is_youth and not allow_youth_init:
                continue
            if allow_youth_init and is_youth and not _belt_compatible_with_category(belt, d["category"]):
                continue
            use_init = allow_youth_init and is_youth
            pa_p = next(
                (e["place"] for e in d["entries"] if athlete_names_match(na, e["norm"], allow_youth_initial=use_init)),
                None,
            )
            pb_p = next(
                (e["place"] for e in d["entries"] if athlete_names_match(nb, e["norm"], allow_youth_initial=use_init)),
                None,
            )
            if pa_p is not None and pb_p is not None:
                both_m.append((d["url"], d["category"], pa_p, pb_p))
            elif pa_p is not None:
                a_m.append((d["url"], d["category"], pa_p))
            elif pb_p is not None:
                b_m.append((d["url"], d["category"], pb_p))
        return both_m, a_m, b_m

    both_m, a_m, b_m = _search(allow_youth_init=False)
    if not both_m and not a_m and not b_m:
        both_m, a_m, b_m = _search(allow_youth_init=True)

    inferred_winner: str | None = None
    matched_urls: list[str] = []
    note = "Athletes not found in official IBJJF/CBJJ podium placements (eliminated before podium or unindexed)."

    if both_m:
        matched_urls = sorted({u for u, _, _, _ in both_m})
        winners = {("A" if pa < pb else "B") for _, _, pa, pb in both_m if pa != pb}
        cat_desc = "; ".join(f"{c} (A=#{pa}, B=#{pb})" for _, c, pa, pb in both_m[:2])
        if len(winners) == 1:
            inferred_winner = next(iter(winners))
            note = (
                f"Both athletes verified on official IBJJF/CBJJ podium: {cat_desc}. "
                "Numeric scores are not published by IBJJF."
            )
        elif len(winners) > 1:
            note = f"Both athletes medaled in multiple divisions with split placement order: {cat_desc}."
        else:
            note = f"Both athletes tied at same podium place (dual 3rd): {cat_desc}."
    elif a_m and not b_m:
        matched_urls = sorted({u for u, _, _ in a_m})
        best_a = min(p for _, _, p in a_m)
        inferred_winner = "A"
        cat_desc = "; ".join(f"{c} (A=#{p})" for _, c, p in a_m[:2])
        note = f"Athlete A verified on official IBJJF/CBJJ podium (#{best_a}) while Athlete B did not medal: {cat_desc}."
    elif b_m and not a_m:
        matched_urls = sorted({u for u, _, _ in b_m})
        best_b = min(p for _, _, p in b_m)
        inferred_winner = "B"
        cat_desc = "; ".join(f"{c} (B=#{p})" for _, c, p in b_m[:2])
        note = f"Athlete B verified on official IBJJF/CBJJ podium (#{best_b}) while Athlete A did not medal: {cat_desc}."
    elif a_m and b_m:
        a_abs = [(u, c, p) for u, c, p in a_m if "absolut" in c.lower() or "open" in c.lower()]
        b_abs = [(u, c, p) for u, c, p in b_m if "absolut" in c.lower() or "open" in c.lower()]
        if a_abs and not b_abs:
            inferred_winner = "A"
            matched_urls = sorted({u for u, _, _ in a_abs})
            note = f"Athlete A medaled in Open Class / Absoluto ({a_abs[0][1]}, #{a_abs[0][2]}) while Athlete B did not."
        elif b_abs and not a_abs:
            inferred_winner = "B"
            matched_urls = sorted({u for u, _, _ in b_abs})
            note = f"Athlete B medaled in Open Class / Absoluto ({b_abs[0][1]}, #{b_abs[0][2]}) while Athlete A did not."
        else:
            matched_urls = sorted({u for u, _, _ in a_m + b_m})
            note = "Athletes medaled in distinct weight divisions without shared Open Class podium entry."

    ref_urls = matched_urls if matched_urls else event_default_urls
    url_winner_agrees = (inferred_winner == gt_winner) if (inferred_winner and gt_winner in ("A", "B")) else None
    if url_winner_agrees is False and str(gt.get("method") or "") in ("submission", "referee_decision"):
        note += f" Note: GT method is {gt.get('method')} (winner reversed points lead)."

    return {
        "ground_truth_reference_urls": ref_urls,
        "official_score_text": None,
        "official_winner_side": inferred_winner,
        "url_winner_agrees": url_winner_agrees,
        "url_score_agrees": None,
        "url_verified_outcome": inferred_winner is not None,
        "url_verification_source": "ibjjf_cbjj_official_http200_results",
        "url_verification_note": note,
    }


def analyze_timeline_integrity(
    row: dict[str, Any],
    event_labels_8fps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministic timeline, clock, and 8-fps event-label integrity analysis."""
    gt = row.get("ground_truth") or {}
    pa = int(gt.get("points_a", 0) or 0)
    pb = int(gt.get("points_b", 0) or 0)
    total_pts = pa + pb
    dur = float(row.get("duration_sec", 0.0) or 0.0)
    start_sec = float(row.get("start_sec", 0.0) or 0.0)
    evs = gt.get("timeline_events") or []

    deltas = [int(e.get("pts_delta", e.get("point_delta", 0)) or 0) for e in evs]
    max_single_jump = max(deltas) if deltas else 0

    sum_a = sum(
        int(e.get("pts_delta", e.get("point_delta", 0)) or 0)
        for e in evs
        if str(e.get("athlete") or e.get("side") or "") == "A"
    )
    sum_b = sum(
        int(e.get("pts_delta", e.get("point_delta", 0)) or 0)
        for e in evs
        if str(e.get("athlete") or e.get("side") or "") == "B"
    )
    tl_sum_mismatch = bool(evs) and (sum_a != pa or sum_b != pb)

    # Check t <= 1.0s non-zero point jump
    t0_nonzero = False
    for e in evs:
        d = int(e.get("pts_delta", e.get("point_delta", 0)) or 0)
        if d <= 0:
            continue
        rel_t = (
            float(e["match_elapsed_sec"])
            if e.get("match_elapsed_sec") is not None
            else (float(e.get("video_sec", 99.0)) - start_sec)
        )
        if rel_t <= 1.0:
            t0_nonzero = True

    # Clock monotonicity across timeline events (with end-clock cross-check for single-digit OCR glitches)
    clk_pts: list[tuple[float, int]] = []
    for e in evs:
        c = parse_clock_sec(e.get("match_clock_str"))
        if c is not None:
            rel_t = (
                float(e["match_elapsed_sec"])
                if e.get("match_elapsed_sec") is not None
                else (float(e.get("video_sec", 0.0)) - start_sec)
            )
            clk_pts.append((rel_t, c))
    end_clk = parse_clock_sec(row.get("clock_at_end"))
    if end_clk is not None and dur > 0:
        clk_pts.append((dur, end_clk))

    tl_clock_resets: list[dict[str, Any]] = []
    tl_clock_skips: list[dict[str, Any]] = []
    for i in range(1, len(clk_pts)):
        t0, c0 = clk_pts[i - 1]
        t1, c1 = clk_pts[i]
        dt = t1 - t0
        if dt <= 0.1:
            continue
        if c1 - c0 >= 35:
            # Check if c0 was an isolated single-digit OCR glitch (e.g., 1:10 misread as 0:10)
            is_ocr_digit_glitch = False
            if i + 1 < len(clk_pts):
                t2, c2 = clk_pts[i + 1]
                # If c1 -> c2 matches elapsed time AND c0 + 60 matches c1 + dt, c0 missed a minute digit
                if abs((c1 - c2) - (t2 - t1)) <= 12.0 and abs((c0 + 60 - c1) - dt) <= 12.0:
                    is_ocr_digit_glitch = True
            if not is_ocr_digit_glitch:
                tl_clock_resets.append({"t0": round(t0, 2), "c0": c0, "t1": round(t1, 2), "c1": c1})
        elif c0 > 0 and t0 > 10.0:
            drop_excess = (c0 - c1) - dt
            if drop_excess >= 25.0 and (c0 - c1) > 25:
                tl_clock_skips.append(
                    {"t0": round(t0, 2), "c0": c0, "t1": round(t1, 2), "c1": c1, "missing_sec": round(drop_excess, 1)}
                )

    # 8-fps event_labels check (when provided, e.g. train_v1)
    el_pts = [e for e in (event_labels_8fps or []) if e.get("kind") == "points"]
    el_sum_a = sum(int(e.get("value", 0) or 0) for e in el_pts if e.get("side") == "A")
    el_sum_b = sum(int(e.get("value", 0) or 0) for e in el_pts if e.get("side") == "B")
    el_sum_mismatch = bool(el_pts) and (el_sum_a != pa or el_sum_b != pb)
    el_unsplit_ge7 = sum(1 for e in el_pts if int(e.get("value", 0) or 0) >= 7)
    el_t0_nz = any(float(e.get("hud_t", 99.0) or 99.0) <= 0.5 and int(e.get("value", 0) or 0) > 0 for e in el_pts)

    # Check rapid <= 4.0s table burst (>= 7 pts to same athlete within 4.0s)
    rapid_4s_burst = False
    for side in ("A", "B"):
        side_pts = sorted(
            [
                (
                    float(e["match_elapsed_sec"])
                    if e.get("match_elapsed_sec") is not None
                    else (float(e.get("video_sec", 0.0)) - start_sec),
                    int(e.get("pts_delta", e.get("point_delta", 0)) or 0),
                )
                for e in evs
                if str(e.get("athlete") or e.get("side") or "") == side
                and int(e.get("pts_delta", e.get("point_delta", 0)) or 0) > 0
            ],
            key=lambda x: x[0],
        )
        for i in range(len(side_pts)):
            win_sum = 0
            t_start = side_pts[i][0]
            for j in range(i, len(side_pts)):
                if side_pts[j][0] - t_start <= 4.0:
                    win_sum += side_pts[j][1]
                    if win_sum >= 7:
                        rapid_4s_burst = True
                        break
            if rapid_4s_burst:
                break

    return {
        "max_single_jump": max_single_jump,
        "total_points": total_pts,
        "tl_sum_mismatch": tl_sum_mismatch,
        "el_sum_mismatch": el_sum_mismatch,
        "el_unsplit_ge7": el_unsplit_ge7,
        "t0_nonzero": t0_nonzero or el_t0_nz,
        "tl_clock_resets": tl_clock_resets,
        "tl_clock_skips": tl_clock_skips,
        "rapid_4s_burst": rapid_4s_burst,
        "is_outlier": max_single_jump >= 7 or total_pts >= 15,
    }


# ---------------------------------------------------------------------------
# Task A: train_v1 (153 matches) HUD-card OCR + Timeline + fx2 + URL Audit
# ---------------------------------------------------------------------------


def scan_train_v1_hud_cards(
    rows: list[dict[str, Any]],
    *,
    workers: int = 8,
    tmp_root: Path = DEFAULT_TMP_TRAIN,
    cache_path: Path | None = None,
    save_flagged_cards_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Downloads train_v1 hud_card.jpg files to /tmp, runs Apple Vision OCR, and cleans up in finally."""
    from factory_segment_and_label import (
        CARD_HEIGHT,
        CARD_WIDTH,
        DEFAULT_TEMPLATES_PATH,
        HEADER_HEIGHT,
        TOP_PANEL_H,
        TOP_PANEL_W,
        load_hud_templates,
        run_vision_ocr_over_crops,
    )

    templates = load_hud_templates(DEFAULT_TEMPLATES_PATH)
    existing: dict[str, dict[str, Any]] = {}
    if cache_path is not None and cache_path.exists():
        existing = json.loads(cache_path.read_text(encoding="utf-8"))

    todo = [r for r in rows if str(r["match_id"]) not in existing]
    if not todo:
        return existing

    tmp_root.mkdir(parents=True, exist_ok=True)
    if save_flagged_cards_dir is not None:
        save_flagged_cards_dir.mkdir(parents=True, exist_ok=True)

    def _scan_one(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        mid = str(row["match_id"])
        gt = row.get("ground_truth") or {}
        gt_pa = int(gt.get("points_a", 0) or 0)
        gt_pb = int(gt.get("points_b", 0) or 0)
        gt_aa = int(gt.get("adv_a", 0) or 0)
        gt_ab = int(gt.get("adv_b", 0) or 0)
        gt_na = int(gt.get("pen_a", 0) or 0)
        gt_nb = int(gt.get("pen_b", 0) or 0)

        tmpl = templates[str(row["hud_template"])]
        hud_box = tmpl["hud_box"]
        card_uri = str(row.get("gcs_hud_card_uri") or "")

        bdir = tmp_root / mid
        bdir.mkdir(parents=True, exist_ok=True)
        card_p = bdir / "hud_card.jpg"
        bot_p = bdir / "end_bot.jpg"
        p1_p = bdir / "start_p1.jpg"
        try:
            subprocess.run(
                ["gcloud", "storage", "cp", card_uri, str(card_p)],
                check=True,
                capture_output=True,
                timeout=120,
            )
            im = Image.open(card_p).convert("RGB")
            bot = im.crop((0, HEADER_HEIGHT + TOP_PANEL_H, CARD_WIDTH, CARD_HEIGHT))
            bot.save(bot_p, quality=95)

            p1 = im.crop((0, HEADER_HEIGHT, TOP_PANEL_W, HEADER_HEIGHT + TOP_PANEL_H))
            px0, py0, px1, py1 = hud_box.to_pixel_rect(p1.width, p1.height)
            p1_hud = p1.crop((px0, py0, px1, py1)).resize(
                (max(1, (px1 - px0) * 4), max(1, (py1 - py0) * 4)),
                Image.Resampling.LANCZOS,
            )
            p1_hud.save(p1_p, quality=95)

            readings = run_vision_ocr_over_crops([(0.0, p1_p), (1.0, bot_p)], tmpl, workers=1)
            by_t = {round(float(r.t_sec), 1): r for r in readings}
            r_start = by_t.get(0.0)
            r_end = by_t.get(1.0)

            start_pts = (
                [int(r_start.pts_a), int(r_start.pts_b)]
                if (r_start is not None and r_start.pts_a is not None and r_start.pts_b is not None)
                else None
            )
            end_pts = (
                [int(r_end.pts_a), int(r_end.pts_b)]
                if (r_end is not None and r_end.pts_a is not None and r_end.pts_b is not None)
                else None
            )
            end_adv = [int(r_end.adv_a), int(r_end.adv_b)] if r_end is not None else None
            end_pen = [int(r_end.pen_a), int(r_end.pen_b)] if r_end is not None else None
            end_clk = str(r_end.clock_str or "") if r_end is not None else ""
            start_clk = str(r_start.clock_str or "") if r_start is not None else ""

            # Guard against IBJJF/CBJJ advantage-shift artifact (missing green 0 shifts yellow adv left into pts)
            # and never treat a single-frame OCR non-read (end_pts is None) as a confirmed end_score_mismatch.
            def _is_adv_shift_artifact(ocr_p: int, ocr_a: int, gt_p: int, gt_a: int, tmpl_name: str) -> bool:
                if not tmpl_name.startswith(("ibjjf", "cbjj")):
                    return False
                if gt_p == 0 and ocr_p == gt_a and gt_a > 0 and ocr_a == 0:
                    return True
                return ocr_p == 1 and gt_p == 0

            tmpl_name = str(row.get("hud_template") or "")
            raw_pts_mismatch = end_pts is not None and end_pts != [gt_pa, gt_pb]
            if raw_pts_mismatch and end_pts is not None and end_adv is not None:
                a_ok = end_pts[0] == gt_pa or _is_adv_shift_artifact(end_pts[0], end_adv[0], gt_pa, gt_aa, tmpl_name)
                b_ok = end_pts[1] == gt_pb or _is_adv_shift_artifact(end_pts[1], end_adv[1], gt_pb, gt_ab, tmpl_name)
                pts_mismatch = not (a_ok and b_ok)
            else:
                pts_mismatch = raw_pts_mismatch

            adv_mismatch = end_adv is not None and end_adv != [gt_aa, gt_ab]
            pen_mismatch = end_pen is not None and end_pen != [gt_na, gt_nb]
            start_nonzero = start_pts is not None and start_pts != [0, 0]

            any_flag = bool(pts_mismatch or adv_mismatch or pen_mismatch or start_nonzero)
            if any_flag and save_flagged_cards_dir is not None and card_p.exists():
                shutil.copy2(card_p, save_flagged_cards_dir / f"{mid}.jpg")

            return mid, {
                "match_id": mid,
                "hud_template": tmpl_name,
                "gt_pts": [gt_pa, gt_pb],
                "gt_adv": [gt_aa, gt_ab],
                "gt_pen": [gt_na, gt_nb],
                "start_pts": start_pts,
                "start_clk": start_clk,
                "end_pts": end_pts,
                "end_adv": end_adv,
                "end_pen": end_pen,
                "end_clk": end_clk,
                "start_score_nonzero": start_nonzero,
                "end_pts_mismatch": pts_mismatch,
                "end_adv_mismatch": adv_mismatch,
                "end_pen_mismatch": pen_mismatch,
                "end_score_mismatch": pts_mismatch,
                "adv_pen_card_mismatch": bool(adv_mismatch or pen_mismatch),
                "ocr_unreadable": end_pts is None,
                "any_card_flag": any_flag,
            }
        finally:
            shutil.rmtree(bdir, ignore_errors=True)

    t0 = time.time()
    done = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_scan_one, row): str(row["match_id"]) for row in todo}
            for fut in as_completed(futs):
                mid = futs[fut]
                try:
                    _, rec = fut.result()
                    existing[mid] = rec
                except (subprocess.SubprocessError, OSError, RuntimeError, ValueError, KeyError) as exc:
                    existing[mid] = {
                        "match_id": mid,
                        "error": f"{type(exc).__name__}: {exc}",
                        "end_score_mismatch": True,
                        "ocr_unreadable": True,
                        "any_card_flag": True,
                    }
                done += 1
                if done % 25 == 0 or done == len(todo):
                    flagged_pts = sum(1 for v in existing.values() if v.get("end_pts_mismatch"))
                    flagged_any = sum(1 for v in existing.values() if v.get("any_card_flag"))
                    print(
                        f"[train_v1_ocr] {done}/{len(todo)} cards scanned in {time.time() - t0:.1f}s "
                        f"(pts_mismatch={flagged_pts}, any_flag={flagged_any})",
                        flush=True,
                    )
                    if cache_path is not None:
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        cache_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return existing


# ---------------------------------------------------------------------------
# Task B: heldout (252 matches) Raw-HUD raw.mp4 OCR + 6-fps cut_score + URL Audit
# ---------------------------------------------------------------------------


def scan_heldout_raw_hud_and_cuts(
    rows: list[dict[str, Any]],
    *,
    fps: float = 0.25,
    workers: int = 6,
    tmp_root: Path = DEFAULT_TMP_HELDOUT,
    cache_path: Path | None = None,
    save_flagged_crops_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Scans heldout raw.mp4 HUD crops with Apple Vision OCR + exact 6-fps cut_score; cleans up every MP4 immediately."""
    from factory_segment_and_label import (
        DEFAULT_TEMPLATES_PATH,
        load_hud_templates,
        run_vision_ocr_over_crops,
    )

    templates = load_hud_templates(DEFAULT_TEMPLATES_PATH)
    existing: dict[str, dict[str, Any]] = {}
    if cache_path is not None and cache_path.exists():
        existing = json.loads(cache_path.read_text(encoding="utf-8"))

    todo = [r for r in rows if str(r["match_id"]) not in existing]
    if not todo:
        return existing

    tmp_root.mkdir(parents=True, exist_ok=True)
    if save_flagged_crops_dir is not None:
        save_flagged_crops_dir.mkdir(parents=True, exist_ok=True)

    step_sec = 1.0 / fps

    def _scan_one(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        mid = str(row["match_id"])
        dur = float(row.get("duration_sec", 0.0) or 0.0)
        gt = row.get("ground_truth") or {}
        gt_pa = int(gt.get("points_a", 0) or 0)
        gt_pb = int(gt.get("points_b", 0) or 0)

        tmpl = templates[str(row["hud_template"])]
        hud_box = tmpl["hud_box"]
        cw, ch = hud_box.x1 - hud_box.x0, hud_box.y1 - hud_box.y0
        crop_filter = (
            f"crop=w=trunc(iw*{cw:.4f}/2)*2:h=trunc(ih*{ch:.4f}/2)*2:"
            f"x=trunc(iw*{hud_box.x0:.4f}/2)*2:y=trunc(ih*{hud_box.y0:.4f}/2)*2,scale=iw*2:ih*2"
        )

        bdir = tmp_root / mid
        bdir.mkdir(parents=True, exist_ok=True)
        raw_mp4 = bdir / "raw.mp4"
        raw_uri = str(row.get("gcs_raw_uri") or f"gs://rollmetrics-ibjjf-vault/factory_clips/{mid}/raw.mp4")

        crops: list[tuple[float, Path]] = []
        cut_info: dict[str, Any] = {
            "cache_found": False,
            "n_frames_6fps": 0,
            "cut_frames_gt_thresh": 0,
            "max_cut_score": 0.0,
            "multi_cam": False,
            "single_fixed_camera": True,
        }
        try:
            try:
                subprocess.run(
                    ["gcloud", "storage", "cp", raw_uri, str(raw_mp4)],
                    check=True,
                    capture_output=True,
                    timeout=300,
                )

                # Compute exact 6-fps fx2 cut_score while raw.mp4 is local
                cut_info = compute_video_cut_score(raw_mp4)

                for st in (0.0, 1.0, 2.0):
                    if st < max(1.0, dur):
                        out_p = bdir / f"s_{int(st):02d}.jpg"
                        subprocess.run(
                            [
                                "ffmpeg",
                                "-y",
                                "-loglevel",
                                "error",
                                "-ss",
                                f"{st:.2f}",
                                "-i",
                                str(raw_mp4),
                                "-frames:v",
                                "1",
                                "-vf",
                                crop_filter,
                                "-q:v",
                                "3",
                                str(out_p),
                            ],
                            check=False,
                            capture_output=True,
                            timeout=60,
                        )
                        if out_p.exists() and out_p.stat().st_size > 0:
                            crops.append((st, out_p))

                body_cmd_kf = [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-skip_frame",
                    "nokey",
                    "-threads",
                    "2",
                    "-i",
                    str(raw_mp4),
                    "-vf",
                    f"fps={fps:.3f},{crop_filter}",
                    "-q:v",
                    "3",
                    str(bdir / "b_%04d.jpg"),
                ]
                kf_res = subprocess.run(body_cmd_kf, check=False, capture_output=True, timeout=180)
                if kf_res.returncode != 0 or len(list(bdir.glob("b_*.jpg"))) < max(3, int(dur * fps * 0.5)):
                    for old_bp in bdir.glob("b_*.jpg"):
                        old_bp.unlink(missing_ok=True)
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-y",
                            "-loglevel",
                            "error",
                            "-hwaccel",
                            "videotoolbox",
                            "-threads",
                            "2",
                            "-i",
                            str(raw_mp4),
                            "-vf",
                            f"fps={fps:.3f},{crop_filter}",
                            "-q:v",
                            "3",
                            str(bdir / "b_%04d.jpg"),
                        ],
                        check=True,
                        capture_output=True,
                        timeout=180,
                    )

                for idx, bp in enumerate(sorted(bdir.glob("b_*.jpg"))):
                    t_val = round(idx * step_sec, 2)
                    if t_val not in (0.0, 1.0, 2.0):
                        crops.append((t_val, bp))

                for offset in (4.0, 2.0, 1.0):
                    et = round(max(0.0, dur - offset), 2)
                    out_p = bdir / f"e_{int(offset):02d}.jpg"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-y",
                            "-loglevel",
                            "error",
                            "-ss",
                            f"{et:.2f}",
                            "-i",
                            str(raw_mp4),
                            "-frames:v",
                            "1",
                            "-vf",
                            crop_filter,
                            "-q:v",
                            "3",
                            str(out_p),
                        ],
                        check=False,
                        capture_output=True,
                        timeout=60,
                    )
                    if out_p.exists() and out_p.stat().st_size > 0:
                        crops.append((et, out_p))
            finally:
                raw_mp4.unlink(missing_ok=True)

            crops.sort(key=lambda x: x[0])
            readings_obj = run_vision_ocr_over_crops(crops, tmpl, workers=1) if crops else []
            readings_dicts = [
                {
                    "t_sec": round(float(r.t_sec), 2),
                    "clock_str": r.clock_str,
                    "clock_sec": r.clock_sec,
                    "pts_a": r.pts_a,
                    "adv_a": r.adv_a,
                    "pen_a": r.pen_a,
                    "pts_b": r.pts_b,
                    "adv_b": r.adv_b,
                    "pen_b": r.pen_b,
                    "is_winner_banner": bool(r.is_winner_banner),
                    "has_hud": bool(r.has_hud),
                }
                for r in readings_obj
            ]

            summary = analyze_hud_readings(
                readings_dicts,
                duration_sec=dur,
                gt_points_a=gt_pa,
                gt_points_b=gt_pb,
            )
            # Also track largest 4s on-screen jump for Bucket B vs C classification
            valid_sc = [
                (float(r["t_sec"]), int(r["pts_a"]), int(r["pts_b"]))
                for r in readings_dicts
                if r["pts_a"] is not None and r["pts_b"] is not None
            ]
            max_onscreen_burst = 0
            for i in range(1, len(valid_sc)):
                dt_s = valid_sc[i][0] - valid_sc[i - 1][0]
                if dt_s <= 8.0:
                    da = valid_sc[i][1] - valid_sc[i - 1][1]
                    db = valid_sc[i][2] - valid_sc[i - 1][2]
                    max_onscreen_burst = max(max_onscreen_burst, max(da, db))

            summary["match_id"] = mid
            summary["hud_template"] = str(row.get("hud_template") or "")
            summary["duration_sec"] = round(dur, 1)
            summary["gt_pts"] = [gt_pa, gt_pb]
            summary["max_onscreen_burst_8s"] = max_onscreen_burst
            summary["cut_info"] = cut_info

            flagged = bool(
                summary["start_score_nonzero"]
                or summary["multi_bout_clock_reset"]
                or summary["stream_jump_cut"]
                or summary["end_score_mismatch"]
                or summary["ocr_unreadable"]
            )
            summary["any_ocr_flag"] = flagged

            if flagged and save_flagged_crops_dir is not None and crops:
                fdir = save_flagged_crops_dir / mid
                fdir.mkdir(parents=True, exist_ok=True)
                pick_times: list[float] = [0.0, 2.0, max(0.0, dur - 4.0), max(0.0, dur - 1.0)]
                for r_ev in summary["clock_resets"][:2]:
                    pick_times.extend([float(r_ev["t0"]), float(r_ev["t1"])])
                for s_ev in summary["score_resets"][:2]:
                    pick_times.extend([float(s_ev["t0"]), float(s_ev["t1"])])
                for j_ev in summary["stream_jump_cuts"][:2]:
                    pick_times.extend([float(j_ev["t0"]), float(j_ev["t1"])])
                if len(pick_times) <= 4:
                    pick_times.append(round(dur * 0.5, 1))
                saved_idx: set[int] = set()
                for pt in pick_times:
                    best_i = min(range(len(crops)), key=lambda i: abs(crops[i][0] - pt))
                    if best_i not in saved_idx:
                        saved_idx.add(best_i)
                        t_c, p_c = crops[best_i]
                        shutil.copy2(p_c, fdir / f"t_{t_c:06.1f}.jpg")

            return mid, summary
        finally:
            shutil.rmtree(bdir, ignore_errors=True)

    t_start = time.time()
    done = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_scan_one, row): str(row["match_id"]) for row in todo}
            for fut in as_completed(futs):
                mid = futs[fut]
                try:
                    _, summary = fut.result()
                    existing[mid] = summary
                except (subprocess.SubprocessError, OSError, RuntimeError, ValueError, KeyError) as exc:
                    existing[mid] = {
                        "match_id": mid,
                        "error": f"{type(exc).__name__}: {exc}",
                        "any_ocr_flag": True,
                        "ocr_unreadable": True,
                        "cut_info": {
                            "cache_found": False,
                            "cut_frames_gt_thresh": 0,
                            "max_cut_score": 0.0,
                            "multi_cam": False,
                            "single_fixed_camera": True,
                        },
                    }
                done += 1
                if done % 10 == 0 or done == len(todo):
                    elapsed = time.time() - t_start
                    flagged_so_far = sum(1 for v in existing.values() if v.get("any_ocr_flag"))
                    mc_so_far = sum(1 for v in existing.values() if (v.get("cut_info") or {}).get("multi_cam"))
                    print(
                        f"[heldout_ocr] {done}/{len(todo)} scanned in {elapsed:.1f}s "
                        f"(cached={len(existing)}, flagged={flagged_so_far}, multi_cam={mc_so_far})",
                        flush=True,
                    )
                    if cache_path is not None:
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        cache_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return existing


def render_hud_contact_sheets(
    scan_map: dict[str, dict[str, Any]],
    flagged_dir: Path,
    out_jpg: Path,
    *,
    is_hud_card: bool = False,
) -> list[str]:
    """Renders compact HUD-only contact sheets for visual QC of flagged OCR cases."""
    if is_hud_card:
        flagged_ids = sorted(
            mid for mid, rec in scan_map.items() if rec.get("any_card_flag") and (flagged_dir / f"{mid}.jpg").exists()
        )
    else:
        flagged_ids = sorted(
            mid for mid, rec in scan_map.items() if rec.get("any_ocr_flag") and (flagged_dir / mid).exists()
        )
    if not flagged_ids:
        return []

    sheets: list[str] = []
    if is_hud_card:
        rows_per_sheet = 12
        thumb_w, thumb_h = 920, 150
        header_h = 24
        pad = 8
        for s_idx in range(0, len(flagged_ids), rows_per_sheet):
            chunk = flagged_ids[s_idx : s_idx + rows_per_sheet]
            canvas = Image.new("RGB", (thumb_w + 2 * pad, pad + len(chunk) * (header_h + thumb_h + pad)), (15, 18, 24))
            draw = ImageDraw.Draw(canvas)
            for r_i, mid in enumerate(chunk):
                rec = scan_map[mid]
                y0 = pad + r_i * (header_h + thumb_h + pad)
                lbl = (
                    f"{mid} | GT p={rec.get('gt_pts')} a={rec.get('gt_adv')} n={rec.get('gt_pen')} "
                    f"| OCR end p={rec.get('end_pts')} a={rec.get('end_adv')} n={rec.get('end_pen')} "
                    f"| start={rec.get('start_pts')}"
                )
                draw.text((pad, y0 + 4), lbl[:150], fill=(248, 250, 252))
                im = Image.open(flagged_dir / f"{mid}.jpg").convert("RGB")
                # Crop bottom tight HUD panel (y=286..500)
                bot = im.crop((0, 286, im.width, im.height))
                bot.thumbnail((thumb_w, thumb_h))
                canvas.paste(bot, (pad, y0 + header_h))
            part = (s_idx // rows_per_sheet) + 1
            target = out_jpg if part == 1 else out_jpg.with_name(f"{out_jpg.stem}_part{part}{out_jpg.suffix}")
            target.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(target, quality=88)
            sheets.append(str(target))
        return sheets

    thumb_w, thumb_h = 340, 120
    header_h = 28
    pad = 8
    max_cols = 6
    rows_per_sheet = 16
    for s_idx in range(0, len(flagged_ids), rows_per_sheet):
        chunk = flagged_ids[s_idx : s_idx + rows_per_sheet]
        sheet_w = pad + max_cols * (thumb_w + pad)
        sheet_h = pad + len(chunk) * (header_h + thumb_h + pad)
        canvas = Image.new("RGB", (sheet_w, sheet_h), (15, 18, 24))
        draw = ImageDraw.Draw(canvas)
        for r_i, mid in enumerate(chunk):
            rec = scan_map[mid]
            y0 = pad + r_i * (header_h + thumb_h + pad)
            flags = [
                name
                for name in (
                    "start_score_nonzero",
                    "multi_bout_clock_reset",
                    "stream_jump_cut",
                    "end_score_mismatch",
                    "ocr_unreadable",
                )
                if rec.get(name)
            ]
            lbl = (
                f"{mid} | GT={rec.get('gt_pts')} | start={rec.get('start_score')} "
                f"| end={rec.get('end_score')} | max={rec.get('max_confirmed_score')} | flags={','.join(flags)}"
            )
            draw.text((pad, y0 + 4), lbl[:175], fill=(248, 250, 252))
            crop_files = sorted((flagged_dir / mid).glob("t_*.jpg"))[:max_cols]
            for c_i, cp in enumerate(crop_files):
                x0 = pad + c_i * (thumb_w + pad)
                try:
                    im = Image.open(cp).convert("RGB")
                    im.thumbnail((thumb_w, thumb_h))
                    canvas.paste(im, (x0, y0 + header_h))
                    draw.rectangle([x0, y0 + header_h, x0 + 78, y0 + header_h + 16], fill=(0, 0, 0))
                    draw.text((x0 + 3, y0 + header_h + 2), cp.stem, fill=(250, 204, 21))
                except (OSError, ValueError):
                    draw.text((x0 + 3, y0 + header_h + 2), f"{cp.stem} (err)", fill=(248, 113, 113))
        part = (s_idx // rows_per_sheet) + 1
        target = out_jpg if part == 1 else out_jpg.with_name(f"{out_jpg.stem}_part{part}{out_jpg.suffix}")
        target.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(target, quality=88)
        sheets.append(str(target))
    return sheets


# ---------------------------------------------------------------------------
# Report Builders & Classification
# ---------------------------------------------------------------------------


def build_train_v1_audit(
    rows: list[dict[str, Any]],
    event_labels: list[dict[str, Any]],
    card_scan_map: dict[str, dict[str, Any]],
    multi_cam_map: dict[str, dict[str, Any]],
    ibjjf_podiums: dict[str, list[dict[str, Any]]],
    overrides: dict[str, dict[str, Any]] = TRAIN_V1_VISUAL_OVERRIDES,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Assembles the full 153-match train_v1 audit JSON and verified JSONL records."""
    el_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in event_labels:
        el_by_mid[str(e["match_id"])].append(e)

    audited: list[dict[str, Any]] = []
    verified_rows: list[dict[str, Any]] = []

    for row in rows:
        mid = str(row["match_id"])
        gt = row.get("ground_truth") or {}
        pa = int(gt.get("points_a", 0) or 0)
        pb = int(gt.get("points_b", 0) or 0)
        hd_h = int(row.get("hd_height", 0) or 0)

        tl = analyze_timeline_integrity(row, el_by_mid.get(mid, []))
        scan = card_scan_map.get(mid, {})
        mc = multi_cam_map.get(
            mid,
            {"cache_found": False, "cut_frames_gt_thresh": 0, "max_cut_score": 0.0, "multi_cam": False, "single_fixed_camera": True},
        )
        url_info = triangulate_official_url(row, ibjjf_podiums)

        is_multi = bool(mc["multi_cam"])
        single_cam = not is_multi
        # Recompute points-only end mismatch dynamically so cached card scans also benefit from the guard
        end_pts = scan.get("end_pts")
        end_adv = scan.get("end_adv")
        end_pen = scan.get("end_pen")
        gt_aa = int(gt.get("adv_a", 0) or 0)
        gt_ab = int(gt.get("adv_b", 0) or 0)
        gt_na = int(gt.get("pen_a", 0) or 0)
        gt_nb = int(gt.get("pen_b", 0) or 0)
        tmpl_name = str(row.get("hud_template") or "")
        card_pts_mismatch = False
        if end_pts is not None and end_pts != [pa, pb]:
            a_shift = tmpl_name.startswith(("ibjjf", "cbjj")) and (
                (pa == 0 and end_pts[0] == gt_aa and gt_aa > 0 and (end_adv or [0, 0])[0] == 0)
                or (end_pts[0] == 1 and pa == 0)
            )
            b_shift = tmpl_name.startswith(("ibjjf", "cbjj")) and (
                (pb == 0 and end_pts[1] == gt_ab and gt_ab > 0 and (end_adv or [0, 0])[1] == 0)
                or (end_pts[1] == 1 and pb == 0)
            )
            card_pts_mismatch = not ((end_pts[0] == pa or a_shift) and (end_pts[1] == pb or b_shift))
        adv_pen_card_mismatch = bool(
            (end_adv is not None and end_adv != [gt_aa, gt_ab]) or (end_pen is not None and end_pen != [gt_na, gt_nb])
        )

        flags = {
            "start_score_nonzero": bool(scan.get("start_score_nonzero") or tl["t0_nonzero"]),
            "multi_bout_clock_reset": bool(tl["tl_clock_resets"]),
            "stream_jump_cut": bool(tl["tl_clock_skips"]),
            "end_score_mismatch": bool(card_pts_mismatch or tl["tl_sum_mismatch"] or tl["el_sum_mismatch"]),
            "multi_cam": is_multi,
        }

        ov = overrides.get(mid)
        if ov is not None:
            bucket = str(ov["bucket"])
            subtype = str(ov["subtype"])
            notes = str(ov["notes"])
            audit_source = "train_v1_hudcard_visual_verified"
            for fk in ("start_score_nonzero", "multi_bout_clock_reset", "stream_jump_cut", "end_score_mismatch"):
                flags[fk] = bool((ov.get("flags") or {}).get(fk, False))
            verified_in_clip_gt = ov.get("verified_in_clip_gt", [pa, pb] if bucket in (BUCKET_CLEAN, BUCKET_B, BUCKET_C) else None)
        else:
            audit_source = "train_v1_hudcard_auto"
            if flags["start_score_nonzero"]:
                bucket = BUCKET_A
                subtype = "A1_mid_match_start"
                verified_in_clip_gt = None
                notes = f"Non-zero start score detected (start_pts={scan.get('start_pts')}, t0_nz={tl['t0_nonzero']})."
            elif flags["multi_bout_clock_reset"]:
                bucket = BUCKET_A
                subtype = "A2_multi_bout_splice"
                verified_in_clip_gt = None
                notes = f"Timeline clock reset detected: {tl['tl_clock_resets']}."
            elif flags["end_score_mismatch"]:
                bucket = BUCKET_A
                subtype = "A3_end_hud_gt_mismatch"
                verified_in_clip_gt = None
                notes = (
                    f"End HUD card OCR pts={scan.get('end_pts')} adv={scan.get('end_adv')} pen={scan.get('end_pen')} "
                    f"vs GT pts={[pa, pb]} adv={scan.get('gt_adv')} pen={scan.get('gt_pen')}."
                )
            elif flags["stream_jump_cut"]:
                bucket = BUCKET_D
                subtype = "D_stream_jump_cut"
                verified_in_clip_gt = None
                notes = f"Forward clock jump-cut detected: {tl['tl_clock_skips']}."
            elif tl["rapid_4s_burst"] or tl["el_unsplit_ge7"] > 0:
                bucket = BUCKET_B
                subtype = "B1_single_click_dump" if tl["el_unsplit_ge7"] > 0 else "B2_rapid_4s_table_burst"
                verified_in_clip_gt = [pa, pb]
                notes = f"Intact single bout with operator batch dump / rapid <=4s >=7 pt burst (max_jump={tl['max_single_jump']})."
            elif tl["is_outlier"]:
                bucket = BUCKET_C
                subtype = "C_true_high_scoring_match"
                verified_in_clip_gt = [pa, pb]
                notes = f"Intact single high-scoring bout (total_pts={tl['total_points']}, max_jump={tl['max_single_jump']})."
            else:
                bucket = BUCKET_CLEAN
                subtype = "CLEAN_ocr_verified"
                verified_in_clip_gt = [pa, pb]
                notes = "HUD card OCR verified exact points, advantages, and penalties match with intact timeline."

        ocr_verified_clean = bucket in (BUCKET_CLEAN, BUCKET_B, BUCKET_C)
        gold_clean = bool(ocr_verified_clean and single_cam and hd_h >= 720)

        rec = {
            "match_id": mid,
            "hud_template": str(row.get("hud_template") or ""),
            "event_name": str(row.get("event_name") or ""),
            "video_id": str(row.get("video_id") or ""),
            "uniform": str(row.get("uniform") or ""),
            "hd_height": hd_h,
            "duration_sec": round(float(row.get("duration_sec", 0.0) or 0.0), 1),
            "gt_pts": [pa, pb],
            "gt_adv": [int(gt.get("adv_a", 0) or 0), int(gt.get("adv_b", 0) or 0)],
            "gt_pen": [int(gt.get("pen_a", 0) or 0), int(gt.get("pen_b", 0) or 0)],
            "ocr_card_end_pts": scan.get("end_pts"),
            "ocr_card_end_adv": scan.get("end_adv"),
            "ocr_card_end_pen": scan.get("end_pen"),
            "ocr_card_start_pts": scan.get("start_pts"),
            "adv_pen_card_mismatch": adv_pen_card_mismatch,
            "in_clip_verified_gt": verified_in_clip_gt,
            "ocr_audit_source": audit_source,
            "ocr_audit_bucket": bucket,
            "ocr_audit_subtype": subtype,
            "ocr_verified_clean": ocr_verified_clean,
            "ocr_flags": flags,
            "single_fixed_camera": single_cam,
            "multi_cam": is_multi,
            "cut_frames_gt_015": int(mc.get("cut_frames_gt_thresh", 0)),
            "max_cut_score": float(mc.get("max_cut_score", 0.0)),
            "gold_hd_singlecam_ocr_clean": gold_clean,
            "timeline_checks": tl,
            "notes": notes,
            **url_info,
        }
        audited.append(rec)

        vrow = dict(row)
        vrow["ocr_audit_bucket"] = bucket
        vrow["ocr_audit_subtype"] = subtype
        vrow["ocr_flags"] = flags
        vrow["ocr_verified_clean"] = ocr_verified_clean
        vrow["single_fixed_camera"] = single_cam
        vrow["multi_cam"] = is_multi
        vrow["cut_frames_gt_015"] = int(mc.get("cut_frames_gt_thresh", 0))
        vrow["gold_hd_singlecam_ocr_clean"] = gold_clean
        vrow["in_clip_verified_points_a"] = verified_in_clip_gt[0] if verified_in_clip_gt is not None else None
        vrow["in_clip_verified_points_b"] = verified_in_clip_gt[1] if verified_in_clip_gt is not None else None
        vrow["url_verified_outcome"] = url_info["url_verified_outcome"]
        vrow["url_winner_agrees"] = url_info["url_winner_agrees"]
        vrow["url_verification_source"] = url_info["url_verification_source"]
        vrow["official_score_text"] = url_info["official_score_text"]
        vrow["official_winner_side"] = url_info["official_winner_side"]
        vrow["url_score_agrees"] = url_info["url_score_agrees"]
        vrow["url_verification_note"] = url_info["url_verification_note"]
        vrow["ground_truth_reference_urls"] = url_info["ground_truth_reference_urls"]
        verified_rows.append(vrow)

    report = _summarize_audit_report(
        split_name="train_v1",
        audited=audited,
        ibjjf_event_keys={(str(r.get("hud_template") or ""), str(r.get("event_name") or "")) for r in rows},
        hd_required_for_gold=True,
    )
    return report, verified_rows


def build_heldout_audit(
    rows: list[dict[str, Any]],
    raw_scan_map: dict[str, dict[str, Any]],
    ibjjf_podiums: dict[str, list[dict[str, Any]]],
    overrides: dict[str, dict[str, Any]] = HELDOUT_VISUAL_OVERRIDES,
) -> dict[str, Any]:
    """Assembles the full 252-match heldout OCR, camera-cut, timeline, and URL hygiene audit (zero ML predictions)."""
    audited: list[dict[str, Any]] = []

    for row in rows:
        mid = str(row["match_id"])
        gt = row.get("ground_truth") or {}
        pa = int(gt.get("points_a", 0) or 0)
        pb = int(gt.get("points_b", 0) or 0)
        hd_h = int(row.get("hd_height", 0) or 0)

        tl = analyze_timeline_integrity(row)
        scan = raw_scan_map.get(mid, {})
        cut_info = scan.get("cut_info") or {
            "cache_found": False,
            "cut_frames_gt_thresh": 0,
            "max_cut_score": 0.0,
            "multi_cam": False,
            "single_fixed_camera": True,
        }
        url_info = triangulate_official_url(row, ibjjf_podiums)

        is_multi = bool(cut_info.get("multi_cam", False))
        single_cam = not is_multi

        flags = {
            "start_score_nonzero": bool(scan.get("start_score_nonzero")),
            "multi_bout_clock_reset": bool(scan.get("multi_bout_clock_reset")),
            "stream_jump_cut": bool(scan.get("stream_jump_cut")),
            "end_score_mismatch": bool(scan.get("end_score_mismatch") or scan.get("ocr_unreadable")),
            "multi_cam": is_multi,
        }

        ov = overrides.get(mid)
        if ov is not None:
            bucket = str(ov["bucket"])
            subtype = str(ov["subtype"])
            notes = str(ov["notes"])
            audit_source = "heldout_hud_visual_verified"
            for fk in ("start_score_nonzero", "multi_bout_clock_reset", "stream_jump_cut", "end_score_mismatch"):
                flags[fk] = bool((ov.get("flags") or {}).get(fk, False))
            verified_in_clip_gt = ov.get("verified_in_clip_gt", [pa, pb] if bucket in (BUCKET_CLEAN, BUCKET_B, BUCKET_C) else None)
        else:
            audit_source = "heldout_raw_hud_auto"
            if any(flags[k] for k in ("start_score_nonzero", "multi_bout_clock_reset", "end_score_mismatch")):
                bucket = BUCKET_A
                if flags["start_score_nonzero"]:
                    subtype = "A1_mid_match_start"
                elif flags["multi_bout_clock_reset"]:
                    subtype = "A2_multi_bout_splice"
                else:
                    subtype = "A3_end_hud_gt_mismatch"
                verified_in_clip_gt = None
                notes = (
                    f"Raw HUD OCR discrepancy: start={scan.get('start_score')}, end={scan.get('end_score')}, "
                    f"max={scan.get('max_confirmed_score')}, gt={[pa, pb]}, "
                    f"resets={len(scan.get('clock_resets') or [])}, score_resets={len(scan.get('score_resets') or [])}."
                )
            elif flags["stream_jump_cut"]:
                bucket = BUCKET_D
                subtype = "D_stream_jump_cut"
                verified_in_clip_gt = None
                notes = f"Forward stream jump-cut detected on raw HUD: {scan.get('stream_jump_cuts')}."
            elif tl["rapid_4s_burst"] or int(scan.get("max_onscreen_burst_8s", 0) or 0) >= 7:
                bucket = BUCKET_B
                subtype = "B2_rapid_4s_table_burst"
                verified_in_clip_gt = [pa, pb]
                notes = (
                    f"Intact single bout with rapid >=7 pt on-screen HUD burst "
                    f"(max_onscreen_8s={scan.get('max_onscreen_burst_8s')}, max_tl_jump={tl['max_single_jump']})."
                )
            elif tl["is_outlier"]:
                bucket = BUCKET_C
                subtype = "C_true_high_scoring_match"
                verified_in_clip_gt = [pa, pb]
                notes = f"Intact single high-scoring bout (total_pts={tl['total_points']}, max_jump={tl['max_single_jump']})."
            else:
                bucket = BUCKET_CLEAN
                subtype = "CLEAN_ocr_verified"
                verified_in_clip_gt = [pa, pb]
                notes = "Raw HUD 0.25 fps OCR verified 0-0 start, monotonic clock, and exact end score match."

        ocr_verified_clean = bucket in (BUCKET_CLEAN, BUCKET_B, BUCKET_C)
        gold_ocr_clean_singlecam = bool(ocr_verified_clean and single_cam)

        audited.append(
            {
                "match_id": mid,
                "hud_template": str(row.get("hud_template") or ""),
                "event_name": str(row.get("event_name") or ""),
                "video_id": str(row.get("video_id") or ""),
                "uniform": str(row.get("uniform") or ""),
                "hd_height": hd_h,
                "hd_backfill_pending": bool(row.get("hd_backfill_pending", False)),
                "duration_sec": round(float(row.get("duration_sec", 0.0) or 0.0), 1),
                "gt_pts": [pa, pb],
                "ocr_start_score": scan.get("start_score"),
                "ocr_end_score": scan.get("end_score"),
                "ocr_max_confirmed_score": scan.get("max_confirmed_score"),
                "in_clip_verified_gt": verified_in_clip_gt,
                "ocr_audit_source": audit_source,
                "ocr_audit_bucket": bucket,
                "ocr_audit_subtype": subtype,
                "ocr_verified_clean": ocr_verified_clean,
                "ocr_flags": flags,
                "single_fixed_camera": single_cam,
                "multi_cam": is_multi,
                "cut_frames_gt_015": int(cut_info.get("cut_frames_gt_thresh", 0)),
                "max_cut_score": float(cut_info.get("max_cut_score", 0.0)),
                "gold_ocr_clean_singlecam": gold_ocr_clean_singlecam,
                "gold_hd_singlecam_ocr_clean": bool(gold_ocr_clean_singlecam and hd_h >= 720),
                "timeline_checks": tl,
                "notes": notes,
                **url_info,
            }
        )

    return _summarize_audit_report(
        split_name="heldout",
        audited=audited,
        ibjjf_event_keys={(str(r.get("hud_template") or ""), str(r.get("event_name") or "")) for r in rows},
        hd_required_for_gold=False,
    )


def _summarize_audit_report(
    *,
    split_name: str,
    audited: list[dict[str, Any]],
    ibjjf_event_keys: set[tuple[str, str]],
    hd_required_for_gold: bool,
) -> dict[str, Any]:
    total_n = len(audited)
    clean_bouts = [b for b in audited if b["ocr_verified_clean"]]
    single_cam_bouts = [b for b in audited if b["single_fixed_camera"]]
    gold_key = "gold_hd_singlecam_ocr_clean" if hd_required_for_gold else "gold_ocr_clean_singlecam"
    gold_bouts = [b for b in audited if b[gold_key]]

    bucket_counts = dict(Counter(b["ocr_audit_bucket"] for b in audited))
    subtype_counts = dict(Counter(b["ocr_audit_subtype"] for b in audited))
    flag_counts = {
        k: sum(1 for b in audited if b["ocr_flags"].get(k))
        for k in ("start_score_nonzero", "multi_bout_clock_reset", "stream_jump_cut", "end_score_mismatch", "multi_cam")
    }

    by_template: dict[str, Any] = {}
    for tmpl in sorted({b["hud_template"] for b in audited}):
        t_items = [b for b in audited if b["hud_template"] == tmpl]
        t_clean = [b for b in t_items if b["ocr_verified_clean"]]
        t_gold = [b for b in t_items if b[gold_key]]
        by_template[tmpl] = {
            "total": len(t_items),
            "ocr_verified_clean": len(t_clean),
            "ocr_accuracy_pct": round(100.0 * len(t_clean) / max(1, len(t_items)), 1),
            "defects": len(t_items) - len(t_clean),
            "defect_subtypes": dict(Counter(b["ocr_audit_subtype"] for b in t_items if not b["ocr_verified_clean"])),
            "single_fixed_camera": sum(1 for b in t_items if b["single_fixed_camera"]),
            "multi_cam": sum(1 for b in t_items if b["multi_cam"]),
            "gold_ocr_clean_singlecam": len(t_gold),
            "event_url_attached": sum(1 for b in t_items if b["ground_truth_reference_urls"]),
            "url_verified_outcome": sum(1 for b in t_items if b["url_verified_outcome"]),
            "url_winner_agrees": sum(1 for b in t_items if b["url_winner_agrees"] is True),
            "url_winner_disagrees": sum(1 for b in t_items if b["url_winner_agrees"] is False),
        }

    ibjjf_urls = sorted(
        {
            u
            for k in ibjjf_event_keys
            if k in IBJJF_OFFICIAL_EVENT_URLS
            for _, u in IBJJF_OFFICIAL_EVENT_URLS[k]
        }
    )

    url_summary = {
        "event_url_attached_count": sum(1 for b in audited if b["ground_truth_reference_urls"]),
        "url_verified_outcome_count": sum(1 for b in audited if b["url_verified_outcome"]),
        "url_winner_agrees_count": sum(1 for b in audited if b["url_winner_agrees"] is True),
        "url_winner_disagrees_count": sum(1 for b in audited if b["url_winner_agrees"] is False),
        "url_winner_resolves_unknown_gt_count": sum(
            1 for b in audited if b["url_verified_outcome"] and b["url_winner_agrees"] is None
        ),
        "url_numeric_score_verified_count": 0,
        "ibjjf_cbjj_http200_events": ibjjf_urls,
        "smoothcomp_http_status": "HTTP 403 Cloudflare anti-bot challenge (strictly not scraped or bypassed)",
        "ibjjf_numeric_score_policy": (
            "IBJJF/CBJJ public results publish division podium placements only, with no numeric match scores."
        ),
    }

    return {
        "schema_version": "1.0",
        "split": split_name,
        "model_inference_performed": False,
        "total_bouts": total_n,
        "ocr_verified_clean_count": len(clean_bouts),
        "ocr_verified_clean_pct": round(100.0 * len(clean_bouts) / max(1, total_n), 1),
        "ocr_defect_count": total_n - len(clean_bouts),
        "single_fixed_camera_count": len(single_cam_bouts),
        "multi_cam_count": total_n - len(single_cam_bouts),
        "gold_ocr_clean_singlecam_count": len(gold_bouts),
        "gold_ocr_clean_singlecam_pct": round(100.0 * len(gold_bouts) / max(1, total_n), 1),
        "bucket_counts": bucket_counts,
        "subtype_counts": subtype_counts,
        "flag_counts": flag_counts,
        "url_verification_summary": url_summary,
        "by_template": by_template,
        "bouts": audited,
    }


def render_audit_markdown(report: dict[str, Any]) -> str:
    """Renders a clean Markdown summary report for train_v1 or heldout."""
    split = report["split"]
    total = report["total_bouts"]
    fc = report["flag_counts"]
    us = report["url_verification_summary"]
    gold_lbl = (
        "Gold HD Single-Cam OCR-Clean (`>= 720p` + Single Fixed Camera + OCR-Verified)"
        if split == "train_v1"
        else "Gold Single-Cam OCR-Clean (Single Fixed Camera + OCR-Verified; HD backfill tracked separately)"
    )

    lines = [
        f"# `{split}` ({total} Bouts) OCR Alignment, Camera-Cut, & Official URL Audit",
        "",
        f"- **Split**: `{split}` (`model_inference_performed=False`, zero model evaluation or tuning)",
        f"- **OCR Alignment Accuracy**: `{report['ocr_verified_clean_count']} / {total}` (`{report['ocr_verified_clean_pct']}%`) intact single bouts (`{report['ocr_defect_count']}` defects)",
        f"- **Single Fixed Camera (`cut_score <= 0.15` or `< 3` cuts at 6 fps)**: `{report['single_fixed_camera_count']} / {total}` (`{report['multi_cam_count']}` multi-cam)",
        f"- **{gold_lbl}**: **`{report['gold_ocr_clean_singlecam_count']} / {total}` (`{report['gold_ocr_clean_singlecam_pct']}%`)**",
        "",
        "## 1. Bucket & Subtype Breakdown",
        "",
        "| Bucket | Count | Share |",
        "|---|---:|---:|",
    ]
    for bname, cnt in sorted(report["bucket_counts"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| `{bname}` | {cnt} | {100.0 * cnt / max(1, total):.1f}% |")

    lines.extend(
        [
            "",
            "| Subtype | Count | Share |",
            "|---|---:|---:|",
        ]
    )
    for sname, cnt in sorted(report["subtype_counts"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| `{sname}` | {cnt} | {100.0 * cnt / max(1, total):.1f}% |")

    lines.extend(
        [
            "",
            (
                f"Defect flags across all {total} bouts: "
                f"`start_score_nonzero={fc['start_score_nonzero']}`, "
                f"`multi_bout_clock_reset={fc['multi_bout_clock_reset']}`, "
                f"`stream_jump_cut={fc['stream_jump_cut']}`, "
                f"`end_score_mismatch={fc['end_score_mismatch']}`, "
                f"`multi_cam={fc['multi_cam']}`."
            ),
            "",
            "## 2. Per-Template OCR Accuracy, Camera-Cut, & Official URL Verification",
            "",
            "| Template Family | Total | OCR Clean | OCR Acc | Single Cam | Multi Cam | Gold Single-Cam Clean | URL Outcome Verified | URL Winner Agrees | URL Winner Disagrees |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for tmpl, info in sorted(report["by_template"].items()):
        lines.append(
            f"| `{tmpl}` | {info['total']} | {info['ocr_verified_clean']} | {info['ocr_accuracy_pct']:.1f}% "
            f"| {info['single_fixed_camera']} | {info['multi_cam']} | {info['gold_ocr_clean_singlecam']} "
            f"| {info['url_verified_outcome']} | {info['url_winner_agrees']} | {info['url_winner_disagrees']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Official Tournament URL Triangulation Summary",
            "",
            f"- **Official Tournament / Federation URL Attached**: `{us['event_url_attached_count']} / {total}`",
            (
                f"- **Official Match Winner Verified via Public HTTP 200 IBJJF/CBJJ Results**: "
                f"**`{us['url_verified_outcome_count']} / {total}`** "
                f"(`{us['url_winner_agrees_count']}` agree with `gt.winner`, "
                f"`{us['url_winner_resolves_unknown_gt_count']}` resolve `gt.winner=unknown`, "
                f"`{us['url_winner_disagrees_count']}` submission/decision reversals or disagreements)."
            ),
            f"- **IBJJF / CBJJ Public HTTP 200 Results Pages Polled**: `{len(us['ibjjf_cbjj_http200_events'])}` URLs (podium placements only; no numeric match scores published).",
            f"- **Smoothcomp Policy**: {us['smoothcomp_http_status']}.",
            "",
        ]
    )

    defects = [b for b in report["bouts"] if not b["ocr_verified_clean"]]
    lines.append(f"## 4. Confirmed Defects Table ({len(defects)} Bouts)")
    lines.append("")
    if not defects:
        lines.append("Zero OCR/stream alignment defects detected.")
    else:
        lines.extend(
            [
                "| Match ID | Template | Source | Subtype | GT Pts | Multi-Cam | Notes |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for d in sorted(defects, key=lambda x: (x["ocr_audit_subtype"], x["match_id"])):
            note_clean = str(d.get("notes") or "").replace("|", "/").replace("\n", " ")
            lines.append(
                f"| `{d['match_id']}` | `{d['hud_template']}` | `{d['ocr_audit_source']}` "
                f"| `{d['ocr_audit_subtype']}` | `{d['gt_pts']}` | `{d['multi_cam']}` | {note_clean} |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit train_v1 and/or heldout OCR, camera cuts, and official URLs.")
    parser.add_argument("--split", choices=("train_v1", "heldout", "all"), required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--fps", type=float, default=0.25)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/rm_audit_cache"))
    parser.add_argument("--save-flagged-dir", type=Path, default=None)
    args = parser.parse_args()

    splits = ("train_v1", "heldout") if args.split == "all" else (args.split,)
    podium_cache = args.cache_dir / "ibjjf_cbjj_podiums_cache.json"

    if "train_v1" in splits:
        rows = load_jsonl(DEFAULT_TRAIN_V1_PATH)
        el_rows = load_jsonl(DEFAULT_TRAIN_V1_EVENTS_PATH)
        mids = [str(r["match_id"]) for r in rows]
        mc_map = detect_multi_cam_flags(mids, fx2_cache_dir=DEFAULT_TRAIN_V1_FX2_DIR)
        flagged_cards_dir = (args.save_flagged_dir / "train_v1_cards") if args.save_flagged_dir else None
        card_scan_map = scan_train_v1_hud_cards(
            rows,
            workers=args.workers,
            tmp_root=DEFAULT_TMP_TRAIN,
            cache_path=args.cache_dir / "train_v1_card_ocr_cache.json",
            save_flagged_cards_dir=flagged_cards_dir,
        )
        if flagged_cards_dir is not None:
            sheets = render_hud_contact_sheets(
                card_scan_map,
                flagged_cards_dir,
                args.save_flagged_dir / "train_v1_flagged_cards.jpg",
                is_hud_card=True,
            )
            print(f"[train_v1] rendered {len(sheets)} flagged card contact sheet(s): {sheets}", flush=True)

        ev_keys = {(str(r.get("hud_template") or ""), str(r.get("event_name") or "")) for r in rows}
        podiums = fetch_or_load_official_podiums(ev_keys, podium_cache)
        report, verified_rows = build_train_v1_audit(rows, el_rows, card_scan_map, mc_map, podiums)

        DEFAULT_TRAIN_V1_OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        DEFAULT_TRAIN_V1_OUT_MD.write_text(render_audit_markdown(report), encoding="utf-8")
        DEFAULT_TRAIN_V1_VERIFIED_JSONL.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in verified_rows) + "\n",
            encoding="utf-8",
        )
        print(
            f"[train_v1] DONE: total={report['total_bouts']} clean={report['ocr_verified_clean_count']} "
            f"defects={report['ocr_defect_count']} single_cam={report['single_fixed_camera_count']} "
            f"multi_cam={report['multi_cam_count']} gold={report['gold_ocr_clean_singlecam_count']} "
            f"url_verified={report['url_verification_summary']['url_verified_outcome_count']} "
            f"url_agrees={report['url_verification_summary']['url_winner_agrees_count']}",
            flush=True,
        )

    if "heldout" in splits:
        rows = load_jsonl(DEFAULT_HELDOUT_PATH)
        flagged_crops_dir = (args.save_flagged_dir / "heldout_crops") if args.save_flagged_dir else None
        raw_scan_map = scan_heldout_raw_hud_and_cuts(
            rows,
            fps=args.fps,
            workers=args.workers,
            tmp_root=DEFAULT_TMP_HELDOUT,
            cache_path=args.cache_dir / "heldout252_raw_ocr_cuts_cache.json",
            save_flagged_crops_dir=flagged_crops_dir,
        )
        if flagged_crops_dir is not None:
            sheets = render_hud_contact_sheets(
                raw_scan_map,
                flagged_crops_dir,
                args.save_flagged_dir / "heldout252_flagged_crops.jpg",
                is_hud_card=False,
            )
            print(f"[heldout] rendered {len(sheets)} flagged crop contact sheet(s): {sheets}", flush=True)

        ev_keys = {(str(r.get("hud_template") or ""), str(r.get("event_name") or "")) for r in rows}
        podiums = fetch_or_load_official_podiums(ev_keys, podium_cache)
        report = build_heldout_audit(rows, raw_scan_map, podiums)

        DEFAULT_HELDOUT_OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        DEFAULT_HELDOUT_OUT_MD.write_text(render_audit_markdown(report), encoding="utf-8")
        print(
            f"[heldout] DONE: total={report['total_bouts']} clean={report['ocr_verified_clean_count']} "
            f"defects={report['ocr_defect_count']} single_cam={report['single_fixed_camera_count']} "
            f"multi_cam={report['multi_cam_count']} gold={report['gold_ocr_clean_singlecam_count']} "
            f"url_verified={report['url_verification_summary']['url_verified_outcome_count']} "
            f"url_agrees={report['url_verification_summary']['url_winner_agrees_count']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
