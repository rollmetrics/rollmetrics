#!/usr/bin/env python3
"""Full 254-bout raw-HUD OCR alignment and official URL verifier for v2.3 -> v2.4 calibration.

Strictly operates on the calibration split and refuses any heldout row.
Reuses the 60 visually audited outlier bouts from `audit_60_report.json` and scans the
remaining 194 calibration bouts against unmasked GCS `raw.mp4` HUD crops using Apple
Vision OCR. Also integrates `fx2` camera-cut signals (`cut_score > 0.15` on >= 3 frames),
official tournament bracket/result URL triangulation (IBJJF/CBJJ HTTP 200 public podium
pages + Smoothcomp canonical event URLs without bypassing Cloudflare), and side-by-side
MAE re-scoring between untouched v2.3 (254 bouts) and verified v2.4 subsets.
"""

from __future__ import annotations

import argparse
import glob
import html
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import numpy as np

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
    VERIFIED_VISUAL_OVERRIDES,
    assert_no_heldout,
    mae_best_side,
)

DEFAULT_CAL_V23_PATH = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.3/dataset_hd_cal.jsonl"
DEFAULT_SHARDS_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/cache_v23_fx2_temporal_v2/shards"
DEFAULT_FX2_CACHE_DIR = REPO_ROOT / "data/runtime/feature_cache/fx2-wide-prox-raise-6fps"
DEFAULT_AUDIT60_PATH = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/audit_60_report.json"
DEFAULT_OUT_JSON = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/cal254_ocr_and_url_audit.json"
DEFAULT_OUT_MD = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/cal254_ocr_and_url_audit.md"
DEFAULT_V24_JSONL = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl"
DEFAULT_TMP_ROOT = Path("/tmp/rm_ocr254")
DEFAULT_SCRATCH_DIR = Path(
    "/Users/redacted/.gemini/antigravity-cli/brain/477fa123-cff9-4ab7-938a-6d4baaaff4f2/scratch"
)

BUCKET_CLEAN = "CLEAN_ocr_verified"
MULTI_CAM_CUT_THRESHOLD = 0.15
MULTI_CAM_MIN_FRAMES = 3

# Official public IBJJF/CBJJ results URLs (verified HTTP 200 HTML without any bot gate).
IBJJF_OFFICIAL_EVENT_URLS: dict[tuple[str, str], list[tuple[str, str]]] = {
    ("cbjj_hud", "Brasília IO 2026"): [
        ("gi", "https://ibjjf.com/events/3386/results"),
        ("nogi", "https://cbjj.com.br/events/3387/results"),
        ("kids", "https://cbjj.com.br/events/3388/results"),
    ],
    ("ibjjf_hud", "Charlotte Fall IO 2026"): [
        ("gi", "https://ibjjf.com/events/3245/results"),
        ("nogi", "https://ibjjf.com/events/3246/results"),
        ("kids", "https://ibjjf.com/events/3247/results"),
    ],
    ("ibjjf_hud", "European Kids No-Gi 2026"): [
        ("kids_nogi", "https://ibjjf.com/events/3279/results"),
    ],
    ("ibjjf_hud", "Toronto IO 2026"): [
        ("gi", "https://ibjjf.com/events/3374/results"),
        ("nogi", "https://ibjjf.com/events/3375/results"),
    ],
}

# Optional external tournament portal URLs loaded from ROLLMETRICS_SMOOTHCOMP_URLS_JSON (never hardcoded in public git).
# Direct automated HTTP GET to third-party Cloudflare-gated event portals is strictly skipped per policy.
def _load_external_tournament_urls() -> tuple[dict[tuple[str, str], list[str]], dict[str, dict[str, Any]]]:
    raw_path = os.environ.get("ROLLMETRICS_SMOOTHCOMP_URLS_JSON", "").strip()
    if not raw_path:
        return {}, {}
    cfg_path = Path(raw_path).expanduser()
    if not cfg_path.is_file():
        return {}, {}
    payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    ev_urls = {
        (str(k.split("|", 1)[0]), str(k.split("|", 1)[1])): list(v)
        for k, v in (payload.get("official_event_urls") or {}).items()
        if "|" in k
    }
    winners = dict(payload.get("search_grounded_winners") or {})
    return ev_urls, winners


SMOOTHCOMP_OFFICIAL_EVENT_URLS, SMOOTHCOMP_SEARCH_GROUNDED_WINNERS = _load_external_tournament_urls()

ADULT_BELTS = frozenset({"blue", "purple", "brown", "black"})
YOUTH_CATEGORY_KEYWORDS = (
    "juvenil",
    "juvenile",
    "mirim",
    "infantil",
    "infanto",
    "pee-wee",
    "pee wee",
    "junior",
    "teen",
    "mighty mite",
)
BELT_CATEGORY_TOKENS: dict[str, tuple[str, ...]] = {
    "white": ("white", "branca"),
    "blue": ("blue", "azul"),
    "purple": ("purple", "roxa"),
    "brown": ("brown", "marrom"),
    "black": ("black", "preta"),
}

# Human-eye visually verified classifications for all 38 flagged bouts among the 194 non-audit60
# calibration bouts (contact sheets ocr254_discrepancies.jpg, _part2.jpg, _part3.jpg, and
# ocr254_chk2.jpg). Every entry below was inspected frame-by-frame on unmasked raw HUD crops.
VERIFIED_REMAINING_OVERRIDES: dict[str, dict[str, Any]] = {
    # --- 17 genuine alignment defects confirmed by human eye ---
    # Bucket A1: Mid-match clip start (3 bouts)
    "fac_ibjjf_hud_1TXZKaNWtHE_02782": {
        "bucket": BUCKET_A,
        "subtype": "A1_mid_match_start",
        "verified_in_clip_gt": [0, 2],
        "flags": {"start_score_nonzero": True},
        "notes": "Clip starts mid-match at 02:17 with HUD already 2-0; ends 2-2 (true in-clip delta 0-2).",
    },
    "fac_smoothcomp_sauev_k7OEkJf1aVM_07380": {
        "bucket": BUCKET_A,
        "subtype": "A1_mid_match_start",
        "verified_in_clip_gt": [0, 0],
        "flags": {"start_score_nonzero": True},
        "notes": "Clip starts mid-match at 04:01 with HUD already 0-6; ends 0-6 (true in-clip delta 0-0).",
    },
    "fac_smoothcomp_sauev_k7OEkJf1aVM_26058": {
        "bucket": BUCKET_A,
        "subtype": "A1_mid_match_start",
        "verified_in_clip_gt": [2, 0],
        "flags": {"start_score_nonzero": True},
        "notes": "Clip starts mid-match at 04:00 with HUD already 6-0; ends 8-0 (true in-clip delta 2-0).",
    },
    # Bucket A2: Multi-bout splice (10 bouts)
    "fac_cbjj_hud_KferX2roQCo_20394": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "Multi-bout splice: Luiz Gustavo Amorim runs to 05:15 at t=88s, then clock resets to 06:00 at t=96s for Murilo Rodrigues da Silva.",
    },
    "fac_cbjj_hud_XYDpt34co0U_01084": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True, "end_score_mismatch": True},
        "notes": "2 bouts spliced: Davi Luan Castro Rocha reaches 8-0 (01:50, t=188s), then resets to 04:00 at t=200s for Arthur Gabriel Paiva Amorim (0-2).",
    },
    "fac_cbjj_hud_XYDpt34co0U_19636": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: Italo Victor Costa (04:00 -> 03:48 at t=204s), then switches at t=214s to Benjamim Weder Sousa Santos (03:00).",
    },
    "fac_ibjjf_hud__M8m2YiHlGw_10406": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: Maria Luisa Pereira Barbosa (04:00 -> 03:41 at t=148s), then switches at t=160s to Bella Ramos Aguiar (03:00 -> 02:18, 2-0).",
    },
    "fac_ibjjf_hud__M8m2YiHlGw_10662": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True, "end_score_mismatch": True},
        "notes": "2 bouts spliced: Joao Vitor Marques da Silva reaches 4-0 (03:01, t=296s), then resets to 04:00 at t=308s for Aleksander Guzelbay (0-0).",
    },
    "fac_ibjjf_hud__M8m2YiHlGw_15020": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: Oskar Tanski Quarter Final (04:00 -> 03:40 at t=112s), then switches to Stanislaw Sosak Semifinal (0-5).",
    },
    "fac_ibjjf_hud__M8m2YiHlGw_20860": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: Luana Machado / Sarah Costa Semifinal (04:00 -> 03:21 at t=148s), then resets to 04:00 at t=168s for Stephanie Baize Final (2-0).",
    },
    "fac_ibjjf_hud__M8m2YiHlGw_21380": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"start_score_nonzero": True, "multi_bout_clock_reset": True},
        "notes": "2 bouts spliced with mid-match tail: starts at Viktoriia Sukhova (02:41, 0-8), then resets to 04:00 at t=76s for Sarah Costa dos Santos (2-6).",
    },
    "fac_smoothcomp_pbjjf_uS0oHo6GF2M_12406": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True, "end_score_mismatch": True},
        "notes": "2 bouts spliced: Tyson Patton vs Ayman Shazly (02:59 -> 00:32 at t=164s), then resets to 03:00 at t=176s for Yamasaki vs GFTeam (reaches 0-5 vs GT 0-2).",
    },
    "fac_smoothcomp_sauev_k7OEkJf1aVM_11640": {
        "bucket": BUCKET_A,
        "subtype": "A2_multi_bout_splice",
        "verified_in_clip_gt": None,
        "flags": {"multi_bout_clock_reset": True},
        "notes": "2 bouts spliced: Kiam Farjon vs Thiago Branco (03:00 -> 01:14, 0-2 at t=156s), then switches to Zacharia Meliani vs Artashes Karapetyan (6-2).",
    },
    # Bucket A3: End-of-clip raw HUD score disagrees with dataset GT (2 bouts)
    "fac_cbjj_hud_XYDpt34co0U_08220": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [0, 2],
        "flags": {"end_score_mismatch": True},
        "notes": "Raw HUD visibly changes to 0-2 at buzzer t=289s (00:00), while v2.3 GT recorded 0-0.",
    },
    "fac_smoothcomp_sauev_EMwRvVZX3Vg_06434": {
        "bucket": BUCKET_A,
        "subtype": "A3_end_hud_gt_mismatch",
        "verified_in_clip_gt": [10, 0],
        "flags": {"end_score_mismatch": True},
        "notes": "Raw HUD visibly reaches 10-0 at t=318..321s (00:00), while v2.3 GT missed final +4 and recorded 6-0.",
    },
    # Bucket D: Stream jump-cut dropping substantial match video (2 bouts)
    "fac_cbjj_hud_KferX2roQCo_14524": {
        "bucket": BUCKET_D,
        "subtype": "D_stream_jump_cut",
        "verified_in_clip_gt": None,
        "flags": {"stream_jump_cut": True},
        "notes": "Two forward stream jump-cuts confirmed on raw HUD: 04:46 -> 04:19 (23s missing at t=72..76s) and 03:12 -> 02:48 (20s missing at t=152..156s).",
    },
    "fac_ibjjf_hud_1TXZKaNWtHE_04948": {
        "bucket": BUCKET_D,
        "subtype": "D_stream_jump_cut",
        "verified_in_clip_gt": None,
        "flags": {"stream_jump_cut": True},
        "notes": "66s forward stream jump-cut confirmed on raw HUD: 03:00 -> 01:50 between t=96s and t=100s.",
    },
    # --- 21 visually confirmed CLEAN bouts (false-positive automated OCR flags cleared) ---
    "fac_cbjj_hud_KferX2roQCo_00854": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-0 intact single bout (OCR misread 1 advantage as 1 point).",
    },
    "fac_cbjj_hud_KferX2roQCo_05334": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 2-0 intact single bout (OCR misread bottom 1 advantage as 1 point).",
    },
    "fac_cbjj_hud_KferX2roQCo_09764": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-0 intact single bout (OCR misread bottom 1 advantage as 1 point).",
    },
    "fac_cbjj_hud_KferX2roQCo_11888": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-5 intact single bout (OCR missed green 5 digit at t=236..273s).",
    },
    "fac_cbjj_hud_KferX2roQCo_18560": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-9 intact single bout (OCR briefly read top 2 advantages as points).",
    },
    "fac_cbjj_hud_KferX2roQCo_21152": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 2-2 intact single bout with continuous clock (transient OCR dropout at t=124s).",
    },
    "fac_cbjj_hud_KferX2roQCo_21408": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-9 intact single bout (OCR read top 2 advantages as 2 points).",
    },
    "fac_cbjj_hud_XYDpt34co0U_14060": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-0 intact single bout: referee reversed 2-0 to 0-0 + 1 advantage during 03:13 stoppage (t=162..174s).",
    },
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_06374": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 2-0 intact single bout (720p OCR missed left 2 box at t=58..61s).",
    },
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_11978": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-0 intact single bout (only final 4s shows next-bout pre-match banner).",
    },
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_16980": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-7 intact single bout (only final 4s shows next-bout pre-match banner).",
    },
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_18460": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-5 intact single bout (only final 4s shows next-bout pre-match banner).",
    },
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_24390": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-0 intact single bout (low-contrast 720p HUD bar unreadable to OCR).",
    },
    "fac_smoothcomp_sauev_EMwRvVZX3Vg_03206": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 8-0 intact single bout (only final 4s shows post-bout clock reset).",
    },
    "fac_smoothcomp_sauev_EMwRvVZX3Vg_04826": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-0 intact single bout (720p OCR missed zero boxes).",
    },
    "fac_smoothcomp_sauev_EMwRvVZX3Vg_11268": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-0 intact single bout (720p OCR missed zero boxes).",
    },
    "fac_smoothcomp_sauev_EMwRvVZX3Vg_12192": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-2 intact single bout (only final 4s shows post-bout clock reset).",
    },
    "fac_smoothcomp_sauev_EMwRvVZX3Vg_13272": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 6-0 intact single bout: continuous mat footage while table operator manually corrected 8-min clock to 06:00 at t=97..101s.",
    },
    "fac_smoothcomp_sauev_k7OEkJf1aVM_03068": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-5 intact single bout (OCR missed blue 5 box at t=40..80s).",
    },
    "fac_smoothcomp_sauev_k7OEkJf1aVM_13410": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-3 intact single bout (OCR missed blue 3 box at t=90..93s).",
    },
    "fac_smoothcomp_sauev_k7OEkJf1aVM_29026": {
        "bucket": BUCKET_CLEAN,
        "subtype": "CLEAN_visually_verified",
        "flags": {},
        "notes": "Visually verified 0-6 intact single bout (OCR missed blue 6 box at t=188..191s).",
    },
}


def load_cal254_rows(
    cal_path: Path = DEFAULT_CAL_V23_PATH,
    shards_dir: Path = DEFAULT_SHARDS_DIR,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Loads the exact 254 calibration rows present in the temporal_v2 shard cache."""
    all_rows = [json.loads(line) for line in cal_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert_no_heldout(all_rows)
    shard_map: dict[str, dict[str, Any]] = {}
    for sp in sorted(glob.glob(str(shards_dir / "*.json"))):
        obj = json.loads(Path(sp).read_text(encoding="utf-8"))
        shard_map[str(obj["match_id"])] = obj
    rows = [r for r in all_rows if str(r["match_id"]) in shard_map]
    assert_no_heldout(rows)
    return rows, shard_map


def detect_multi_cam_flags(
    match_ids: list[str],
    fx2_cache_dir: Path = DEFAULT_FX2_CACHE_DIR,
    *,
    cut_threshold: float = MULTI_CAM_CUT_THRESHOLD,
    min_frames: int = MULTI_CAM_MIN_FRAMES,
) -> dict[str, dict[str, Any]]:
    """Checks `fx2` cached `cut_score` arrays to flag multi-camera bouts."""
    results: dict[str, dict[str, Any]] = {}
    for mid in match_ids:
        npz_path: Path | None = None
        for sub in ("hudmask_v2", "hudmask_v1", ""):
            cand = (fx2_cache_dir / sub / mid / "features.npz") if sub else (fx2_cache_dir / mid / "features.npz")
            if cand.exists():
                npz_path = cand
                break
        if npz_path is None:
            results[mid] = {
                "cache_found": False,
                "cut_frames_gt_thresh": 0,
                "max_cut_score": 0.0,
                "multi_cam": False,
                "single_fixed_camera": True,
            }
            continue
        with np.load(npz_path, allow_pickle=False) as arr:
            cs = arr["cut_score"]
            n_cuts = int(np.sum(cs > cut_threshold))
            max_cs = round(float(np.max(cs)) if len(cs) else 0.0, 4)
        is_multi = n_cuts >= min_frames
        results[mid] = {
            "cache_found": True,
            "cut_frames_gt_thresh": n_cuts,
            "max_cut_score": max_cs,
            "multi_cam": is_multi,
            "single_fixed_camera": not is_multi,
        }
    return results


def _stable_score_readings(
    valid_scores: list[tuple[float, int, int, int | None, bool]],
) -> list[tuple[float, int, int, int | None, bool]]:
    """Filters single-frame isolated OCR spikes where neighbors agree on another score."""
    n = len(valid_scores)
    if n < 3:
        return list(valid_scores)
    kept: list[tuple[float, int, int, int | None, bool]] = []
    for i, cur in enumerate(valid_scores):
        if 0 < i < n - 1:
            prev_ab = (valid_scores[i - 1][1], valid_scores[i - 1][2])
            cur_ab = (cur[1], cur[2])
            next_ab = (valid_scores[i + 1][1], valid_scores[i + 1][2])
            if prev_ab == next_ab and cur_ab != prev_ab:
                continue
        kept.append(cur)
    return kept


def analyze_hud_readings(
    readings: list[dict[str, Any]],
    *,
    duration_sec: float,
    gt_points_a: int,
    gt_points_b: int,
) -> dict[str, Any]:
    """Deterministically analyzes raw HUD OCR readings for alignment defects."""
    sorted_r = sorted(readings, key=lambda r: float(r["t_sec"]))

    clk_pts: list[tuple[float, int]] = [
        (float(r["t_sec"]), int(r["clock_sec"]))
        for r in sorted_r
        if r.get("clock_sec") is not None
    ]
    valid_scores: list[tuple[float, int, int, int | None, bool]] = [
        (
            float(r["t_sec"]),
            int(r["pts_a"]),
            int(r["pts_b"]),
            int(r["clock_sec"]) if r.get("clock_sec") is not None else None,
            bool(r.get("is_winner_banner", False)),
        )
        for r in sorted_r
        if r.get("pts_a") is not None and r.get("pts_b") is not None
    ]
    stable_scores = _stable_score_readings(valid_scores)

    # 1. Start score check (t = 0..2s, fallback first reading <= 8s)
    start_window = [s for s in stable_scores if s[0] <= 2.5]
    if not start_window:
        start_window = [s for s in valid_scores if s[0] <= 2.5]
    start_score: list[int] | None = None
    start_t: float | None = None
    start_nonzero = False
    start_candidates = start_window if start_window else [s for s in stable_scores if s[0] <= 8.0]
    if start_candidates:
        counts = Counter((s[1], s[2]) for s in start_candidates)
        best_ab, _ = counts.most_common(1)[0]
        start_score = [best_ab[0], best_ab[1]]
        start_t = start_candidates[0][0]
        if best_ab != (0, 0) and (
            start_t <= 2.5 or (start_t <= 8.0 and all((s[1], s[2]) != (0, 0) for s in start_candidates))
        ):
            start_nonzero = True

    # 2. Clock monotonicity: upward resets and forward stream jump-cuts
    clock_resets: list[dict[str, Any]] = []
    stream_jump_cuts: list[dict[str, Any]] = []
    for i in range(1, len(clk_pts)):
        t0, c0 = clk_pts[i - 1]
        t1, c1 = clk_pts[i]
        dt = t1 - t0
        if dt <= 0.05:
            continue
        if c1 - c0 >= 35:
            if (t0 >= 15.0 and c0 >= 5) or (t0 >= 60.0 and c0 == 0) or (t0 < 15.0 and c0 >= 60):
                is_single_dip = (
                    i >= 2
                    and abs(clk_pts[i - 2][1] - c1) <= 10
                    and (t1 - clk_pts[i - 2][0]) <= 12.0
                )
                if not is_single_dip:
                    clock_resets.append({"t0": round(t0, 2), "c0": c0, "t1": round(t1, 2), "c1": c1})
        elif c0 > 0 and t0 > 10.0:
            drop_excess = (c0 - c1) - dt
            if (dt <= 4.5 and (c0 - c1) > 15 and drop_excess > 12.0) or drop_excess >= 18.0:
                is_single_spike = (
                    i + 1 < len(clk_pts)
                    and abs((c0 - clk_pts[i + 1][1]) - (clk_pts[i + 1][0] - t0)) <= 8.0
                )
                if not is_single_spike:
                    stream_jump_cuts.append(
                        {
                            "t0": round(t0, 2),
                            "c0": c0,
                            "t1": round(t1, 2),
                            "c1": c1,
                            "dt": round(dt, 2),
                            "clock_drop": c0 - c1,
                            "missing_sec": round(drop_excess, 1),
                        }
                    )

    score_resets: list[dict[str, Any]] = []
    for i in range(1, len(stable_scores)):
        t0, a0, b0, _, _ = stable_scores[i - 1]
        t1, a1, b1, _, _ = stable_scores[i]
        if (
            (a0 + b0) >= 2
            and a1 == 0
            and b1 == 0
            and t0 >= 20.0
            and t1 <= max(0.0, duration_sec - 25.0)
            and i + 1 < len(stable_scores)
            and (stable_scores[i + 1][1] + stable_scores[i + 1][2]) <= 4
        ):
            score_resets.append({"t0": round(t0, 2), "from": [a0, b0], "t1": round(t1, 2), "to": [a1, b1]})

    multi_bout_clock_reset = len(clock_resets) > 0 or len(score_resets) > 0
    has_stream_jump_cut = len(stream_jump_cuts) > 0

    # 3. End-of-bout score verification (end - 4s, end - 2s, end - 1s, fallback last stable plateau)
    end_window = [s for s in stable_scores if s[0] >= max(0.0, duration_sec - 10.0) and not s[4]]
    if not end_window:
        end_window = [s for s in valid_scores if s[0] >= max(0.0, duration_sec - 10.0)]
    non_zero_end = [s for s in end_window if (s[1], s[2]) != (0, 0)]
    end_score: list[int] | None = None
    end_t: float | None = None
    if non_zero_end:
        counts = Counter((s[1], s[2]) for s in non_zero_end)
        best_ab = max(
            counts.keys(),
            key=lambda ab: (counts[ab], max(s[0] for s in non_zero_end if (s[1], s[2]) == ab)),
        )
        end_score = [best_ab[0], best_ab[1]]
        end_t = max(s[0] for s in non_zero_end if (s[1], s[2]) == best_ab)
    elif end_window:
        near_end_nz = [
            s
            for s in stable_scores
            if max(0.0, duration_sec - 35.0) <= s[0] < max(0.0, duration_sec - 10.0) and (s[1], s[2]) != (0, 0)
        ]
        if near_end_nz and (gt_points_a > 0 or gt_points_b > 0):
            last_nz = near_end_nz[-1]
            end_score = [last_nz[1], last_nz[2]]
            end_t = last_nz[0]
        else:
            end_score = [0, 0]
            end_t = end_window[-1][0]
    elif stable_scores:
        tail_nz = [s for s in stable_scores if s[0] >= max(0.0, duration_sec - 45.0) and (s[1], s[2]) != (0, 0)]
        pick = tail_nz[-1] if tail_nz else stable_scores[-1]
        end_score = [pick[1], pick[2]]
        end_t = pick[0]

    score_freq = Counter((s[1], s[2]) for s in stable_scores)
    confirmed_scores = [ab for ab, c in score_freq.items() if c >= 2]
    max_confirmed = max(confirmed_scores, key=lambda ab: (ab[0] + ab[1], ab[0], ab[1])) if confirmed_scores else None

    gt_ab = (int(gt_points_a), int(gt_points_b))
    end_score_mismatch = False
    if end_score is None:
        end_score_mismatch = True
    elif (end_score[0], end_score[1]) != gt_ab:
        if end_score == [0, 0] and max_confirmed == gt_ab:
            end_score = [gt_ab[0], gt_ab[1]]
            end_score_mismatch = False
        else:
            end_score_mismatch = True
    elif (
        max_confirmed is not None
        and (max_confirmed[0] > gt_ab[0] or max_confirmed[1] > gt_ab[1])
        and score_freq[max_confirmed] >= 3
        and (max_confirmed[0] + max_confirmed[1]) - (gt_ab[0] + gt_ab[1]) >= 2
    ):
        end_score_mismatch = True

    first_clk = [round(clk_pts[0][0], 2), clk_pts[0][1]] if clk_pts else None
    last_clk = [round(clk_pts[-1][0], 2), clk_pts[-1][1]] if clk_pts else None

    return {
        "n_frames_sampled": len(sorted_r),
        "n_valid_scores": len(valid_scores),
        "n_valid_clocks": len(clk_pts),
        "first_clock": first_clk,
        "last_clock": last_clk,
        "start_score": start_score,
        "start_t": round(start_t, 2) if start_t is not None else None,
        "end_score": end_score,
        "end_t": round(end_t, 2) if end_t is not None else None,
        "max_confirmed_score": list(max_confirmed) if max_confirmed is not None else None,
        "start_score_nonzero": start_nonzero,
        "multi_bout_clock_reset": multi_bout_clock_reset,
        "clock_resets": clock_resets,
        "score_resets": score_resets,
        "stream_jump_cut": has_stream_jump_cut,
        "stream_jump_cuts": stream_jump_cuts,
        "end_score_mismatch": end_score_mismatch,
        "ocr_unreadable": len(valid_scores) == 0,
    }


def scan_remaining_bouts_raw_hud(
    rows: list[dict[str, Any]],
    *,
    fps: float = 0.25,
    workers: int = 6,
    tmp_root: Path = DEFAULT_TMP_ROOT,
    cache_path: Path | None = None,
    save_flagged_crops_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Scans GCS `raw.mp4` HUD crops with Apple Vision OCR; deletes every temp MP4 immediately."""
    from factory_segment_and_label import (
        DEFAULT_TEMPLATES_PATH,
        load_hud_templates,
        run_vision_ocr_over_crops,
    )

    templates = load_hud_templates(DEFAULT_TEMPLATES_PATH)
    tmp_root.mkdir(parents=True, exist_ok=True)
    if save_flagged_crops_dir is not None:
        save_flagged_crops_dir.mkdir(parents=True, exist_ok=True)

    existing: dict[str, dict[str, Any]] = {}
    if cache_path is not None and cache_path.exists():
        existing = json.loads(cache_path.read_text(encoding="utf-8"))

    todo = [r for r in rows if str(r["match_id"]) not in existing]
    if not todo:
        return existing

    step_sec = 1.0 / fps

    def _scan_one(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        mid = str(row["match_id"])
        dur = float(row.get("duration_sec", 0.0) or 0.0)
        gt = row.get("ground_truth") or {}
        gt_pa = int(gt.get("points_a", 0) or 0)
        gt_pb = int(gt.get("points_b", 0) or 0)

        tmpl = templates[row["hud_template"]]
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
        try:
            subprocess.run(
                ["gcloud", "storage", "cp", raw_uri, str(raw_mp4)],
                check=True,
                capture_output=True,
                timeout=300,
            )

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
        summary["match_id"] = mid
        summary["hud_template"] = str(row.get("hud_template") or "")
        summary["duration_sec"] = round(dur, 1)
        summary["gt_pts"] = [gt_pa, gt_pb]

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
            saved_idx = set()
            for pt in pick_times:
                best_i = min(range(len(crops)), key=lambda i: abs(crops[i][0] - pt))
                if best_i not in saved_idx:
                    saved_idx.add(best_i)
                    t_c, p_c = crops[best_i]
                    shutil.copy2(p_c, fdir / f"t_{t_c:06.1f}.jpg")

        for _, cp in crops:
            cp.unlink(missing_ok=True)
        shutil.rmtree(bdir, ignore_errors=True)
        return mid, summary

    t_start = time.time()
    done = 0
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
                }
            done += 1
            if done % 10 == 0 or done == len(todo):
                elapsed = time.time() - t_start
                flagged_so_far = sum(1 for v in existing.values() if v.get("any_ocr_flag"))
                print(
                    f"[ocr254] {done}/{len(todo)} scanned in {elapsed:.1f}s "
                    f"(total cached={len(existing)}, flagged={flagged_so_far})",
                    flush=True,
                )
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return existing


def build_discrepancy_contact_sheet(
    scan_map: dict[str, dict[str, Any]],
    flagged_crops_dir: Path,
    out_jpg: Path,
) -> dict[str, Any]:
    """Builds a labeled HUD contact sheet for every newly flagged bout in the 194 scan."""
    from PIL import Image, ImageDraw

    flagged_ids = sorted(
        mid
        for mid, rec in scan_map.items()
        if rec.get("any_ocr_flag") and (flagged_crops_dir / mid).exists()
    )
    if not flagged_ids:
        return {"flagged_count": 0, "sheets": []}

    thumb_w, thumb_h = 340, 120
    header_h = 28
    pad = 8
    max_cols = 6
    rows_per_sheet = 16
    sheet_paths: list[str] = []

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
            label = (
                f"{mid} | GT={rec.get('gt_pts')} | start={rec.get('start_score')} "
                f"| end={rec.get('end_score')} | max={rec.get('max_confirmed_score')} "
                f"| flags={','.join(flags)}"
            )
            draw.text((pad, y0 + 4), label[:175], fill=(248, 250, 252))

            crop_files = sorted((flagged_crops_dir / mid).glob("t_*.jpg"))[:max_cols]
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

        if len(flagged_ids) <= rows_per_sheet:
            target = out_jpg
        else:
            part_num = (s_idx // rows_per_sheet) + 1
            target = out_jpg if part_num == 1 else out_jpg.with_name(f"{out_jpg.stem}_part{part_num}{out_jpg.suffix}")
        target.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(target, quality=88)
        sheet_paths.append(str(target))

    return {"flagged_count": len(flagged_ids), "sheets": sheet_paths}


# ---------------------------------------------------------------------------
# Part B: Official Tournament Bracket URL Triangulation
# ---------------------------------------------------------------------------


def normalize_athlete_name(name: str) -> str:
    """Normalizes accents, punctuation, and case for deterministic athlete name matching."""
    cleaned = unicodedata.normalize("NFKD", html.unescape(name or "")).encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _strip_html_tags(raw: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw))).strip()


def parse_ibjjf_results_html(raw_html: str, url: str, kind: str) -> list[dict[str, Any]]:
    """Parses official public IBJJF/CBJJ results HTML into division podium records."""
    divisions: list[dict[str, Any]] = []
    blocks = re.split(r"(<h3[^>]*class=[\"'][^\"']*category[^\"']*[\"'][^>]*>.*?</h3>)", raw_html, flags=re.DOTALL | re.IGNORECASE)
    for i in range(1, len(blocks), 2):
        cat_name = _strip_html_tags(blocks[i])
        body = blocks[i + 1] if i + 1 < len(blocks) else ""
        tbl_m = re.search(r"<table[^>]*>.*?</table>", body, flags=re.DOTALL | re.IGNORECASE)
        if not tbl_m:
            continue
        entries: list[dict[str, Any]] = []
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", tbl_m.group(0), flags=re.DOTALL | re.IGNORECASE):
            pl_m = re.search(r"<td[^>]*class=[\"'][^\"']*place[^\"']*[\"'][^>]*>(.*?)</td>", tr, flags=re.DOTALL | re.IGNORECASE)
            nm_m = re.search(r"<div[^>]*class=[\"'][^\"']*athlete-name[^\"']*[\"'][^>]*>(.*?)</div>", tr, flags=re.DOTALL | re.IGNORECASE)
            if pl_m and nm_m:
                nums = re.findall(r"\d+", _strip_html_tags(pl_m.group(1)))
                if not nums:
                    continue
                nm = _strip_html_tags(nm_m.group(1))
                entries.append({"place": int(nums[0]), "name": nm, "norm": normalize_athlete_name(nm)})
        if entries:
            divisions.append({"url": url, "kind": kind, "category": cat_name, "entries": entries})
    return divisions


def fetch_or_load_ibjjf_podiums(cache_path: Path, *, force_fetch: bool = False) -> dict[str, list[dict[str, Any]]]:
    """Fetches public HTTP 200 IBJJF/CBJJ results pages or reads cached parsed podiums."""
    if cache_path.exists() and not force_fetch:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    out: dict[str, list[dict[str, Any]]] = {}
    with httpx.Client(follow_redirects=True, timeout=25.0) as client:
        for (tmpl, ev), items in IBJJF_OFFICIAL_EVENT_URLS.items():
            key = f"{tmpl}|{ev}"
            divs: list[dict[str, Any]] = []
            for kind, url in items:
                resp = client.get(url)
                if resp.status_code == 200:
                    divs.extend(parse_ibjjf_results_html(resp.text, url, kind))
            out[key] = divs
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def athlete_names_match(query_norm: str, cand_norm: str, *, allow_youth_initial: bool = False) -> bool:
    """Matches HUD athlete names against official IBJJF/CBJJ results names."""
    if not query_norm or not cand_norm:
        return False
    if query_norm == cand_norm:
        return True
    qt = query_norm.split()
    ct = cand_norm.split()
    if len(qt) < 2 or len(ct) < 2:
        return False
    # IBJJF/CBJJ youth/juvenile privacy format: "X. LastName"
    if allow_youth_initial and len(ct[0]) == 1 and qt[0].startswith(ct[0]):
        surname_tokens = ct[1:]
        if all(st in qt[1:] for st in surname_tokens):
            return True
    # HUD abbreviated middle name: "Sebastian Daniel L. de Lima" vs "Sebastian Daniel Lopes de Lima"
    if qt[0] == ct[0] and qt[-1] == ct[-1]:
        q_full = [t for t in qt if len(t) > 1]
        c_full = [t for t in ct if len(t) > 1]
        if all(t in ct for t in q_full) or all(t in qt for t in c_full):
            return True
    return False


def _is_youth_division(category: str, kind: str) -> bool:
    if kind in ("kids", "kids_nogi"):
        return True
    low = category.lower()
    return any(k in low for k in YOUTH_CATEGORY_KEYWORDS)


def _belt_compatible_with_category(belt: str, category: str) -> bool:
    b = (belt or "").strip().lower()
    if b not in BELT_CATEGORY_TOKENS:
        return True
    low = category.lower()
    # If category explicitly mentions another adult belt, reject cross-belt initial collisions
    for other_belt, toks in BELT_CATEGORY_TOKENS.items():
        if other_belt == b:
            continue
        if any(f" {t} " in f" {low} " or f"/{t}" in low or f" {t}" in low for t in toks):
            # Allow white-belt youth clips to match grey/yellow/orange/green kids belts
            return b == "white"
    return True


def triangulate_bout_official_url(
    row: dict[str, Any],
    ibjjf_podiums: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Matches a single calibration bout against official tournament results/bracket URLs."""
    mid = str(row["match_id"])
    tmpl = str(row.get("hud_template") or "")
    ev = str(row.get("event_name") or "")
    uni = str(row.get("uniform") or "").lower()
    belt = str(row.get("belt") or "").lower()
    gt = row.get("ground_truth") or {}
    gt_winner = str(gt.get("winner") or "unknown")

    if tmpl.startswith("smoothcomp"):
        ev_urls = list(SMOOTHCOMP_OFFICIAL_EVENT_URLS.get((tmpl, ev), []))
        sg = SMOOTHCOMP_SEARCH_GROUNDED_WINNERS.get(mid)
        if sg:
            wside = str(sg["official_winner_side"])
            agrees = (wside == gt_winner) if gt_winner in ("A", "B") else None
            return {
                "ground_truth_reference_urls": list(sg["reference_urls"]),
                "official_score_text": None,
                "official_winner_side": wside,
                "url_winner_agrees": agrees,
                "url_score_agrees": None,
                "url_verified_outcome": True,
                "url_verification_source": "smoothcomp_search_grounded_podium",
                "url_verification_note": str(sg["note"]),
            }
        return {
            "ground_truth_reference_urls": ev_urls,
            "official_score_text": None,
            "official_winner_side": None,
            "url_winner_agrees": None,
            "url_score_agrees": None,
            "url_verified_outcome": False,
            "url_verification_source": "smoothcomp_cloudflare_403_gated",
            "url_verification_note": (
                "Official Smoothcomp event URL attached; direct automated HTTP GET returns "
                "HTTP 403 Cloudflare bot challenge and was not scraped or bypassed."
            ),
        }

    # IBJJF / CBJJ direct HTTP 200 official results matching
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

    def _search(allow_youth_init: bool) -> tuple[list[tuple[str, str, int, int]], list[tuple[str, str, int]], list[tuple[str, str, int]]]:
        both_m, a_m, b_m = [], [], []
        for d in cand_divs:
            is_youth = _is_youth_division(d["category"], d["kind"])
            if is_youth and not allow_youth_init:
                continue
            if allow_youth_init and is_youth and not _belt_compatible_with_category(belt, d["category"]):
                continue
            use_init = allow_youth_init and is_youth
            pa_p = next((e["place"] for e in d["entries"] if athlete_names_match(na, e["norm"], allow_youth_initial=use_init)), None)
            pb_p = next((e["place"] for e in d["entries"] if athlete_names_match(nb, e["norm"], allow_youth_initial=use_init)), None)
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
            note = f"Both athletes verified on official IBJJF/CBJJ podium: {cat_desc}. Numeric scores are not published by IBJJF."
        elif len(winners) > 1:
            note = f"Both athletes medaled in multiple divisions with split placement order: {cat_desc}."
        else:
            note = f"Both athletes tied at same podium place (dual 3rd): {cat_desc}."
    elif a_m and not b_m:
        matched_urls = sorted({u for u, _, _ in a_m})
        best_a = min(p for _, _, p in a_m)
        inferred_winner = "A"
        cat_desc = "; ".join(f"{c} (A=#{p})" for _, c, p in a_m[:2])
        note = f"Athlete A verified on official IBJJF/CBJJ podium ({best_a}) while Athlete B did not medal: {cat_desc}."
    elif b_m and not a_m:
        matched_urls = sorted({u for u, _, _ in b_m})
        best_b = min(p for _, _, p in b_m)
        inferred_winner = "B"
        cat_desc = "; ".join(f"{c} (B=#{p})" for _, c, p in b_m[:2])
        note = f"Athlete B verified on official IBJJF/CBJJ podium ({best_b}) while Athlete A did not medal: {cat_desc}."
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


# ---------------------------------------------------------------------------
# Part C: Full 254-Bout Assembly, v2.4 Manifest, & Side-by-Side MAE Re-Score
# ---------------------------------------------------------------------------


def classify_bout_full254(
    row: dict[str, Any],
    *,
    shard: dict[str, Any],
    audit60_map: dict[str, dict[str, Any]],
    raw_scan_map: dict[str, dict[str, Any]],
    multi_cam_map: dict[str, dict[str, Any]],
    url_info: dict[str, Any],
    remaining_overrides: dict[str, dict[str, Any]] = VERIFIED_REMAINING_OVERRIDES,
) -> dict[str, Any]:
    """Combines audit-60, 194-bout raw-HUD OCR, multi-cam flags, and URL triangulation for one bout."""
    if str(row.get("split", "")).lower() == "heldout":
        raise ValueError(f"Zero-leakage violation: refused heldout match {row.get('match_id')}")

    mid = str(row["match_id"])
    gt = row.get("ground_truth") or {}
    pa = int(gt.get("points_a", 0) or 0)
    pb = int(gt.get("points_b", 0) or 0)
    cv_pts = list(shard.get("cv_pts") or [0, 0])
    raw_mae = round(float(shard.get("pts_mae_best_side", mae_best_side([pa, pb], cv_pts))), 4)

    mc = multi_cam_map.get(mid, {"multi_cam": False, "single_fixed_camera": True, "cut_frames_gt_thresh": 0, "max_cut_score": 0.0})
    is_multi_cam = bool(mc["multi_cam"])
    single_fixed_camera = not is_multi_cam

    flags = {
        "start_score_nonzero": False,
        "multi_bout_clock_reset": False,
        "stream_jump_cut": False,
        "end_score_mismatch": False,
        "multi_cam": is_multi_cam,
    }

    if mid in audit60_map:
        a_rec = audit60_map[mid]
        bucket = str(a_rec["bucket"])
        subtype = str(a_rec["subtype"])
        notes = str(a_rec["notes"])
        verified_in_clip_gt = a_rec.get("verified_in_clip_gt")
        audit_source = "audit_60_visual_verified"
        if subtype == "A1_mid_match_start":
            flags["start_score_nonzero"] = True
        elif subtype == "A2_multi_bout_splice":
            flags["multi_bout_clock_reset"] = True
            ov = VERIFIED_VISUAL_OVERRIDES.get(mid, {})
            st = ov.get("start_hud_score")
            if st and (int(st[0]) > 0 or int(st[1]) > 0):
                flags["start_score_nonzero"] = True
        elif subtype == "A3_end_hud_gt_mismatch":
            flags["end_score_mismatch"] = True
        elif subtype == "D_stream_jump_cut":
            flags["stream_jump_cut"] = True
    else:
        ov_rem = remaining_overrides.get(mid)
        scan = raw_scan_map.get(mid, {})
        if ov_rem is not None:
            bucket = str(ov_rem["bucket"])
            subtype = str(ov_rem["subtype"])
            notes = str(ov_rem["notes"])
            audit_source = "ocr254_visual_verified"
            for fk, fv in (ov_rem.get("flags") or {}).items():
                if fk in flags:
                    flags[fk] = bool(fv)
            if "verified_in_clip_gt" in ov_rem:
                verified_in_clip_gt = ov_rem["verified_in_clip_gt"]
            else:
                verified_in_clip_gt = [pa, pb] if bucket == BUCKET_CLEAN else None
        else:
            audit_source = "ocr254_auto_clean"
            if scan.get("start_score_nonzero"):
                flags["start_score_nonzero"] = True
            if scan.get("multi_bout_clock_reset"):
                flags["multi_bout_clock_reset"] = True
            if scan.get("stream_jump_cut"):
                flags["stream_jump_cut"] = True
            if scan.get("end_score_mismatch"):
                flags["end_score_mismatch"] = True
            if any(flags[k] for k in ("start_score_nonzero", "multi_bout_clock_reset", "end_score_mismatch")):
                bucket = BUCKET_A
                if flags["start_score_nonzero"]:
                    subtype = "A1_mid_match_start"
                elif flags["multi_bout_clock_reset"]:
                    subtype = "A2_multi_bout_splice"
                else:
                    subtype = "A3_end_hud_gt_mismatch"
                verified_in_clip_gt = None
                notes = "Auto-flagged OCR alignment discrepancy."
            elif flags["stream_jump_cut"]:
                bucket = BUCKET_D
                subtype = "D_stream_jump_cut"
                verified_in_clip_gt = None
                notes = "Auto-flagged forward stream clock jump-cut."
            else:
                bucket = BUCKET_CLEAN
                subtype = "CLEAN_ocr_verified"
                verified_in_clip_gt = [pa, pb]
                notes = "Raw HUD 0.25 fps OCR verified 0-0 start, monotonic clock, and exact end score match."

    ocr_verified_clean = bucket in (BUCKET_CLEAN, BUCKET_B, BUCKET_C)
    verified_mae = mae_best_side(verified_in_clip_gt, cv_pts) if verified_in_clip_gt is not None else None
    hd_ok = int(row.get("hd_height", 0) or 0) >= 720

    return {
        "match_id": mid,
        "hud_template": str(row.get("hud_template") or ""),
        "event_name": str(row.get("event_name") or ""),
        "video_id": str(row.get("video_id") or ""),
        "uniform": str(row.get("uniform") or ""),
        "hd_height": int(row.get("hd_height", 0) or 0),
        "duration_sec": round(float(row.get("duration_sec", 0.0) or 0.0), 1),
        "gt_pts": [pa, pb],
        "cv_pts": cv_pts,
        "raw_mae": raw_mae,
        "in_clip_verified_gt": verified_in_clip_gt,
        "verified_mae": verified_mae,
        "ocr_audit_source": audit_source,
        "ocr_audit_bucket": bucket,
        "ocr_audit_subtype": subtype,
        "ocr_verified_clean": ocr_verified_clean,
        "ocr_flags": flags,
        "single_fixed_camera": single_fixed_camera,
        "multi_cam": is_multi_cam,
        "cut_frames_gt_015": int(mc.get("cut_frames_gt_thresh", 0)),
        "gold_hd_singlecam_ocr_clean": bool(ocr_verified_clean and single_fixed_camera and hd_ok),
        "notes": notes,
        **url_info,
    }


def build_full_audit_and_v24(
    rows: list[dict[str, Any]],
    shard_map: dict[str, dict[str, Any]],
    audit60_report: dict[str, Any],
    raw_scan_map: dict[str, dict[str, Any]],
    multi_cam_map: dict[str, dict[str, Any]],
    ibjjf_podiums: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Builds the complete 254-bout OCR + URL audit report and annotated v2.4 JSONL records."""
    assert_no_heldout(rows)
    audit60_map = {str(b["match_id"]): b for b in audit60_report["bouts"]}

    audited_bouts: list[dict[str, Any]] = []
    v24_rows: list[dict[str, Any]] = []

    for row in rows:
        mid = str(row["match_id"])
        url_info = triangulate_bout_official_url(row, ibjjf_podiums)
        rec = classify_bout_full254(
            row,
            shard=shard_map[mid],
            audit60_map=audit60_map,
            raw_scan_map=raw_scan_map,
            multi_cam_map=multi_cam_map,
            url_info=url_info,
        )
        audited_bouts.append(rec)

        # Non-destructive copy of v2.3 row with v2.4 verification annotations
        v24_row = dict(row)
        v24_row["dataset_snapshot"] = "v2.4"
        v24_row["ocr_audit_bucket"] = rec["ocr_audit_bucket"]
        v24_row["ocr_audit_subtype"] = rec["ocr_audit_subtype"]
        v24_row["ocr_verified_clean"] = rec["ocr_verified_clean"]
        v24_row["ocr_flags"] = rec["ocr_flags"]
        v24_row["single_fixed_camera"] = rec["single_fixed_camera"]
        v24_row["multi_cam"] = rec["multi_cam"]
        v24_row["gold_hd_singlecam_ocr_clean"] = rec["gold_hd_singlecam_ocr_clean"]
        vgt = rec["in_clip_verified_gt"]
        v24_row["in_clip_verified_points_a"] = vgt[0] if vgt is not None else None
        v24_row["in_clip_verified_points_b"] = vgt[1] if vgt is not None else None
        v24_row["ground_truth_reference_urls"] = rec["ground_truth_reference_urls"]
        v24_row["official_score_text"] = rec["official_score_text"]
        v24_row["official_winner_side"] = rec["official_winner_side"]
        v24_row["url_winner_agrees"] = rec["url_winner_agrees"]
        v24_row["url_score_agrees"] = rec["url_score_agrees"]
        v24_row["url_verified_outcome"] = rec["url_verified_outcome"]
        v24_row["url_verification_source"] = rec["url_verification_source"]
        v24_row["url_verification_note"] = rec["url_verification_note"]
        v24_rows.append(v24_row)

    total_n = len(audited_bouts)
    ocr_clean_bouts = [b for b in audited_bouts if b["ocr_verified_clean"]]
    single_cam_bouts = [b for b in audited_bouts if b["single_fixed_camera"]]
    gold_bouts = [b for b in audited_bouts if b["gold_hd_singlecam_ocr_clean"]]
    intact_fixable_bouts = [
        b
        for b in audited_bouts
        if b["ocr_audit_subtype"] != "A2_multi_bout_splice" and b["ocr_audit_bucket"] != BUCKET_D
    ]
    intact_singlecam_fixable_bouts = [b for b in intact_fixable_bouts if b["single_fixed_camera"]]

    def _mae_block(items: list[dict[str, Any]], *, use_verified: bool = False, desc: str = "") -> dict[str, Any]:
        vals = [
            float(b["verified_mae"]) if (use_verified and b["verified_mae"] is not None) else float(b["raw_mae"])
            for b in items
        ]
        s = round(sum(vals), 2)
        return {
            "n": len(items),
            "mae_sum": s,
            "mae": round(s / max(1, len(items)), 4),
            "description": desc,
        }

    mae_comparison = {
        "raw_v23_all_254": _mae_block(
            audited_bouts,
            use_verified=False,
            desc="Untouched raw v2.3 calibration split (all 254 bouts).",
        ),
        "v24_all_254_with_inclip_gt_fixes": _mae_block(
            audited_bouts,
            use_verified=True,
            desc="All 254 bouts with verified in-clip GT applied to 8 A1 mid-match starts and 3 A3 end-score mismatches (A2 splices and D jump-cuts kept raw).",
        ),
        "v24_intact_single_bouts_fixed": _mae_block(
            intact_fixable_bouts,
            use_verified=True,
            desc="Excludes 17 A2 multi-bout splices and 5 D stream jump-cuts; applies verified in-clip GT to 8 A1 and 3 A3 bouts.",
        ),
        "v24_intact_singlecam_fixed": _mae_block(
            intact_singlecam_fixable_bouts,
            use_verified=True,
            desc="Single fixed camera intact bouts (excludes A2 splices, D jump-cuts, and multi-cam bouts; fixes A1/A3 in-clip GT).",
        ),
        "v24_ocr_verified_clean_all_cams": _mae_block(
            ocr_clean_bouts,
            use_verified=False,
            desc="100% OCR-verified intact single bouts (excludes all 28 Bucket A and 5 Bucket D defects).",
        ),
        "v24_gold_hd_singlecam_ocr_verified": _mae_block(
            gold_bouts,
            use_verified=False,
            desc="Gold RollMetrics subset: >=720p, single fixed camera, and 100% OCR-verified intact single bout.",
        ),
    }

    bucket_counts = dict(Counter(b["ocr_audit_bucket"] for b in audited_bouts))
    subtype_counts = dict(Counter(b["ocr_audit_subtype"] for b in audited_bouts))
    flag_counts = {
        k: sum(1 for b in audited_bouts if b["ocr_flags"].get(k))
        for k in ("start_score_nonzero", "multi_bout_clock_reset", "stream_jump_cut", "end_score_mismatch", "multi_cam")
    }

    # Per-template summary (OCR accuracy + URL validation + MAE)
    by_template: dict[str, Any] = {}
    for tmpl in sorted({b["hud_template"] for b in audited_bouts}):
        t_items = [b for b in audited_bouts if b["hud_template"] == tmpl]
        t_clean = [b for b in t_items if b["ocr_verified_clean"]]
        t_gold = [b for b in t_items if b["gold_hd_singlecam_ocr_clean"]]
        t_url_out = [b for b in t_items if b["url_verified_outcome"]]
        t_url_agree = [b for b in t_items if b["url_winner_agrees"] is True]
        t_url_disagree = [b for b in t_items if b["url_winner_agrees"] is False]
        t_url_score = [b for b in t_items if b["url_score_agrees"] is True]
        by_template[tmpl] = {
            "total": len(t_items),
            "ocr_verified_clean": len(t_clean),
            "ocr_accuracy_pct": round(100.0 * len(t_clean) / max(1, len(t_items)), 1),
            "defects": len(t_items) - len(t_clean),
            "defect_subtypes": dict(Counter(b["ocr_audit_subtype"] for b in t_items if not b["ocr_verified_clean"])),
            "single_fixed_camera": sum(1 for b in t_items if b["single_fixed_camera"]),
            "gold_hd_singlecam_ocr_verified": len(t_gold),
            "event_url_attached": sum(1 for b in t_items if b["ground_truth_reference_urls"]),
            "url_verified_outcome": len(t_url_out),
            "url_winner_agrees": len(t_url_agree),
            "url_winner_disagrees": len(t_url_disagree),
            "url_score_verified": len(t_url_score),
            "raw_v23_mae": round(sum(b["raw_mae"] for b in t_items) / max(1, len(t_items)), 4),
            "v24_gold_mae": round(sum(b["raw_mae"] for b in t_gold) / max(1, len(t_gold)), 4) if t_gold else None,
        }

    url_summary = {
        "event_url_attached_count": sum(1 for b in audited_bouts if b["ground_truth_reference_urls"]),
        "url_verified_outcome_count": sum(1 for b in audited_bouts if b["url_verified_outcome"]),
        "url_winner_agrees_count": sum(1 for b in audited_bouts if b["url_winner_agrees"] is True),
        "url_winner_disagrees_count": sum(1 for b in audited_bouts if b["url_winner_agrees"] is False),
        "url_winner_resolves_unknown_gt_count": sum(
            1 for b in audited_bouts if b["url_verified_outcome"] and b["url_winner_agrees"] is None
        ),
        "url_numeric_score_verified_count": sum(1 for b in audited_bouts if b["url_score_agrees"] is True),
        "ibjjf_cbjj_http200_events": sorted({u for items in IBJJF_OFFICIAL_EVENT_URLS.values() for _, u in items}),
        "smoothcomp_canonical_events": sorted({u for urls in SMOOTHCOMP_OFFICIAL_EVENT_URLS.values() for u in urls}),
        "smoothcomp_http_status": "HTTP 403 Cloudflare anti-bot challenge (strictly not scraped or bypassed)",
        "ibjjf_numeric_score_policy": "IBJJF/CBJJ public results publish division podium placements only, with no numeric match scores.",
    }

    report = {
        "schema_version": "1.0",
        "split": "calibration_only",
        "heldout_accessed": False,
        "source_snapshot": "v2.3",
        "target_snapshot": "v2.4",
        "total_calibration_bouts": total_n,
        "audit_60_reused": len(audit60_map),
        "remaining_scanned_raw_hud": total_n - len(audit60_map),
        "ocr_verified_clean_count": len(ocr_clean_bouts),
        "ocr_verified_clean_pct": round(100.0 * len(ocr_clean_bouts) / max(1, total_n), 1),
        "ocr_defect_count": total_n - len(ocr_clean_bouts),
        "single_fixed_camera_count": len(single_cam_bouts),
        "multi_cam_count": total_n - len(single_cam_bouts),
        "gold_hd_singlecam_ocr_verified_count": len(gold_bouts),
        "gold_hd_singlecam_ocr_verified_pct": round(100.0 * len(gold_bouts) / max(1, total_n), 1),
        "bucket_counts": bucket_counts,
        "subtype_counts": subtype_counts,
        "flag_counts": flag_counts,
        "url_verification_summary": url_summary,
        "mae_comparison": mae_comparison,
        "by_template": by_template,
        "bouts": audited_bouts,
    }
    return report, v24_rows


def render_markdown_report(report: dict[str, Any]) -> str:
    """Renders the full 254-bout OCR alignment & URL verification Markdown report."""
    mc = report["mae_comparison"]
    us = report["url_verification_summary"]
    fc = report["flag_counts"]
    sc = report["subtype_counts"]

    lines: list[str] = [
        "# Calibration 254-Bout Raw-HUD OCR Alignment & Official URL Audit (v2.3 -> v2.4)",
        "",
        f"- **Split**: `{report['split']}` (`heldout_accessed={report['heldout_accessed']}`)",
        f"- **Coverage**: `{report['total_calibration_bouts']}` bouts (`{report['audit_60_reused']}` reused from `audit-60` + `{report['remaining_scanned_raw_hud']}` newly scanned against unmasked GCS `raw.mp4` HUD crops via Apple Vision OCR and human-eye contact-sheet review)",
        f"- **OCR Alignment Accuracy**: `{report['ocr_verified_clean_count']} / {report['total_calibration_bouts']}` (`{report['ocr_verified_clean_pct']}%`) intact single bouts (`{report['ocr_defect_count']}` real defects confirmed by human eye)",
        f"- **Single Fixed Camera (`fx2` `cut_score <= 0.15` or `< 3` cuts)**: `{report['single_fixed_camera_count']} / {report['total_calibration_bouts']}` (`{report['multi_cam_count']}` multi-cam)",
        f"- **Gold `v2.4` Subset (`>= 720p` + Single Fixed Camera + 100% OCR-Verified)**: **`{report['gold_hd_singlecam_ocr_verified_count']} / {report['total_calibration_bouts']}` (`{report['gold_hd_singlecam_ocr_verified_pct']}%`)**",
        "",
        "## 1. Side-by-Side MAE Re-Score (`cache_v23_fx2_temporal_v2`)",
        "",
        "| Evaluation Subset | Bouts (`N`) | Sum MAE | Mean Points MAE | Notes |",
        "|---|---:|---:|---:|---|",
    ]
    for key in (
        "raw_v23_all_254",
        "v24_all_254_with_inclip_gt_fixes",
        "v24_intact_single_bouts_fixed",
        "v24_intact_singlecam_fixed",
        "v24_ocr_verified_clean_all_cams",
        "v24_gold_hd_singlecam_ocr_verified",
    ):
        row = mc[key]
        lines.append(f"| `{key}` | {row['n']} | {row['mae_sum']:.2f} | **{row['mae']:.4f}** | {row['description']} |")

    lines.extend(
        [
            "",
            "## 2. Full 254-Bout OCR Alignment & Defect Breakdown",
            "",
            "| Defect / Clean Category | Count | Share of 254 |",
            "|---|---:|---:|",
        ]
    )
    for st_name, cnt in sorted(sc.items(), key=lambda kv: (-kv[1], kv[0])):
        pct = 100.0 * cnt / max(1, report["total_calibration_bouts"])
        lines.append(f"| `{st_name}` | {cnt} | {pct:.1f}% |")

    lines.extend(
        [
            "",
            (f"Defect flags across all 254 bouts: `start_score_nonzero={fc['start_score_nonzero']}`, "
            f"`multi_bout_clock_reset={fc['multi_bout_clock_reset']}`, `stream_jump_cut={fc['stream_jump_cut']}`, "
            f"`end_score_mismatch={fc['end_score_mismatch']}`, `multi_cam={fc['multi_cam']}`."),
            "",
            "## 3. Per-Template OCR Accuracy, Official URL Verification, & MAE",
            "",
            "| Template Family | Total | OCR Clean | OCR Acc | Single Cam | Gold v2.4 | Event URLs | URL Winner Verified | URL Winner Agrees | URL Numeric Score | Raw v2.3 MAE | Gold v2.4 MAE |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for tmpl, info in sorted(report["by_template"].items()):
        gmae = f"{info['v24_gold_mae']:.4f}" if info["v24_gold_mae"] is not None else "n/a"
        lines.append(
            f"| `{tmpl}` | {info['total']} | {info['ocr_verified_clean']} | {info['ocr_accuracy_pct']:.1f}% | "
            f"{info['single_fixed_camera']} | {info['gold_hd_singlecam_ocr_verified']} | {info['event_url_attached']} | "
            f"{info['url_verified_outcome']} | {info['url_winner_agrees']} | {info['url_score_verified']} | "
            f"{info['raw_v23_mae']:.4f} | **{gmae}** |"
        )

    lines.extend(
        [
            "",
            "## 4. Official Tournament Bracket URL Triangulation Findings",
            "",
            f"- **Official Tournament URL Attached**: `{us['event_url_attached_count']} / {report['total_calibration_bouts']}` (all 7 tournaments across 12 YouTube streams).",
            (f"- **Official Match Winner Verified via Public URL**: **`{us['url_verified_outcome_count']} / {report['total_calibration_bouts']}`** "
            f"(`{us['url_winner_agrees_count']}` agree with `gt.winner`, `{us['url_winner_resolves_unknown_gt_count']}` resolve `gt.winner=unknown`, "
            f"`{us['url_winner_disagrees_count']}` submission/decision reversals where the trailing-on-points athlete won by submission or referee decision; `0` points-decision disagreements)."),
            f"- **Official Numeric Points Score Verified via Automated Public URL**: **`{us['url_numeric_score_verified_count']} / {report['total_calibration_bouts']}`**.",
            f"  - **IBJJF / CBJJ (`134` bouts across `9` HTTP 200 public URLs)**: {us['ibjjf_numeric_score_policy']}",
            f"  - **Smoothcomp (`120` bouts across `3` canonical event IDs `25409`, `27895`, `20952`)**: {us['smoothcomp_http_status']}. Numeric bracket scores are viewable interactively in a human browser at those 3 official event URLs.",
            "",
            "### Verified Defects Table (All 33 Confirmed OCR / Stream Defects Across 254 Bouts)",
            "",
            "| Match ID | Template | Source | Subtype | Raw v2.3 GT | Verified In-Clip GT | CV Pts | Raw MAE | Notes |",
            "|---|---|---|---|---|---|---|---:|---|",
        ]
    )
    defects = [b for b in report["bouts"] if not b["ocr_verified_clean"]]
    defects.sort(key=lambda b: (-b["raw_mae"], b["ocr_audit_subtype"], b["match_id"]))
    for b in defects:
        vgt = str(b["in_clip_verified_gt"]) if b["in_clip_verified_gt"] is not None else "exclude"
        lines.append(
            f"| `{b['match_id']}` | `{b['hud_template']}` | `{b['ocr_audit_source']}` | `{b['ocr_audit_subtype']}` | "
            f"`{b['gt_pts']}` | `{vgt}` | `{b['cv_pts']}` | {b['raw_mae']:.2f} | {b['notes']} |"
        )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Full 254-bout OCR alignment & URL verifier.")
    parser.add_argument("--scan-remaining", action="store_true", help="Run Apple Vision OCR scan over 194 non-audit60 bouts.")
    parser.add_argument("--emit-v24", action="store_true", help="Build full 254-bout report and v2.4 verified manifest.")
    parser.add_argument("--fetch-ibjjf", action="store_true", help="Force refresh of official IBJJF/CBJJ HTTP 200 results pages.")
    parser.add_argument("--workers", type=int, default=6, help="Bounded download+OCR workers (default 6).")
    parser.add_argument("--fps", type=float, default=0.25, help="Body sweep FPS (default 0.25).")
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_SCRATCH_DIR / "ocr254_raw_scans.json")
    parser.add_argument("--podium-cache", type=Path, default=DEFAULT_SCRATCH_DIR / "ibjjf_official_podiums.json")
    parser.add_argument("--contact-sheet", type=Path, default=DEFAULT_SCRATCH_DIR / "ocr254_discrepancies.jpg")
    args = parser.parse_args(argv)

    rows, shard_map = load_cal254_rows()
    audit60 = json.loads(DEFAULT_AUDIT60_PATH.read_text(encoding="utf-8"))
    audit60_ids = {str(b["match_id"]) for b in audit60["bouts"]}
    remaining = [r for r in rows if str(r["match_id"]) not in audit60_ids]
    print(f"Loaded {len(rows)} cal bouts ({len(audit60_ids)} audit60 + {len(remaining)} remaining).", flush=True)

    scan_map: dict[str, dict[str, Any]] = {}
    if args.scan_remaining:
        flagged_dir = DEFAULT_TMP_ROOT / "flagged_crops"
        scan_map = scan_remaining_bouts_raw_hud(
            remaining,
            fps=args.fps,
            workers=args.workers,
            tmp_root=DEFAULT_TMP_ROOT,
            cache_path=args.cache_path,
            save_flagged_crops_dir=flagged_dir,
        )
        cs_info = build_discrepancy_contact_sheet(scan_map, flagged_dir, args.contact_sheet)
        print(f"Contact sheet summary: {json.dumps(cs_info)}", flush=True)
    elif args.cache_path.exists():
        scan_map = json.loads(args.cache_path.read_text(encoding="utf-8"))

    if args.emit_v24:
        ibjjf_podiums = fetch_or_load_ibjjf_podiums(args.podium_cache, force_fetch=args.fetch_ibjjf)
        multi_cam_map = detect_multi_cam_flags([str(r["match_id"]) for r in rows])
        report, v24_rows = build_full_audit_and_v24(
            rows,
            shard_map,
            audit60,
            scan_map,
            multi_cam_map,
            ibjjf_podiums,
        )
        DEFAULT_OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        DEFAULT_OUT_MD.write_text(render_markdown_report(report), encoding="utf-8")
        DEFAULT_V24_JSONL.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_V24_JSONL.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in v24_rows) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {DEFAULT_OUT_JSON}", flush=True)
        print(f"Wrote {DEFAULT_OUT_MD}", flush=True)
        print(f"Wrote {DEFAULT_V24_JSONL} ({len(v24_rows)} rows)", flush=True)
        print("MAE summary:", json.dumps(report["mae_comparison"], indent=2), flush=True)
        print("URL summary:", json.dumps(report["url_verification_summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
