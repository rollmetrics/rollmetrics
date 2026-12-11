#!/usr/bin/env python3
"""DEC10 v7.1 (Track C) Gemini Decision-1 & Neon Prompt Optimization A/B Benchmark.

Standalone, zero-collision A/B suite comparing current production prompts (Baseline)
against sharpened IBJJF domain-grounded prompts (V2) strictly on Cal v2.4 / train_cal:

- Sub-Experiment 1a (`gemini-decision-1` Dispute Veto Visual Rubric):
  60 labeled Cal v2.4 events (30 true scoring points vs 30 true 0-pt / reset / non-scoring raises).
  Reports ROC AUC, Brier Score, F1 / Precision / Recall at p >= 0.50, reset FPR, and exact USD spend.

- Sub-Experiment 1b (`gemini-decision-1` Uniform / Outfit Rubric):
  50 train_cal matches (25 nogi + 25 gi from `cv_decision1_states.jsonl`).
  Reports exact per-athlete accuracy on nogi, gi, overall, and exact USD spend.

- Sub-Experiment 2 (`gemini-4-neon` High-Thinking Referee-Zoom VAR Prompt):
  20-match Cal v2.4 Stress Set (10 remaining >2 pt misses including 8 blowouts + 2 reset FPs,
  plus 10 clean 0.0-error regression guards across 0-0, 2-0, 3-0, 5-0).
  Reuses identical cached Baseline results (`medium`, `5fps`, `high`) from
  `benchmarks/scoreboard_v2/dec10_v7_agentic_var/cache/` where available.
  Strict acceptance gate: V2 wins only if it lowers 20-match MAE with ZERO regressions
  (0 new false positives) on the 10 clean regression guards.

Safety & Budget Invariants:
1. Zero Dec10 heldout access (`assert_not_dec10_heldout` + explicit split != "heldout").
2. 100% masked video only (`"masked" in uri and "raw.mp4" not in uri`), audio stripped (`-an`).
3. Every temporary MP4 and Gemini Files API upload deleted in `finally:` blocks.
4. Hard USD spend caps (`pricing.py` table): <= $0.25 for Sub-Exp 1, <= $3.00 for Sub-Exp 2,
   <= $3.50 total combined.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import logging
import math
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
from google import genai
from google.genai import types

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (str(BACKEND_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rollmetrics.config import get_settings
from rollmetrics.evals.pricing import get_model_pricing
from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import (
    estimate_gemini_cost_usd,
    extract_interaction_text,
    extract_interaction_usage,
)
from rollmetrics.video.cv_neon_hybrid import (
    _TERMINAL_POLL_STATUSES,
    DECISION1_MODEL_ID,
    HIGHFPS_VAR_RESPONSE_SCHEMA,
    LOCKED_DEC10_HELDOUT_VIDEO_IDS,
    VALID_POINT_VALUES,
    BudgetExceededError,
    CVMatchEvidence,
    _atomic_write_json,
    _call_with_retries,
    _interaction_field,
    _is_transient_error,
    _upload_wait_active,
    assert_masked_calibration_record,
    assert_masked_uri,
    assert_not_dec10_heldout,
    build_agentic_highfps_var_prompt,
    build_decision1_dispute_questions,
    compute_match_score_metrics,
    cut_masked_dispute_clip_mp4,
    download_masked_gcs_video,
    estimate_decision1_cost_usd,
    format_mmss,
    load_clean_v24_calibration_records,
    load_fx2_referee_boxes,
    propose_agentic_candidate_windows,
    render_composite_refzoom_reel_5fps,
    sanitize_carbon_events,
)

from scripts.eval_v7_agentic_highfps_var import (
    DEFAULT_CHUNKED_CACHE,
    DEFAULT_D1_CACHE,
    DEFAULT_DATASET,
    DEFAULT_FX2,
    DEFAULT_HIGHFPS_CACHE,
    DEFAULT_NEON_CACHE,
    DEFAULT_STATES,
    DEFAULT_T3_CACHE,
    DEFAULT_V5_SHARDS,
    _build_stack_context,
)
from scripts.grow_cv_decision1_states import (
    DEFAULT_FEATURE_CACHE_ROOTS,
    OUTFIT_CHOICES,
    _extract_choice_answer,
    _resize_max_dim,
    build_start_crop_questions,
    compute_athlete_pair_crop_box,
    find_fx2_npz_path,
    load_fx2_features,
)

logger = logging.getLogger(__name__)

OUT_ROOT = REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v71_prompt_ab"
CACHE_ROOT = OUT_ROOT / "cache"
HAND_BURST_PATH = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl"
STATES_PATH = DEFAULT_STATES

# Fixed 10 remaining >2 pt misses from dec10_v7_agentic_var/eval.json (excluding SEQ03RpW5_I_19216)
STRESS_BIG_MISS_IDS: tuple[str, ...] = (
    "fac_ibjjf_hud_1TXZKaNWtHE_06454",  # GT [6, 12] blowout
    "fac_ibjjf_hud_xrGlt61mQpU_00252",  # GT [21, 0] blowout
    "fac_cbjj_hud_chfbGb6-kEg_06468",  # GT [0, 17] blowout
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_19340",  # GT [0, 16] blowout
    "fac_cbjj_hud_chfbGb6-kEg_02854",  # GT [0, 22] blowout
    "fac_ibjjf_hud_1TXZKaNWtHE_04450",  # GT [27, 0] blowout
    "fac_cbjj_hud_KferX2roQCo_02416",  # GT [4, 7] under-count
    "fac_ibjjf_hud_1TXZKaNWtHE_01472",  # GT [12, 0] blowout
    "fac_cbjj_hud_KferX2roQCo_19220",  # GT [7, 0] false-positive over-count
    "fac_cbjj_hud_XYDpt34co0U_14060",  # GT [0, 0] false-positive reset
)

RESET_FP_IDS: frozenset[str] = frozenset(
    {
        "fac_cbjj_hud_KferX2roQCo_19220",
        "fac_cbjj_hud_XYDpt34co0U_14060",
    }
)

# Fixed 10 clean 0.0-error Cal v2.4 regression guards across 0-0, 2-0, 3-0, 5-0 and all 4 broadcast families
REGRESSION_GUARD_IDS: tuple[str, ...] = (
    # 3x 0-0
    "fac_cbjj_hud_chfbGb6-kEg_06896",
    "fac_ibjjf_hud_1TXZKaNWtHE_08304",
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_10154",
    # 3x 2-0
    "fac_ibjjf_hud_xrGlt61mQpU_03152",
    "fac_smoothcomp_sauev_k7OEkJf1aVM_10308",
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_06374",
    # 2x 3-0
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_13492",
    "fac_smoothcomp_sauev_k7OEkJf1aVM_13410",
    # 2x 5-0
    "fac_cbjj_hud_KferX2roQCo_04530",
    "fac_smoothcomp_sauev_k7OEkJf1aVM_03068",
)


# ---------------------------------------------------------------------------
# Pricing-Table Hard Budget Guard
# ---------------------------------------------------------------------------


class PricingTableBudgetGuard:
    """Thread-safe hard USD budget circuit breaker enforcing pricing.py caps."""

    def __init__(self, max_budget_usd: float) -> None:
        self.max_budget_usd = max(0.0, float(max_budget_usd))
        self._lock = threading.Lock()
        self.spent_pricing_table_usd: float = 0.0
        self.spent_conservative_usd: float = 0.0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_thought_tokens: int = 0
        self.call_count: int = 0

    def check_can_spend(self, reserve_usd: float = 0.0) -> None:
        with self._lock:
            if self.spent_pricing_table_usd + max(0.0, reserve_usd) > self.max_budget_usd:
                raise BudgetExceededError(
                    f"Pricing-table budget cap reached: spent=${self.spent_pricing_table_usd:.4f} "
                    f"+ reserve=${reserve_usd:.4f} > cap=${self.max_budget_usd:.2f}"
                )

    def record_decision1(self, input_tokens: int) -> float:
        cost = estimate_decision1_cost_usd(input_tokens)
        with self._lock:
            self.spent_pricing_table_usd = round(self.spent_pricing_table_usd + cost, 6)
            self.spent_conservative_usd = round(self.spent_conservative_usd + cost, 6)
            self.total_input_tokens += max(0, int(input_tokens))
            self.call_count += 1
        return cost

    def record_neon(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        thought_tokens: int = 0,
        service_tier: str = "standard",
    ) -> dict[str, float]:
        pr = get_model_pricing(model)
        tier_mult = 0.5 if service_tier.strip().lower() in ("flex", "deferred") else 1.0
        tbl_usd = round(
            tier_mult
            * (
                (max(0, int(input_tokens)) / 1_000_000.0) * pr.input_usd_per_1m_tokens
                + (max(0, int(output_tokens)) / 1_000_000.0) * pr.output_usd_per_1m_tokens
            ),
            6,
        )
        std_tbl_usd = round(
            (max(0, int(input_tokens)) / 1_000_000.0) * pr.input_usd_per_1m_tokens
            + (max(0, int(output_tokens)) / 1_000_000.0) * pr.output_usd_per_1m_tokens,
            6,
        )
        cons_usd = estimate_gemini_cost_usd(
            model, input_tokens, output_tokens, service_tier=service_tier
        )
        with self._lock:
            self.spent_pricing_table_usd = round(self.spent_pricing_table_usd + tbl_usd, 6)
            self.spent_conservative_usd = round(self.spent_conservative_usd + cons_usd, 6)
            self.total_input_tokens += max(0, int(input_tokens))
            self.total_output_tokens += max(0, int(output_tokens))
            self.total_thought_tokens += max(0, int(thought_tokens))
            self.call_count += 1
        return {
            "pricing_table_cost_usd": tbl_usd,
            "standard_pricing_table_cost_usd": std_tbl_usd,
            "estimated_cost_usd": cons_usd,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_budget_usd": self.max_budget_usd,
                "spent_pricing_table_usd": round(self.spent_pricing_table_usd, 6),
                "spent_conservative_usd": round(self.spent_conservative_usd, 6),
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "total_thought_tokens": self.total_thought_tokens,
                "call_count": self.call_count,
            }


# ---------------------------------------------------------------------------
# Strict Safety Guards
# ---------------------------------------------------------------------------


def assert_strict_non_heldout_row(row: dict[str, Any]) -> str:
    """Enforces zero heldout access and strict masked GCS video URI."""
    split = str(row.get("split") or "").strip().lower()
    if split == "heldout":
        raise ValueError(f"Zero-heldout violation: split=='heldout' for {row.get('match_id')}")
    mid = str(row.get("match_id") or "")
    vid = str(row.get("video_id") or "")
    if vid in LOCKED_DEC10_HELDOUT_VIDEO_IDS or any(h in mid for h in LOCKED_DEC10_HELDOUT_VIDEO_IDS):
        raise ValueError(f"Zero-heldout violation: locked heldout stream in {mid!r}")
    uri = assert_masked_uri(str(row.get("gcs_masked_uri") or ""))
    if "raw.mp4" in uri.lower() or "masked" not in uri.lower():
        raise ValueError(f"Masked-only violation: {uri!r}")
    return uri


def _make_v1beta_client() -> genai.Client:
    cfg = get_settings()
    api_key = (cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in settings/environment.")
    return genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})


def _make_neon_client() -> genai.Client:
    cfg = get_settings()
    api_key = (cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in settings/environment.")
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=600000))


# ---------------------------------------------------------------------------
# V2 Prompts (Sub-Experiments 1a, 1b, 2)
# ---------------------------------------------------------------------------


def build_decision1_dispute_questions_v2(*, has_prior_25s: bool = False) -> dict[str, Any]:
    """V2 Sharp IBJJF Visual Rubric for 8-second masked dispute clips."""
    questions: dict[str, Any] = {
        "ref_confirms_points": {
            "type": "noul",
            "instructions": (
                "Inspect the foreground center BJJ referee in this 8-second masked clip. "
                "Does the foreground referee hold ONE arm raised clearly ABOVE shoulder height "
                "with 2, 3, or 4 distinct separated fingers held steady to award NEW IBJJF points? "
                "Answer YES only if the arm is raised ABOVE shoulder height with 2, 3, or 4 separated "
                "fingers held steady for a new live score on the foreground mat. "
                "Answer NO for ALL non-scoring gestures: "
                "(1) Advantage: arm extended horizontally out to the side at shoulder height with open palm or thumb; "
                "(2) Out-of-bounds reset: flat open palm pushing or gesturing toward the mat center; "
                "(3) Boundary or uniform fix: pointing downward or outward at the mat edge, belt, or gi; "
                "(4) Parou stop or match end: crossed arms, downward palms, two-arm stop, or winner hand-raise; "
                "(5) Cancel points: horizontal waving hand side-to-side cancelling a prior score; "
                "(6) Closed-fist penalty, background-mat referee, or scoreless grappling."
            ),
        },
        "clip_points_choice": {
            "type": "choice",
            "instructions": (
                "Classify the foreground center referee's hand gesture by arm angle and separated finger count "
                "in this 8-second masked clip."
            ),
            "criteria": {
                "0": (
                    "0 points (non-scoring): no overhead 2/3/4-finger point gesture. Includes horizontal "
                    "side-arm advantage, flat open palm pushing to center for out-of-bounds reset, pointing "
                    "down/out at boundary or gi, crossed/downward palms for Parou stop, horizontal waving "
                    "hand cancelling points, closed-fist penalty, winner hand-raise, background-mat referee, "
                    "or scoreless grappling."
                ),
                "2": (
                    "2 points: foreground referee holds ONE arm raised ABOVE shoulder height with 2 distinct "
                    "separated fingers (V-sign) held steady (takedown, sweep, knee on belly, or 3rd opponent penalty)."
                ),
                "3": (
                    "3 points: foreground referee holds ONE arm raised ABOVE shoulder height with 3 distinct "
                    "separated fingers held steady (guard pass)."
                ),
                "4": (
                    "4 points: foreground referee holds ONE arm raised ABOVE shoulder height with 4 distinct "
                    "separated fingers held steady and thumb tucked (mount or back control)."
                ),
            },
        },
    }
    if has_prior_25s:
        questions["is_resignal_duplicate"] = {
            "type": "noul",
            "instructions": (
                "Another score for the same athlete was already awarded within the past 25 seconds. "
                "Is the referee merely re-showing or repeating that same prior call to the scoring table "
                "without a new 3-second positional transition?"
            ),
        }
    return questions


def build_outfit_questions_baseline() -> dict[str, Any]:
    """Exact baseline left/right outfit questions from grow_cv_decision1_states.py."""
    full = build_start_crop_questions()
    return {
        "left_athlete_outfit": full["left_athlete_outfit"],
        "right_athlete_outfit": full["right_athlete_outfit"],
    }


def build_outfit_questions_v2() -> dict[str, Any]:
    """V2 Explicit Lapel/Belt vs Spandex/No-Belt Rubric for uniform classification."""
    criteria_v2 = {
        "white_gi": (
            "GI uniform: thick loose woven WHITE cotton jacket with overlapping collar lapels, "
            "a tied colored belt around the waist, and loose white gi pants."
        ),
        "blue_gi": (
            "GI uniform: thick loose woven BLUE cotton jacket with overlapping collar lapels, "
            "a tied colored belt around the waist, and loose blue gi pants."
        ),
        "black_gi": (
            "GI uniform: thick loose woven BLACK cotton jacket with overlapping collar lapels, "
            "a tied colored belt around the waist, and loose black gi pants."
        ),
        "other_gi": (
            "GI uniform: thick loose woven cotton jacket (other color) with overlapping collar lapels, "
            "a tied colored belt around the waist, and loose gi pants."
        ),
        "nogi_rashguard": (
            "NO-GI uniform: tight-fitting spandex rashguard or compression top (white, black, blue, "
            "or colored) and athletic shorts or spats with NO tied belt and NO jacket lapels."
        ),
    }
    instr_tpl = (
        "Classify the uniform of the foreground competing athlete on the {side} side. "
        "Check garment construction BEFORE fabric color: look closely for thick woven cotton "
        "jacket lapels, a tied colored belt around the waist, and loose pants (= gi); versus "
        "tight-fitting spandex rashguard and shorts/spats with NO belt and NO lapels "
        "(= nogi_rashguard, even if the rashguard is white, black, or blue)."
    )
    return {
        "left_athlete_outfit": {
            "type": "choice",
            "instructions": instr_tpl.format(side="LEFT"),
            "criteria": criteria_v2,
        },
        "right_athlete_outfit": {
            "type": "choice",
            "instructions": instr_tpl.format(side="RIGHT"),
            "criteria": criteria_v2,
        },
    }


def build_decision1_dispute_questions_v2b() -> dict[str, Any]:
    """V2b Competing-Class Visual Rubric separating overhead points vs side advantage vs reset/stop."""
    return {
        "gesture_class": {
            "type": "choice",
            "instructions": (
                "What gesture is the foreground center BJJ referee making in this 8-second masked clip? "
                "Focus on arm elevation relative to the shoulder and hand shape."
            ),
            "criteria": {
                "overhead_points": (
                    "Arm raised vertically ABOVE shoulder height holding 2, 3, or 4 separated fingers "
                    "steady to award IBJJF points (takedown, sweep, knee on belly, guard pass, mount, back)."
                ),
                "side_advantage": (
                    "Arm extended horizontally out to the side at shoulder height with open palm or thumb "
                    "to award an advantage (0 points)."
                ),
                "reset_stop_procedural": (
                    "Non-scoring procedural gesture: flat open palm pushing toward center for out-of-bounds reset, "
                    "pointing down/out at boundary or gi, crossed/downward palms for Parou stop, horizontal waving "
                    "hand cancelling points, closed-fist penalty, or end-of-match winner hand-raise."
                ),
                "no_ref_gesture": (
                    "No foreground referee scoring gesture visible (live grappling, referee hands down, "
                    "referee out of frame, or only a background-mat referee gesturing)."
                ),
            },
        },
        "clip_points_choice": {
            "type": "choice",
            "instructions": (
                "How many NEW IBJJF points does the foreground center referee clearly award in this clip?"
            ),
            "criteria": {
                "0": "0 points: side-arm advantage, reset/boundary/Parou/cancel/penalty gesture, or no scoring signal.",
                "2": "2 points: arm raised ABOVE shoulder with 2 separated fingers steady.",
                "3": "3 points: arm raised ABOVE shoulder with 3 separated fingers steady.",
                "4": "4 points: arm raised ABOVE shoulder with 4 separated fingers steady.",
            },
        },
    }


def build_outfit_questions_v2b() -> dict[str, Any]:
    """V2b Binary Gi-vs-NoGi + Outfit Rubric eliminating 4-vs-1 Gi probability split."""
    v2_outfits = build_outfit_questions_v2()
    return {
        "match_uniform_type": {
            "type": "choice",
            "instructions": (
                "Is this a GI match or a NO-GI match? Inspect the two foreground competing athletes for "
                "garment construction first: thick woven cotton kimono jackets with collar lapels, long loose "
                "sleeves, tied waist belts, and loose full-length pants (= gi); versus tight-fitting spandex "
                "rashguards/compression tops and athletic shorts or spats with NO tied belt and NO lapels (= nogi)."
            ),
            "criteria": {
                "gi": (
                    "GI match: athletes wear thick loose woven cotton BJJ kimono jackets with collar lapels, "
                    "tied colored belts around the waist, and loose full-length gi pants."
                ),
                "nogi": (
                    "NO-GI match: athletes wear tight-fitting spandex rashguards/compression tops (any color) "
                    "and fight shorts or compression spats with NO waist belt and NO kimono lapels."
                ),
            },
        },
        **v2_outfits,
    }


def build_agentic_highfps_var_prompt_v2(
    cv_ev: CVMatchEvidence,
    windows: list[dict[str, Any]],
    window_reel_map: list[dict[str, Any]],
    identity_header: dict[str, str],
    neon_events: list[dict[str, Any]],
    carbon_events: list[dict[str, Any]] | None = None,
    *,
    fps: int = 5,
) -> str:
    """V2 Chain-of-Intervals + Explicit Negative-Gesture Prompt for 5fps Referee-Zoom VAR."""
    a_attire = identity_header.get("athlete_a_attire") or "Athlete A (referee right arm / wristband side)"
    b_attire = identity_header.get("athlete_b_attire") or "Athlete B (referee left arm / bare wrist side)"
    wb_arm = identity_header.get("wristband_arm") or "right"

    map_lines: list[str] = []
    for wm, win in zip(window_reel_map, windows, strict=False):
        wi = wm["window_idx"]
        gt0, gt1 = float(wm["global_t0"]), float(wm["global_t1"])
        rt0, rt1 = float(wm["reel_t0"]), float(wm["reel_t1"])
        cues: list[str] = []
        for tr in cv_ev.v4_transitions:
            pts = int(tr.get("pts", 0) or 0)
            ts = float(tr.get("t_sec", 0.0) or 0.0)
            if pts in VALID_POINT_VALUES and (gt0 - 2.0) <= ts <= (gt1 + 2.0):
                arm = str(tr.get("arm") or "right").lower()
                cues.append(f"v5 Ath {'A' if arm == 'right' else 'B'} +{pts}@{ts:.1f}s")
        for ne in neon_events:
            ts = float(ne["timestamp_sec"])
            if (gt0 - 2.0) <= ts <= (gt1 + 2.0):
                cues.append(f"Neon Ath {ne['athlete']} +{ne['points']}@{ts:.1f}s")
        for ce in carbon_events or []:
            ts = float(ce["timestamp_sec"])
            if (gt0 - 2.0) <= ts <= (gt1 + 2.0):
                cues.append(f"Carbon Ath {ce['athlete']} +{ce['points']}@{ts:.1f}s")
        cue_s = "; ".join(cues[:6]) if cues else f"sources={win.get('sources', [])}"
        map_lines.append(
            f"  * Window W{wi}: reel {rt0:4.1f}s-{rt1:4.1f}s -> GLOBAL {gt0:5.1f}s-{gt1:5.1f}s "
            f"({format_mmss(gt0)}-{format_mmss(gt1)}) | cues: {cue_s}"
        )

    return (
        f"You are the Chief IBJJF Black-Belt Video Assistant Referee (VAR) performing a {fps} fps "
        f"(200ms spacing) forensic split-screen review of {len(windows)} candidate windows from a "
        f"masked {cv_ev.uniform} bout (full bout duration {cv_ev.duration_sec:.1f}s).\n\n"
        "SPLIT-SCREEN LAYOUT:\n"
        "- LEFT PANEL: Zoomed tracking view centered on the foreground referee's upper body and hands.\n"
        "- RIGHT PANEL: Full masked mat showing both athletes' grappling positions and 3.0s stabilizations.\n"
        "- Top-left yellow overlay `W{k} t=XXX.Xs` gives the exact GLOBAL match timestamp in seconds.\n\n"
        "LOCKED ATHLETE IDENTITY (MANDATORY ACROSS ALL WINDOWS):\n"
        f"- Athlete A: {a_attire}\n"
        f"- Athlete B: {b_attire}\n"
        f"- Referee arm mapping: Athlete A = foreground referee's ANATOMICAL RIGHT ARM (wristband arm: {wb_arm}); "
        "Athlete B = foreground referee's ANATOMICAL LEFT ARM (bare wrist).\n\n"
        "MANDATORY 3-STAGE CHAIN-OF-INTERVALS PROTOCOL:\n"
        "STAGE 1 - ENUMERATE EVERY OVERHEAD ARM-RAISE INTERVAL [t_start, t_end]:\n"
        "- Scan EVERY window at 200ms resolution on the LEFT PANEL and list in `audit_notes` every distinct "
        "interval `[t_start, t_end]` where the foreground center referee's arm rises ABOVE shoulder height.\n"
        "- Explicitly split brief 0.2s-0.6s arm drops or ascending finger shifts between consecutive awards "
        "in rapid scoring chains (for example: +3 guard_pass followed immediately by +4 mount = +7; "
        "+2 takedown/sweep followed by +3 guard_pass = +5; +2 sweep -> +4 mount = +6; "
        "+4 mount -> +4 back_control = +8). Emit EACH distinct award as its own chronological event.\n"
        "- Explicitly check for repeated mount or back_control entries after an escape or guard recovery: "
        "if the bottom athlete escapes or recovers guard/turtle and the top athlete later re-establishes "
        "mount or back_control for 3.0s with a fresh 4-finger signal, count BOTH distinct +4 awards.\n"
        "- Ignore cues from external detectors if the video contradicts them; trust the 5fps video evidence.\n\n"
        "STAGE 2 - EXPLICIT IBJJF NEGATIVE-GESTURE REJECTION GATE:\n"
        "For EVERY enumerated interval, REJECT and do NOT emit points if it matches any non-scoring gesture:\n"
        "- Out-of-bounds / center reset: flat open palm pushing or gesturing toward the mat center, or walking athletes back.\n"
        "- Boundary or gi fix: pointing downward or outward at the mat edge, belt, or lapel.\n"
        "- Parou stop or match end: crossed arms, downward palms, two-arm stop, brief open-palm hand lift "
        "immediately preceding a Parou/match-end stop in the final seconds, or winner hand-raise.\n"
        "- Cancel points: horizontal waving hand side-to-side erasing a prior point call.\n"
        "- Advantage: arm extended horizontally out to the side at shoulder height with open palm or thumb (0 pts).\n"
        "- Penalty: closed fist or finger pointing at an athlete (0 pts unless clearly 3rd penalty +2 pts).\n"
        "- Background-mat referee: any referee officiating a different mat behind the foreground match.\n"
        "- Repeat re-signal reminder: referee briefly drops arm and re-shows the SAME call to the table "
        "with NO new 3.0s positional transition in between (mark `is_resignal_reminder=true` and exclude from sum).\n\n"
        "STAGE 3 - CROSS-CHECK FINGER COUNT (2, 3, 4) AGAINST RIGHT-PANEL GRAPPLING TRANSITION:\n"
        "For each surviving overhead scoring interval, verify BOTH panels match before emitting:\n"
        "- 2 fingers <-> takedown, sweep, or knee_on_belly (3.0s stabilized).\n"
        "- 3 fingers <-> guard_pass (clearing legs from guard into side control/north-south for 3.0s; "
        "a guard_pass CANNOT be awarded immediately after knee_on_belly if the athlete was already past guard).\n"
        "- 4 fingers <-> mount, back_control, or back_mount (3.0s stabilized).\n"
        "- Confirm the foreground referee's anatomical arm (right=A, left=B) matches the scoring top athlete.\n\n"
        "CANDIDATE WINDOWS IN THIS REEL:\n"
        + "\n".join(map_lines)
        + "\n\nReturn strict JSON matching the schema. Put your Stage 1 interval list and Stage 2 rejections "
        "concisely in `audit_notes`. Use exact GLOBAL seconds from `t=XXX.Xs` for `timestamp_sec`, and sum only "
        "non-reminder valid IBJJF point events ({2, 3, 4}) into `points_a` and `points_b`."
    )


# ---------------------------------------------------------------------------
# Statistical Metrics Helpers
# ---------------------------------------------------------------------------


def compute_binary_metrics(y_true: list[int], y_prob: list[float], threshold: float = 0.50) -> dict[str, Any]:
    """Computes ROC AUC (exact Mann-Whitney U with tie averaging), Brier Score, F1/Prec/Rec/FPR."""
    n = len(y_true)
    if n == 0:
        return {}
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = n - n_pos

    # Exact ROC AUC with tie handling
    if n_pos > 0 and n_neg > 0:
        pos_scores = [p for p, y in zip(y_prob, y_true, strict=True) if y == 1]
        neg_scores = [p for p, y in zip(y_prob, y_true, strict=True) if y == 0]
        wins = 0.0
        for ps in pos_scores:
            for ns in neg_scores:
                if ps > ns:
                    wins += 1.0
                elif ps == ns:
                    wins += 0.5
        roc_auc = wins / float(n_pos * n_neg)
    else:
        roc_auc = float("nan")

    brier = sum((p - float(y)) ** 2 for p, y in zip(y_prob, y_true, strict=True)) / float(n)
    tp = sum(1 for p, y in zip(y_prob, y_true, strict=True) if p >= threshold and y == 1)
    fp = sum(1 for p, y in zip(y_prob, y_true, strict=True) if p >= threshold and y == 0)
    tn = sum(1 for p, y in zip(y_prob, y_true, strict=True) if p < threshold and y == 0)
    fn = sum(1 for p, y in zip(y_prob, y_true, strict=True) if p < threshold and y == 1)

    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    fpr = fp / float(fp + tn) if (fp + tn) > 0 else 0.0
    acc = (tp + tn) / float(n)

    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "roc_auc": round(roc_auc, 4) if not math.isnan(roc_auc) else None,
        "brier_score": round(brier, 4),
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "accuracy": round(acc, 4),
    }


def _evenly_spaced(items: list[Any], k: int) -> list[Any]:
    if len(items) <= k:
        return list(items)
    idxs = [round(i * (len(items) - 1) / float(k - 1)) for i in range(k)]
    seen: set[int] = set()
    out: list[Any] = []
    for idx in idxs:
        while idx in seen and idx + 1 < len(items):
            idx += 1
        seen.add(idx)
        out.append(items[idx])
    return out


# ---------------------------------------------------------------------------
# Sub-Experiment 1a: Decision-1 Dispute Veto Visual Rubric (60 Cal v2.4 events)
# ---------------------------------------------------------------------------


def select_1a_events(cal_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Selects 60 clean Cal v2.4 events: 30 true scoring points vs 30 true 0-pt / non-scoring raises."""
    hb_rows = [
        json.loads(line)
        for line in HAND_BURST_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hb_cal = [r for r in hb_rows if r.get("match_id") in cal_by_id]

    lbl_to_pts = {"two": 2, "three": 3, "four": 4}
    pos_by_val: dict[int, list[dict[str, Any]]] = {2: [], 3: [], 4: []}
    for r in sorted(hb_cal, key=lambda x: (x["match_id"], float(x["t0"]))):
        if r.get("win_type") == "pos" and r.get("label") in lbl_to_pts:
            pos_by_val[lbl_to_pts[r["label"]]].append(r)

    chosen_pos_raw = (
        _evenly_spaced(pos_by_val[2], 12)
        + _evenly_spaced(pos_by_val[3], 9)
        + _evenly_spaced(pos_by_val[4], 9)
    )
    events: list[dict[str, Any]] = []
    for r in chosen_pos_raw:
        mid = str(r["match_id"])
        rec = cal_by_id[mid]
        assert_not_dec10_heldout(rec)
        uri = assert_masked_calibration_record(rec)
        arm = str(r.get("arm") or "right").lower()
        t_center = round(0.5 * (float(r["t0"]) + float(r["t1"])), 2)
        gt_pts = lbl_to_pts[str(r["label"])]
        events.append(
            {
                "event_key": f"pos__{r['sample_id']}__{mid}__{round(t_center * 10):05d}",
                "match_id": mid,
                "gcs_masked_uri": uri,
                "duration_sec": float(rec.get("duration_sec") or 300.0),
                "timestamp_sec": t_center,
                "ref_arm": arm,
                "athlete": "A" if arm == "right" else "B",
                "gt_is_points": 1,
                "gt_points": gt_pts,
                "gt_subkind": f"points_{gt_pts}",
                "source": "hand_burst_labels_v1",
            }
        )

    # 24 human-verified non-scoring raises from hand_burst_labels_v1
    neg_hb_labels = {"procedural", "advantage", "penalty", "not_signal", "open_palm", "fist"}
    neg_hb = [
        r
        for r in sorted(hb_cal, key=lambda x: (x["match_id"], float(x["t0"])))
        if r.get("label") in neg_hb_labels
    ]
    for r in neg_hb:
        mid = str(r["match_id"])
        rec = cal_by_id[mid]
        assert_not_dec10_heldout(rec)
        uri = assert_masked_calibration_record(rec)
        arm = str(r.get("arm") or "right").lower()
        t_center = round(0.5 * (float(r["t0"]) + float(r["t1"])), 2)
        subkind = str(r["label"])
        events.append(
            {
                "event_key": f"neg_hb__{r['sample_id']}__{mid}__{round(t_center * 10):05d}",
                "match_id": mid,
                "gcs_masked_uri": uri,
                "duration_sec": float(rec.get("duration_sec") or 300.0),
                "timestamp_sec": t_center,
                "ref_arm": arm,
                "athlete": "A" if arm == "right" else "B",
                "gt_is_points": 0,
                "gt_points": 0,
                "gt_subkind": subkind,
                "source": "hand_burst_labels_v1",
            }
        )

    # + 6 gt_zero_match false-positive dispute clips from distinct 0-0 Cal v2.4 matches
    seen_zero_mids: set[str] = set()
    zero_candidates: list[dict[str, Any]] = []
    for p in sorted(DEFAULT_D1_CACHE.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        mid = str(d.get("match_id") or "")
        if mid not in cal_by_id or mid in seen_zero_mids:
            continue
        rec = cal_by_id[mid]
        if int(rec["in_clip_verified_points_a"]) + int(rec["in_clip_verified_points_b"]) != 0:
            continue
        seen_zero_mids.add(mid)
        zero_candidates.append(d)
    for d in zero_candidates[:6]:
        mid = str(d["match_id"])
        rec = cal_by_id[mid]
        assert_not_dec10_heldout(rec)
        uri = assert_masked_calibration_record(rec)
        ath = str(d.get("athlete") or "A")
        arm = "right" if ath == "A" else "left"
        ts = round(float(d["timestamp_sec"]), 2)
        events.append(
            {
                "event_key": f"neg_d1zero__{d['dispute_key']}",
                "match_id": mid,
                "gcs_masked_uri": uri,
                "duration_sec": float(rec.get("duration_sec") or 300.0),
                "timestamp_sec": ts,
                "ref_arm": arm,
                "athlete": ath,
                "gt_is_points": 0,
                "gt_points": 0,
                "gt_subkind": "reset_zero_match_fp",
                "source": "decision1_disputes_gt_zero",
            }
        )

    assert len(events) == 60, f"Expected 60 events for 1a, got {len(events)}"
    assert sum(e["gt_is_points"] for e in events) == 30
    return events


def _call_decision1_clip_variant(
    client: Any,
    clip_mp4_bytes: bytes,
    ev: dict[str, Any],
    *,
    t0: float,
    clip_dur: float,
    variant: str,
    budget_guard: PricingTableBudgetGuard,
) -> dict[str, Any]:
    budget_guard.check_can_spend(reserve_usd=0.002)
    b64 = base64.b64encode(clip_mp4_bytes).decode("ascii")
    if variant == "baseline":
        questions = build_decision1_dispute_questions(has_prior_25s=False)
    elif variant == "v2":
        questions = build_decision1_dispute_questions_v2(has_prior_25s=False)
    else:
        raise ValueError(f"Unknown 1a variant: {variant}")

    arm = str(ev["ref_arm"])
    ath = str(ev["athlete"])
    context_text = (
        f"Masked IBJJF BJJ match clip ({t0:.1f}s to {t0 + clip_dur:.1f}s; scoreboard areas are masked black). "
        f"Target athlete: Athlete {ath} (scored by foreground referee's anatomical {arm.upper()} arm). "
        f"Review referee hand signal near t={float(ev['timestamp_sec']):.1f}s.\n"
    )

    t_start = time.perf_counter()
    res = None
    last_err = ""
    for attempt in range(3):
        try:
            res = client.decisions.create(
                model=DECISION1_MODEL_ID,
                input=[
                    {"type": "text", "text": context_text},
                    {"type": "video", "data": b64, "mime_type": "video/mp4"},
                ],
                questions=questions,
            )
            break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            low = last_err.lower()
            if "prohibited_content" in low or "input blocked" in low:
                return {
                    "event_key": ev["event_key"],
                    "variant": variant,
                    "blocked": True,
                    "error": last_err[:200],
                    "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                    "input_tokens": 0,
                    "cost_usd": 0.0,
                    "p_ref_confirms_points": 0.5,
                    "clip_points_choice": "0",
                    "clip_points_probs": {"0": 0.25, "2": 0.25, "3": 0.25, "4": 0.25},
                }
            if attempt + 1 >= 3 or not _is_transient_error(exc):
                raise
            time.sleep(1.0 * (attempt + 1))

    if res is None:
        raise RuntimeError(f"gemini-decision-1 1a failed for {ev['event_key']}: {last_err}")

    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    usage = getattr(res, "usage", None)
    in_tok = int(getattr(usage, "total_input_tokens", 0) or 0)
    cost_usd = budget_guard.record_decision1(in_tok)

    ans = res.answers
    p_ref = float(ans["ref_confirms_points"].noul)
    cpc = ans["clip_points_choice"]
    probs = {str(k): round(float(v), 5) for k, v in dict(cpc.probabilities).items()}
    return {
        "event_key": ev["event_key"],
        "variant": variant,
        "blocked": False,
        "latency_ms": latency_ms,
        "input_tokens": in_tok,
        "cost_usd": cost_usd,
        "p_ref_confirms_points": round(p_ref, 5),
        "p_nonzero_choice": round(1.0 - float(probs.get("0", 0.0)), 5),
        "clip_points_choice": str(cpc.choice),
        "clip_points_probs": probs,
    }


def run_subexp_1a(
    cal_by_id: dict[str, dict[str, Any]],
    budget_guard: PricingTableBudgetGuard,
    *,
    workers: int = 4,
) -> dict[str, Any]:
    """Runs Sub-Experiment 1a (60 Cal v2.4 events, Baseline vs V2 on identical 8s masked clips)."""
    cache_dir = CACHE_ROOT / "subexp_1a"
    cache_dir.mkdir(parents=True, exist_ok=True)
    events = select_1a_events(cal_by_id)

    # Group events by match_id so each masked video is downloaded at most once
    by_mid: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        by_mid.setdefault(ev["match_id"], []).append(ev)

    client = _make_v1beta_client()
    results_by_key: dict[str, dict[str, Any]] = {}

    def _process_match(mid: str, ev_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out_rows: list[dict[str, Any]] = []
        need_download = False
        for ev in ev_list:
            cp = cache_dir / f"{ev['event_key']}.json"
            if not cp.is_file():
                need_download = True
                break

        if not need_download:
            for ev in ev_list:
                cp = cache_dir / f"{ev['event_key']}.json"
                row = json.loads(cp.read_text(encoding="utf-8"))
                row["from_cache"] = True
                out_rows.append(row)
            return out_rows

        uri = assert_masked_uri(ev_list[0]["gcs_masked_uri"])
        with tempfile.TemporaryDirectory(prefix=f"rm_ab1a_{mid[:12]}_") as tmp_str:
            src_mp4 = Path(tmp_str) / "masked_src.mp4"
            try:
                download_masked_gcs_video(uri, src_mp4)
                for ev in ev_list:
                    cp = cache_dir / f"{ev['event_key']}.json"
                    if cp.is_file():
                        row = json.loads(cp.read_text(encoding="utf-8"))
                        row["from_cache"] = True
                        out_rows.append(row)
                        continue
                    clip_bytes, t0, clip_dur = cut_masked_dispute_clip_mp4(
                        src_mp4,
                        float(ev["timestamp_sec"]),
                        float(ev["duration_sec"]),
                    )
                    base_res = _call_decision1_clip_variant(
                        client,
                        clip_bytes,
                        ev,
                        t0=t0,
                        clip_dur=clip_dur,
                        variant="baseline",
                        budget_guard=budget_guard,
                    )
                    v2_res = _call_decision1_clip_variant(
                        client,
                        clip_bytes,
                        ev,
                        t0=t0,
                        clip_dur=clip_dur,
                        variant="v2",
                        budget_guard=budget_guard,
                    )
                    row = {
                        **ev,
                        "t0": t0,
                        "clip_dur": clip_dur,
                        "baseline": base_res,
                        "v2": v2_res,
                        "from_cache": False,
                    }
                    _atomic_write_json(cp, row)
                    out_rows.append(row)
            finally:
                with contextlib.suppress(OSError):
                    if src_mp4.exists():
                        src_mp4.unlink()
        return out_rows

    logger.info("Sub-Experiment 1a: running %d events across %d Cal v2.4 matches...", len(events), len(by_mid))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_process_match, mid, evs): mid for mid, evs in by_mid.items()}
        for fut in as_completed(futs):
            for row in fut.result():
                results_by_key[row["event_key"]] = row

    ordered = [results_by_key[ev["event_key"]] for ev in events]

    def _eval_arm(arm_name: str) -> dict[str, Any]:
        y_true = [int(r["gt_is_points"]) for r in ordered]
        y_pref = [float(r[arm_name]["p_ref_confirms_points"]) for r in ordered]
        y_pnz = [float(r[arm_name].get("p_nonzero_choice", 1.0 - float(r[arm_name]["clip_points_probs"].get("0", 0.0)))) for r in ordered]

        m_pref = compute_binary_metrics(y_true, y_pref, threshold=0.50)
        m_pnz = compute_binary_metrics(y_true, y_pnz, threshold=0.50)

        # False-positive rate specifically on 0-pt resets (procedural + reset_zero_match_fp)
        reset_rows = [r for r in ordered if r["gt_subkind"] in ("procedural", "reset_zero_match_fp")]
        reset_fp_pref = sum(1 for r in reset_rows if float(r[arm_name]["p_ref_confirms_points"]) >= 0.50)
        reset_fp_pnz = sum(
            1 for r in reset_rows if (1.0 - float(r[arm_name]["clip_points_probs"].get("0", 0.0))) >= 0.50
        )

        # Advantage / penalty FPR
        advpen_rows = [r for r in ordered if r["gt_subkind"] in ("advantage", "penalty", "open_palm", "fist", "not_signal")]
        advpen_fp_pref = sum(1 for r in advpen_rows if float(r[arm_name]["p_ref_confirms_points"]) >= 0.50)

        # 4-way exact choice accuracy & positive-only finger accuracy
        exact_4way = sum(1 for r in ordered if str(r[arm_name]["clip_points_choice"]) == str(r["gt_points"]))
        pos_rows = [r for r in ordered if r["gt_is_points"] == 1]
        pos_exact_val = sum(1 for r in pos_rows if str(r[arm_name]["clip_points_choice"]) == str(r["gt_points"]))

        cost_usd = round(sum(float(r[arm_name].get("cost_usd", 0.0)) for r in ordered), 6)
        in_tok = sum(int(r[arm_name].get("input_tokens", 0)) for r in ordered)

        return {
            "p_ref_confirms_points": m_pref,
            "p_nonzero_choice": m_pnz,
            "reset_subset_n": len(reset_rows),
            "reset_fpr_pref_050": round(reset_fp_pref / float(max(1, len(reset_rows))), 4),
            "reset_fp_count_pref_050": reset_fp_pref,
            "reset_fpr_pnz_050": round(reset_fp_pnz / float(max(1, len(reset_rows))), 4),
            "advpen_subset_n": len(advpen_rows),
            "advpen_fpr_pref_050": round(advpen_fp_pref / float(max(1, len(advpen_rows))), 4),
            "choice_4way_acc": round(exact_4way / float(len(ordered)), 4),
            "pos_finger_acc": round(pos_exact_val / float(max(1, len(pos_rows))), 4),
            "input_tokens": in_tok,
            "cost_usd": cost_usd,
        }

    base_stats = _eval_arm("baseline")
    v2_stats = _eval_arm("v2")
    total_cost = round(base_stats["cost_usd"] + v2_stats["cost_usd"], 6)
    logger.info(
        "1a DONE | Baseline AUC=%.4f Brier=%.4f F1=%.4f ResetFPR=%.3f | V2 AUC=%.4f Brier=%.4f F1=%.4f ResetFPR=%.3f | Cost=$%.5f",
        base_stats["p_ref_confirms_points"]["roc_auc"],
        base_stats["p_ref_confirms_points"]["brier_score"],
        base_stats["p_ref_confirms_points"]["f1"],
        base_stats["reset_fpr_pref_050"],
        v2_stats["p_ref_confirms_points"]["roc_auc"],
        v2_stats["p_ref_confirms_points"]["brier_score"],
        v2_stats["p_ref_confirms_points"]["f1"],
        v2_stats["reset_fpr_pref_050"],
        total_cost,
    )
    return {
        "n_events": len(ordered),
        "n_pos": 30,
        "n_neg": 30,
        "baseline": base_stats,
        "v2": v2_stats,
        "total_cost_usd": total_cost,
        "events": ordered,
    }


# ---------------------------------------------------------------------------
# Sub-Experiment 1b: Decision-1 Uniform / Outfit Rubric (50 train_cal matches)
# ---------------------------------------------------------------------------


def select_1b_matches() -> list[dict[str, Any]]:
    """Selects 50 train_cal matches (25 nogi + 25 gi) stratified across all 4 broadcast families."""
    rows: list[dict[str, Any]] = []
    for line in STATES_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        split = str(r.get("split") or "").strip().lower()
        if split == "heldout":
            continue
        if any(h in str(r.get("match_id") or "") for h in LOCKED_DEC10_HELDOUT_VIDEO_IDS):
            continue
        assert_strict_non_heldout_row(r)
        if r.get("uniform_label") in ("gi", "nogi"):
            rows.append(r)

    quotas = {
        "cbjj_hud": 7,
        "ibjjf_hud": 6,
        "smoothcomp_pbjjf": 6,
        "smoothcomp_sauevents": 6,
    }
    selected: list[dict[str, Any]] = []
    for u_val in ("nogi", "gi"):
        for fam, q in quotas.items():
            pool = sorted(
                (r for r in rows if r.get("uniform_label") == u_val and r.get("hud_template") == fam),
                key=lambda x: str(x["match_id"]),
            )
            chosen = _evenly_spaced(pool, q)
            assert len(chosen) == q, f"Expected {q} rows for ({u_val}, {fam}), got {len(chosen)}"
            selected.extend(chosen)

    assert len(selected) == 50
    return selected


def _call_decision1_outfit_variant(
    client: Any,
    jpeg_bytes: bytes,
    t_sec: float,
    duration_sec: float,
    *,
    variant: str,
    budget_guard: PricingTableBudgetGuard,
) -> dict[str, Any]:
    budget_guard.check_can_spend(reserve_usd=0.0005)
    questions = build_outfit_questions_baseline() if variant == "baseline" else build_outfit_questions_v2()
    ctx = (
        f"Tight masked athlete-pair crop at match start t={t_sec:.1f}s of {duration_sec:.1f}s "
        "(scoreboard masked black). Focus on the two foreground competing athletes.\n"
    )
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    t0 = time.perf_counter()
    res = None
    last_err = ""
    for attempt in range(3):
        try:
            res = client.decisions.create(
                model=DECISION1_MODEL_ID,
                input=[
                    {"type": "text", "text": ctx},
                    {"type": "image", "data": b64, "mime_type": "image/jpeg"},
                ],
                questions=questions,
            )
            break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if "prohibited_content" in last_err.lower() or "input blocked" in last_err.lower():
                return {
                    "variant": variant,
                    "blocked": True,
                    "error": last_err[:200],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "input_tokens": 0,
                    "cost_usd": 0.0,
                    "left_outfit": "other_gi",
                    "right_outfit": "other_gi",
                    "left_probs": {},
                    "right_probs": {},
                }
            if attempt + 1 >= 3 or not _is_transient_error(exc):
                raise
            time.sleep(1.0 * (attempt + 1))

    if res is None:
        raise RuntimeError(f"gemini-decision-1 1b failed: {last_err}")

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    usage = getattr(res, "usage", None)
    in_tok = int(getattr(usage, "total_input_tokens", 0) or 0)
    cost_usd = budget_guard.record_decision1(in_tok)

    l_ch, l_pr = _extract_choice_answer(res.answers["left_athlete_outfit"], OUTFIT_CHOICES)
    r_ch, r_pr = _extract_choice_answer(res.answers["right_athlete_outfit"], OUTFIT_CHOICES)
    return {
        "variant": variant,
        "blocked": False,
        "latency_ms": latency_ms,
        "input_tokens": in_tok,
        "cost_usd": cost_usd,
        "left_outfit": l_ch,
        "right_outfit": r_ch,
        "left_probs": l_pr,
        "right_probs": r_pr,
    }


def run_subexp_1b(
    budget_guard: PricingTableBudgetGuard,
    *,
    workers: int = 4,
) -> dict[str, Any]:
    """Runs Sub-Experiment 1b (50 train_cal matches: 25 nogi + 25 gi, Baseline vs V2)."""
    cache_dir = CACHE_ROOT / "subexp_1b"
    cache_dir.mkdir(parents=True, exist_ok=True)
    matches = select_1b_matches()
    client = _make_v1beta_client()
    results_by_mid: dict[str, dict[str, Any]] = {}

    def _process_one(row: dict[str, Any]) -> dict[str, Any]:
        mid = str(row["match_id"])
        cp = cache_dir / f"{mid}.json"
        if cp.is_file():
            cached = json.loads(cp.read_text(encoding="utf-8"))
            cached["from_cache"] = True
            return cached

        uri = assert_strict_non_heldout_row(row)
        decoded_frames = row.get("decoded_frames") or []
        t_start = float(decoded_frames[0]["t_sec"]) if decoded_frames else 3.0
        dur = float(row.get("duration_sec") or 300.0)

        # Locate fx2 features (excluding heldout root strictly!)
        non_heldout_fx_roots = [
            r for r in DEFAULT_FEATURE_CACHE_ROOTS if "heldout" not in str(r).lower()
        ]
        npz_path = find_fx2_npz_path(mid, cache_roots=non_heldout_fx_roots)
        fx2_feat = load_fx2_features(npz_path)

        with tempfile.TemporaryDirectory(prefix=f"rm_ab1b_{mid[:12]}_") as tmp_str:
            src_mp4 = Path(tmp_str) / "masked_src.mp4"
            try:
                download_masked_gcs_video(uri, src_mp4)
                cap = cv2.VideoCapture(str(src_mp4))
                if not cap.isOpened():
                    raise RuntimeError(f"OpenCV failed to open {src_mp4}")
                try:
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    fcount = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    if fps > 0.0 and fcount > 0:
                        f_idx = max(0, min(fcount - 1, round(t_start * fps)))
                        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    else:
                        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_start * 1000.0))
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = cap.read()
                    if not ok or frame is None:
                        raise RuntimeError(f"Failed to decode start frame for {mid}")
                finally:
                    cap.release()

                fh, fw = frame.shape[:2]
                x1, y1, x2, y2, crop_src = compute_athlete_pair_crop_box(fx2_feat, t_start, fw, fh)
                cropped = frame[y1:y2, x1:x2]
                resized = _resize_max_dim(cropped, max_dim=768)
                enc_ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                if not enc_ok:
                    raise RuntimeError(f"JPEG encode failed for {mid}")
                jpeg_bytes = buf.tobytes()
            finally:
                with contextlib.suppress(OSError):
                    if src_mp4.exists():
                        src_mp4.unlink()

        base_res = _call_decision1_outfit_variant(
            client, jpeg_bytes, t_start, dur, variant="baseline", budget_guard=budget_guard
        )
        v2_res = _call_decision1_outfit_variant(
            client, jpeg_bytes, t_start, dur, variant="v2", budget_guard=budget_guard
        )
        out = {
            "match_id": mid,
            "split": str(row.get("split") or ""),
            "hud_template": str(row.get("hud_template") or ""),
            "uniform_label": str(row.get("uniform_label") or ""),
            "t_start": round(t_start, 2),
            "crop_source": crop_src,
            "historical_left_outfit": str(row.get("left_outfit") or ""),
            "historical_right_outfit": str(row.get("right_outfit") or ""),
            "baseline": base_res,
            "v2": v2_res,
            "from_cache": False,
        }
        _atomic_write_json(cp, out)
        return out

    logger.info("Sub-Experiment 1b: running %d train_cal matches (25 nogi + 25 gi)...", len(matches))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_process_one, row): row["match_id"] for row in matches}
        for fut in as_completed(futs):
            res = fut.result()
            results_by_mid[res["match_id"]] = res

    ordered = [results_by_mid[m["match_id"]] for m in matches]

    def _eval_outfit_arm(arm: str) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        for u_val in ("nogi", "gi", "overall"):
            sub = ordered if u_val == "overall" else [r for r in ordered if r["uniform_label"] == u_val]
            ath_ok = 0
            ath_tot = 0
            both_ok = 0
            for r in sub:
                gt_nogi = r["uniform_label"] == "nogi"
                if arm == "historical":
                    l_pred, r_pred = r["historical_left_outfit"], r["historical_right_outfit"]
                else:
                    l_pred, r_pred = r[arm]["left_outfit"], r[arm]["right_outfit"]
                l_ok = (l_pred == "nogi_rashguard") == gt_nogi
                r_ok = (r_pred == "nogi_rashguard") == gt_nogi
                ath_ok += int(l_ok) + int(r_ok)
                ath_tot += 2
                both_ok += int(l_ok and r_ok)
            stats[u_val] = {
                "n_matches": len(sub),
                "athletes_correct": ath_ok,
                "athletes_total": ath_tot,
                "per_athlete_acc": round(ath_ok / float(max(1, ath_tot)), 4),
                "both_athletes_acc": round(both_ok / float(max(1, len(sub))), 4),
            }
        by_fam: dict[str, Any] = {}
        for fam in ("cbjj_hud", "ibjjf_hud", "smoothcomp_pbjjf", "smoothcomp_sauevents"):
            sub = [r for r in ordered if r["hud_template"] == fam and r["uniform_label"] == "nogi"]
            ok = 0
            for r in sub:
                l_pred = r["historical_left_outfit"] if arm == "historical" else r[arm]["left_outfit"]
                r_pred = r["historical_right_outfit"] if arm == "historical" else r[arm]["right_outfit"]
                ok += int(l_pred == "nogi_rashguard") + int(r_pred == "nogi_rashguard")
            by_fam[fam] = {
                "n_matches": len(sub),
                "athletes_correct": ok,
                "athletes_total": 2 * len(sub),
                "nogi_acc": round(ok / float(max(1, 2 * len(sub))), 4),
            }
        stats["nogi_by_family"] = by_fam
        if arm != "historical":
            stats["input_tokens"] = sum(int(r[arm].get("input_tokens", 0)) for r in ordered)
            stats["cost_usd"] = round(sum(float(r[arm].get("cost_usd", 0.0)) for r in ordered), 6)
        return stats

    hist_stats = _eval_outfit_arm("historical")
    base_stats = _eval_outfit_arm("baseline")
    v2_stats = _eval_outfit_arm("v2")
    total_cost = round(base_stats["cost_usd"] + v2_stats["cost_usd"], 6)
    logger.info(
        "1b DONE | Baseline nogi=%.1f%% gi=%.1f%% all=%.1f%% | V2 nogi=%.1f%% gi=%.1f%% all=%.1f%% | Cost=$%.5f",
        100 * base_stats["nogi"]["per_athlete_acc"],
        100 * base_stats["gi"]["per_athlete_acc"],
        100 * base_stats["overall"]["per_athlete_acc"],
        100 * v2_stats["nogi"]["per_athlete_acc"],
        100 * v2_stats["gi"]["per_athlete_acc"],
        100 * v2_stats["overall"]["per_athlete_acc"],
        total_cost,
    )
    return {
        "n_matches": len(ordered),
        "historical_subset": hist_stats,
        "baseline": base_stats,
        "v2": v2_stats,
        "total_cost_usd": total_cost,
        "matches": ordered,
    }


def run_subexp_1a_v2b(
    cal_by_id: dict[str, dict[str, Any]],
    budget_guard: PricingTableBudgetGuard,
    *,
    workers: int = 6,
) -> dict[str, Any]:
    """Runs V2b competing-class gesture rubric on the exact same 60 Cal v2.4 events."""
    cache_dir = CACHE_ROOT / "subexp_1a_v2b"
    cache_dir.mkdir(parents=True, exist_ok=True)
    events = select_1a_events(cal_by_id)
    by_mid: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        by_mid.setdefault(ev["match_id"], []).append(ev)

    client = _make_v1beta_client()
    results_by_key: dict[str, dict[str, Any]] = {}
    questions = build_decision1_dispute_questions_v2b()

    def _process_match(mid: str, ev_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out_rows: list[dict[str, Any]] = []
        if all((cache_dir / f"{ev['event_key']}.json").is_file() for ev in ev_list):
            for ev in ev_list:
                row = json.loads((cache_dir / f"{ev['event_key']}.json").read_text(encoding="utf-8"))
                row["from_cache"] = True
                out_rows.append(row)
            return out_rows

        uri = assert_masked_uri(ev_list[0]["gcs_masked_uri"])
        with tempfile.TemporaryDirectory(prefix=f"rm_ab1av2b_{mid[:10]}_") as tmp_str:
            src_mp4 = Path(tmp_str) / "masked_src.mp4"
            try:
                download_masked_gcs_video(uri, src_mp4)
                for ev in ev_list:
                    cp = cache_dir / f"{ev['event_key']}.json"
                    if cp.is_file():
                        row = json.loads(cp.read_text(encoding="utf-8"))
                        row["from_cache"] = True
                        out_rows.append(row)
                        continue
                    clip_bytes, t0, clip_dur = cut_masked_dispute_clip_mp4(
                        src_mp4, float(ev["timestamp_sec"]), float(ev["duration_sec"])
                    )
                    budget_guard.check_can_spend(reserve_usd=0.002)
                    b64 = base64.b64encode(clip_bytes).decode("ascii")
                    arm = str(ev["ref_arm"])
                    ath = str(ev["athlete"])
                    ctx = (
                        f"Masked IBJJF BJJ match clip ({t0:.1f}s to {t0 + clip_dur:.1f}s; scoreboard areas are masked black). "
                        f"Target athlete: Athlete {ath} (scored by foreground referee's anatomical {arm.upper()} arm). "
                        f"Review referee hand signal near t={float(ev['timestamp_sec']):.1f}s.\n"
                    )
                    t_s = time.perf_counter()
                    res = None
                    for attempt in range(3):
                        try:
                            res = client.decisions.create(
                                model=DECISION1_MODEL_ID,
                                input=[
                                    {"type": "text", "text": ctx},
                                    {"type": "video", "data": b64, "mime_type": "video/mp4"},
                                ],
                                questions=questions,
                            )
                            break
                        except Exception as exc:
                            if attempt + 1 >= 3 or not _is_transient_error(exc):
                                raise
                            time.sleep(1.0 * (attempt + 1))
                    assert res is not None
                    lat_ms = round((time.perf_counter() - t_s) * 1000.0, 1)
                    in_tok = int(getattr(getattr(res, "usage", None), "total_input_tokens", 0) or 0)
                    cost_usd = budget_guard.record_decision1(in_tok)
                    gc = res.answers["gesture_class"]
                    gc_probs = {str(k): round(float(v), 5) for k, v in dict(gc.probabilities).items()}
                    cpc = res.answers["clip_points_choice"]
                    cp_probs = {str(k): round(float(v), 5) for k, v in dict(cpc.probabilities).items()}
                    row = {
                        **ev,
                        "latency_ms": lat_ms,
                        "input_tokens": in_tok,
                        "cost_usd": cost_usd,
                        "gesture_choice": str(gc.choice),
                        "gesture_probs": gc_probs,
                        "p_overhead_points": float(gc_probs.get("overhead_points", 0.0)),
                        "p_nonzero_choice": round(1.0 - float(cp_probs.get("0", 0.0)), 5),
                        "clip_points_choice": str(cpc.choice),
                        "clip_points_probs": cp_probs,
                        "from_cache": False,
                    }
                    _atomic_write_json(cp, row)
                    out_rows.append(row)
            finally:
                with contextlib.suppress(OSError):
                    if src_mp4.exists():
                        src_mp4.unlink()
        return out_rows

    logger.info("Sub-Experiment 1a V2b: running %d events across %d matches...", len(events), len(by_mid))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_process_match, mid, evs): mid for mid, evs in by_mid.items()}
        for fut in as_completed(futs):
            for row in fut.result():
                results_by_key[row["event_key"]] = row

    ordered = [results_by_key[ev["event_key"]] for ev in events]
    y_true = [int(r["gt_is_points"]) for r in ordered]
    y_gc = [float(r["p_overhead_points"]) for r in ordered]
    y_pnz = [float(r["p_nonzero_choice"]) for r in ordered]
    m_gc = compute_binary_metrics(y_true, y_gc, threshold=0.50)
    m_pnz = compute_binary_metrics(y_true, y_pnz, threshold=0.50)
    reset_rows = [r for r in ordered if r["gt_subkind"] in ("procedural", "reset_zero_match_fp")]
    reset_fp_gc = sum(1 for r in reset_rows if float(r["p_overhead_points"]) >= 0.50)
    exact_4way = sum(1 for r in ordered if str(r["clip_points_choice"]) == str(r["gt_points"]))
    pos_rows = [r for r in ordered if r["gt_is_points"] == 1]
    pos_exact_val = sum(1 for r in pos_rows if str(r["clip_points_choice"]) == str(r["gt_points"]))
    cost_usd = round(sum(float(r.get("cost_usd", 0.0)) for r in ordered), 6)
    logger.info(
        "1a V2b DONE | p_overhead AUC=%.4f Brier=%.4f F1=%.4f ResetFPR=%.3f | 1-p0 AUC=%.4f | Cost=$%.5f",
        m_gc["roc_auc"],
        m_gc["brier_score"],
        m_gc["f1"],
        reset_fp_gc / float(max(1, len(reset_rows))),
        m_pnz["roc_auc"],
        cost_usd,
    )
    return {
        "p_overhead_points": m_gc,
        "p_nonzero_choice": m_pnz,
        "reset_subset_n": len(reset_rows),
        "reset_fpr_050": round(reset_fp_gc / float(max(1, len(reset_rows))), 4),
        "reset_fp_count_050": reset_fp_gc,
        "choice_4way_acc": round(exact_4way / float(len(ordered)), 4),
        "pos_finger_acc": round(pos_exact_val / float(max(1, len(pos_rows))), 4),
        "input_tokens": sum(int(r.get("input_tokens", 0)) for r in ordered),
        "cost_usd": cost_usd,
        "events": ordered,
    }


def run_subexp_1b_v2b(
    budget_guard: PricingTableBudgetGuard,
    *,
    workers: int = 6,
) -> dict[str, Any]:
    """Runs V2b Binary Gi-vs-NoGi + Outfit Rubric on the exact same 50 train_cal matches."""
    cache_dir = CACHE_ROOT / "subexp_1b_v2b"
    cache_dir.mkdir(parents=True, exist_ok=True)
    matches = select_1b_matches()
    client = _make_v1beta_client()
    questions = build_outfit_questions_v2b()
    results_by_mid: dict[str, dict[str, Any]] = {}

    def _process_one(row: dict[str, Any]) -> dict[str, Any]:
        mid = str(row["match_id"])
        cp = cache_dir / f"{mid}.json"
        if cp.is_file():
            cached = json.loads(cp.read_text(encoding="utf-8"))
            cached["from_cache"] = True
            return cached

        uri = assert_strict_non_heldout_row(row)
        decoded_frames = row.get("decoded_frames") or []
        t_start = float(decoded_frames[0]["t_sec"]) if decoded_frames else 3.0
        dur = float(row.get("duration_sec") or 300.0)
        non_heldout_fx_roots = [
            r for r in DEFAULT_FEATURE_CACHE_ROOTS if "heldout" not in str(r).lower()
        ]
        npz_path = find_fx2_npz_path(mid, cache_roots=non_heldout_fx_roots)
        fx2_feat = load_fx2_features(npz_path)

        with tempfile.TemporaryDirectory(prefix=f"rm_ab1bv2b_{mid[:10]}_") as tmp_str:
            src_mp4 = Path(tmp_str) / "masked_src.mp4"
            try:
                download_masked_gcs_video(uri, src_mp4)
                cap = cv2.VideoCapture(str(src_mp4))
                try:
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    fcount = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    if fps > 0.0 and fcount > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(fcount - 1, round(t_start * fps))))
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = cap.read()
                    assert ok and frame is not None
                finally:
                    cap.release()
                fh, fw = frame.shape[:2]
                x1, y1, x2, y2, _ = compute_athlete_pair_crop_box(fx2_feat, t_start, fw, fh)
                resized = _resize_max_dim(frame[y1:y2, x1:x2], max_dim=768)
                ok_enc, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                assert ok_enc
                jpeg_bytes = buf.tobytes()
            finally:
                with contextlib.suppress(OSError):
                    if src_mp4.exists():
                        src_mp4.unlink()

        budget_guard.check_can_spend(reserve_usd=0.0005)
        ctx = (
            f"Tight masked athlete-pair crop at match start t={t_start:.1f}s of {dur:.1f}s "
            "(scoreboard masked black). Focus on the two foreground competing athletes.\n"
        )
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        t0 = time.perf_counter()
        res = None
        for attempt in range(3):
            try:
                res = client.decisions.create(
                    model=DECISION1_MODEL_ID,
                    input=[
                        {"type": "text", "text": ctx},
                        {"type": "image", "data": b64, "mime_type": "image/jpeg"},
                    ],
                    questions=questions,
                )
                break
            except Exception as exc:
                if attempt + 1 >= 3 or not _is_transient_error(exc):
                    raise
                time.sleep(1.0 * (attempt + 1))
        assert res is not None
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        in_tok = int(getattr(getattr(res, "usage", None), "total_input_tokens", 0) or 0)
        cost_usd = budget_guard.record_decision1(in_tok)
        u_ch, u_pr = _extract_choice_answer(res.answers["match_uniform_type"], ("gi", "nogi"))
        l_ch, l_pr = _extract_choice_answer(res.answers["left_athlete_outfit"], OUTFIT_CHOICES)
        r_ch, r_pr = _extract_choice_answer(res.answers["right_athlete_outfit"], OUTFIT_CHOICES)
        gi_only = ("white_gi", "blue_gi", "black_gi", "other_gi")
        if u_ch == "nogi":
            l_gated, r_gated = "nogi_rashguard", "nogi_rashguard"
        else:
            l_gated = max(gi_only, key=lambda c: float(l_pr.get(c, 0.0)))
            r_gated = max(gi_only, key=lambda c: float(r_pr.get(c, 0.0)))
        out = {
            "match_id": mid,
            "hud_template": str(row.get("hud_template") or ""),
            "uniform_label": str(row.get("uniform_label") or ""),
            "latency_ms": lat_ms,
            "input_tokens": in_tok,
            "cost_usd": cost_usd,
            "match_uniform_choice": u_ch,
            "match_uniform_probs": u_pr,
            "left_outfit_gated": l_gated,
            "right_outfit_gated": r_gated,
            "left_outfit_raw": l_ch,
            "right_outfit_raw": r_ch,
            "from_cache": False,
        }
        _atomic_write_json(cp, out)
        return out

    logger.info("Sub-Experiment 1b V2b: running %d train_cal matches...", len(matches))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_process_one, row): row["match_id"] for row in matches}
        for fut in as_completed(futs):
            res = fut.result()
            results_by_mid[res["match_id"]] = res

    ordered = [results_by_mid[m["match_id"]] for m in matches]
    stats: dict[str, Any] = {}
    for u_val in ("nogi", "gi", "overall"):
        sub = ordered if u_val == "overall" else [r for r in ordered if r["uniform_label"] == u_val]
        ath_ok = 0
        ath_tot = 0
        both_ok = 0
        for r in sub:
            gt_nogi = r["uniform_label"] == "nogi"
            l_ok = (r["left_outfit_gated"] == "nogi_rashguard") == gt_nogi
            r_ok = (r["right_outfit_gated"] == "nogi_rashguard") == gt_nogi
            ath_ok += int(l_ok) + int(r_ok)
            ath_tot += 2
            both_ok += int(l_ok and r_ok)
        stats[u_val] = {
            "n_matches": len(sub),
            "athletes_correct": ath_ok,
            "athletes_total": ath_tot,
            "per_athlete_acc": round(ath_ok / float(max(1, ath_tot)), 4),
            "both_athletes_acc": round(both_ok / float(max(1, len(sub))), 4),
        }
    by_fam: dict[str, Any] = {}
    for fam in ("cbjj_hud", "ibjjf_hud", "smoothcomp_pbjjf", "smoothcomp_sauevents"):
        sub = [r for r in ordered if r["hud_template"] == fam and r["uniform_label"] == "nogi"]
        ok = sum(
            int(r["left_outfit_gated"] == "nogi_rashguard") + int(r["right_outfit_gated"] == "nogi_rashguard")
            for r in sub
        )
        by_fam[fam] = {
            "n_matches": len(sub),
            "athletes_correct": ok,
            "athletes_total": 2 * len(sub),
            "nogi_acc": round(ok / float(max(1, 2 * len(sub))), 4),
        }
    stats["nogi_by_family"] = by_fam
    stats["input_tokens"] = sum(int(r.get("input_tokens", 0)) for r in ordered)
    stats["cost_usd"] = round(sum(float(r.get("cost_usd", 0.0)) for r in ordered), 6)
    stats["matches"] = ordered
    logger.info(
        "1b V2b DONE | nogi=%.1f%% gi=%.1f%% all=%.1f%% | Cost=$%.5f",
        100 * stats["nogi"]["per_athlete_acc"],
        100 * stats["gi"]["per_athlete_acc"],
        100 * stats["overall"]["per_athlete_acc"],
        stats["cost_usd"],
    )
    return stats


# ---------------------------------------------------------------------------
# Sub-Experiment 2: Neon High-Thinking Referee-Zoom Prompt A/B (20-match Stress Set)
# ---------------------------------------------------------------------------


def _run_neon_interaction_on_uploaded_reel(
    client: Any,
    up_uri: str,
    prompt: str,
    *,
    match_id: str,
    variant: str,
    duration_sec: float,
    model: str = "gemini-4-neon",
    fps: int = 5,
    media_resolution: str = "medium",
    thinking_level: str = "high",
    service_tier: str = "flex",
    budget_guard: PricingTableBudgetGuard,
) -> dict[str, Any]:
    reserve = 0.08 if service_tier == "flex" else 0.16
    budget_guard.check_can_spend(reserve_usd=reserve)

    t_api0 = time.perf_counter()
    req_tier = (service_tier or "standard").strip().lower()
    actual_tier = req_tier if req_tier in ("flex", "priority") else "standard"

    video_input: dict[str, Any] = {
        "type": "video",
        "uri": up_uri,
        "mime_type": "video/mp4",
        "processing": {"fps": float(fps), "content_layers": ["frames"]},
        "resolution": media_resolution,
    }
    gen_cfg: dict[str, Any] = {
        "temperature": 0.1,
        "thinking_level": thinking_level,
    }
    kwargs: dict[str, Any] = {
        "model": model,
        "input": [video_input, {"type": "text", "text": prompt}],
        "generation_config": gen_cfg,
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": HIGHFPS_VAR_RESPONSE_SCHEMA,
        },
        "background": True,
    }
    if actual_tier in ("flex", "priority"):
        kwargs["service_tier"] = actual_tier

    def _submit_and_poll(call_kw: dict[str, Any], poll_timeout_s: float) -> Any:
        inter = _call_with_retries(lambda: client.interactions.create(**call_kw))
        st = str(_interaction_field(inter, "status") or "").strip().lower()
        cur_id = str(_interaction_field(inter, "id") or "").strip()
        dl = time.monotonic() + poll_timeout_s
        while st and st != "completed" and cur_id:
            if st in _TERMINAL_POLL_STATUSES:
                raise RuntimeError(f"Neon {variant} interaction {cur_id} terminated status={st}")
            if time.monotonic() >= dl:
                raise TimeoutError(f"Neon {variant} interaction {cur_id} timed out")
            time.sleep(3.0)
            inter = _call_with_retries(lambda _id=cur_id: client.interactions.get(id=_id))
            st = str(_interaction_field(inter, "status") or "").strip().lower()
        return inter

    try:
        poll_s = 240.0 if actual_tier == "flex" else 600.0
        interaction = _submit_and_poll(kwargs, poll_s)
    except Exception as exc:
        if actual_tier == "flex":
            logger.warning(
                "Neon %s flex tier failed/timed out on %s (%s); retrying on standard.",
                variant,
                match_id,
                exc,
            )
            budget_guard.check_can_spend(reserve_usd=0.16)
            std_kwargs = {k: v for k, v in kwargs.items() if k != "service_tier"}
            actual_tier = "standard"
            interaction = _submit_and_poll(std_kwargs, 600.0)
        else:
            raise

    api_latency_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
    raw_text = extract_interaction_text(interaction)
    in_tok, out_tok, th_tok = extract_interaction_usage(interaction)
    parsed = parse_json_lenient(raw_text)
    sanitized = sanitize_carbon_events(parsed, duration_sec)
    costs = budget_guard.record_neon(model, in_tok, out_tok, th_tok, service_tier=actual_tier)

    return {
        "match_id": match_id,
        "variant": variant,
        "model": model,
        "fps": fps,
        "media_resolution": media_resolution,
        "thinking_level": thinking_level,
        "service_tier": actual_tier,
        "api_latency_ms": api_latency_ms,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thought_tokens": th_tok,
        "pricing_table_cost_usd": costs["pricing_table_cost_usd"],
        "standard_pricing_table_cost_usd": costs["standard_pricing_table_cost_usd"],
        "estimated_cost_usd": costs["estimated_cost_usd"],
        "raw_parsed": parsed,
        "sanitized_events": sanitized,
        "from_cache": False,
        "reused_v7_cache": False,
    }


def _score_neon_result(rec: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
    gt_a = int(rec["in_clip_verified_points_a"])
    gt_b = int(rec["in_clip_verified_points_b"])
    san = res.get("sanitized_events") or []
    pa = sum(int(e["points"]) for e in san if e.get("athlete") == "A")
    pb = sum(int(e["points"]) for e in san if e.get("athlete") == "B")
    m = compute_match_score_metrics(gt_a, gt_b, pa, pb)
    return {
        "gt_pts": [gt_a, gt_b],
        "pred_pts": [pa, pb],
        "n_events": len(san),
        **m,
    }


def run_subexp_2(
    records: list[dict[str, Any]],
    budget_guard: PricingTableBudgetGuard,
    *,
    service_tier: str = "flex",
    workers: int = 3,
) -> dict[str, Any]:
    """Runs Sub-Experiment 2 on the 20-match Cal v2.4 Stress Set (10 misses + 10 clean guards)."""
    base_cache_dir = CACHE_ROOT / "subexp_2_baseline"
    v2_cache_dir = CACHE_ROOT / "subexp_2_v2"
    base_cache_dir.mkdir(parents=True, exist_ok=True)
    v2_cache_dir.mkdir(parents=True, exist_ok=True)

    rec_by_id = {str(r["match_id"]): r for r in records}
    all_20_ids = list(STRESS_BIG_MISS_IDS) + list(REGRESSION_GUARD_IDS)
    assert len(all_20_ids) == 20 and len(set(all_20_ids)) == 20

    for mid in all_20_ids:
        assert mid in rec_by_id, f"Missing Cal v2.4 match_id: {mid}"
        assert_not_dec10_heldout(rec_by_id[mid])
        assert_masked_calibration_record(rec_by_id[mid])

    ctx = _build_stack_context(
        records,
        DEFAULT_V5_SHARDS,
        DEFAULT_FX2,
        DEFAULT_NEON_CACHE,
        DEFAULT_D1_CACHE,
        DEFAULT_T3_CACHE,
        DEFAULT_CHUNKED_CACHE,
        DEFAULT_STATES,
    )
    client = _make_neon_client()

    results: dict[str, dict[str, Any]] = {}

    def _run_one_match(mid: str) -> dict[str, Any]:
        rec = rec_by_id[mid]
        safe_uri = assert_masked_calibration_record(rec)
        cv_ev = ctx["cv_by_id"][mid]
        neon_evs = ctx["neon_san_by_id"][mid]
        carbon_evs = ctx["carbon_san_by_id"].get(mid)
        states = ctx["states_by_id"].get(mid)
        id_header = ctx["id_header_by_id"][mid]

        windows = propose_agentic_candidate_windows(
            cv_ev,
            neon_evs,
            carbon_events=carbon_evs,
            state_changes=states,
            max_windows=6,
            max_total_sec=72.0,
        )

        # Check Baseline cache: first local subexp_2_baseline, then existing dec10_v7_agentic_var/cache (only if identical medium/5fps/high)
        base_cp = base_cache_dir / f"{mid}.json"
        v2_cp = v2_cache_dir / f"{mid}.json"
        v7_cp = DEFAULT_HIGHFPS_CACHE / f"{mid}.json"

        base_res: dict[str, Any] | None = None
        if base_cp.is_file():
            base_res = json.loads(base_cp.read_text(encoding="utf-8"))
            base_res["from_cache"] = True
        elif v7_cp.is_file():
            cand = json.loads(v7_cp.read_text(encoding="utf-8"))
            if (
                int(cand.get("fps", 0)) == 5
                and str(cand.get("media_resolution", "")).lower() == "medium"
                and str(cand.get("thinking_level", "")).lower() == "high"
                and str(cand.get("model", "")) == "gemini-4-neon"
            ):
                base_res = {
                    **cand,
                    "variant": "baseline",
                    "from_cache": True,
                    "reused_v7_cache": True,
                    # Zero incremental spend since reused from existing v7 cache
                    "incremental_pricing_table_cost_usd": 0.0,
                }
                _atomic_write_json(base_cp, base_res)

        v2_res: dict[str, Any] | None = None
        if v2_cp.is_file():
            v2_res = json.loads(v2_cp.read_text(encoding="utf-8"))
            v2_res["from_cache"] = True

        if base_res is None or v2_res is None:
            ref_tracks = load_fx2_referee_boxes(mid, DEFAULT_FX2)
            with tempfile.TemporaryDirectory(prefix=f"rm_ab2_{mid[:12]}_") as tmp_str:
                tmp_dir = Path(tmp_str)
                raw_dl = tmp_dir / "masked_src.mp4"
                reel_mp4 = tmp_dir / "composite_5fps_noaudio.mp4"
                up_name = ""
                try:
                    download_masked_gcs_video(safe_uri, raw_dl)
                    reel_meta = render_composite_refzoom_reel_5fps(
                        raw_dl,
                        reel_mp4,
                        windows,
                        ref_tracks,
                        fps=5,
                    )
                    with contextlib.suppress(OSError):
                        raw_dl.unlink()

                    uploaded = _upload_wait_active(client, reel_mp4)
                    up_name = (
                        uploaded.get("name")
                        if isinstance(uploaded, dict)
                        else getattr(uploaded, "name", "")
                    )
                    up_uri = (
                        uploaded.get("uri")
                        if isinstance(uploaded, dict)
                        else getattr(uploaded, "uri", "")
                    )

                    if base_res is None:
                        p_base = build_agentic_highfps_var_prompt(
                            cv_ev,
                            windows,
                            reel_meta["window_reel_map"],
                            id_header,
                            neon_evs,
                            carbon_events=carbon_evs,
                            fps=5,
                        )
                        base_res = _run_neon_interaction_on_uploaded_reel(
                            client,
                            up_uri,
                            p_base,
                            match_id=mid,
                            variant="baseline",
                            duration_sec=cv_ev.duration_sec,
                            fps=5,
                            media_resolution="medium",
                            thinking_level="high",
                            service_tier=service_tier,
                            budget_guard=budget_guard,
                        )
                        base_res["windows"] = windows
                        base_res["reel_meta"] = reel_meta
                        base_res["incremental_pricing_table_cost_usd"] = base_res["pricing_table_cost_usd"]
                        _atomic_write_json(base_cp, base_res)

                    if v2_res is None:
                        p_v2 = build_agentic_highfps_var_prompt_v2(
                            cv_ev,
                            windows,
                            reel_meta["window_reel_map"],
                            id_header,
                            neon_evs,
                            carbon_events=carbon_evs,
                            fps=5,
                        )
                        v2_res = _run_neon_interaction_on_uploaded_reel(
                            client,
                            up_uri,
                            p_v2,
                            match_id=mid,
                            variant="v2",
                            duration_sec=cv_ev.duration_sec,
                            fps=5,
                            media_resolution="medium",
                            thinking_level="high",
                            service_tier=service_tier,
                            budget_guard=budget_guard,
                        )
                        v2_res["windows"] = windows
                        v2_res["reel_meta"] = reel_meta
                        v2_res["incremental_pricing_table_cost_usd"] = v2_res["pricing_table_cost_usd"]
                        _atomic_write_json(v2_cp, v2_res)
                finally:
                    if up_name:
                        with contextlib.suppress(Exception):
                            client.files.delete(name=up_name)
                    for fp in (raw_dl, reel_mp4):
                        with contextlib.suppress(OSError):
                            if fp.exists():
                                fp.unlink()

        assert base_res is not None and v2_res is not None
        s_base = _score_neon_result(rec, base_res)
        s_v2 = _score_neon_result(rec, v2_res)
        group = (
            "reset_fp"
            if mid in RESET_FP_IDS
            else ("blowout_undercount" if mid in STRESS_BIG_MISS_IDS else "regression_guard")
        )
        logger.info(
            "SubExp2 %s [%s] GT=%s | Base=%s (err=%.1f) -> V2=%s (err=%.1f)",
            mid,
            group,
            s_base["gt_pts"],
            s_base["pred_pts"],
            s_base["err_best"],
            s_v2["pred_pts"],
            s_v2["err_best"],
        )
        return {
            "match_id": mid,
            "group": group,
            "hud_template": str(rec["hud_template"]),
            "uniform": str(cv_ev.uniform),
            "gt_pts": s_base["gt_pts"],
            "baseline_reused_v7_cache": bool(base_res.get("reused_v7_cache", False)),
            "baseline_pred_pts": s_base["pred_pts"],
            "baseline_err_best": s_base["err_best"],
            "baseline_err_exact_side": s_base["err_exact"],
            "baseline_n_events": s_base["n_events"],
            "baseline_cost_usd": float(base_res.get("pricing_table_cost_usd", 0.0)),
            "baseline_incremental_cost_usd": float(
                base_res.get("incremental_pricing_table_cost_usd", base_res.get("pricing_table_cost_usd", 0.0))
            ),
            "baseline_service_tier": str(base_res.get("service_tier", "standard")),
            "v2_pred_pts": s_v2["pred_pts"],
            "v2_err_best": s_v2["err_best"],
            "v2_err_exact_side": s_v2["err_exact"],
            "v2_n_events": s_v2["n_events"],
            "v2_cost_usd": float(v2_res.get("pricing_table_cost_usd", 0.0)),
            "v2_service_tier": str(v2_res.get("service_tier", "standard")),
            "delta_err_best": round(float(s_v2["err_best"]) - float(s_base["err_best"]), 2),
        }

    logger.info("Sub-Experiment 2: running 20-match Cal v2.4 Stress Set (service_tier=%s)...", service_tier)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_run_one_match, mid): mid for mid in all_20_ids}
        for fut in as_completed(futs):
            row = fut.result()
            results[row["match_id"]] = row

    ordered = [results[mid] for mid in all_20_ids]

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        b_mae = sum(float(r["baseline_err_best"]) for r in sub) / float(max(1, n))
        v_mae = sum(float(r["v2_err_best"]) for r in sub) / float(max(1, n))
        b_exact = sum(1 for r in sub if float(r["baseline_err_best"]) == 0.0)
        v_exact = sum(1 for r in sub if float(r["v2_err_best"]) == 0.0)
        improved = sum(1 for r in sub if float(r["v2_err_best"]) < float(r["baseline_err_best"]))
        regressed = sum(1 for r in sub if float(r["v2_err_best"]) > float(r["baseline_err_best"]))
        return {
            "n": n,
            "baseline_mae": round(b_mae, 4),
            "v2_mae": round(v_mae, 4),
            "delta_mae": round(v_mae - b_mae, 4),
            "baseline_exact_n": b_exact,
            "baseline_exact_pct": round(100.0 * b_exact / float(max(1, n)), 1),
            "v2_exact_n": v_exact,
            "v2_exact_pct": round(100.0 * v_exact / float(max(1, n)), 1),
            "improved": improved,
            "regressed": regressed,
        }

    blowouts = [r for r in ordered if r["group"] == "blowout_undercount"]
    reset_fps = [r for r in ordered if r["group"] == "reset_fp"]
    big10 = [r for r in ordered if r["group"] in ("blowout_undercount", "reset_fp")]
    guards = [r for r in ordered if r["group"] == "regression_guard"]

    # Strict regression-guard check: 0 new false positives and 0 regressions vs baseline on the 10 clean guards
    guard_new_fp = sum(
        1
        for r in guards
        if (sum(r["v2_pred_pts"]) > sum(r["gt_pts"]))
        and (sum(r["baseline_pred_pts"]) <= sum(r["gt_pts"]))
    )
    guard_any_fp_v2 = sum(1 for r in guards if sum(r["v2_pred_pts"]) > sum(r["gt_pts"]))
    guard_any_fp_base = sum(1 for r in guards if sum(r["baseline_pred_pts"]) > sum(r["gt_pts"]))
    guard_regressed = sum(1 for r in guards if float(r["v2_err_best"]) > float(r["baseline_err_best"]))

    overall_agg = _agg(ordered)
    gate_passed = bool(
        overall_agg["delta_mae"] < 0.0
        and guard_regressed == 0
        and guard_new_fp == 0
        and guard_any_fp_v2 <= guard_any_fp_base
    )

    inc_base_cost = round(sum(float(r["baseline_incremental_cost_usd"]) for r in ordered), 6)
    v2_cost = round(sum(float(r["v2_cost_usd"]) for r in ordered), 6)
    total_new_spend = round(inc_base_cost + v2_cost, 6)

    return {
        "n_matches": len(ordered),
        "service_tier_requested": service_tier,
        "reused_v7_baseline_count": sum(1 for r in ordered if r["baseline_reused_v7_cache"]),
        "overall_20": overall_agg,
        "big_miss_10": _agg(big10),
        "blowout_undercount_8": _agg(blowouts),
        "reset_fp_2": _agg(reset_fps),
        "regression_guard_10": {
            **_agg(guards),
            "baseline_fp_matches": guard_any_fp_base,
            "v2_fp_matches": guard_any_fp_v2,
            "new_fp_vs_baseline": guard_new_fp,
            "regressed_vs_baseline": guard_regressed,
        },
        "acceptance_gate_passed": gate_passed,
        "incremental_baseline_cost_usd": inc_base_cost,
        "v2_cost_usd": v2_cost,
        "total_new_spend_usd": total_new_spend,
        "matches": ordered,
    }


# ---------------------------------------------------------------------------
# Report Writer (eval.json + eval.md, zero em-dashes / en-dashes)
# ---------------------------------------------------------------------------


def write_eval_reports(payload: dict[str, Any]) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    json_path = OUT_ROOT / "eval.json"
    md_path = OUT_ROOT / "eval.md"
    _atomic_write_json(json_path, payload)

    lines: list[str] = [
        "# DEC10 v7.1 (Track C) Gemini Decision-1 & Neon Prompt Optimization A/B",
        "",
        f"Generated UTC: `{payload['generated_utc']}`",
        "",
        "## Safety & Spend Audit",
        "- **Zero Dec10 heldout access**: Strictly `Cal v2.4 (216)` and non-heldout `train_cal` records.",
        "- **100% masked video only**: Every URI validated for `masked` and no `raw.mp4`; audio stripped (`-an`).",
        "- **Zero temp/remote bloat**: All temporary MP4 clips and uploaded Gemini Files unlinked in `finally:`.",
        (
            f"- **Exact Total API Spend (`pricing.py`)**: **${payload['spend']['total_pricing_table_usd']:.4f}** (cap `$3.50`): "
            f"Sub-Exp 1a `${payload['spend']['subexp_1a_usd']:.5f}`, "
            f"Sub-Exp 1b `${payload['spend']['subexp_1b_usd']:.5f}`, "
            f"Sub-Exp 2 `${payload['spend']['subexp_2_usd']:.4f}`."
        ),
        "",
    ]

    if payload.get("subexp_1a"):
        s1a = payload["subexp_1a"]
        b, v = s1a["baseline"], s1a["v2"]
        bp, vp = b["p_ref_confirms_points"], v["p_ref_confirms_points"]
        bz, vz = b["p_nonzero_choice"], v["p_nonzero_choice"]
        lines.extend(
            [
                "## Sub-Experiment 1a: `gemini-decision-1` Dispute Veto Visual Rubric (60 Cal v2.4 Events)",
                "",
                f"Balanced set: `{s1a['n_pos']}` true scoring point raises vs `{s1a['n_neg']}` true 0-pt / reset / non-scoring raises. Total spend: **${s1a['total_cost_usd']:.5f}**.",
                "",
                "| Metric | Baseline (`cv_neon_hybrid`) | V2 Sharp IBJJF Rubric | Delta |",
                "| --- | ---: | ---: | ---: |",
                f"| `p_ref` ROC AUC | {bp['roc_auc']:.4f} | **{vp['roc_auc']:.4f}** | {vp['roc_auc'] - bp['roc_auc']:+.4f} |",
                f"| `p_ref` Brier Score (lower better) | {bp['brier_score']:.4f} | **{vp['brier_score']:.4f}** | {vp['brier_score'] - bp['brier_score']:+.4f} |",
                f"| `p_ref` F1 @ 0.50 | {bp['f1']:.4f} | **{vp['f1']:.4f}** | {vp['f1'] - bp['f1']:+.4f} |",
                f"| `p_ref` Precision @ 0.50 | {bp['precision']:.4f} | **{vp['precision']:.4f}** | {vp['precision'] - bp['precision']:+.4f} |",
                f"| `p_ref` Recall @ 0.50 | {bp['recall']:.4f} | **{vp['recall']:.4f}** | {vp['recall'] - bp['recall']:+.4f} |",
                f"| `p_ref` Overall Non-Scoring FPR @ 0.50 | {100*bp['fpr']:.1f}% | **{100*vp['fpr']:.1f}%** | {100*(vp['fpr'] - bp['fpr']):+.1f}pp |",
                f"| `p_ref` 0-pt Reset FPR @ 0.50 (n={b['reset_subset_n']}) | {100*b['reset_fpr_pref_050']:.1f}% ({b['reset_fp_count_pref_050']}/{b['reset_subset_n']}) | **{100*v['reset_fpr_pref_050']:.1f}% ({v['reset_fp_count_pref_050']}/{v['reset_subset_n']})** | {100*(v['reset_fpr_pref_050'] - b['reset_fpr_pref_050']):+.1f}pp |",
                f"| `1 - p0` Choice ROC AUC | {bz['roc_auc']:.4f} | **{vz['roc_auc']:.4f}** | {vz['roc_auc'] - bz['roc_auc']:+.4f} |",
                f"| `1 - p0` Choice Brier Score | {bz['brier_score']:.4f} | **{vz['brier_score']:.4f}** | {vz['brier_score'] - bz['brier_score']:+.4f} |",
                f"| `1 - p0` Choice F1 @ 0.50 | {bz['f1']:.4f} | **{vz['f1']:.4f}** | {vz['f1'] - bz['f1']:+.4f} |",
                f"| 4-Way Choice Accuracy (`0/2/3/4`) | {100*b['choice_4way_acc']:.1f}% | **{100*v['choice_4way_acc']:.1f}%** | {100*(v['choice_4way_acc'] - b['choice_4way_acc']):+.1f}pp |",
                f"| Positive Finger Value Acc (`2/3/4`, n=30) | {100*b['pos_finger_acc']:.1f}% | **{100*v['pos_finger_acc']:.1f}%** | {100*(v['pos_finger_acc'] - b['pos_finger_acc']):+.1f}pp |",
                f"| API Spend (USD) | ${b['cost_usd']:.5f} | ${v['cost_usd']:.5f} | ${v['cost_usd'] - b['cost_usd']:+.5f} |",
                "",
            ]
        )

    if payload.get("subexp_1a_v2b"):
        v2b = payload["subexp_1a_v2b"]
        g = v2b["p_overhead_points"]
        z = v2b["p_nonzero_choice"]
        lines.extend(
            [
                "### Sub-Experiment 1a Follow-up: V2b Competing-Class Visual Rubric (`gesture_class`)",
                "",
                f"4-way competing gesture class (`overhead_points` vs `side_advantage` vs `reset_stop_procedural` vs `no_ref_gesture`) on the exact same 60 clips. Incremental spend: **${v2b['cost_usd']:.5f}**.",
                "",
                "| Metric | V2b Competing-Class Rubric |",
                "| --- | ---: |",
                f"| `p_overhead_points` ROC AUC | **{g['roc_auc']:.4f}** |",
                f"| `p_overhead_points` Brier Score | **{g['brier_score']:.4f}** |",
                f"| `p_overhead_points` F1 @ 0.50 (Prec / Rec) | **{g['f1']:.4f}** ({g['precision']:.4f} / {g['recall']:.4f}) |",
                f"| `p_overhead_points` Non-Scoring FPR @ 0.50 | **{100*g['fpr']:.1f}%** |",
                f"| `p_overhead_points` 0-pt Reset FPR @ 0.50 (n={v2b['reset_subset_n']}) | **{100*v2b['reset_fpr_050']:.1f}% ({v2b['reset_fp_count_050']}/{v2b['reset_subset_n']})** |",
                f"| `1 - p0` Choice ROC AUC / Brier / F1 | **{z['roc_auc']:.4f}** / {z['brier_score']:.4f} / {z['f1']:.4f} |",
                f"| 4-Way Choice Acc / Pos Finger Acc | {100*v2b['choice_4way_acc']:.1f}% / {100*v2b['pos_finger_acc']:.1f}% |",
                "",
            ]
        )

    if payload.get("subexp_1b"):
        s1b = payload["subexp_1b"]
        b, v = s1b["baseline"], s1b["v2"]
        lines.extend(
            [
                "## Sub-Experiment 1b: `gemini-decision-1` Uniform / Outfit Rubric (50 `train_cal` Matches)",
                "",
                f"Stratified set: `25` nogi + `25` gi (`100` athletes) across all 4 broadcast families. Total spend: **${s1b['total_cost_usd']:.5f}**.",
                "",
                "| Slice | Baseline Per-Athlete Acc | V2 Lapel/Belt vs Spandex Acc | Delta |",
                "| --- | ---: | ---: | ---: |",
                f"| **No-Gi (`25` matches, `50` athletes)** | {100*b['nogi']['per_athlete_acc']:.1f}% ({b['nogi']['athletes_correct']}/50) | **{100*v['nogi']['per_athlete_acc']:.1f}% ({v['nogi']['athletes_correct']}/50)** | {100*(v['nogi']['per_athlete_acc'] - b['nogi']['per_athlete_acc']):+.1f}pp |",
                f"| **Gi (`25` matches, `50` athletes)** | {100*b['gi']['per_athlete_acc']:.1f}% ({b['gi']['athletes_correct']}/50) | **{100*v['gi']['per_athlete_acc']:.1f}% ({v['gi']['athletes_correct']}/50)** | {100*(v['gi']['per_athlete_acc'] - b['gi']['per_athlete_acc']):+.1f}pp |",
                f"| **Overall (`50` matches, `100` athletes)** | {100*b['overall']['per_athlete_acc']:.1f}% ({b['overall']['athletes_correct']}/100) | **{100*v['overall']['per_athlete_acc']:.1f}% ({v['overall']['athletes_correct']}/100)** | {100*(v['overall']['per_athlete_acc'] - b['overall']['per_athlete_acc']):+.1f}pp |",
                f"| Both-Athletes Match Acc (No-Gi) | {100*b['nogi']['both_athletes_acc']:.1f}% | **{100*v['nogi']['both_athletes_acc']:.1f}%** | {100*(v['nogi']['both_athletes_acc'] - b['nogi']['both_athletes_acc']):+.1f}pp |",
                f"| Both-Athletes Match Acc (Gi) | {100*b['gi']['both_athletes_acc']:.1f}% | **{100*v['gi']['both_athletes_acc']:.1f}%** | {100*(v['gi']['both_athletes_acc'] - b['gi']['both_athletes_acc']):+.1f}pp |",
                "",
                "### No-Gi Per-Broadcast Breakdown",
                "",
                "| Broadcast Family | Baseline No-Gi Acc | V2 No-Gi Acc | Delta |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for fam in ("cbjj_hud", "ibjjf_hud", "smoothcomp_pbjjf", "smoothcomp_sauevents"):
            bf = b["nogi_by_family"][fam]
            vf = v["nogi_by_family"][fam]
            lines.append(
                f"| `{fam}` | {100*bf['nogi_acc']:.1f}% ({bf['athletes_correct']}/{bf['athletes_total']}) | **{100*vf['nogi_acc']:.1f}% ({vf['athletes_correct']}/{vf['athletes_total']})** | {100*(vf['nogi_acc'] - bf['nogi_acc']):+.1f}pp |"
            )
        lines.append("")

    if payload.get("subexp_1b_v2b"):
        v2b = payload["subexp_1b_v2b"]
        b = payload["subexp_1b"]["baseline"]
        lines.extend(
            [
                "### Sub-Experiment 1b Follow-up: V2b Binary Gi-vs-NoGi Gate + Outfit Rubric",
                "",
                f"Adds a shared-prefill binary `match_uniform_type` (`gi` vs `nogi`) gate to eliminate the 4-vs-1 Gi class probability split. Incremental spend: **${v2b['cost_usd']:.5f}**.",
                "",
                "| Slice | Baseline | V2b Binary Gate | Delta vs Baseline |",
                "| --- | ---: | ---: | ---: |",
                f"| **No-Gi (`25` matches, `50` athletes)** | {100*b['nogi']['per_athlete_acc']:.1f}% ({b['nogi']['athletes_correct']}/50) | **{100*v2b['nogi']['per_athlete_acc']:.1f}% ({v2b['nogi']['athletes_correct']}/50)** | {100*(v2b['nogi']['per_athlete_acc'] - b['nogi']['per_athlete_acc']):+.1f}pp |",
                f"| **Gi (`25` matches, `50` athletes)** | {100*b['gi']['per_athlete_acc']:.1f}% ({b['gi']['athletes_correct']}/50) | **{100*v2b['gi']['per_athlete_acc']:.1f}% ({v2b['gi']['athletes_correct']}/50)** | {100*(v2b['gi']['per_athlete_acc'] - b['gi']['per_athlete_acc']):+.1f}pp |",
                f"| **Overall (`50` matches, `100` athletes)** | {100*b['overall']['per_athlete_acc']:.1f}% ({b['overall']['athletes_correct']}/100) | **{100*v2b['overall']['per_athlete_acc']:.1f}% ({v2b['overall']['athletes_correct']}/100)** | {100*(v2b['overall']['per_athlete_acc'] - b['overall']['per_athlete_acc']):+.1f}pp |",
                "",
            ]
        )

    if payload.get("subexp_2"):
        s2 = payload["subexp_2"]
        o20 = s2["overall_20"]
        b10 = s2["big_miss_10"]
        bl8 = s2["blowout_undercount_8"]
        rf2 = s2["reset_fp_2"]
        rg10 = s2["regression_guard_10"]
        gate_str = "PASS" if s2["acceptance_gate_passed"] else "FAIL"
        lines.extend(
            [
                "## Sub-Experiment 2: `gemini-4-neon` 5fps High-Thinking Referee-Zoom Prompt A/B (20-Match Stress Set)",
                "",
                f"- **Acceptance Gate Verdict**: **{gate_str}** (lower 20-match MAE + 0 regressions / 0 new FPs on 10 clean guards).",
                f"- **Reused cached v7 Baseline matches**: `{s2['reused_v7_baseline_count']}` / 20.",
                f"- **Exact Incremental Spend (`pricing.py`)**: **${s2['total_new_spend_usd']:.4f}** (Baseline new: `${s2['incremental_baseline_cost_usd']:.4f}`, V2: `${s2['v2_cost_usd']:.4f}`).",
                "",
                "### Aggregate Summary",
                "",
                "| Slice | N | Baseline MAE | V2 MAE | Delta MAE | Base Exact % | V2 Exact % | Improved / Regressed |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
                f"| **All 20 Stress Matches** | {o20['n']} | {o20['baseline_mae']:.4f} | **{o20['v2_mae']:.4f}** | {o20['delta_mae']:+.4f} | {o20['baseline_exact_pct']:.1f}% | **{o20['v2_exact_pct']:.1f}%** | {o20['improved']} / {o20['regressed']} |",
                f"| Big Misses Total (`>2 pt`) | {b10['n']} | {b10['baseline_mae']:.4f} | **{b10['v2_mae']:.4f}** | {b10['delta_mae']:+.4f} | {b10['baseline_exact_pct']:.1f}% | **{b10['v2_exact_pct']:.1f}%** | {b10['improved']} / {b10['regressed']} |",
                f"| Blowout / Under-Counts | {bl8['n']} | {bl8['baseline_mae']:.4f} | **{bl8['v2_mae']:.4f}** | {bl8['delta_mae']:+.4f} | {bl8['baseline_exact_pct']:.1f}% | **{bl8['v2_exact_pct']:.1f}%** | {bl8['improved']} / {bl8['regressed']} |",
                f"| Reset / Over-Count FPs | {rf2['n']} | {rf2['baseline_mae']:.4f} | **{rf2['v2_mae']:.4f}** | {rf2['delta_mae']:+.4f} | {rf2['baseline_exact_pct']:.1f}% | **{rf2['v2_exact_pct']:.1f}%** | {rf2['improved']} / {rf2['regressed']} |",
                f"| Clean Regression Guards | {rg10['n']} | {rg10['baseline_mae']:.4f} | **{rg10['v2_mae']:.4f}** | {rg10['delta_mae']:+.4f} | {rg10['baseline_exact_pct']:.1f}% | **{rg10['v2_exact_pct']:.1f}%** | {rg10['improved']} / {rg10['regressed']} (new FP={rg10['new_fp_vs_baseline']}) |",
                "",
                "### Per-Match Breakdown (All 20 Matches)",
                "",
                "| Group | Match ID | GT | Baseline 5fps | V2 5fps | Err Base -> V2 | Delta | V2 Cost |",
                "| --- | --- | --- | --- | --- | --- | ---: | ---: |",
            ]
        )
        for r in s2["matches"]:
            lines.append(
                f"| `{r['group']}` | `{r['match_id']}` | {r['gt_pts']} | {r['baseline_pred_pts']} | {r['v2_pred_pts']} | "
                f"{r['baseline_err_best']:.1f} -> **{r['v2_err_best']:.1f}** | {r['delta_err_best']:+.1f} | ${r['v2_cost_usd']:.4f} |"
            )
        lines.append("")

    md_text = "\n".join(lines).rstrip() + "\n"
    assert "\u2014" not in md_text and "\u2013" not in md_text, "Disallowed dash character detected in report!"
    md_path.write_text(md_text, encoding="utf-8")
    logger.info("Wrote reports to %s and %s", json_path, md_path)


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="DEC10 v7.1 Prompt Optimization A/B Suite")
    parser.add_argument(
        "--subexp",
        choices=("all", "1a", "1b", "1a_v2b", "1b_v2b", "2"),
        default="all",
        help="Which sub-experiment to run.",
    )
    parser.add_argument("--workers-d1", type=int, default=4, help="Concurrency for Decision-1 runs.")
    parser.add_argument("--workers-neon", type=int, default=3, help="Concurrency for Neon runs.")
    parser.add_argument(
        "--service-tier",
        choices=("flex", "standard"),
        default="flex",
        help="Service tier for Neon Interactions API calls.",
    )
    parser.add_argument("--max-budget-d1", type=float, default=0.25, help="Hard USD cap for Sub-Exp 1.")
    parser.add_argument("--max-budget-neon", type=float, default=3.00, help="Hard USD cap for Sub-Exp 2.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    records = load_clean_v24_calibration_records(DEFAULT_DATASET)
    cal_by_id = {str(r["match_id"]): r for r in records}

    # Load any existing partial report so running subexp sequentially preserves all sections
    eval_json_path = OUT_ROOT / "eval.json"
    if eval_json_path.is_file():
        payload = json.loads(eval_json_path.read_text(encoding="utf-8"))
    else:
        payload = {}

    d1_guard = PricingTableBudgetGuard(max_budget_usd=args.max_budget_d1)
    neon_guard = PricingTableBudgetGuard(max_budget_usd=args.max_budget_neon)

    if args.subexp in ("all", "1a"):
        payload["subexp_1a"] = run_subexp_1a(cal_by_id, d1_guard, workers=args.workers_d1)

    if args.subexp in ("all", "1b"):
        payload["subexp_1b"] = run_subexp_1b(d1_guard, workers=args.workers_d1)

    if args.subexp == "1a_v2b":
        payload["subexp_1a_v2b"] = run_subexp_1a_v2b(cal_by_id, d1_guard, workers=args.workers_d1)

    if args.subexp == "1b_v2b":
        payload["subexp_1b_v2b"] = run_subexp_1b_v2b(d1_guard, workers=args.workers_d1)

    if args.subexp in ("all", "2"):
        # Enforce combined total cap <= $3.50
        spent_1 = (
            float(payload.get("subexp_1a", {}).get("total_cost_usd", 0.0))
            + float(payload.get("subexp_1b", {}).get("total_cost_usd", 0.0))
            + float(payload.get("subexp_1a_v2b", {}).get("cost_usd", 0.0))
            + float(payload.get("subexp_1b_v2b", {}).get("cost_usd", 0.0))
        )
        neon_guard.max_budget_usd = min(args.max_budget_neon, max(0.0, 3.50 - spent_1))
        payload["subexp_2"] = run_subexp_2(
            records,
            neon_guard,
            service_tier=args.service_tier,
            workers=args.workers_neon,
        )

    c1a = float(payload.get("subexp_1a", {}).get("total_cost_usd", 0.0)) + float(
        payload.get("subexp_1a_v2b", {}).get("cost_usd", 0.0)
    )
    c1b = float(payload.get("subexp_1b", {}).get("total_cost_usd", 0.0)) + float(
        payload.get("subexp_1b_v2b", {}).get("cost_usd", 0.0)
    )
    c2 = float(payload.get("subexp_2", {}).get("total_new_spend_usd", 0.0))
    payload["generated_utc"] = datetime.now(UTC).isoformat()
    payload["spend"] = {
        "subexp_1a_usd": round(c1a, 6),
        "subexp_1b_usd": round(c1b, 6),
        "subexp_1_total_usd": round(c1a + c1b, 6),
        "subexp_2_usd": round(c2, 6),
        "total_pricing_table_usd": round(c1a + c1b + c2, 6),
        "hard_cap_usd": 3.50,
    }
    write_eval_reports(payload)


if __name__ == "__main__":
    main()
