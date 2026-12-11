"""CV (v4 + fx2) + Gemini 4 Neon Agentic Video Hybrid Scoring Engine.

Combines deterministic pure-CV referee signal features (v4 temporal decoder shards +
fx2-student-v2-6fps hand-signal probabilities) with Gemini 4 Neon agentic video
understanding (`processing="agentic"`) via the Interactions API.

Core safety invariants:
1. Zero scoreboard leakage: every video downloaded or uploaded MUST come from a
   verified masked URI (`"masked" in uri and "raw.mp4" not in uri and "hud_card" not in uri`)
   with `leakage_check_passed == True`, and audio is always stripped (`-an`) before upload.
2. Zero heldout access: strictly `split == "calibration"` records only.
3. Hard budget circuit breaker: tracks exact `input_tokens`, `output_tokens`,
   `thought_tokens`, and USD spend per interaction and halts before exceeding cap.
4. Zero disk/remote bloat: temporary MP4s and Gemini Files API uploads are always
   deleted in `finally:` blocks, while compact JSON outputs are cached atomically.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import math
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rollmetrics.config import Settings, get_settings
from rollmetrics.evals.pricing import get_model_pricing
from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import (
    estimate_gemini_cost_usd,
    extract_interaction_text,
    extract_interaction_usage,
)

logger = logging.getLogger(__name__)

VALID_POINT_VALUES: frozenset[int] = frozenset({2, 3, 4})
BROADCAST_FAMILIES: tuple[str, ...] = (
    "cbjj_hud",
    "ibjjf_hud",
    "smoothcomp_pbjjf",
    "smoothcomp_sauevents",
)
_TERMINAL_POLL_STATUSES: frozenset[str] = frozenset(
    {"failed", "cancelled", "incomplete", "budget_exceeded"}
)
_TRANSIENT_TOKENS: tuple[str, ...] = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "RESOURCE_EXHAUSTED",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "OVERLOADED",
    "TIMEOUT",
    "CONNECTION",
    "RATE_LIMIT",
)

NEON_HYBRID_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "athlete_a_attire": {"type": "string"},
        "athlete_b_attire": {"type": "string"},
        "wristband_arm": {
            "type": "string",
            "enum": ["right", "left", "unknown"],
        },
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp_sec": {"type": "number"},
                    "athlete": {"type": "string", "enum": ["A", "B"]},
                    "ref_arm": {"type": "string", "enum": ["right", "left", "unclear"]},
                    "event_type": {
                        "type": "string",
                        "enum": [
                            "takedown",
                            "sweep",
                            "knee_on_belly",
                            "guard_pass",
                            "mount",
                            "back_control",
                            "penalty_points",
                        ],
                    },
                    "points": {"type": "integer", "enum": [2, 3, 4]},
                    "referee_confirmed": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "timestamp_sec",
                    "athlete",
                    "ref_arm",
                    "event_type",
                    "points",
                    "referee_confirmed",
                    "confidence",
                    "evidence",
                ],
            },
        },
        "points_a": {"type": "integer"},
        "points_b": {"type": "integer"},
        "winner": {"type": "string", "enum": ["A", "B", "draw"]},
        "method": {
            "type": "string",
            "enum": [
                "points",
                "submission",
                "advantages",
                "penalties",
                "dq",
                "decision",
                "unknown",
            ],
        },
    },
    "required": [
        "athlete_a_attire",
        "athlete_b_attire",
        "wristband_arm",
        "events",
        "points_a",
        "points_b",
        "winner",
        "method",
    ],
}


# ---------------------------------------------------------------------------
# Safety & Zero-Leakage Guards
# ---------------------------------------------------------------------------


def assert_masked_uri(uri: str) -> str:
    """Asserts that a video URI refers strictly to a masked clip and never raw/HUD media."""
    cleaned = str(uri or "").strip()
    low = cleaned.lower()
    if not cleaned:
        raise ValueError("Empty video URI rejected by zero-leakage guard.")
    if "raw.mp4" in low or "/raw." in low or "hud_card" in low:
        raise ValueError(f"Zero-leakage violation: raw or HUD URI forbidden ({cleaned}).")
    if "masked" not in low:
        raise ValueError(f"Zero-leakage violation: URI must contain 'masked' ({cleaned}).")
    return cleaned


def assert_masked_calibration_record(record: dict[str, Any]) -> str:
    """Validates a v2.4 dataset row for zero heldout and zero scoreboard leakage."""
    split = str(record.get("split") or "").strip().lower()
    if split != "calibration":
        raise ValueError(
            f"Zero-heldout violation: expected split='calibration', got {split!r} "
            f"for {record.get('match_id')}."
        )
    if record.get("leakage_check_passed") is not True:
        raise ValueError(
            f"Zero-leakage violation: leakage_check_passed is not True for {record.get('match_id')}."
        )
    uri = assert_masked_uri(str(record.get("gcs_masked_uri") or ""))
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// masked URI, got {uri!r}.")
    return uri


def load_clean_v24_calibration_records(jsonl_path: Path) -> list[dict[str, Any]]:
    """Loads all verified clean single-camera HD calibration rows (`gold_hd_singlecam_ocr_clean`)."""
    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("gold_hd_singlecam_ocr_clean") is not True:
                continue
            assert_masked_calibration_record(row)
            records.append(row)
    return records


def select_stratified_pilot_36(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically selects 36 stratified calibration matches (9 per broadcast family).

    Within each of the 4 broadcast families (`cbjj_hud`, `ibjjf_hud`, `smoothcomp_pbjjf`,
    `smoothcomp_sauevents`), selects 3 low-score (0-2 pts), 3 mid-score (3-7 pts), and
    3 high-score (>= 8 pts) bouts spread evenly across sorted match_ids.
    """
    selected: list[dict[str, Any]] = []
    for fam in BROADCAST_FAMILIES:
        fam_rows = sorted(
            (r for r in records if r.get("hud_template") == fam),
            key=lambda r: str(r["match_id"]),
        )
        buckets: dict[str, list[dict[str, Any]]] = {"low": [], "mid": [], "high": []}
        for r in fam_rows:
            tot = int(r["in_clip_verified_points_a"]) + int(r["in_clip_verified_points_b"])
            if tot <= 2:
                buckets["low"].append(r)
            elif tot <= 7:
                buckets["mid"].append(r)
            else:
                buckets["high"].append(r)
        for bname in ("low", "mid", "high"):
            pool = buckets[bname]
            if len(pool) < 3:
                raise ValueError(f"Family {fam} bucket {bname} has only {len(pool)} matches (<3).")
            # Deterministic evenly spaced indices across the sorted pool
            idxs = [
                round(i * (len(pool) - 1) / 2.0)
                for i in range(3)
            ]
            # Deduplicate safeguard
            seen: set[int] = set()
            for idx in idxs:
                while idx in seen and idx + 1 < len(pool):
                    idx += 1
                seen.add(idx)
                selected.append(pool[idx])
    return selected


# ---------------------------------------------------------------------------
# Budget Circuit Breaker
# ---------------------------------------------------------------------------


class BudgetExceededError(RuntimeError):
    """Raised when estimated cumulative API spend would exceed the configured USD cap."""


class BudgetGuard:
    """Thread-safe hard USD budget circuit breaker across concurrent workers."""

    def __init__(self, max_budget_usd: float = 25.0, *, basis: str = "conservative") -> None:
        self.max_budget_usd = max(0.0, float(max_budget_usd))
        self.basis = basis if basis in ("conservative", "pricing_table") else "conservative"
        self._lock = threading.Lock()
        self.spent_conservative_usd: float = 0.0
        self.spent_pricing_table_usd: float = 0.0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_thought_tokens: int = 0
        self.call_count: int = 0

    def check_can_spend(self, reserve_usd: float = 0.0) -> None:
        with self._lock:
            spent = (
                self.spent_pricing_table_usd
                if self.basis == "pricing_table"
                else self.spent_conservative_usd
            )
            if spent + max(0.0, reserve_usd) >= self.max_budget_usd:
                raise BudgetExceededError(
                    f"Budget circuit breaker tripped ({self.basis}): spent=${spent:.4f} "
                    f"+ reserve=${reserve_usd:.4f} >= cap=${self.max_budget_usd:.2f}"
                )

    def record_usage(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        thought_tokens: int = 0,
        service_tier: str = "standard",
    ) -> dict[str, float]:
        cons_usd = estimate_gemini_cost_usd(
            model, input_tokens, output_tokens, service_tier=service_tier
        )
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
        with self._lock:
            self.spent_conservative_usd = round(self.spent_conservative_usd + cons_usd, 6)
            self.spent_pricing_table_usd = round(self.spent_pricing_table_usd + tbl_usd, 6)
            self.total_input_tokens += int(input_tokens)
            self.total_output_tokens += int(output_tokens)
            self.total_thought_tokens += int(thought_tokens)
            self.call_count += 1
        return {
            "estimated_cost_usd": cons_usd,
            "pricing_table_cost_usd": tbl_usd,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_budget_usd": self.max_budget_usd,
                "spent_conservative_usd": round(self.spent_conservative_usd, 6),
                "spent_pricing_table_usd": round(self.spent_pricing_table_usd, 6),
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "total_thought_tokens": self.total_thought_tokens,
                "call_count": self.call_count,
            }


# ---------------------------------------------------------------------------
# CV Evidence & Uncertainty Feature Extraction (Zero Ground-Truth Leakage)
# ---------------------------------------------------------------------------


@dataclass
class CandidateRaiseCluster:
    t_start: float
    t_end: float
    arm: str  # "right" (Athlete A) or "left" (Athlete B)
    athlete: str  # "A" or "B"
    n_frames: int
    strict_frames: int
    p_points_mean: float
    p_points_max: float
    p_adv_mean: float
    p_pen_mean: float
    p_2: float
    p_3: float
    p_4: float
    pred_pts: int
    v4_accepted: bool = False
    v4_pts: int = 0
    v4_confidence: float = 0.0
    is_uncertain: bool = False


@dataclass
class CVMatchEvidence:
    match_id: str
    hud_template: str
    uniform: str
    duration_sec: float
    cv_pts_a: int
    cv_pts_b: int
    cv_adv_a: int
    cv_adv_b: int
    cv_pen_a: int
    cv_pen_b: int
    ref_visible_pct: float
    n_episodes: int
    posterior_mean_right: float
    posterior_mean_left: float
    p_zero_right: float
    p_zero_left: float
    v4_transitions: list[dict[str, Any]] = field(default_factory=list)
    candidate_raises: list[CandidateRaiseCluster] = field(default_factory=list)
    uncertainty_score: float = 0.0
    uncertainty_reasons: list[str] = field(default_factory=list)


def _locate_fx2_npz(fx_root: Path, match_id: str, mask_version: str = "v2") -> Path | None:
    preferred = fx_root / f"hudmask_{mask_version}" / match_id / "features.npz"
    if preferred.is_file():
        return preferred
    for sub in ("hudmask_v2", "hudmask_v1"):
        cand = fx_root / sub / match_id / "features.npz"
        if cand.is_file():
            return cand
    return None


def _cluster_fx2_raises(
    npz_path: Path,
    v4_transitions: list[dict[str, Any]],
    gap_sec: float = 1.8,
) -> list[CandidateRaiseCluster]:
    """Groups per-frame fx2 raise detections into arm-specific candidate gesture windows."""
    if not npz_path.is_file():
        return []
    with np.load(npz_path, allow_pickle=True) as z:
        t_arr = np.asarray(z["t"], dtype=np.float64)
        r_frame = np.asarray(z["r_frame"], dtype=np.int32)
        r_arm = np.asarray(z["r_arm"], dtype=np.int8)
        r_strict = np.asarray(z["r_strict"], dtype=bool)
        r_pv = np.asarray(z["r_pv"], dtype=np.float32)
        r_ps = np.asarray(z["r_ps"], dtype=np.float32)

    if len(r_frame) == 0:
        return []

    # Group per arm (0=left->B, 1=right->A)
    clusters: list[CandidateRaiseCluster] = []
    for arm_code, arm_name, ath in ((1, "right", "A"), (0, "left", "B")):
        idxs = np.where(r_arm == arm_code)[0]
        if len(idxs) == 0:
            continue
        order = idxs[np.argsort(t_arr[r_frame[idxs]])]
        groups: list[list[int]] = []
        cur: list[int] = [int(order[0])]
        for idx in order[1:]:
            t_prev = float(t_arr[r_frame[cur[-1]]])
            t_cur = float(t_arr[r_frame[int(idx)]])
            if t_cur - t_prev <= gap_sec:
                cur.append(int(idx))
            else:
                groups.append(cur)
                cur = [int(idx)]
        groups.append(cur)

        for grp in groups:
            g_arr = np.array(grp, dtype=np.int32)
            ts = t_arr[r_frame[g_arr]]
            t_s = round(float(ts.min()), 2)
            t_e = round(float(ts.max()), 2)
            ps = r_ps[g_arr]  # [points, advantage, penalty, other, unusable]
            pv = r_pv[g_arr]  # [2, 3, 4]
            strict_n = int(r_strict[g_arr].sum())

            p_pts_col = ps[:, 0]
            p_pts_mean = float(np.mean(p_pts_col))
            p_pts_max = float(np.max(p_pts_col))
            p_adv_mean = float(np.mean(ps[:, 1]))
            p_pen_mean = float(np.mean(ps[:, 2]))

            # Weight value probs by p_pts so peak raise frames dominate
            weights = np.clip(p_pts_col, 0.05, 1.0)
            w_pv = np.average(pv, axis=0, weights=weights)
            w_sum = float(np.sum(w_pv))
            if w_sum > 1e-6:
                w_pv = w_pv / w_sum
            p2, p3, p4 = float(w_pv[0]), float(w_pv[1]), float(w_pv[2])
            pred_pts = (2, 3, 4)[int(np.argmax(w_pv))]

            # Check overlap with v4 accepted scoring transitions on same arm
            v4_match = None
            for tr in v4_transitions:
                if int(tr.get("pts", 0) or 0) <= 0:
                    continue
                if str(tr.get("arm", "")).lower() != arm_name:
                    continue
                tr_t = float(tr.get("t_sec", -999.0))
                if (t_s - 3.5) <= tr_t <= (t_e + 3.5):
                    v4_match = tr
                    break

            dur = t_e - t_s
            val_max = max(p2, p3, p4)
            is_unc = bool(
                (0.15 <= p_pts_max <= 0.85)
                or (p_pts_max >= 0.25 and v4_match is None)
                or (v4_match is not None and (val_max < 0.72 or float(v4_match.get("confidence", 1.0)) < 0.85))
                or (dur >= 3.8 and p_pts_max >= 0.30)
            )
            clusters.append(
                CandidateRaiseCluster(
                    t_start=t_s,
                    t_end=t_e,
                    arm=arm_name,
                    athlete=ath,
                    n_frames=len(grp),
                    strict_frames=strict_n,
                    p_points_mean=round(p_pts_mean, 3),
                    p_points_max=round(p_pts_max, 3),
                    p_adv_mean=round(p_adv_mean, 3),
                    p_pen_mean=round(p_pen_mean, 3),
                    p_2=round(p2, 3),
                    p_3=round(p3, 3),
                    p_4=round(p4, 3),
                    pred_pts=pred_pts,
                    v4_accepted=v4_match is not None,
                    v4_pts=int(v4_match.get("pts", 0)) if v4_match else 0,
                    v4_confidence=round(float(v4_match.get("confidence", 0.0)), 3) if v4_match else 0.0,
                    is_uncertain=is_unc,
                )
            )

    clusters.sort(key=lambda c: (c.t_start, c.arm))
    return clusters


def compute_cv_uncertainty_score(ev: CVMatchEvidence) -> tuple[float, list[str]]:
    """Computes a zero-leakage CV uncertainty/escalation priority score from CV observables only.

    High-confidence scoreless bouts (`cv_tot == 0`, `post_tot < 0.5`, zero unaccepted raises)
    are placed in the lowest escalation tier because Pure CV v4 already achieves ~0.17 MAE on
    them at $0.00. Active scoring bouts with posterior disagreement, unaccepted candidate raises,
    borderline confidences, or low referee visibility receive highest escalation priority.
    """
    reasons: list[str] = []
    cv_tot = ev.cv_pts_a + ev.cv_pts_b
    post_tot = ev.posterior_mean_right + ev.posterior_mean_left
    post_gap = abs(ev.posterior_mean_right - ev.cv_pts_a) + abs(ev.posterior_mean_left - ev.cv_pts_b)

    unaccepted_med = sum(
        1 for c in ev.candidate_raises if (not c.v4_accepted) and c.p_points_max >= 0.25
    )
    borderline_acc = sum(
        1
        for c in ev.candidate_raises
        if c.v4_accepted and (c.v4_confidence < 0.88 or max(c.p_2, c.p_3, c.p_4) < 0.75)
    )
    long_raises = sum(
        1 for c in ev.candidate_raises if (c.t_end - c.t_start) >= 3.8 and c.p_points_max >= 0.30
    )

    if cv_tot == 0 and post_tot < 0.5 and unaccepted_med == 0:
        score = 0.05 * float(ev.n_episodes)
        reasons.append("clean_zero_score_cv")
        return round(score, 4), reasons

    score = 5.0 if cv_tot >= 2 else 1.0
    score += 0.25 * float(min(cv_tot, 16))
    if cv_tot >= 6 or post_tot >= 6.0:
        reasons.append(f"high_scoring_activity(cv={cv_tot},post={post_tot:.1f})")

    score += 1.60 * post_gap
    if post_gap >= 0.9:
        reasons.append(f"posterior_gap({post_gap:.2f})")

    score += 0.90 * float(min(unaccepted_med, 8))
    if unaccepted_med > 0:
        reasons.append(f"unaccepted_raises({unaccepted_med})")

    score += 1.10 * float(min(borderline_acc, 6))
    if borderline_acc > 0:
        reasons.append(f"borderline_accepted({borderline_acc})")

    score += 0.10 * float(min(ev.n_episodes, 30))
    if long_raises > 0:
        score += 0.45 * float(min(long_raises, 4))
        reasons.append(f"long_combo_raises({long_raises})")

    if ev.ref_visible_pct < 88.0:
        score += (88.0 - ev.ref_visible_pct) * 0.15
        reasons.append(f"low_ref_vis({ev.ref_visible_pct:.1f}%)")

    return round(score, 4), reasons


def load_cv_evidence(
    record: dict[str, Any],
    shard_dir: Path,
    fx_root: Path,
) -> CVMatchEvidence:
    """Loads v4 CV shard and fx2 candidate raise clusters for a calibration match."""
    match_id = str(record["match_id"])
    shard_path = shard_dir / f"{match_id}.json"
    shard = json.loads(shard_path.read_text(encoding="utf-8"))

    cv_pts = shard.get("cv_pts") or [0, 0]
    cv_adv = shard.get("cv_adv") or [0, 0]
    cv_pen = shard.get("cv_pen") or [0, 0]
    td = shard.get("temporal_decoder") or {}
    transitions = list(shard.get("state_transitions") or [])

    npz_path = _locate_fx2_npz(fx_root, match_id, str(record.get("mask_version") or "v2"))
    raises = _cluster_fx2_raises(npz_path, transitions) if npz_path is not None else []

    ev = CVMatchEvidence(
        match_id=match_id,
        hud_template=str(record.get("hud_template") or shard.get("hud_template") or ""),
        uniform=str(record.get("uniform") or shard.get("uniform") or "gi"),
        duration_sec=float(record.get("duration_sec") or shard.get("duration_sec") or 0.0),
        cv_pts_a=int(cv_pts[0]),
        cv_pts_b=int(cv_pts[1]),
        cv_adv_a=int(cv_adv[0]),
        cv_adv_b=int(cv_adv[1]),
        cv_pen_a=int(cv_pen[0]),
        cv_pen_b=int(cv_pen[1]),
        ref_visible_pct=float(shard.get("ref_visible_pct") or 0.0),
        n_episodes=int(td.get("n_episodes") or 0),
        posterior_mean_right=float(td.get("posterior_mean_right") or 0.0),
        posterior_mean_left=float(td.get("posterior_mean_left") or 0.0),
        p_zero_right=float(td.get("p_zero_right") or 1.0),
        p_zero_left=float(td.get("p_zero_left") or 1.0),
        v4_transitions=transitions,
        candidate_raises=raises,
    )
    ev.uncertainty_score, ev.uncertainty_reasons = compute_cv_uncertainty_score(ev)
    return ev


# ---------------------------------------------------------------------------
# Prompt Formatting & Video Preprocessing (Mode B & Mode C)
# ---------------------------------------------------------------------------


def format_mmss(sec: float) -> str:
    sec_i = max(0, round(sec))
    return f"{sec_i // 60:02d}:{sec_i % 60:02d}"


def format_cv_anchor_prompt_block(ev: CVMatchEvidence, max_candidates: int = 24) -> str:
    """Formats CV v4 transitions and fx2 candidate raises as concise advisory hints."""
    lines: list[str] = [
        (
            f"FAST CV DETECTOR SUMMARY (advisory hints ONLY, duration={ev.duration_sec:.1f}s, "
            f"uniform={ev.uniform}, ref_visible={ev.ref_visible_pct:.0f}%):"
        ),
        (
            f"- CV tentative total: Athlete A (ref RIGHT arm) = {ev.cv_pts_a} pts, "
            f"Athlete B (ref LEFT arm) = {ev.cv_pts_b} pts "
            f"(posterior means: A={ev.posterior_mean_right:.1f}, B={ev.posterior_mean_left:.1f}; "
            f"candidate episodes={ev.n_episodes})."
        ),
    ]
    scoring_tr = [t for t in ev.v4_transitions if int(t.get("pts", 0) or 0) > 0]
    if scoring_tr:
        lines.append("- CV v4 accepted point transitions:")
        for tr in scoring_tr:
            arm = str(tr.get("arm") or "right").lower()
            ath = "A" if arm == "right" else "B"
            t_s = float(tr.get("t_sec") or 0.0)
            lines.append(
                f"  * t={t_s:.1f}s ({format_mmss(t_s)}): Athlete {ath} (ref {arm} arm) "
                f"+{int(tr.get('pts', 0))} ({tr.get('event')}, conf={float(tr.get('confidence', 0.0)):.2f}, "
                f"pos={tr.get('from_state')}->{tr.get('to_state')})"
            )
    else:
        lines.append("- CV v4 accepted point transitions: NONE (verify carefully whether CV missed any scores!).")

    # Select top candidate raises by relevance (accepted or p_points_max >= 0.18)
    ranked = [
        c
        for c in ev.candidate_raises
        if c.v4_accepted or c.p_points_max >= 0.18 or c.p_adv_mean >= 0.45
    ]
    ranked.sort(key=lambda c: (not c.v4_accepted, -c.p_points_max, c.t_start))
    top = sorted(ranked[:max_candidates], key=lambda c: c.t_start)
    if top:
        lines.append("- CV fx2 candidate referee arm raises (verify each one visually):")
        for c in top:
            tag = f"V4_ACCEPTED(+{c.v4_pts})" if c.v4_accepted else "UNACCEPTED_CANDIDATE"
            lines.append(
                f"  * t={c.t_start:.1f}-{c.t_end:.1f}s ({format_mmss(c.t_start)}): "
                f"ref {c.arm} arm (Ath {c.athlete}) | {tag} | p_pts={c.p_points_max:.2f} "
                f"(mean={c.p_points_mean:.2f}), p_adv={c.p_adv_mean:.2f}, p_pen={c.p_pen_mean:.2f} | "
                f"val_probs[+2={c.p_2:.2f}, +3={c.p_3:.2f}, +4={c.p_4:.2f}] (strict_f={c.strict_frames})"
            )
    return "\n".join(lines)


def build_mode_b_prompt(ev: CVMatchEvidence, *, strict_combo_v2: bool = False) -> str:
    """Builds the precision IBJJF referee-first prompt for full-match Neon agentic video."""
    cv_block = format_cv_anchor_prompt_block(ev)
    extra_combo_note = ""
    if strict_combo_v2:
        extra_combo_note = (
            "\nHIGH-PRECISION AUDIT CHECKLIST:\n"
            "- On high-scoring matches, do NOT stop counting early. Inspect the ENTIRE timeline from 0s "
            f"to {ev.duration_sec:.0f}s.\n"
            "- When an athlete sweeps/takes down (+2), immediately passes (+3), and takes mount or back (+4), "
            "the referee often holds their arm up continuously while changing fingers (2 -> 3 -> 4) within 5-15s. "
            "Report EACH distinct point award as its own event!\n"
            "- Double-check Athlete A vs Athlete B arm identity on EVERY event using the referee's anatomical "
            "RIGHT arm = Athlete A and anatomical LEFT arm = Athlete B.\n"
            "- If the match ends in a submission or referee decision with zero scoring signals before the tap, "
            "return events=[] and points_a=0, points_b=0. Never count the winner hand raise as points.\n"
        )

    return (
        "You are an official IBJJF Black-Belt Referee auditing a masked Brazilian Jiu-Jitsu match video "
        f"(duration {ev.duration_sec:.1f}s, uniform: {ev.uniform}).\n\n"
        "ATHLETE SIDE ANCHORING (CRITICAL INVARIANT):\n"
        "- Athlete A is ALWAYS the athlete scored with the referee's ANATOMICAL RIGHT ARM "
        "(green/yellow IBJJF wristband arm; stands to the referee's right at bout start).\n"
        "- Athlete B is ALWAYS the athlete scored with the referee's ANATOMICAL LEFT ARM "
        "(bare wrist arm; stands to the referee's left at bout start).\n"
        "- Perspective check: when the referee faces the camera, their anatomical RIGHT arm is on the "
        "viewer's LEFT; when their back faces the camera, their anatomical RIGHT arm is on the viewer's RIGHT.\n"
        "- Record both `athlete` ('A' or 'B') and `ref_arm` ('right' for A, 'left' for B) for every event, "
        "and cross-check consistently with each athlete's gi/rashguard description.\n\n"
        "IBJJF POINT SCORING RULES & REFEREE HAND SIGNALS:\n"
        "- +2 points (2 fingers raised vertically): takedown, sweep, knee_on_belly, or 3rd opponent penalty.\n"
        "- +3 points (3 fingers raised vertically): guard_pass.\n"
        "- +4 points (4 fingers raised vertically): mount, back_control (both hooks or body triangle).\n"
        "- ZERO points (DO NOT include in `events`): advantages (arm extended horizontally/sideways with open palm), "
        "1st/2nd penalties, Parou/reset/fight gestures, adjacent background-mat referees, and the final "
        "winner hand-raise after the match ends.\n"
        "- Rapid scoring chains: athletes frequently score back-to-back combos (2+3=5, 3+4=7, 2+3+4=9, "
        "or mount->back->mount 4+4+4) within 5-15 seconds. Use agentic zoom/frame inspection to count every "
        "distinct scoring signal and 3-second stabilized position!\n"
        "- Deduplication: holding the SAME 3-finger signal for 4 seconds is ONE +3 event. Only emit a second "
        "event if the referee clearly awards a new distinct position or changes finger count for a new score.\n\n"
        f"{cv_block}\n\n"
        "YOUR TASK:\n"
        "1. Our fast CV detector noticed candidate referee gestures above. Verify EACH listed timestamp "
        "visually using agentic frame inspection: confirm true point awards, fix wrong finger counts "
        "(e.g. 2 vs 3 vs 4) or wrong arm attribution, and reject false positives (advantages, resets, "
        "adjacent-mat refs, winner hand-raises).\n"
        "2. Actively inspect the REST of the match video for ANY scoring referee gestures or 3-second "
        "stabilized positions that CV missed (especially rapid 2+3+4 combos, mount/back 4+4 transitions, "
        "or wide/occluded referee raises).\n"
        "3. Return strictly valid JSON matching the schema with chronological `events` (points in {2,3,4} ONLY) "
        "and exact summed totals `points_a` and `points_b`."
        f"{extra_combo_note}"
    )


def select_targeted_windows(
    ev: CVMatchEvidence,
    *,
    max_windows: int = 8,
    max_total_sec: float = 95.0,
) -> list[tuple[float, float, str]]:
    """Selects focused time windows for Mode C (CV-triggered Neon agentic clips)."""
    raw_windows: list[tuple[float, float, float, str]] = []  # (priority, start, end, reason)
    dur = max(1.0, ev.duration_sec)

    for tr in ev.v4_transitions:
        if int(tr.get("pts", 0) or 0) <= 0:
            continue
        t_s = float(tr.get("t_sec") or 0.0)
        conf = float(tr.get("confidence") or 0.0)
        prio = 10.0 + (2.0 if conf < 0.85 else 0.0)
        raw_windows.append(
            (
                prio,
                max(0.0, t_s - 4.0),
                min(dur, t_s + 6.0),
                f"v4_{tr.get('arm')}_+{tr.get('pts')}",
            )
        )

    for c in ev.candidate_raises:
        if c.v4_accepted:
            pad_after = 8.0 if (c.t_end - c.t_start) >= 3.5 else 5.5
            raw_windows.append(
                (
                    9.5,
                    max(0.0, c.t_start - 3.5),
                    min(dur, c.t_end + pad_after),
                    f"acc_{c.arm}_p{c.p_points_max:.2f}",
                )
            )
        elif c.is_uncertain or c.p_points_max >= 0.22:
            prio = 5.0 + 4.0 * c.p_points_max + (1.5 if (c.t_end - c.t_start) >= 3.5 else 0.0)
            raw_windows.append(
                (
                    prio,
                    max(0.0, c.t_start - 4.0),
                    min(dur, c.t_end + 6.0),
                    f"unc_{c.arm}_p{c.p_points_max:.2f}",
                )
            )

    if not raw_windows:
        return []

    # Sort by priority descending, pick up to max_windows while merging overlapping intervals
    raw_windows.sort(key=lambda x: -x[0])
    chosen: list[tuple[float, float, str]] = []
    for _prio, ws, we, reason in raw_windows:
        merged = False
        for i, (cs, ce, creason) in enumerate(chosen):
            if ws <= ce + 3.0 and we >= cs - 3.0:
                chosen[i] = (min(cs, ws), max(ce, we), f"{creason}+{reason}")
                merged = True
                break
        if not merged:
            if len(chosen) >= max_windows:
                continue
            chosen.append((ws, we, reason))
        # Check cumulative duration
        chosen.sort(key=lambda x: x[0])
        tot = sum(e - s for s, e, _ in chosen)
        if tot >= max_total_sec:
            break

    # Final merge pass and clamp total duration
    chosen.sort(key=lambda x: x[0])
    merged_list: list[tuple[float, float, str]] = []
    for ws, we, reason in chosen:
        if merged_list and ws <= merged_list[-1][1] + 2.5:
            ps, pe, pr = merged_list[-1]
            merged_list[-1] = (ps, max(pe, we), f"{pr}|{reason}")
        else:
            merged_list.append((round(ws, 1), round(we, 1), reason))

    # Clamp cumulative duration to max_total_sec
    final_list: list[tuple[float, float, str]] = []
    acc_dur = 0.0
    for ws, we, reason in merged_list:
        seg_dur = we - ws
        if acc_dur + seg_dur > max_total_sec and final_list:
            rem = max_total_sec - acc_dur
            if rem >= 5.0:
                final_list.append((ws, round(ws + rem, 1), reason))
            break
        final_list.append((ws, we, reason))
        acc_dur += seg_dur
    return final_list


def build_mode_c_prompt(
    ev: CVMatchEvidence,
    reel_segments: list[dict[str, Any]],
) -> str:
    """Builds the targeted-clips adjudication prompt for Mode C."""
    cv_block = format_cv_anchor_prompt_block(ev)
    seg_lines = [
        "STITCHED TARGETED CLIP REEL MANIFEST (each clip has its original match timestamp `t=MM:SS` burned into the top-left corner):"
    ]
    for idx, seg in enumerate(reel_segments, start=1):
        seg_lines.append(
            f"  Clip {idx}: reel {seg['reel_start']:.1f}s-{seg['reel_end']:.1f}s "
            f"=> ORIGINAL MATCH TIME {seg['match_start']:.1f}s-{seg['match_end']:.1f}s "
            f"({format_mmss(seg['match_start'])}-{format_mmss(seg['match_end'])}) [{seg['reason']}]"
        )
    seg_block = "\n".join(seg_lines)

    return (
        "You are an official IBJJF Black-Belt Referee adjudicating a STITCHED REEL of focused candidate "
        f"scoring windows from a masked BJJ match (full match duration {ev.duration_sec:.1f}s, uniform: {ev.uniform}).\n\n"
        "IMPORTANT TIMESTAMP RULE:\n"
        "- Report every event's `timestamp_sec` in ORIGINAL MATCH SECONDS (matching the `t=MM:SS` badge in the "
        "top-left corner and the manifest below), NOT reel playback seconds!\n\n"
        "ATHLETE SIDE ANCHORING (CRITICAL INVARIANT):\n"
        "- Athlete A = referee's ANATOMICAL RIGHT ARM (green/yellow wristband arm).\n"
        "- Athlete B = referee's ANATOMICAL LEFT ARM (bare wrist arm).\n"
        "- Perspective check: facing camera => ref anatomical RIGHT is viewer's LEFT; back to camera => viewer's RIGHT.\n\n"
        "SCORING RULES:\n"
        "- Only emit official IBJJF point awards: +2 (takedown/sweep/knee_on_belly/3rd penalty), "
        "+3 (guard_pass), +4 (mount/back_control).\n"
        "- Exclude advantages (horizontal open palm), 1st/2nd penalties, resets, parou, adjacent-mat refs, "
        "and end-of-match winner hand-raises.\n"
        "- Count every distinct point score inside rapid chains (e.g. 2+3+4) if the referee clearly signals each one, "
        "and never double-count one held signal.\n\n"
        f"{seg_block}\n\n"
        f"{cv_block}\n\n"
        "Inspect every clip carefully with agentic zoom, verify or reject each CV candidate, catch any chained "
        "scores within these clips, and return strict JSON with original-match `timestamp_sec` and summed `points_a`, `points_b`."
    )


def download_masked_gcs_video(gcs_uri: str, dest_path: Path) -> Path:
    """Downloads a verified masked video from GCS using gcloud storage cp (fallback gsutil)."""
    safe_uri = assert_masked_uri(gcs_uri)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    gcloud_bin = shutil.which("gcloud")
    gsutil_bin = shutil.which("gsutil")
    if gcloud_bin:
        cmd = [gcloud_bin, "storage", "cp", safe_uri, str(dest_path)]
    elif gsutil_bin:
        cmd = [gsutil_bin, "cp", safe_uri, str(dest_path)]
    else:
        raise RuntimeError("Neither gcloud nor gsutil CLI found on PATH.")
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not dest_path.is_file():
        raise RuntimeError(f"GCS download failed for {safe_uri}: {res.stderr.strip()[:400]}")
    return dest_path


def probe_video_info(video_path: Path) -> dict[str, Any]:
    """Probes resolution, duration, and size via ffprobe."""
    ffprobe = shutil.which("ffprobe")
    size_bytes = video_path.stat().st_size if video_path.is_file() else 0
    info: dict[str, Any] = {"size_bytes": size_bytes, "width": 0, "height": 0, "duration": 0.0}
    if not ffprobe:
        return info
    res = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:format=duration",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        try:
            data = json.loads(res.stdout)
            streams = data.get("streams") or []
            if streams:
                info["width"] = int(streams[0].get("width") or 0)
                info["height"] = int(streams[0].get("height") or 0)
            fmt = data.get("format") or {}
            info["duration"] = float(fmt.get("duration") or 0.0)
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            logger.debug("ffprobe json parse failed for %s: %s", video_path.name, exc)
    return info


def prepare_mode_b_video(
    src_masked_path: Path,
    out_path: Path,
    *,
    max_mb: float = 38.0,
    target_height: int = 720,
    target_fps: int = 15,
) -> Path:
    """Prepares a masked match MP4 for Neon upload, ALWAYS stripping audio (`-an`).

    If the source clip is already compact (`<= max_mb`) and `<= 720p`, remuxes cleanly
    with `-c:v copy -an` in <1s. Otherwise transcodes to 720p@15fps H.264 (`-an`) so
    uploads are fast while referee hand gestures stay sharp.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH.")
    info = probe_video_info(src_masked_path)
    size_mb = info["size_bytes"] / (1024.0 * 1024.0)
    height = int(info.get("height") or 0)

    if size_mb <= max_mb and 0 < height <= target_height:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(src_masked_path),
            "-c:v",
            "copy",
            "-an",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
    else:
        vf = f"scale=-2:min({target_height}\\,ih)"
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(src_masked_path),
            "-vf",
            vf,
            "-r",
            str(int(target_fps)),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"ffmpeg prepare_mode_b_video failed: {res.stderr.strip()[-400:]}")
    return out_path


def render_mode_c_reel(
    src_masked_path: Path,
    windows: list[tuple[float, float, str]],
    out_path: Path,
    *,
    target_height: int = 720,
    target_fps: float = 12.0,
) -> list[dict[str, Any]]:
    """Extracts targeted windows and renders a stitched H.264 MP4 with burned-in `t=MM:SS` overlays."""
    if not windows:
        return []
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH.")

    cap = cv2.VideoCapture(str(src_masked_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open masked video {src_masked_path}")

    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if src_fps <= 1.0 or src_fps > 120.0:
            src_fps = 30.0
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        if src_h > target_height:
            scale = target_height / float(src_h)
            out_h = target_height
            out_w = round(src_w * scale / 2.0) * 2
        else:
            out_w = (src_w // 2) * 2
            out_h = (src_h // 2) * 2

        proc = subprocess.Popen(
            [
                ffmpeg,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{out_w}x{out_h}",
                "-r",
                f"{target_fps:.2f}",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-an",
                "-movflags",
                "+faststart",
                str(out_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        segments_meta: list[dict[str, Any]] = []
        reel_frames_written = 0
        stride = max(1, round(src_fps / target_fps))
        eff_fps = src_fps / float(stride)

        assert proc.stdin is not None
        for seg_idx, (ws, we, reason) in enumerate(windows, start=1):
            start_f = max(0, round(ws * src_fps))
            end_f = max(start_f + 1, round(we * src_fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
            reel_start = reel_frames_written / float(target_fps)
            cur_f = start_f
            while cur_f <= end_f:
                ok, frame = cap.read()
                if not ok:
                    break
                if (cur_f - start_f) % stride == 0:
                    if frame.shape[1] != out_w or frame.shape[0] != out_h:
                        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                    t_orig = cur_f / src_fps
                    label = f"CLIP {seg_idx} | t={format_mmss(t_orig)} ({t_orig:05.1f}s)"
                    cv2.rectangle(frame, (10, 10), (320, 44), (10, 14, 19), -1)
                    cv2.putText(
                        frame,
                        label,
                        (18, 34),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.68,
                        (248, 250, 252),
                        2,
                        cv2.LINE_AA,
                    )
                    proc.stdin.write(frame.tobytes())
                    reel_frames_written += 1
                cur_f += 1
            reel_end = reel_frames_written / float(target_fps)
            if reel_end > reel_start:
                segments_meta.append(
                    {
                        "clip_index": seg_idx,
                        "reel_start": round(reel_start, 2),
                        "reel_end": round(reel_end, 2),
                        "match_start": round(ws, 2),
                        "match_end": round(we, 2),
                        "eff_fps": round(eff_fps, 2),
                        "reason": reason,
                    }
                )

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0 or not out_path.is_file():
            raise RuntimeError(f"ffmpeg render_mode_c_reel failed (rc={ret}): {stderr_out[-400:]}")
        return segments_meta
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Gemini 4 Neon Agentic Interaction Client
# ---------------------------------------------------------------------------


def _is_transient_error(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    msg = f"{type(exc).__name__}: {exc}".upper()
    return any(tok in msg for tok in _TRANSIENT_TOKENS)


def _call_with_retries(fn: Any, *, max_attempts: int = 4, base_delay: float = 2.0) -> Any:
    last_exc: BaseException | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max_attempts or not _is_transient_error(exc):
                raise
            delay = min(30.0, base_delay * (2.0**attempt))
            logger.warning("Transient Gemini error (attempt %d/%d): %s; retrying in %.1fs", attempt + 1, max_attempts, exc, delay)
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _interaction_field(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _upload_wait_active(client: Any, video_path: Path, poll_sec: float = 1.5, timeout_sec: float = 180.0) -> Any:
    uploaded = _call_with_retries(lambda: client.files.upload(file=str(video_path)))
    deadline = time.monotonic() + timeout_sec
    while True:
        st = str(getattr(uploaded, "state", "") or "").upper()
        if not st or st == "ACTIVE" or st.endswith("ACTIVE"):
            return uploaded
        if st.endswith(("FAILED", "ERROR")):
            raise RuntimeError(f"Gemini File upload failed for {video_path.name}: state={st}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for Gemini file ACTIVE: {video_path.name}")
        time.sleep(poll_sec)
        up_name = uploaded.name
        uploaded = _call_with_retries(lambda _n=up_name: client.files.get(name=_n))


def run_neon_agentic_video_call(
    client: Any,
    video_path: Path,
    prompt: str,
    *,
    model: str = "gemini-4-neon",
    thinking_level: str = "medium",
    temperature: float = 0.1,
    service_tier: str = "standard",
    budget_guard: BudgetGuard | None = None,
    poll_interval_sec: float = 3.5,
    poll_timeout_sec: float = 900.0,
) -> dict[str, Any]:
    """Uploads `video_path`, calls `gemini-4-neon` with `processing="agentic"`, and cleans up file."""
    if budget_guard is not None:
        budget_guard.check_can_spend(reserve_usd=0.05)

    t0 = time.perf_counter()
    uploaded = _upload_wait_active(client, video_path)
    up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
    up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

    try:
        gen_cfg: dict[str, Any] = {"temperature": float(temperature)}
        if thinking_level:
            gen_cfg["thinking_level"] = thinking_level

        kwargs: dict[str, Any] = {
            "model": model,
            "input": [
                {
                    "type": "video",
                    "uri": up_uri,
                    "mime_type": "video/mp4",
                    "processing": "agentic",
                },
                {"type": "text", "text": prompt},
            ],
            "generation_config": gen_cfg,
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": NEON_HYBRID_RESPONSE_SCHEMA,
            },
            "background": True,
        }
        req_tier = (service_tier or "standard").strip().lower()
        if req_tier in ("flex", "priority"):
            kwargs["service_tier"] = req_tier

        actual_tier = req_tier if req_tier in ("flex", "priority") else "standard"
        try:
            interaction = _call_with_retries(lambda: client.interactions.create(**kwargs))
        except Exception as exc:
            if actual_tier == "flex" and _is_transient_error(exc):
                logger.warning("Flex tier unavailable (%s); falling back to standard tier.", exc)
                std_kwargs = {k: v for k, v in kwargs.items() if k != "service_tier"}
                actual_tier = "standard"
                interaction = _call_with_retries(lambda: client.interactions.create(**std_kwargs))
            else:
                raise
        status = str(_interaction_field(interaction, "status") or "").strip().lower()
        iid = str(_interaction_field(interaction, "id") or "").strip()

        deadline = time.monotonic() + poll_timeout_sec
        while status and status != "completed" and iid:
            if status in _TERMINAL_POLL_STATUSES:
                raise RuntimeError(f"Interaction {iid} terminated with status={status}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Interaction {iid} timed out (last status={status})")
            time.sleep(poll_interval_sec)
            interaction = _call_with_retries(lambda _id=iid: client.interactions.get(id=_id))
            status = str(_interaction_field(interaction, "status") or "").strip().lower()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raw_text = extract_interaction_text(interaction)
        parsed = parse_json_lenient(raw_text)
        in_tok, out_tok, th_tok = extract_interaction_usage(interaction)

        if budget_guard is not None:
            costs = budget_guard.record_usage(
                model, in_tok, out_tok, th_tok, service_tier=actual_tier
            )
        else:
            pr = get_model_pricing(model)
            mult = 0.5 if actual_tier in ("flex", "deferred") else 1.0
            costs = {
                "estimated_cost_usd": estimate_gemini_cost_usd(model, in_tok, out_tok, actual_tier),
                "pricing_table_cost_usd": round(
                    mult
                    * (
                        (in_tok / 1_000_000.0) * pr.input_usd_per_1m_tokens
                        + (out_tok / 1_000_000.0) * pr.output_usd_per_1m_tokens
                    ),
                    6,
                ),
            }

        return {
            "model": model,
            "thinking_level": thinking_level,
            "service_tier": actual_tier,
            "latency_ms": latency_ms,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "thought_tokens": th_tok,
            "estimated_cost_usd": costs["estimated_cost_usd"],
            "pricing_table_cost_usd": costs["pricing_table_cost_usd"],
            "parsed": parsed,
        }
    finally:
        if up_name:
            with contextlib.suppress(Exception):
                client.files.delete(name=up_name)


# ---------------------------------------------------------------------------
# Deterministic IBJJF Post-Processing & CV + Neon Fusion
# ---------------------------------------------------------------------------


def sanitize_neon_events(
    parsed: dict[str, Any],
    duration_sec: float,
    *,
    dedup_same_pts_sec: float = 3.5,
    min_confidence: float = 0.35,
    align_arm_to_athlete: bool = True,
) -> list[dict[str, Any]]:
    """Enforces deterministic IBJJF scoring legality and deduplication on raw Neon events.

    - Keeps only valid point awards in {2, 3, 4} (guaranteeing illegal 1-point totals never occur).
    - Drops winner hand-raises near bout end and very low-confidence noise.
    - Deduplicates duplicate same-athlete, same-point echoes within `dedup_same_pts_sec` while
      preserving ascending combo chains (e.g. +2 -> +3 -> +4 within 3.5s) and distinct
      mount <-> back_control transitions.
    - Optionally resolves athlete side using explicit `ref_arm` (`right`->A, `left`->B) when
      `wristband_arm == "right"` (the 99.2% IBJJF invariant).
    """
    raw_events = parsed.get("events") if isinstance(parsed, dict) else []
    if not isinstance(raw_events, list):
        return []

    wristband_arm = str(parsed.get("wristband_arm") or "right").strip().lower()
    cleaned: list[dict[str, Any]] = []
    for item in raw_events:
        if not isinstance(item, dict):
            continue
        try:
            pts = int(item.get("points") or 0)
        except (TypeError, ValueError):
            continue
        if pts not in VALID_POINT_VALUES:
            continue

        try:
            ts = float(item.get("timestamp_sec") or 0.0)
        except (TypeError, ValueError):
            ts = 0.0
        ts = max(0.0, min(float(duration_sec) if duration_sec > 0 else ts, ts))

        try:
            conf = float(item.get("confidence", 0.7))
        except (TypeError, ValueError):
            conf = 0.7
        if conf < min_confidence:
            continue

        evidence = str(item.get("evidence") or "").strip()
        ev_low = evidence.lower()
        if (
            duration_sec > 10.0
            and ts >= duration_sec - 3.0
            and any(tok in ev_low for tok in ("winner", "hand raise", "match end", "decision", "victory"))
        ):
            continue

        athlete = str(item.get("athlete") or "").strip().upper()
        ref_arm = str(item.get("ref_arm") or "unclear").strip().lower()
        if align_arm_to_athlete and ref_arm in ("right", "left"):
            if wristband_arm == "left":
                arm_ath = "B" if ref_arm == "right" else "A"
            else:
                arm_ath = "A" if ref_arm == "right" else "B"
            if athlete not in ("A", "B"):
                athlete = arm_ath
        if athlete not in ("A", "B"):
            continue

        ev_type = str(item.get("event_type") or "sweep").strip().lower()
        # Enforce canonical IBJJF point value per event_type
        type_pts_map = {
            "takedown": 2,
            "sweep": 2,
            "knee_on_belly": 2,
            "penalty_points": 2,
            "guard_pass": 3,
            "mount": 4,
            "back_control": 4,
        }
        if (
            ev_type in type_pts_map
            and type_pts_map[ev_type] != pts
            and not bool(item.get("referee_confirmed", False))
        ):
            pts = type_pts_map[ev_type]

        cleaned.append(
            {
                "timestamp_sec": round(ts, 1),
                "athlete": athlete,
                "ref_arm": ref_arm,
                "event_type": ev_type,
                "points": pts,
                "referee_confirmed": bool(item.get("referee_confirmed", False)),
                "confidence": round(max(0.0, min(1.0, conf)), 3),
                "evidence": evidence,
            }
        )

    cleaned.sort(key=lambda e: (e["timestamp_sec"], e["athlete"], e["points"]))

    deduped: list[dict[str, Any]] = []
    for ev in cleaned:
        merged = False
        for i in range(len(deduped) - 1, -1, -1):
            prev = deduped[i]
            if ev["timestamp_sec"] - prev["timestamp_sec"] > dedup_same_pts_sec:
                break
            if prev["athlete"] != ev["athlete"]:
                continue
            # Same point value and same event category within dedup window => echo
            same_pts = prev["points"] == ev["points"]
            distinct_4pt_transition = (
                prev["points"] == 4
                and ev["points"] == 4
                and prev["event_type"] != ev["event_type"]
                and {prev["event_type"], ev["event_type"]} == {"mount", "back_control"}
                and (ev["timestamp_sec"] - prev["timestamp_sec"]) >= 2.0
            )
            if same_pts and not distinct_4pt_transition:
                prev_rank = (int(prev["referee_confirmed"]), prev["confidence"])
                ev_rank = (int(ev["referee_confirmed"]), ev["confidence"])
                if ev_rank > prev_rank:
                    deduped[i] = ev
                merged = True
                break
        if not merged:
            deduped.append(ev)

    return deduped


def sum_event_points(events: list[dict[str, Any]]) -> tuple[int, int]:
    pts_a = sum(int(e["points"]) for e in events if e.get("athlete") == "A")
    pts_b = sum(int(e["points"]) for e in events if e.get("athlete") == "B")
    return pts_a, pts_b


def fuse_cv_and_neon(
    cv_ev: CVMatchEvidence,
    neon_events: list[dict[str, Any]],
    *,
    mode: str = "cv_student_veto",
    match_window_sec: float = 6.5,
    neon_uncorroborated_min_conf: float = 0.72,
    cv_rescue_min_conf: float = 0.93,
    cv_rescue_min_p_pts: float = 0.85,
    student_veto_p_pts_thr: float = 0.35,
    end_of_clip_guard_sec: float = 1.5,
) -> tuple[tuple[int, int], list[dict[str, Any]]]:
    """Fuses CV v4 + fx2 raise probabilities with Neon agentic verified events.

    Modes:
    - `neon_raw`: pure sanitized Neon events (still CV-anchored in prompt).
    - `ref_confirmed`: keeps Neon events with `referee_confirmed=True` and outside final 1.5s horn/parou.
    - `cv_student_veto`: `ref_confirmed` plus high-res 1080p DINOv2 hand-student veto when a Neon
      event aligns with a CV fx2 raise that v4 rejected AND `p_points_max < 0.35` (preserving
      all Neon detections where CV had no raise, such as wide-shot or occluded hands).
    - `neon_verified`: keeps Neon events that are referee-confirmed, high-confidence, or CV-corroborated.
    - `prob_fusion`: bidirectional probabilistic fusion matching Neon events against CV v4
      transitions and fx2 student raise posteriors (reconciling finger values on matches and
      rescuing ultra-high-confidence CV events missed by Neon).
    - `arm_enforced`: same as `neon_raw` but forces `athlete` from `ref_arm` (`right`->A, `left`->B)
      whenever `ref_arm` is explicit.
    """
    if mode == "neon_raw":
        return sum_event_points(neon_events), list(neon_events)

    if mode == "ref_confirmed":
        kept_ref = [
            dict(e)
            for e in neon_events
            if bool(e.get("referee_confirmed"))
            and not (
                cv_ev.duration_sec > 15.0
                and float(e.get("timestamp_sec") or 0.0) >= cv_ev.duration_sec - end_of_clip_guard_sec
            )
        ]
        return sum_event_points(kept_ref), kept_ref

    if mode == "cv_student_veto":
        kept_veto: list[dict[str, Any]] = []
        for e in neon_events:
            if not bool(e.get("referee_confirmed")):
                continue
            ts = float(e.get("timestamp_sec") or 0.0)
            if cv_ev.duration_sec > 15.0 and ts >= cv_ev.duration_sec - end_of_clip_guard_sec:
                continue
            ath = str(e.get("athlete") or "")
            near = [
                c
                for c in cv_ev.candidate_raises
                if c.athlete == ath and (c.t_start - 4.5 <= ts <= c.t_end + 4.5)
            ]
            if near and (not any(c.v4_accepted for c in near)) and max(c.p_points_max for c in near) < student_veto_p_pts_thr:
                continue
            kept_veto.append(dict(e))
        return sum_event_points(kept_veto), kept_veto

    if mode == "arm_enforced":
        remapped: list[dict[str, Any]] = []
        for e in neon_events:
            e2 = dict(e)
            if e2.get("ref_arm") == "right":
                e2["athlete"] = "A"
            elif e2.get("ref_arm") == "left":
                e2["athlete"] = "B"
            remapped.append(e2)
        return sum_event_points(remapped), remapped

    cv_scoring_tr = [
        t for t in cv_ev.v4_transitions if int(t.get("pts", 0) or 0) in VALID_POINT_VALUES
    ]
    used_cv_idx: set[int] = set()
    fused: list[dict[str, Any]] = []

    for ne in neon_events:
        ts = float(ne["timestamp_sec"])
        ath = str(ne["athlete"])
        arm = "right" if ath == "A" else "left"
        n_pts = int(ne["points"])
        n_conf = float(ne["confidence"])
        n_ref = bool(ne["referee_confirmed"])

        # Find nearest unused CV v4 transition on same arm
        best_tr_idx: int | None = None
        best_tr_dt = 1e9
        for idx, tr in enumerate(cv_scoring_tr):
            if idx in used_cv_idx:
                continue
            tr_arm = str(tr.get("arm") or "").lower()
            if tr_arm != arm:
                continue
            dt = abs(float(tr.get("t_sec") or 0.0) - ts)
            if dt <= match_window_sec and dt < best_tr_dt:
                best_tr_dt = dt
                best_tr_idx = idx

        # Find nearest fx2 candidate raise on same arm
        best_raise: CandidateRaiseCluster | None = None
        best_r_dt = 1e9
        for c in cv_ev.candidate_raises:
            if c.arm != arm:
                continue
            dt = 0.0 if c.t_start <= ts <= c.t_end else min(abs(c.t_start - ts), abs(c.t_end - ts))
            if dt <= match_window_sec and dt < best_r_dt:
                best_r_dt = dt
                best_raise = c

        corroborated = (best_tr_idx is not None) or (
            best_raise is not None and best_raise.p_points_max >= 0.22
        )

        if mode == "neon_verified":
            if n_ref or corroborated or n_conf >= neon_uncorroborated_min_conf:
                fused.append(dict(ne))
            continue

        # prob_fusion
        if best_tr_idx is not None:
            used_cv_idx.add(best_tr_idx)
            tr = cv_scoring_tr[best_tr_idx]
            cv_p = int(tr.get("pts") or n_pts)
            cv_c = float(tr.get("confidence") or 0.7)
            chosen_pts = n_pts
            if cv_p != n_pts and best_raise is not None:
                # Combine Neon likelihood with fx2 student value distribution
                p_map = {2: best_raise.p_2, 3: best_raise.p_3, 4: best_raise.p_4}
                w_neon = 0.68 * (0.95 if n_ref else 0.75) * max(0.4, n_conf)
                w_cv = 0.32 * max(0.4, cv_c)
                scores = {}
                for pv_k in (2, 3, 4):
                    n_prob = 0.85 if pv_k == n_pts else 0.075
                    scores[pv_k] = w_neon * n_prob + w_cv * p_map[pv_k]
                chosen_pts = max(scores, key=lambda k: scores[k])
            item = dict(ne)
            item["points"] = chosen_pts
            item["fusion_source"] = "cv+neon_agreed"
            fused.append(item)
        elif corroborated:
            if n_ref or n_conf >= 0.50:
                item = dict(ne)
                item["fusion_source"] = "neon+fx2_raise"
                fused.append(item)
        else:
            # Uncorroborated by CV (e.g. wide-shot or occluded ref)
            if (n_ref and n_conf >= 0.65) or n_conf >= neon_uncorroborated_min_conf:
                item = dict(ne)
                item["fusion_source"] = "neon_only"
                fused.append(item)

    if mode == "prob_fusion":
        # Rescue ultra-high-confidence CV v4 events completely missed by Neon
        for idx, tr in enumerate(cv_scoring_tr):
            if idx in used_cv_idx:
                continue
            cv_c = float(tr.get("confidence") or 0.0)
            if cv_c < cv_rescue_min_conf:
                continue
            tr_arm = str(tr.get("arm") or "right").lower()
            tr_t = float(tr.get("t_sec") or 0.0)
            # Check matching fx2 raise has high p_pts and strict frames
            matching_r = [
                c
                for c in cv_ev.candidate_raises
                if c.arm == tr_arm and (c.t_start - 3.5) <= tr_t <= (c.t_end + 3.5)
            ]
            if not matching_r:
                continue
            best_r = max(matching_r, key=lambda c: c.p_points_max)
            if best_r.p_points_max >= cv_rescue_min_p_pts and best_r.strict_frames >= 3:
                # Ensure no Neon event of same arm is already within 5s
                ath = "A" if tr_arm == "right" else "B"
                if any(
                    e["athlete"] == ath and abs(float(e["timestamp_sec"]) - tr_t) <= 5.0
                    for e in fused
                ):
                    continue
                fused.append(
                    {
                        "timestamp_sec": round(tr_t, 1),
                        "athlete": ath,
                        "ref_arm": tr_arm,
                        "event_type": str(tr.get("event") or "sweep").lower(),
                        "points": int(tr.get("pts") or 2),
                        "referee_confirmed": True,
                        "confidence": round(cv_c, 3),
                        "evidence": f"cv_v4_rescue(conf={cv_c:.3f},p_pts={best_r.p_points_max:.2f})",
                        "fusion_source": "cv_v4_rescue",
                    }
                )

    fused.sort(key=lambda e: float(e["timestamp_sec"]))
    return sum_event_points(fused), fused


# ---------------------------------------------------------------------------
# Metrics, Distributions & Confidence-Gated Cascade Evaluation
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = k - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_match_score_metrics(
    gt_a: int,
    gt_b: int,
    pred_a: int,
    pred_b: int,
) -> dict[str, Any]:
    """Computes exact-side MAE, best-side MAE, and side consistency for one bout."""
    err_exact = 0.5 * (abs(pred_a - gt_a) + abs(pred_b - gt_b))
    err_swapped = 0.5 * (abs(pred_a - gt_b) + abs(pred_b - gt_a))
    err_best = min(err_exact, err_swapped)
    # Side consistent if exact-side error <= swapped-side error
    side_consistent = bool(err_exact <= err_swapped)
    return {
        "err_best": round(err_best, 4),
        "err_exact": round(err_exact, 4),
        "err_swapped": round(err_swapped, 4),
        "side_consistent": side_consistent,
        "exact_match_best": bool(err_best == 0.0),
        "exact_match_exact_side": bool(err_exact == 0.0),
    }


def aggregate_metrics(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregates full error distribution, accuracy bands, side consistency, latency, and cost."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    best_errs = sorted(float(r["err_best"]) for r in rows)
    exact_errs = sorted(float(r["err_exact"]) for r in rows)
    lats = [float(r.get("latency_sec") or 0.0) for r in rows]
    costs_cons = [float(r.get("estimated_cost_usd") or 0.0) for r in rows]
    costs_tbl = [float(r.get("pricing_table_cost_usd") or 0.0) for r in rows]

    non_tied_side = [r for r in rows if float(r["err_exact"]) != float(r["err_swapped"])]
    side_cons_pct = (
        round(
            100.0 * sum(1 for r in non_tied_side if r["side_consistent"]) / len(non_tied_side),
            2,
        )
        if non_tied_side
        else 100.0
    )

    out: dict[str, Any] = {
        "n": n,
        "mean_mae_best": round(sum(best_errs) / n, 4),
        "mean_mae_exact_side": round(sum(exact_errs) / n, 4),
        "median_err": round(_percentile(best_errs, 50.0), 3),
        "p75_err": round(_percentile(best_errs, 75.0), 3),
        "p90_err": round(_percentile(best_errs, 90.0), 3),
        "p95_err": round(_percentile(best_errs, 95.0), 3),
        "exact_match_pct": round(100.0 * sum(1 for e in best_errs if e == 0.0) / n, 2),
        "exact_match_exact_side_pct": round(100.0 * sum(1 for e in exact_errs if e == 0.0) / n, 2),
        "le_1pt_pct": round(100.0 * sum(1 for e in best_errs if e <= 1.0) / n, 2),
        "le_2pt_pct": round(100.0 * sum(1 for e in best_errs if e <= 2.0) / n, 2),
        "side_consistency_pct": side_cons_pct,
        "mean_latency_sec": round(sum(lats) / n, 2),
        "median_latency_sec": round(statistics.median(lats), 2),
        "mean_cost_usd_conservative": round(sum(costs_cons) / n, 5),
        "total_cost_usd_conservative": round(sum(costs_cons), 4),
        "mean_cost_usd_pricing_table": round(sum(costs_tbl) / n, 5),
        "total_cost_usd_pricing_table": round(sum(costs_tbl), 4),
    }

    by_fam: dict[str, Any] = {}
    for fam in BROADCAST_FAMILIES:
        sub = [r for r in rows if r.get("hud_template") == fam]
        if sub:
            sb = sorted(float(r["err_best"]) for r in sub)
            se = sorted(float(r["err_exact"]) for r in sub)
            by_fam[fam] = {
                "n": len(sub),
                "mean_mae_best": round(sum(sb) / len(sub), 4),
                "mean_mae_exact_side": round(sum(se) / len(sub), 4),
                "median_err": round(_percentile(sb, 50.0), 3),
                "p90_err": round(_percentile(sb, 90.0), 3),
                "exact_match_pct": round(100.0 * sum(1 for e in sb if e == 0.0) / len(sub), 2),
                "le_1pt_pct": round(100.0 * sum(1 for e in sb if e <= 1.0) / len(sub), 2),
                "le_2pt_pct": round(100.0 * sum(1 for e in sb if e <= 2.0) / len(sub), 2),
            }
    out["by_family"] = by_fam
    return out


def evaluate_confidence_gated_cascade(
    cv_rows: list[dict[str, Any]],
    neon_rows_by_id: dict[str, dict[str, Any]],
    escalation_fracs: tuple[float, ...] = (0.0, 0.25, 0.30, 0.50, 0.75, 1.0),
) -> list[dict[str, Any]]:
    """Evaluates zero-leakage Confidence-Gated Hybrid Cascade (Mode D) across escalation fractions.

    Uses strictly leave-one-video-out (`video_id`) out-of-fold quantile thresholds on the
    zero-leakage CV `uncertainty_score` so no match's own score ever sets its threshold.
    """
    n = len(cv_rows)
    if n == 0:
        return []
    curve: list[dict[str, Any]] = []
    for frac in escalation_fracs:
        blended: list[dict[str, Any]] = []
        escalated_count = 0
        for row in cv_rows:
            mid = str(row["match_id"])
            vid = str(row.get("video_id") or mid)
            u_score = float(row.get("uncertainty_score") or 0.0)

            if frac <= 0.0:
                escalate = False
            elif frac >= 1.0:
                escalate = mid in neon_rows_by_id
            else:
                # Out-of-fold threshold from all other videos
                other_scores = sorted(
                    float(r.get("uncertainty_score") or 0.0)
                    for r in cv_rows
                    if str(r.get("video_id") or r["match_id"]) != vid
                )
                if not other_scores:
                    other_scores = sorted(float(r.get("uncertainty_score") or 0.0) for r in cv_rows)
                thresh = _percentile(other_scores, 100.0 * (1.0 - frac))
                escalate = (u_score >= thresh) and (mid in neon_rows_by_id)

            if escalate:
                escalated_count += 1
                blended.append(neon_rows_by_id[mid])
            else:
                blended.append(row)

        agg = aggregate_metrics(blended)
        curve.append(
            {
                "target_escalation_pct": round(100.0 * frac, 1),
                "actual_escalated": escalated_count,
                "actual_escalation_pct": round(100.0 * escalated_count / n, 1),
                **agg,
            }
        )
    return curve


# ---------------------------------------------------------------------------
# End-to-End Single-Match Runner (Atomic Disk Cache + Guaranteed Cleanup)
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    tmp.replace(path)


def run_single_match_hybrid(
    record: dict[str, Any],
    cv_ev: CVMatchEvidence,
    *,
    mode: str,  # "mode_b" or "mode_c"
    cache_dir: Path,
    client: Any,
    model: str = "gemini-4-neon",
    thinking_level: str = "medium",
    service_tier: str = "standard",
    budget_guard: BudgetGuard | None = None,
    strict_combo_v2: bool = False,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Runs Mode B or Mode C on one calibration match with atomic caching and temp cleanup."""
    safe_uri = assert_masked_calibration_record(record)
    match_id = str(record["match_id"])
    cache_path = cache_dir / mode / f"{match_id}.json"

    if cache_path.is_file() and not force_refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached["from_cache"] = True
        return cached

    # Mode C with zero candidate raises skips API call cleanly ($0.00)
    targeted_windows: list[tuple[float, float, str]] = []
    if mode == "mode_c":
        targeted_windows = select_targeted_windows(cv_ev)
        if not targeted_windows:
            result = {
                "match_id": match_id,
                "mode": mode,
                "gcs_masked_uri": safe_uri,
                "skipped_zero_candidates": True,
                "model": model,
                "thinking_level": thinking_level,
                "service_tier": service_tier,
                "latency_ms": 0.0,
                "input_tokens": 0,
                "output_tokens": 0,
                "thought_tokens": 0,
                "estimated_cost_usd": 0.0,
                "pricing_table_cost_usd": 0.0,
                "raw_parsed": {
                    "athlete_a_attire": "",
                    "athlete_b_attire": "",
                    "wristband_arm": "unknown",
                    "events": [],
                    "points_a": 0,
                    "points_b": 0,
                    "winner": "draw",
                    "method": "unknown",
                },
                "sanitized_events": [],
                "reel_segments": [],
                "cv_summary": {
                    "cv_pts": [cv_ev.cv_pts_a, cv_ev.cv_pts_b],
                    "uncertainty_score": cv_ev.uncertainty_score,
                },
                "from_cache": False,
            }
            _atomic_write_json(cache_path, result)
            return result

    if budget_guard is not None:
        budget_guard.check_can_spend(reserve_usd=0.05)

    with tempfile.TemporaryDirectory(prefix=f"rm_{mode}_{match_id[:16]}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        raw_dl_path = tmp_dir / "masked_src.mp4"
        upload_path = tmp_dir / "upload_masked_noaudio.mp4"
        try:
            download_masked_gcs_video(safe_uri, raw_dl_path)
            reel_segments: list[dict[str, Any]] = []
            if mode == "mode_b":
                prepare_mode_b_video(raw_dl_path, upload_path)
                prompt = build_mode_b_prompt(cv_ev, strict_combo_v2=strict_combo_v2)
            elif mode == "mode_c":
                reel_segments = render_mode_c_reel(raw_dl_path, targeted_windows, upload_path)
                if not reel_segments:
                    raise RuntimeError(f"Mode C produced empty reel for {match_id}")
                prompt = build_mode_c_prompt(cv_ev, reel_segments)
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            # Delete raw downloaded file immediately before network call to minimize disk footprint
            with contextlib.suppress(OSError):
                raw_dl_path.unlink()

            call_res = run_neon_agentic_video_call(
                client,
                upload_path,
                prompt,
                model=model,
                thinking_level=thinking_level,
                service_tier=service_tier,
                budget_guard=budget_guard,
            )
            parsed = call_res["parsed"]
            sanitized = sanitize_neon_events(parsed, cv_ev.duration_sec)
            result = {
                "match_id": match_id,
                "mode": mode,
                "gcs_masked_uri": safe_uri,
                "skipped_zero_candidates": False,
                "model": call_res["model"],
                "thinking_level": call_res["thinking_level"],
                "service_tier": call_res["service_tier"],
                "latency_ms": call_res["latency_ms"],
                "input_tokens": call_res["input_tokens"],
                "output_tokens": call_res["output_tokens"],
                "thought_tokens": call_res["thought_tokens"],
                "estimated_cost_usd": call_res["estimated_cost_usd"],
                "pricing_table_cost_usd": call_res["pricing_table_cost_usd"],
                "raw_parsed": parsed,
                "sanitized_events": sanitized,
                "reel_segments": reel_segments,
                "cv_summary": {
                    "cv_pts": [cv_ev.cv_pts_a, cv_ev.cv_pts_b],
                    "uncertainty_score": cv_ev.uncertainty_score,
                    "uncertainty_reasons": cv_ev.uncertainty_reasons,
                },
                "from_cache": False,
            }
            _atomic_write_json(cache_path, result)
            return result
        finally:
            for p in (raw_dl_path, upload_path):
                with contextlib.suppress(OSError):
                    if p.exists():
                        p.unlink()


async def run_batch_hybrid_async(
    records: list[dict[str, Any]],
    cv_by_id: dict[str, CVMatchEvidence],
    *,
    mode: str,
    cache_dir: Path,
    model: str = "gemini-4-neon",
    thinking_level: str = "medium",
    service_tier: str = "standard",
    concurrency: int = 4,
    budget_guard: BudgetGuard | None = None,
    strict_combo_v2: bool = False,
    force_refresh: bool = False,
    settings: Settings | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Runs Mode B or Mode C across a batch with bounded concurrency and resumable cache."""
    from google import genai
    from google.genai import types

    cfg = settings or get_settings()
    api_key = (cfg.gemini_api_key or "").strip()
    if not api_key:
        raise RuntimeError("ROLLMETRICS_GEMINI_API_KEY / GEMINI_API_KEY is missing.")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=600000),
    )

    sem = asyncio.Semaphore(max(1, int(concurrency)))
    results: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    stop_flag = False

    async def _worker(idx: int, rec: dict[str, Any]) -> None:
        nonlocal stop_flag
        mid = str(rec["match_id"])
        async with sem:
            if stop_flag:
                return
            try:
                res = await asyncio.to_thread(
                    run_single_match_hybrid,
                    rec,
                    cv_by_id[mid],
                    mode=mode,
                    cache_dir=cache_dir,
                    client=client,
                    model=model,
                    thinking_level=thinking_level,
                    service_tier=service_tier,
                    budget_guard=budget_guard,
                    strict_combo_v2=strict_combo_v2,
                    force_refresh=force_refresh,
                )
                results[mid] = res
                pts_a, pts_b = sum_event_points(res.get("sanitized_events") or [])
                gt_a = int(rec["in_clip_verified_points_a"])
                gt_b = int(rec["in_clip_verified_points_b"])
                m = compute_match_score_metrics(gt_a, gt_b, pts_a, pts_b)
                b_str = (
                    f"budget=${budget_guard.spent_conservative_usd:.2f}/${budget_guard.max_budget_usd:.2f}"
                    if budget_guard
                    else ""
                )
                tag = "CACHE" if res.get("from_cache") else "API"
                logger.info(
                    "[%s %d/%d %s] %s (%s) gt=(%d,%d) pred=(%d,%d) err=%.1f "
                    "in=%d out=%d th=%d cost=$%.4f lat=%.1fs %s",
                    mode,
                    idx + 1,
                    len(records),
                    tag,
                    mid,
                    rec.get("hud_template"),
                    gt_a,
                    gt_b,
                    pts_a,
                    pts_b,
                    m["err_best"],
                    res.get("input_tokens", 0),
                    res.get("output_tokens", 0),
                    res.get("thought_tokens", 0),
                    res.get("estimated_cost_usd", 0.0),
                    float(res.get("latency_ms", 0.0)) / 1000.0,
                    b_str,
                )
            except BudgetExceededError as exc:
                stop_flag = True
                logger.error("Budget guard halted batch at %s: %s", mid, exc)
                errors.append({"match_id": mid, "error": str(exc), "fatal_budget": True})
            except Exception as exc:
                logger.exception("Error processing %s in %s", mid, mode)
                errors.append({"match_id": mid, "error": f"{type(exc).__name__}: {exc}"})

    await asyncio.gather(*(_worker(i, r) for i, r in enumerate(records)))
    return results, errors


def cv_evidence_to_dict(ev: CVMatchEvidence) -> dict[str, Any]:
    return asdict(ev)


# ---------------------------------------------------------------------------
# 2-Layer Zero-Leakage v5 + Gemini 4 Neon Router & Event-Level Arbitrator
# ---------------------------------------------------------------------------


PRECALL_FEATURE_NAMES: tuple[str, ...] = (
    "is_zero_zero",
    "v5_tot",
    "n_events",
    "post_tot",
    "post_gap",
    "min_event_conf",
    "mean_event_conf",
    "event_entropy",
    "n_uncertain_raises",
    "n_34_ambig_raises",
    "n_long_raises",
    "n_episodes",
    "ref_vis_frac",
    "longest_ref_occlusion_sec",
    "ground_grappling_frac",
    "n_unmatched_active_windows",
    "duration_sec",
)


@dataclass
class PreCallCVFeatures:
    """Strictly causal pre-call CV signals extracted from v5 shards and fx2 cache (zero Neon/GT fields)."""

    match_id: str
    v5_pts_a: int
    v5_pts_b: int
    v5_tot: float
    is_zero_zero: float
    n_events: float
    post_tot: float
    post_gap: float
    p_zero_right: float
    p_zero_left: float
    min_event_conf: float
    mean_event_conf: float
    event_entropy: float
    n_uncertain_raises: float
    n_34_ambig_raises: float
    n_long_raises: float
    n_episodes: float
    ref_vis_frac: float
    longest_ref_occlusion_sec: float
    ground_grappling_frac: float
    n_unmatched_active_windows: float
    duration_sec: float

    def to_vector(self, feature_names: tuple[str, ...] = PRECALL_FEATURE_NAMES) -> np.ndarray:
        return np.array([float(getattr(self, k)) for k in feature_names], dtype=np.float64)


def extract_precall_cv_features(
    record: dict[str, Any],
    cv_ev: CVMatchEvidence,
    fx_root: Path | None = None,
) -> PreCallCVFeatures:
    """Extracts Layer 1 pre-call routing features strictly from v5 CV shards and fx2 features.npz."""
    longest_occ = 0.0
    ref_vis_frac = max(0.0, min(1.0, float(cv_ev.ref_visible_pct) / 100.0))
    ground_frac = 0.0
    unmatched_active = 0

    npz_path = (
        _locate_fx2_npz(fx_root, cv_ev.match_id, str(record.get("mask_version") or "v2"))
        if fx_root is not None
        else None
    )
    if npz_path is not None and npz_path.is_file():
        with np.load(npz_path, allow_pickle=True) as z:
            t_arr = np.asarray(z["t"], dtype=np.float64)
            ref_ok = np.asarray(z["ref_has_kp"], dtype=bool)
            if len(t_arr) > 1 and len(ref_ok) == len(t_arr):
                dt = float(np.median(np.diff(t_arr)))
                cur_run = best_run = 0
                for ok in ref_ok:
                    if not ok:
                        cur_run += 1
                        best_run = max(best_run, cur_run)
                    else:
                        cur_run = 0
                longest_occ = round(best_run * dt, 2)
                ref_vis_frac = float(np.mean(ref_ok))

            if "ath_box" in z:
                ath_box = np.asarray(z["ath_box"], dtype=np.float32)
                valid = np.all(np.isfinite(ath_box), axis=(1, 2))
                if np.any(valid):
                    b0 = ath_box[valid, 0]
                    b1 = ath_box[valid, 1]
                    ar0 = np.maximum(1.0, b0[:, 3] - b0[:, 1]) / np.maximum(1.0, b0[:, 2] - b0[:, 0])
                    ar1 = np.maximum(1.0, b1[:, 3] - b1[:, 1]) / np.maximum(1.0, b1[:, 2] - b1[:, 0])
                    ground = (ar0 < 1.25) | (ar1 < 1.25)
                    ground_frac = float(np.mean(ground))
                    v5_ts = [
                        float(tr.get("t_sec") or 0.0)
                        for tr in cv_ev.v4_transitions
                        if int(tr.get("pts", 0) or 0) in VALID_POINT_VALUES
                    ]
                    t_valid = t_arr[valid]
                    dur_int = max(15, round(cv_ev.duration_sec))
                    for ws in range(0, dur_int, 15):
                        we = ws + 15
                        win_m = (t_valid >= ws) & (t_valid < we)
                        if int(np.sum(win_m)) < 20 or float(np.mean(ground[win_m])) < 0.70:
                            continue
                        if any((ws - 5.0) <= vt <= (we + 5.0) for vt in v5_ts):
                            continue
                        win_all = (t_arr >= ws) & (t_arr < we)
                        ref_drop = float(np.mean(~ref_ok[win_all])) if np.any(win_all) else 0.0
                        has_unacc = any(
                            (not c.v4_accepted)
                            and c.p_points_max >= 0.25
                            and (ws <= c.t_start <= we)
                            for c in cv_ev.candidate_raises
                        )
                        if ref_drop >= 0.15 or has_unacc:
                            unmatched_active += 1

    v5_scoring = [
        tr for tr in cv_ev.v4_transitions if int(tr.get("pts", 0) or 0) in VALID_POINT_VALUES
    ]
    confs = [max(1e-6, min(1.0 - 1e-6, float(tr.get("confidence", 0.0)))) for tr in v5_scoring]
    v5_tot = cv_ev.cv_pts_a + cv_ev.cv_pts_b
    post_tot = cv_ev.posterior_mean_right + cv_ev.posterior_mean_left
    post_gap = abs(cv_ev.posterior_mean_right - cv_ev.cv_pts_a) + abs(
        cv_ev.posterior_mean_left - cv_ev.cv_pts_b
    )
    event_entropy = float(sum(-(c * math.log(c) + (1.0 - c) * math.log(1.0 - c)) for c in confs))

    n_unc = sum(1 for c in cv_ev.candidate_raises if 0.35 <= c.p_points_max <= 0.80)
    n_34 = sum(
        1
        for c in cv_ev.candidate_raises
        if c.p_points_max >= 0.35 and c.p_3 >= 0.25 and c.p_4 >= 0.25 and abs(c.p_3 - c.p_4) <= 0.30
    )
    n_long = sum(
        1 for c in cv_ev.candidate_raises if (c.t_end - c.t_start) >= 3.5 and c.p_points_max >= 0.35
    )

    return PreCallCVFeatures(
        match_id=cv_ev.match_id,
        v5_pts_a=cv_ev.cv_pts_a,
        v5_pts_b=cv_ev.cv_pts_b,
        v5_tot=float(v5_tot),
        is_zero_zero=float(v5_tot == 0),
        n_events=float(len(v5_scoring)),
        post_tot=round(post_tot, 4),
        post_gap=round(post_gap, 4),
        p_zero_right=round(cv_ev.p_zero_right, 4),
        p_zero_left=round(cv_ev.p_zero_left, 4),
        min_event_conf=round(min(confs) if confs else 1.0, 4),
        mean_event_conf=round(float(np.mean(confs)) if confs else 1.0, 4),
        event_entropy=round(event_entropy, 4),
        n_uncertain_raises=float(n_unc),
        n_34_ambig_raises=float(n_34),
        n_long_raises=float(n_long),
        n_episodes=float(cv_ev.n_episodes),
        ref_vis_frac=round(ref_vis_frac, 4),
        longest_ref_occlusion_sec=round(longest_occ, 2),
        ground_grappling_frac=round(ground_frac, 4),
        n_unmatched_active_windows=float(unmatched_active),
        duration_sec=round(float(cv_ev.duration_sec), 1),
    )


def compute_precall_rule_priority(features: PreCallCVFeatures) -> float:
    """Interpretable zero-parameter Layer 1 pre-call priority score for Neon escalation.

    Places clean 0-0 CV bouts (`v5_tot == 0` and `post_tot < 0.5`) into the lowest tier
    and prioritizes active scoring bouts with lower event confidence, higher posterior gap,
    longer match duration, lower referee visibility, and active ground grappling.
    """
    if features.is_zero_zero > 0.5 and features.post_tot < 0.5:
        score = -10.0 + 0.01 * features.duration_sec + 0.5 * features.n_unmatched_active_windows
        return round(score, 4)

    score = (
        2.0 * (1.0 - features.min_event_conf)
        + 1.0 * features.post_gap
        + 0.005 * features.duration_sec
        + 0.12 * features.n_events
        + 5.0 * (1.0 - features.ref_vis_frac)
        + 0.25 * features.ground_grappling_frac
    )
    return round(score, 4)


def fit_predict_oof_ridge(
    x_mat: np.ndarray,
    y_target: np.ndarray,
    groups: list[str],
    *,
    alpha: float = 100.0,
) -> np.ndarray:
    """Strictly group-out-of-fold standardized L2 Ridge regressor predicting expected Neon gain."""
    n = len(groups)
    preds = np.zeros(n, dtype=np.float64)
    uniq = sorted(set(groups))
    g_arr = np.array(groups)
    for g in uniq:
        tr_m = g_arr != g
        te_m = ~tr_m
        mu = x_mat[tr_m].mean(axis=0)
        sd = np.maximum(x_mat[tr_m].std(axis=0), 1e-6)
        x_tr = np.hstack([(x_mat[tr_m] - mu) / sd, np.ones((int(tr_m.sum()), 1))])
        x_te = np.hstack([(x_mat[te_m] - mu) / sd, np.ones((int(te_m.sum()), 1))])
        reg = np.eye(x_tr.shape[1], dtype=np.float64) * float(alpha)
        reg[-1, -1] = 0.0
        w = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ y_target[tr_m])
        preds[te_m] = x_te @ w
    return preds


def fit_predict_oof_logistic(
    x_mat: np.ndarray,
    y_gain: np.ndarray,
    groups: list[str],
    *,
    l2_reg: float = 30.0,
    max_iter: int = 40,
) -> np.ndarray:
    """Strictly group-out-of-fold L2 weighted logistic model predicting P(Neon beats v5)."""
    n = len(groups)
    preds = np.zeros(n, dtype=np.float64)
    uniq = sorted(set(groups))
    g_arr = np.array(groups)
    for g in uniq:
        tr_m = g_arr != g
        te_m = ~tr_m
        mu = x_mat[tr_m].mean(axis=0)
        sd = np.maximum(x_mat[tr_m].std(axis=0), 1e-6)
        x_tr = np.hstack([(x_mat[tr_m] - mu) / sd, np.ones((int(tr_m.sum()), 1))])
        x_te = np.hstack([(x_mat[te_m] - mu) / sd, np.ones((int(te_m.sum()), 1))])
        y_bin = (y_gain[tr_m] > 0.0).astype(np.float64)
        wt = np.where(y_gain[tr_m] != 0.0, np.abs(y_gain[tr_m]), 0.15)
        w = np.zeros(x_tr.shape[1], dtype=np.float64)
        reg_diag = np.r_[np.full(x_tr.shape[1] - 1, float(l2_reg)), 1e-6]
        for _ in range(max_iter):
            z = np.clip(x_tr @ w, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            grad = x_tr.T @ (wt * (p - y_bin)) + np.r_[float(l2_reg) * w[:-1], 0.0]
            hess = (x_tr.T * (wt * p * (1.0 - p))) @ x_tr + np.diag(reg_diag)
            step = np.linalg.solve(hess, grad)
            w -= step
            if float(np.max(np.abs(step))) < 1e-6:
                break
        preds[te_m] = 1.0 / (1.0 + np.exp(-np.clip(x_te @ w, -20.0, 20.0)))
    return preds


def fit_predict_oof_depth2_tree(
    x_mat: np.ndarray,
    y_target: np.ndarray,
    groups: list[str],
    *,
    min_leaf: int = 18,
) -> np.ndarray:
    """Strictly group-out-of-fold depth-2 CART regression tree predicting expected Neon gain."""

    def _best_split(
        x_tr: np.ndarray, y_tr: np.ndarray, idxs: np.ndarray
    ) -> tuple[float, int, float, np.ndarray, np.ndarray] | None:
        if len(idxs) < 2 * min_leaf:
            return None
        y_sub = y_tr[idxs]
        base_sse = float(np.sum((y_sub - y_sub.mean()) ** 2))
        best_gain = 0.0
        best_res: tuple[float, int, float, np.ndarray, np.ndarray] | None = None
        for j in range(x_tr.shape[1]):
            qs = np.unique(np.quantile(x_tr[idxs, j], np.linspace(0.15, 0.85, 7)))
            for thr in qs:
                left = idxs[x_tr[idxs, j] <= thr]
                right = idxs[x_tr[idxs, j] > thr]
                if len(left) < min_leaf or len(right) < min_leaf:
                    continue
                sse = float(
                    np.sum((y_tr[left] - y_tr[left].mean()) ** 2)
                    + np.sum((y_tr[right] - y_tr[right].mean()) ** 2)
                )
                gain = base_sse - sse
                if gain > best_gain:
                    best_gain = gain
                    best_res = (gain, j, float(thr), left, right)
        return best_res

    def _fit_d2(x_tr: np.ndarray, y_tr: np.ndarray) -> dict[str, Any]:
        all_idx = np.arange(len(y_tr))
        sp = _best_split(x_tr, y_tr, all_idx)
        if sp is None:
            return {"leaf": float(y_tr.mean())}
        _, j0, t0, l0, r0 = sp

        def _child(sub_idx: np.ndarray) -> dict[str, Any]:
            sc = _best_split(x_tr, y_tr, sub_idx)
            if sc is None:
                return {"leaf": float(y_tr[sub_idx].mean())}
            _, j1, t1, l1, r1 = sc
            return {
                "j": j1,
                "t": t1,
                "l": {"leaf": float(y_tr[l1].mean())},
                "r": {"leaf": float(y_tr[r1].mean())},
            }

        return {"j": j0, "t": t0, "l": _child(l0), "r": _child(r0)}

    def _pred(node: dict[str, Any], row: np.ndarray) -> float:
        while "leaf" not in node:
            node = node["l"] if row[node["j"]] <= node["t"] else node["r"]
        return float(node["leaf"])

    n = len(groups)
    preds = np.zeros(n, dtype=np.float64)
    g_arr = np.array(groups)
    for g in sorted(set(groups)):
        tr_m = g_arr != g
        te_idx = np.where(~tr_m)[0]
        tree = _fit_d2(x_mat[tr_m], y_target[tr_m])
        for idx in te_idx:
            preds[idx] = _pred(tree, x_mat[idx])
    return preds


@dataclass(frozen=True)
class EventArbitrationConfig:
    """Hyperparameters for Layer 2 timestamp-aligned v5 + Neon event-level arbitration."""

    match_window_sec: float = 7.0
    fx_veto_p_pts: float = 0.04
    fx_veto_min_ref_vis: float = 85.0
    v5_rescue_min_conf: float = 0.98
    v5_rescue_min_fx_p: float = 0.80
    student_val_override_p: float = 0.78
    student_val_override_v5_conf: float = 0.96
    student_val_override_max_neon_conf: float = 0.96
    drop_unconfirmed_below_conf: float = 0.0
    dedup_same_pts_sec: float = 3.5


def arbitrate_v5_and_neon_events(
    cv_ev: CVMatchEvidence,
    raw_neon_parsed: dict[str, Any],
    config: EventArbitrationConfig | None = None,
) -> tuple[tuple[int, int], list[dict[str, Any]], dict[str, int]]:
    """Layer 2 timestamp-aligned event arbitrator combining v5 CV events, fx2 student, and Neon.

    1. Aligns Neon sanitized events with v5 scoring transitions within `match_window_sec` on the
       same referee arm. Agreed events lock immediately; +2/+3/+4 value disagreements use the
       1080p DINOv2 hand student attached to the v5 transition when highly confident.
    2. Filters Neon-only hallucinations when the referee was clearly visible (`ref_vis >= 85%`)
       and the 1080p hand student inspected that arm raise with `p_points_max < fx_veto_p_pts`
       (non-scoring gesture such as advantage/penalty/reset), while keeping Neon-only detections
       during ref occlusion or unobserved raises.
    3. Rescues ultra-high-confidence v5-only events (`conf >= v5_rescue_min_conf` and
       `fx2 p_points_max >= v5_rescue_min_fx_p`) missed by Neon on rapid scoring combos.
    4. Enforces IBJJF legality (`S != 1` guaranteed since all events are in {2, 3, 4}) and
       refractory deduplication.
    """
    cfg = config or EventArbitrationConfig()
    san = sanitize_neon_events(
        raw_neon_parsed,
        cv_ev.duration_sec,
        dedup_same_pts_sec=cfg.dedup_same_pts_sec,
    )
    v5_tr = [
        tr for tr in cv_ev.v4_transitions if int(tr.get("pts", 0) or 0) in VALID_POINT_VALUES
    ]

    used_v5: set[int] = set()
    kept: list[dict[str, Any]] = []
    stats = {
        "agreed": 0,
        "neon_only": 0,
        "vetoed_fx2_low_p": 0,
        "vetoed_unconfirmed": 0,
        "rescued_v5": 0,
        "student_val_override": 0,
    }

    for ne in san:
        ts = float(ne["timestamp_sec"])
        ath = str(ne["athlete"])
        arm = "right" if ath == "A" else "left"
        n_pts = int(ne["points"])
        n_conf = float(ne["confidence"])
        n_ref = bool(ne["referee_confirmed"])

        best_i: int | None = None
        best_dt = 1e9
        for i, tr in enumerate(v5_tr):
            if i in used_v5 or str(tr.get("arm") or "").lower() != arm:
                continue
            dt = abs(float(tr.get("t_sec") or 0.0) - ts)
            if dt <= cfg.match_window_sec and dt < best_dt:
                best_dt = dt
                best_i = i

        if best_i is not None:
            used_v5.add(best_i)
            tr = v5_tr[best_i]
            cv_p = int(tr.get("pts") or n_pts)
            cv_c = float(tr.get("confidence") or 0.8)
            tr_t = float(tr.get("t_sec") or ts)
            chosen_pts = n_pts
            if cv_p != n_pts and cfg.student_val_override_p <= 1.0:
                near_tr = [
                    c
                    for c in cv_ev.candidate_raises
                    if c.arm == arm and (c.t_start - 3.0) <= tr_t <= (c.t_end + 3.0)
                ]
                if near_tr:
                    br = max(near_tr, key=lambda c: c.p_points_max)
                    p_map = {2: br.p_2, 3: br.p_3, 4: br.p_4}
                    if (
                        p_map[cv_p] >= cfg.student_val_override_p
                        and cv_c >= cfg.student_val_override_v5_conf
                        and n_conf <= cfg.student_val_override_max_neon_conf
                    ):
                        chosen_pts = cv_p
                        stats["student_val_override"] += 1
            kept.append({**ne, "points": chosen_pts, "arb_source": "agreed"})
            stats["agreed"] += 1
        else:
            if (not n_ref) and n_conf < cfg.drop_unconfirmed_below_conf:
                stats["vetoed_unconfirmed"] += 1
                continue
            near_ne = [
                c
                for c in cv_ev.candidate_raises
                if c.arm == arm and (c.t_start - 5.0) <= ts <= (c.t_end + 5.0)
            ]
            if (
                cfg.fx_veto_p_pts > 0.0
                and near_ne
                and cv_ev.ref_visible_pct >= cfg.fx_veto_min_ref_vis
                and (not any(c.v4_accepted for c in near_ne))
                and max(c.p_points_max for c in near_ne) < cfg.fx_veto_p_pts
            ):
                stats["vetoed_fx2_low_p"] += 1
                continue
            kept.append({**ne, "arb_source": "neon_only"})
            stats["neon_only"] += 1

    if cfg.v5_rescue_min_conf <= 1.0:
        for i, tr in enumerate(v5_tr):
            if i in used_v5:
                continue
            cv_c = float(tr.get("confidence") or 0.0)
            if cv_c < cfg.v5_rescue_min_conf:
                continue
            arm = str(tr.get("arm") or "right").lower()
            ath = "A" if arm == "right" else "B"
            ts = float(tr.get("t_sec") or 0.0)
            pts_val = int(tr.get("pts") or 0)
            if pts_val not in VALID_POINT_VALUES:
                continue
            near_r = [
                c
                for c in cv_ev.candidate_raises
                if c.arm == arm and (c.t_start - 3.5) <= ts <= (c.t_end + 3.5)
            ]
            max_p = max((c.p_points_max for c in near_r), default=0.0)
            if max_p < cfg.v5_rescue_min_fx_p:
                continue
            # Refractory guard against duplicating an already-kept same-point event
            if any(
                e["athlete"] == ath
                and int(e["points"]) == pts_val
                and abs(float(e["timestamp_sec"]) - ts) <= max(cfg.dedup_same_pts_sec, 4.0)
                for e in kept
            ):
                continue
            kept.append(
                {
                    "timestamp_sec": round(ts, 1),
                    "athlete": ath,
                    "ref_arm": arm,
                    "event_type": str(tr.get("event") or "sweep").lower(),
                    "points": pts_val,
                    "referee_confirmed": True,
                    "confidence": round(cv_c, 3),
                    "evidence": f"v5_high_conf_rescue(conf={cv_c:.3f},p_pts={max_p:.2f})",
                    "arb_source": "v5_rescue",
                }
            )
            stats["rescued_v5"] += 1

    kept.sort(key=lambda e: (float(e["timestamp_sec"]), str(e["athlete"]), int(e["points"])))
    pts_a, pts_b = sum_event_points(kept)
    # Explicit IBJJF legality invariant: single-point totals are impossible
    if pts_a == 1 or pts_b == 1:  # pragma: no cover - structurally unreachable from {2,3,4}
        raise AssertionError(f"Illegal IBJJF score total encountered: ({pts_a}, {pts_b})")
    return (pts_a, pts_b), kept, stats


def load_soft_ibjjf_trajectory(
    record: dict[str, Any],
    fx_root: Path,
) -> Any | None:
    """Runs `SoftIBJJFStateGraph.run_on_arrays` on cached fx2 arrays for whole-match state checks."""
    from rollmetrics.video.temporal_match_decoder import SoftIBJJFStateGraph

    npz_path = _locate_fx2_npz(
        fx_root,
        str(record["match_id"]),
        str(record.get("mask_version") or "v2"),
    )
    if npz_path is None or not npz_path.is_file():
        return None
    with np.load(npz_path, allow_pickle=True) as z:
        meta = json.loads(bytes(z["meta_json"]).decode("utf-8")) if "meta_json" in z else {}
        arrs = {
            k: z[k]
            for k in (
                "t",
                "ath_box",
                "ath_kp",
                "ath_sc",
                "ath_has_pose",
                "sam_used",
                "ref_kp",
                "ref_crop",
                "ref_has_kp",
            )
        }
        frame_hw = tuple(meta.get("frame_hw", [1080, 1920]))
        fps = float(meta.get("fps", 6.0))
        return SoftIBJJFStateGraph.run_on_arrays(arrs, (int(frame_hw[0]), int(frame_hw[1])), fps)


def apply_whole_match_ibjjf_state_constraints(
    events: list[dict[str, Any]],
    cv_ev: CVMatchEvidence,
    trajectory: Any | None = None,
    *,
    single_cluster_split_sec: float = 3.0,
    unagreed_rescore_cooldown_sec: float = 25.0,
    td_sweep_conflict_sec: float = 8.0,
    min_sustained_reset_frac: float = 0.70,
    post_match_lifecycle_thr: float = 0.70,
) -> tuple[tuple[int, int], list[dict[str, Any]], dict[str, int]]:
    """Enforces whole-match IBJJF positional state-machine constraints on merged CV + Neon events.

    Uses `SoftIBJJFStateGraph` positional beliefs and v5 `PAROU` transitions to suppress:
    1. Single-cluster referee re-signal splits (e.g. +2 then +3 within <3s inside one single
       fx2 raise cluster where v5 emitted a single scoring event, such as `KferX2roQCo_19220`).
    2. Unagreed (`v5_rescue` or `neon_only`) back-to-back duplicate `guard_pass`, `mount`, or
       `back_control` events within `unagreed_rescore_cooldown_sec` lacking opponent reversal,
       `PAROU`, or sustained standing/guard/scramble positional reset.
    3. Unagreed same-actor `takedown`/`sweep` conflicts within `td_sweep_conflict_sec` without reset.
    4. Post-match winner-raise `neon_only` artifacts when `SoftIBJJFStateGraph` lifecycle indicates
       match termination (`lifecycle[:, 3] >= post_match_lifecycle_thr`).
    """
    ordered = sorted(events, key=lambda e: (float(e["timestamp_sec"]), str(e["athlete"])))
    clean: list[dict[str, Any]] = []
    suppressed = {
        "single_cluster_split": 0,
        "unagreed_rescore_no_reset": 0,
        "td_sweep_conflict": 0,
        "post_match_lifecycle": 0,
    }

    def _sustained_reset_frac(t_prev: float, t_curr: float) -> float:
        if trajectory is None or len(getattr(trajectory, "t", ())) == 0:
            return 0.0
        t_arr = trajectory.t
        i0 = int(np.searchsorted(t_arr, t_prev))
        i1 = int(np.searchsorted(t_arr, t_curr))
        p_slice = trajectory.position[i0:i1]
        if len(p_slice) == 0:
            return 0.0
        # Columns 0=STANDING, 2=GUARD, 3=SCRAMBLE in SoftIBJJFStateGraph POSITION_NAMES
        return float(np.mean((p_slice[:, 0] + p_slice[:, 2] + p_slice[:, 3]) > 0.55))

    for item in ordered:
        t = float(item["timestamp_sec"])
        ath = str(item["athlete"])
        arm = "right" if ath == "A" else "left"
        etype = str(item.get("event_type") or "").lower()
        src = str(item.get("arb_source") or "")

        # 4. Post-match winner-raise suppression
        if src == "neon_only" and trajectory is not None and len(getattr(trajectory, "t", ())) > 0:
            idx = int(np.clip(np.searchsorted(trajectory.t, t), 0, len(trajectory.t) - 1))
            if float(trajectory.lifecycle[idx, 3]) >= post_match_lifecycle_thr:
                suppressed["post_match_lifecycle"] += 1
                continue

        # 1. Single-cluster referee re-signal split guard
        if src == "neon_only" and clean:
            prev = clean[-1]
            dt = t - float(prev["timestamp_sec"])
            if (
                prev["athlete"] == ath
                and dt < single_cluster_split_sec
                and str(prev.get("arb_source") or "") == "agreed"
            ):
                prev_t = float(prev["timestamp_sec"])
                same_clusters = [
                    c
                    for c in cv_ev.candidate_raises
                    if c.arm == arm
                    and (c.t_start - 3.0) <= prev_t <= (c.t_end + 3.0)
                    and (c.t_start - 3.0) <= t <= (c.t_end + 3.0)
                ]
                v5_in_win = [
                    tr
                    for tr in cv_ev.v4_transitions
                    if int(tr.get("pts", 0) or 0) in VALID_POINT_VALUES
                    and str(tr.get("arm") or "").lower() == arm
                    and abs(float(tr.get("t_sec") or 0.0) - t) <= 6.0
                ]
                if same_clusters and len(v5_in_win) == 1:
                    v5_pts = int(v5_in_win[0]["pts"])
                    if int(item["points"]) == v5_pts and int(prev["points"]) != v5_pts:
                        clean[-1] = item
                    suppressed["single_cluster_split"] += 1
                    continue

        # 2. Unagreed back-to-back duplicate guard_pass/mount/back_control without sustained reset
        if src != "agreed" and etype in ("guard_pass", "mount", "back_control"):
            blocked = False
            for prev in reversed(clean):
                prev_t = float(prev["timestamp_sec"])
                dt = t - prev_t
                if dt > unagreed_rescore_cooldown_sec:
                    break
                if prev["athlete"] == ath and str(prev.get("event_type") or "").lower() == etype:
                    opp = "B" if ath == "A" else "A"
                    opp_reset = any(
                        prev_t < float(x["timestamp_sec"]) < t
                        and x["athlete"] == opp
                        and str(x.get("event_type") or "").lower() in ("sweep", "takedown")
                        for x in clean
                    )
                    parou_reset = any(
                        prev_t < float(tr.get("t_sec") or -1.0) < t
                        and str(tr.get("event") or "").upper() == "PAROU"
                        for tr in cv_ev.v4_transitions
                    )
                    if (
                        (not opp_reset)
                        and (not parou_reset)
                        and _sustained_reset_frac(prev_t, t) < min_sustained_reset_frac
                    ):
                        blocked = True
                        break
            if blocked:
                suppressed["unagreed_rescore_no_reset"] += 1
                continue

        # 3. Unagreed same-actor takedown/sweep conflict within 8s without reset
        if src != "agreed" and etype in ("takedown", "sweep"):
            blocked = False
            for prev in reversed(clean):
                prev_t = float(prev["timestamp_sec"])
                if t - prev_t > td_sweep_conflict_sec:
                    break
                if (
                    prev["athlete"] == ath
                    and str(prev.get("event_type") or "").lower() in ("takedown", "sweep")
                    and _sustained_reset_frac(prev_t, t) < min_sustained_reset_frac
                ):
                    blocked = True
                    break
            if blocked:
                suppressed["td_sweep_conflict"] += 1
                continue

        clean.append(item)

    pts_a, pts_b = sum_event_points(clean)
    if pts_a == 1 or pts_b == 1:  # pragma: no cover - structurally unreachable from {2,3,4}
        raise AssertionError(f"Illegal IBJJF score total encountered: ({pts_a}, {pts_b})")
    return (pts_a, pts_b), clean, suppressed


# ---------------------------------------------------------------------------
# Targeted gemini-decision-1 (System-1 Calibrated Decisions API) Dispute Veto
# ---------------------------------------------------------------------------

DECISION1_MODEL_ID = "gemini-decision-1"
DECISION1_USD_PER_M_INPUT = 0.10


def estimate_decision1_cost_usd(input_tokens: int) -> float:
    """Estimates USD cost for a single gemini-decision-1 prefill call ($0.10 / 1M input tokens)."""
    return round((max(0, int(input_tokens)) / 1_000_000.0) * DECISION1_USD_PER_M_INPUT, 6)


def build_decision1_dispute_questions(*, has_prior_25s: bool) -> dict[str, Any]:
    """Builds sharp calibrated System-1 questions for an 8-second masked dispute clip."""
    questions: dict[str, Any] = {
        "ref_confirms_points": {
            "type": "noul",
            "instructions": (
                "Does the foreground center BJJ referee clearly raise one arm vertically with "
                "2, 3, or 4 extended fingers to award NEW IBJJF points in this 8-second clip? "
                "Answer No for horizontal open-palm advantages, closed-fist penalties, Parou/reset "
                "stoppages, end-of-match winner hand-raises, background-mat referees, or scoreless grappling."
            ),
        },
        "clip_points_choice": {
            "type": "choice",
            "instructions": (
                "How many NEW IBJJF points are clearly awarded by the foreground center referee "
                "for the target athlete in this 8-second masked clip?"
            ),
            "criteria": {
                "0": "0 points: no new referee point gesture (advantage, penalty, stoppage, winner raise, or grappling without score).",
                "2": "2 points: referee clearly signals 2 fingers vertically (takedown, sweep, knee on belly, or 3rd opponent penalty).",
                "3": "3 points: referee clearly signals 3 fingers vertically (guard pass).",
                "4": "4 points: referee clearly signals 4 fingers vertically (mount or back control).",
            },
        },
    }
    if has_prior_25s:
        questions["is_resignal_duplicate"] = {
            "type": "noul",
            "instructions": (
                "Another score for the same athlete was already awarded within the past 25 seconds. "
                "Is the referee in this clip merely re-signaling or repeating that previous call to the "
                "scoring table without a brand-new scoring transition?"
            ),
        }
    return questions


def collect_disputed_events_for_decision1(
    cv_ev: CVMatchEvidence,
    kept_events: list[dict[str, Any]],
    *,
    include_agreed_val_disagree: bool = True,
    match_window_sec: float = 7.0,
) -> list[dict[str, Any]]:
    """Collects disputed events (`neon_only`, `v5_rescue`, and 1-to-1 `agreed_val_disagree`) for one bout."""
    v5_tr = [
        tr for tr in cv_ev.v4_transitions if int(tr.get("pts", 0) or 0) in VALID_POINT_VALUES
    ]
    used_v5: set[int] = set()
    disputes: list[dict[str, Any]] = []

    for idx, ev in enumerate(kept_events):
        src = str(ev.get("arb_source") or "")
        ts = float(ev["timestamp_sec"])
        ath = str(ev["athlete"])
        arm = "right" if ath == "A" else "left"
        ev_pts = int(ev["points"])

        # 1-to-1 nearest match to v5 transition to detect genuine value disagreements
        matched_v5_pts: int | None = None
        if src == "agreed":
            best_i: int | None = None
            best_dt = 1e9
            for i, tr in enumerate(v5_tr):
                if i in used_v5 or str(tr.get("arm") or "").lower() != arm:
                    continue
                dt = abs(float(tr.get("t_sec") or 0.0) - ts)
                if dt <= match_window_sec and dt < best_dt:
                    best_dt = dt
                    best_i = i
            if best_i is not None:
                used_v5.add(best_i)
                matched_v5_pts = int(v5_tr[best_i]["pts"])

        dispute_kind: str | None = None
        if src in ("neon_only", "v5_rescue"):
            dispute_kind = src
        elif (
            include_agreed_val_disagree
            and src == "agreed"
            and matched_v5_pts is not None
            and matched_v5_pts != ev_pts
        ):
            dispute_kind = "agreed_val_disagree"

        if dispute_kind is None:
            continue

        prior_same = [
            kept_events[j]
            for j in range(len(kept_events))
            if j != idx
            and str(kept_events[j]["athlete"]) == ath
            and 0.0 < (ts - float(kept_events[j]["timestamp_sec"])) <= 25.0
        ]
        has_prior_25s = bool(prior_same)
        prior_desc = (
            f"Prior same-athlete score +{int(prior_same[-1]['points'])} ({prior_same[-1].get('event_type', '')}) "
            f"at t={float(prior_same[-1]['timestamp_sec']):.1f}s."
            if prior_same
            else ""
        )
        dispute_key = f"{cv_ev.match_id}__{ath}__{round(ts * 10):05d}__{dispute_kind}"
        disputes.append(
            {
                "dispute_key": dispute_key,
                "match_id": cv_ev.match_id,
                "event_index": idx,
                "timestamp_sec": round(ts, 1),
                "athlete": ath,
                "ref_arm": arm,
                "proposed_points": ev_pts,
                "v5_matched_points": matched_v5_pts,
                "event_type": str(ev.get("event_type") or ""),
                "dispute_kind": dispute_kind,
                "has_prior_25s": has_prior_25s,
                "prior_desc": prior_desc,
                "duration_sec": cv_ev.duration_sec,
            }
        )
    return disputes


def cut_masked_dispute_clip_mp4(
    src_masked_path: Path,
    center_sec: float,
    bout_duration_sec: float,
    *,
    half_window_sec: float = 4.0,
    width: int = 768,
    fps: int = 3,
) -> tuple[bytes, float, float]:
    """Slices a compact, audio-stripped (`-an`) masked MP4 around `center_sec` and unlinks temp file."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH.")
    t0 = max(0.0, float(center_sec) - float(half_window_sec))
    t1 = min(max(t0 + 2.0, float(bout_duration_sec)), float(center_sec) + float(half_window_sec))
    clip_dur = max(2.0, t1 - t0)

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        out_p = Path(tmp.name)
    try:
        res = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-ss",
                f"{t0:.2f}",
                "-i",
                str(src_masked_path),
                "-t",
                f"{clip_dur:.2f}",
                "-an",
                "-vf",
                f"fps={int(fps)},scale={int(width)}:-2",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "26",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_p),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not out_p.is_file():
            raise RuntimeError(f"ffmpeg dispute clip cut failed: {res.stderr.strip()[-300:]}")
        return out_p.read_bytes(), round(t0, 2), round(clip_dur, 2)
    finally:
        with contextlib.suppress(OSError):
            out_p.unlink(missing_ok=True)


def call_decision1_dispute_clip(
    client: Any,
    clip_mp4_bytes: bytes,
    dispute: dict[str, Any],
    *,
    t0: float,
    clip_dur: float,
    budget_guard: BudgetGuard | None = None,
) -> dict[str, Any]:
    """Calls `gemini-decision-1` (`v1beta`) on a single no-audio masked dispute clip."""
    if budget_guard is not None:
        budget_guard.check_can_spend(reserve_usd=0.002)

    b64 = base64.b64encode(clip_mp4_bytes).decode("ascii")
    has_prior = bool(dispute.get("has_prior_25s", False))
    questions = build_decision1_dispute_questions(has_prior_25s=has_prior)
    arm = str(dispute.get("ref_arm") or "right")
    ath = str(dispute.get("athlete") or "A")
    prior_note = f" {dispute['prior_desc']}" if dispute.get("prior_desc") else ""
    context_text = (
        f"Masked IBJJF BJJ match clip ({t0:.1f}s to {t0 + clip_dur:.1f}s; scoreboard areas are masked black). "
        f"Target athlete: Athlete {ath} (scored by foreground referee's anatomical {arm.upper()} arm). "
        f"Candidate under review: +{int(dispute['proposed_points'])} ({dispute.get('event_type', '')}) "
        f"near t={float(dispute['timestamp_sec']):.1f}s.{prior_note}\n"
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
                    "dispute_key": dispute["dispute_key"],
                    "match_id": dispute["match_id"],
                    "dispute_kind": dispute["dispute_kind"],
                    "timestamp_sec": dispute["timestamp_sec"],
                    "athlete": ath,
                    "proposed_points": dispute["proposed_points"],
                    "v5_matched_points": dispute.get("v5_matched_points"),
                    "has_prior_25s": has_prior,
                    "t0": t0,
                    "clip_dur": clip_dur,
                    "blocked": True,
                    "error": last_err[:200],
                    "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                    "input_tokens": 0,
                    "cost_usd": 0.0,
                    "p_ref_confirms_points": 0.5,
                    "clip_points_choice": str(dispute["proposed_points"]),
                    "clip_points_probs": {"0": 0.25, "2": 0.25, "3": 0.25, "4": 0.25},
                    "p_is_resignal_duplicate": 0.0,
                }
            if attempt + 1 >= 3 or not _is_transient_error(exc):
                raise
            time.sleep(1.0 * (attempt + 1))

    if res is None:
        raise RuntimeError(f"gemini-decision-1 failed for {dispute['dispute_key']}: {last_err}")

    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    usage = getattr(res, "usage", None)
    in_tok = int(getattr(usage, "total_input_tokens", 0) or 0)
    cost_usd = estimate_decision1_cost_usd(in_tok)

    if budget_guard is not None:
        with budget_guard._lock:
            budget_guard.spent_conservative_usd = round(budget_guard.spent_conservative_usd + cost_usd, 6)
            budget_guard.spent_pricing_table_usd = round(budget_guard.spent_pricing_table_usd + cost_usd, 6)
            budget_guard.total_input_tokens += in_tok
            budget_guard.call_count += 1

    ans = res.answers
    p_ref = float(ans["ref_confirms_points"].noul)
    cpc = ans["clip_points_choice"]
    probs = {str(k): round(float(v), 5) for k, v in dict(cpc.probabilities).items()}
    p_resig = float(ans["is_resignal_duplicate"].noul) if has_prior and "is_resignal_duplicate" in ans else 0.0

    return {
        "dispute_key": dispute["dispute_key"],
        "match_id": dispute["match_id"],
        "dispute_kind": dispute["dispute_kind"],
        "timestamp_sec": dispute["timestamp_sec"],
        "athlete": ath,
        "proposed_points": int(dispute["proposed_points"]),
        "v5_matched_points": dispute.get("v5_matched_points"),
        "has_prior_25s": has_prior,
        "t0": t0,
        "clip_dur": clip_dur,
        "blocked": False,
        "latency_ms": latency_ms,
        "input_tokens": in_tok,
        "cost_usd": cost_usd,
        "p_ref_confirms_points": round(p_ref, 5),
        "clip_points_choice": str(cpc.choice),
        "clip_points_probs": probs,
        "p_is_resignal_duplicate": round(p_resig, 5),
    }


@dataclass(frozen=True)
class Decision1VetoConfig:
    """Calibrated threshold config for applying gemini-decision-1 dispute verdicts.

    On high-activity CV bouts (`v5_tot > neon_only_max_v5_tot`), CV systematically
    under-counts rapid scoring chains so Neon's `neon_only` additions are preserved.
    On low/mid-activity CV bouts (`v5_tot <= neon_only_max_v5_tot`), `neon_only` events
    where `gemini-decision-1` independently reports low referee-signal probability
    (`p_ref_confirms_points < neon_only_min_ref_p` or `p0 >= neon_only_max_p0`) are vetoed.
    """

    neon_only_min_ref_p: float = 0.40
    neon_only_max_p0: float = 1.01
    neon_only_max_v5_tot: int = 6
    neon_only_max_neon_conf: float = 1.0
    v5_rescue_min_ref_p: float = 0.0
    v5_rescue_max_p0: float = 1.01
    resignal_veto_p: float = 1.01
    val_override_min_p: float = 1.01  # >1.0 disables agreed value overrides by default


def apply_decision1_dispute_veto(
    kept_events: list[dict[str, Any]],
    disputes: list[dict[str, Any]],
    decision1_by_key: dict[str, dict[str, Any]],
    config: Decision1VetoConfig | None = None,
    *,
    v5_total_pts: int | None = None,
) -> tuple[tuple[int, int], list[dict[str, Any]], dict[str, int]]:
    """Applies calibrated gemini-decision-1 verdicts to disputed events while preserving IBJJF legality."""
    cfg = config or Decision1VetoConfig()
    dispute_by_idx = {int(d["event_index"]): d for d in disputes}
    final_events: list[dict[str, Any]] = []
    stats = {
        "d1_vetoed_neon_only": 0,
        "d1_vetoed_v5_rescue": 0,
        "d1_vetoed_resignal": 0,
        "d1_val_overridden": 0,
        "d1_confirmed": 0,
    }

    for idx, ev in enumerate(kept_events):
        disp = dispute_by_idx.get(idx)
        if disp is None:
            final_events.append(dict(ev))
            continue
        verdict = decision1_by_key.get(str(disp["dispute_key"]))
        if verdict is None or bool(verdict.get("blocked", False)):
            final_events.append(dict(ev))
            continue

        dkind = str(disp["dispute_kind"])
        p_ref = float(verdict.get("p_ref_confirms_points", 0.5))
        probs = verdict.get("clip_points_probs") or {}
        p0 = float(probs.get("0", 0.0))
        p_resig = float(verdict.get("p_is_resignal_duplicate", 0.0))

        if dkind == "neon_only":
            in_v5_scope = v5_total_pts is None or int(v5_total_pts) <= int(cfg.neon_only_max_v5_tot)
            in_conf_scope = float(ev.get("confidence", 1.0)) <= float(cfg.neon_only_max_neon_conf)
            if in_v5_scope and disp.get("has_prior_25s") and p_resig >= cfg.resignal_veto_p:
                stats["d1_vetoed_resignal"] += 1
                continue
            if (
                in_v5_scope
                and in_conf_scope
                and (p_ref < cfg.neon_only_min_ref_p or p0 >= cfg.neon_only_max_p0)
            ):
                stats["d1_vetoed_neon_only"] += 1
                continue
            stats["d1_confirmed"] += 1
            final_events.append(dict(ev))
        elif dkind == "v5_rescue":
            if disp.get("has_prior_25s") and p_resig >= cfg.resignal_veto_p:
                stats["d1_vetoed_resignal"] += 1
                continue
            if p_ref < cfg.v5_rescue_min_ref_p or p0 >= cfg.v5_rescue_max_p0:
                stats["d1_vetoed_v5_rescue"] += 1
                continue
            stats["d1_confirmed"] += 1
            final_events.append(dict(ev))
        elif dkind == "agreed_val_disagree":
            ev_copy = dict(ev)
            choice_str = str(verdict.get("clip_points_choice") or "")
            v5_p = disp.get("v5_matched_points")
            if choice_str in ("2", "3", "4") and v5_p is not None:
                c_pts = int(choice_str)
                c_prob = float(probs.get(choice_str, 0.0))
                if c_pts == int(v5_p) and c_pts != int(ev["points"]) and c_prob >= cfg.val_override_min_p:
                    ev_copy["points"] = c_pts
                    ev_copy["d1_override"] = True
                    stats["d1_val_overridden"] += 1
                else:
                    stats["d1_confirmed"] += 1
            final_events.append(ev_copy)
        else:
            final_events.append(dict(ev))

    pts_a, pts_b = sum_event_points(final_events)
    if pts_a == 1 or pts_b == 1:  # pragma: no cover - structurally unreachable from {2,3,4}
        raise AssertionError(f"Illegal IBJJF score total encountered: ({pts_a}, {pts_b})")
    return (pts_a, pts_b), final_events, stats


# ---------------------------------------------------------------------------
# Tier-3 gemini-4-carbon Agentic Forensic VAR Escalation & 3-Way Consensus
# ---------------------------------------------------------------------------

CARBON_MODEL_ID = "gemini-4-carbon"

CARBON_TIER3_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "athlete_a_attire": {"type": "string"},
        "athlete_b_attire": {"type": "string"},
        "wristband_arm": {"type": "string", "enum": ["right", "left", "unknown"]},
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp_sec": {"type": "number"},
                    "athlete": {"type": "string", "enum": ["A", "B"]},
                    "ref_arm": {"type": "string", "enum": ["right", "left", "unclear"]},
                    "event_type": {
                        "type": "string",
                        "enum": [
                            "takedown",
                            "sweep",
                            "knee_on_belly",
                            "guard_pass",
                            "mount",
                            "back_control",
                            "penalty_points",
                        ],
                    },
                    "points": {"type": "integer", "enum": [2, 3, 4]},
                    "referee_confirmed": {"type": "boolean"},
                    "is_resignal_reminder": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "timestamp_sec",
                    "athlete",
                    "ref_arm",
                    "event_type",
                    "points",
                    "referee_confirmed",
                    "is_resignal_reminder",
                    "confidence",
                    "evidence",
                ],
            },
        },
        "points_a": {"type": "integer"},
        "points_b": {"type": "integer"},
        "advantages_a": {"type": "integer"},
        "advantages_b": {"type": "integer"},
        "penalties_a": {"type": "integer"},
        "penalties_b": {"type": "integer"},
        "winner": {"type": "string", "enum": ["A", "B", "draw"]},
        "method": {
            "type": "string",
            "enum": [
                "points",
                "submission",
                "advantages",
                "penalties",
                "dq",
                "decision",
                "unknown",
            ],
        },
        "audit_notes": {"type": "string"},
    },
    "required": [
        "athlete_a_attire",
        "athlete_b_attire",
        "wristband_arm",
        "events",
        "points_a",
        "points_b",
        "advantages_a",
        "advantages_b",
        "penalties_a",
        "penalties_b",
        "winner",
        "method",
        "audit_notes",
    ],
}


def compute_tier3_escalation_priority(
    cv_ev: CVMatchEvidence,
    neon_sanitized_events: list[dict[str, Any]],
    d1_pts: tuple[int, int],
    disputes: list[dict[str, Any]],
) -> tuple[float, list[str]]:
    """Computes a strictly causal pre-Tier-3 escalation priority score (zero ground-truth access).

    Targets blowout complexity (`max_pred >= 8`), large cross-model disagreement between v5 and
    Neon (`abs(v5_tot - neon_tot) >= 3` or `side_mae >= 1.5`), high dispute density (`>= 2` clips),
    and low referee visibility on active bouts (`ref_vis < 65%` or `< 85%` with side disagreement).
    """
    reasons: list[str] = []
    v5_a, v5_b = cv_ev.cv_pts_a, cv_ev.cv_pts_b
    v5_tot = v5_a + v5_b
    na, nb = sum_event_points(neon_sanitized_events)
    n_tot = na + nb
    d1_tot = int(d1_pts[0]) + int(d1_pts[1])

    max_pred = max(v5_tot, n_tot, d1_tot)
    tot_dis = abs(v5_tot - n_tot)
    side_dis = 0.5 * (abs(v5_a - na) + abs(v5_b - nb))
    n_unagreed = sum(1 for d in disputes if d.get("dispute_kind") in ("neon_only", "v5_rescue"))

    score = 0.0
    if max_pred >= 8:
        score += 6.0 + 0.5 * float(max_pred - 8)
        reasons.append(f"high_complexity(max_pred={max_pred})")
    if tot_dis >= 3:
        score += 4.0 + 0.7 * float(tot_dis - 3)
        reasons.append(f"total_disagreement(diff={tot_dis})")
    if side_dis >= 1.5:
        score += 2.2 * float(side_dis)
        reasons.append(f"side_disagreement(mae={side_dis:.1f})")
    if len(disputes) >= 2:
        score += 2.5
        reasons.append(f"disputes({len(disputes)})")
    elif len(disputes) == 1:
        score += 0.8
    if n_unagreed >= 2:
        score += 3.0
        reasons.append(f"unagreed_disputes({n_unagreed})")
    if cv_ev.ref_visible_pct < 65.0 and max_pred >= 2:
        score += 4.5
        reasons.append(f"low_ref_vis({cv_ev.ref_visible_pct:.0f}%)")
    elif cv_ev.ref_visible_pct < 85.0 and side_dis >= 1.5:
        score += 3.0
        reasons.append(f"mid_ref_vis_disagree({cv_ev.ref_visible_pct:.0f}%)")
    if (v5_a > v5_b and na < nb) or (v5_a < v5_b and na > nb):
        score += 5.0
        reasons.append("winner_flip")

    post_gap = abs(cv_ev.posterior_mean_right - v5_a) + abs(cv_ev.posterior_mean_left - v5_b)
    score += 0.20 * post_gap + 0.04 * float(min(cv_ev.n_episodes, 40))
    return round(score, 4), reasons


def build_tier3_carbon_forensic_prompt(
    cv_ev: CVMatchEvidence,
    neon_sanitized_events: list[dict[str, Any]],
    d1_verdicts: list[dict[str, Any]] | None = None,
) -> str:
    """Builds the forensic Tier-3 VAR prompt presenting v5 and Neon events as competing hypotheses."""
    cv_block = format_cv_anchor_prompt_block(cv_ev, max_candidates=28)
    na, nb = sum_event_points(neon_sanitized_events)
    neon_lines = [
        f"TIER-2 NEON MODE B HYPOTHESIS (total A={na}, B={nb}; verify independently against video):"
    ]
    if neon_sanitized_events:
        for e in neon_sanitized_events:
            neon_lines.append(
                f"  * t={float(e['timestamp_sec']):.1f}s ({format_mmss(float(e['timestamp_sec']))}): "
                f"Athlete {e['athlete']} (ref {e.get('ref_arm', 'unclear')} arm) +{int(e['points'])} "
                f"{e.get('event_type', '')} [ref_conf={bool(e.get('referee_confirmed'))}, "
                f"conf={float(e.get('confidence', 0.0)):.2f}] | {str(e.get('evidence', ''))[:100]}"
            )
    else:
        neon_lines.append("  * NONE (0 - 0)")

    d1_lines: list[str] = []
    if d1_verdicts:
        d1_lines.append("SYSTEM-1 DECISION-1 CLIP VERDICTS ON DISPUTED WINDOWS:")
        for v in d1_verdicts:
            p0 = float((v.get("clip_points_probs") or {}).get("0", 0.0))
            d1_lines.append(
                f"  * t={float(v.get('timestamp_sec', 0.0)):.1f}s Ath {v.get('athlete')} "
                f"({v.get('dispute_kind')}, +{v.get('proposed_points')}): "
                f"p_ref={float(v.get('p_ref_confirms_points', 0.0)):.2f}, p0={p0:.2f}, "
                f"choice={v.get('clip_points_choice')}, p_resig={float(v.get('p_is_resignal_duplicate', 0.0)):.2f}"
            )
    d1_block = ("\n" + "\n".join(d1_lines) + "\n") if d1_lines else ""

    return (
        "You are the Chief IBJJF Black-Belt Video Assistant Referee (VAR) performing a forensic Tier-3 "
        f"audit of a masked Brazilian Jiu-Jitsu match (duration {cv_ev.duration_sec:.1f}s, uniform: {cv_ev.uniform}).\n\n"
        "ATHLETE SIDE ANCHORING (MANDATORY INVARIANT):\n"
        "- Athlete A is ALWAYS scored by the foreground referee's ANATOMICAL RIGHT ARM (green/yellow wristband side).\n"
        "- Athlete B is ALWAYS scored by the foreground referee's ANATOMICAL LEFT ARM (bare wrist side).\n"
        "- Camera perspective check: referee facing camera => anatomical RIGHT is viewer's LEFT; "
        "back to camera => anatomical RIGHT is viewer's RIGHT.\n\n"
        "FOUR FORENSIC FAILURE MODES TO AUDIT WITH EXTREME PRECISION:\n"
        "1. RAPID BLOWOUT COMBO CHAINS (+2->+4, +3->+4, +4->+4 Mount-to-Back): On high-scoring matches "
        "(10 to 27 points), DO NOT stop counting early. Inspect the ENTIRE video from 0s to "
        f"{cv_ev.duration_sec:.0f}s. Count EVERY distinct 3.0-second stabilized scoring transition and EVERY "
        "ascending finger change (e.g. sweep +2 -> guard pass +3 -> mount +4 -> back control +4 -> mount +4). "
        "Whenever an athlete passes guard directly into full mount or back control, OR whenever the referee "
        "holds their arm raised overhead for more than 4 seconds, zoom frame-by-frame across the entire raise "
        "to verify whether fingers change mid-raise (e.g. 3 fingers for guard pass then 4 fingers for mount = +7).\n"
        "2. REFEREE RE-SIGNALING REMINDERS & BUZZER-BEATER CHECKS: Referees sometimes flash the same fingers "
        "a second time 2 to 15 seconds later toward the scoring table or adjust fingers during the same "
        "pass/knee-on-belly sequence without a new distinct positional transition. Count each actual scoring "
        "action ONCE (mark repeat echoes `is_resignal_reminder=true`). Also verify end-of-bout gestures: "
        "do NOT award points if time expires before full 3.0s stabilization and completed referee signal.\n"
        "3. EXHIBITION / SCORELESS ROUNDS / NON-SCORING GESTURES: Exclude horizontal open-palm advantages, "
        "closed-fist 1st/2nd penalties, Parou/reset gestures, background-mat referees, and end-of-match "
        "winner hand-raises. If a round has grappling without official point awards, mark `referee_confirmed=false`.\n"
        "4. FULL SCOREBOARD ACCOUNTING: Also record total `advantages_a`, `advantages_b`, `penalties_a`, "
        "`penalties_b`, `winner`, and `method`.\n\n"
        "COMPETING HYPOTHESES TO RECONCILE:\n"
        f"{cv_block}\n\n"
        + "\n".join(neon_lines)
        + "\n"
        + d1_block
        + "\nTASK:\n"
        "Use agentic video zoom/frame inspection to adjudicate every disagreement between v5 CV and Neon, "
        "catch ANY scoring chain that BOTH missed (especially in high-scoring blowouts), reject any false "
        "positives or re-signal duplicates, and return strict JSON matching the schema with chronological "
        "valid IBJJF point events ({2, 3, 4} ONLY) and exact summed `points_a` and `points_b`."
    )


def sanitize_carbon_events(
    parsed: dict[str, Any],
    duration_sec: float,
    *,
    dedup_same_pts_sec: float = 3.5,
) -> list[dict[str, Any]]:
    """Sanitizes Carbon Tier-3 events, excluding `is_resignal_reminder == True` echoes."""
    raw_events = parsed.get("events") if isinstance(parsed, dict) else []
    filtered_raw = [
        e for e in (raw_events or []) if isinstance(e, dict) and not bool(e.get("is_resignal_reminder", False))
    ]
    patched = dict(parsed) if isinstance(parsed, dict) else {}
    patched["events"] = filtered_raw
    return sanitize_neon_events(patched, duration_sec, dedup_same_pts_sec=dedup_same_pts_sec)


def fuse_three_way_cv_neon_carbon(
    cv_ev: CVMatchEvidence,
    neon_events: list[dict[str, Any]],
    carbon_parsed: dict[str, Any],
    trajectory: Any | None = None,
    *,
    mode: str = "carbon_override_stack",
    d1_fallback_pts: tuple[int, int] | None = None,
    arb_config: EventArbitrationConfig | None = None,
    match_window_sec: float = 7.5,
    carbon_only_min_conf: float = 0.70,
    blowout_threshold_pts: int = 12,
) -> tuple[tuple[int, int], list[dict[str, Any]], dict[str, int]]:
    """Combines v5 CV, Neon Mode B, and Tier-3 Carbon events under strict IBJJF legality (`S != 1`).

    Modes:
    - `carbon_override_stack`: Three-rule zero-tuning stack integration:
      (1) 3-way unanimity (`v5 == Neon == Carbon`) outputs the unanimous score directly;
      (2) active Carbon forensic override (`Carbon != Neon`) feeds Carbon's reminder-filtered
          events through Layer 2A (`arbitrate_v5_and_neon_events`) + `SoftIBJJFStateGraph`;
      (3) Carbon echo (`Carbon == Neon`) preserves the already-audited Layer 2A + Decision-1 stack.
    - `carbon_layer2a_stack`: Always feeds Carbon's reminder-filtered events through Layer 2A + State Graph.
    - `carbon_direct`: sanitized Carbon events + whole-match IBJJF state constraints.
    - `carbon_ref_only`: Carbon events with `referee_confirmed == True` + state constraints.
    - `three_way_consensus`: Timestamp-aligned 3-way event vote across {v5, Neon, Carbon}.
    - `carbon_blowout_else_consensus`: uses `carbon_direct` when `max(v5, neon, carbon) >= blowout_threshold_pts`
      and `three_way_consensus` otherwise.
    """
    c_evs = sanitize_carbon_events(carbon_parsed, cv_ev.duration_sec)
    c_pts = sum_event_points(c_evs)
    n_pts = sum_event_points(neon_events)
    v5_pts = (cv_ev.cv_pts_a, cv_ev.cv_pts_b)
    cfg = arb_config or EventArbitrationConfig()

    def _patched_carbon() -> dict[str, Any]:
        raw_evs = carbon_parsed.get("events") if isinstance(carbon_parsed, dict) else []
        patched = dict(carbon_parsed) if isinstance(carbon_parsed, dict) else {}
        patched["events"] = [
            e
            for e in (raw_evs or [])
            if isinstance(e, dict) and not bool(e.get("is_resignal_reminder", False))
        ]
        return patched

    if mode == "carbon_override_stack":
        if v5_pts == n_pts == c_pts:
            return c_pts, c_evs, {"three_way_unanimous": 1}
        if c_pts != n_pts:
            _, k0, st_a = arbitrate_v5_and_neon_events(cv_ev, _patched_carbon(), config=cfg)
            (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(k0, cv_ev, trajectory)
            return (pa, pb), clean, {"carbon_active_override": 1, **st_a, **sup}
        if d1_fallback_pts is not None:
            return (int(d1_fallback_pts[0]), int(d1_fallback_pts[1])), [], {"carbon_echo_keep_d1": 1}
        _, k0, st_a = arbitrate_v5_and_neon_events(cv_ev, _patched_carbon(), config=cfg)
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(k0, cv_ev, trajectory)
        return (pa, pb), clean, {"carbon_layer2a_fallback": 1, **st_a, **sup}

    if mode == "carbon_layer2a_stack":
        _, k0, st_a = arbitrate_v5_and_neon_events(cv_ev, _patched_carbon(), config=cfg)
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(k0, cv_ev, trajectory)
        return (pa, pb), clean, {"carbon_layer2a_stack": 1, **st_a, **sup}

    if mode == "carbon_direct":
        tagged = [{**e, "arb_source": "carbon_direct"} for e in c_evs]
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(tagged, cv_ev, trajectory)
        return (pa, pb), clean, {"carbon_events": len(clean), **sup}

    if mode == "carbon_ref_only":
        tagged = [{**e, "arb_source": "carbon_direct"} for e in c_evs if bool(e.get("referee_confirmed"))]
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(tagged, cv_ev, trajectory)
        return (pa, pb), clean, {"carbon_events": len(clean), **sup}

    c_tot = sum(int(e["points"]) for e in c_evs)
    v5_tot = cv_ev.cv_pts_a + cv_ev.cv_pts_b
    n_tot = sum(int(e["points"]) for e in neon_events)
    if mode == "carbon_blowout_else_consensus" and max(c_tot, v5_tot, n_tot) >= blowout_threshold_pts:
        return fuse_three_way_cv_neon_carbon(
            cv_ev, neon_events, carbon_parsed, trajectory, mode="carbon_direct"
        )

    # 3-way timestamp-aligned consensus across {v5, Neon, Carbon}
    v5_tr = [
        tr for tr in cv_ev.v4_transitions if int(tr.get("pts", 0) or 0) in VALID_POINT_VALUES
    ]
    used_v5: set[int] = set()
    used_n: set[int] = set()
    kept: list[dict[str, Any]] = []
    stats = {"majority_3way": 0, "majority_2way": 0, "carbon_only_kept": 0, "carbon_only_dropped": 0}

    for ce in c_evs:
        ts = float(ce["timestamp_sec"])
        ath = str(ce["athlete"])
        arm = "right" if ath == "A" else "left"
        c_pts = int(ce["points"])

        # Match nearest unused v5 event
        bi_v5: int | None = None
        bd_v5 = 1e9
        for i, tr in enumerate(v5_tr):
            if i in used_v5 or str(tr.get("arm") or "").lower() != arm:
                continue
            dt = abs(float(tr.get("t_sec") or 0.0) - ts)
            if dt <= match_window_sec and dt < bd_v5:
                bd_v5 = dt
                bi_v5 = i

        # Match nearest unused Neon event
        bi_n: int | None = None
        bd_n = 1e9
        for j, ne in enumerate(neon_events):
            if j in used_n or str(ne["athlete"]) != ath:
                continue
            dt = abs(float(ne["timestamp_sec"]) - ts)
            if dt <= match_window_sec and dt < bd_n:
                bd_n = dt
                bi_n = j

        votes = 1 + int(bi_v5 is not None) + int(bi_n is not None)
        if votes >= 2:
            val_votes = [c_pts]
            if bi_v5 is not None:
                used_v5.add(bi_v5)
                val_votes.append(int(v5_tr[bi_v5]["pts"]))
            if bi_n is not None:
                used_n.add(bi_n)
                val_votes.append(int(neon_events[bi_n]["points"]))
            # Majority vote on point value; Carbon breaks ties
            chosen_pts = c_pts
            for candidate_p in (2, 3, 4):
                if val_votes.count(candidate_p) >= 2:
                    chosen_pts = candidate_p
                    break
            kept.append({**ce, "points": chosen_pts, "arb_source": "agreed"})
            if votes == 3:
                stats["majority_3way"] += 1
            else:
                stats["majority_2way"] += 1
        elif bool(ce.get("referee_confirmed")) and float(ce.get("confidence", 0.0)) >= carbon_only_min_conf:
            kept.append({**ce, "arb_source": "carbon_only"})
            stats["carbon_only_kept"] += 1
        else:
            stats["carbon_only_dropped"] += 1

    # Also keep any remaining v5 + Neon 2/3 majority events that Carbon missed
    for j, ne in enumerate(neon_events):
        if j in used_n:
            continue
        ts = float(ne["timestamp_sec"])
        ath = str(ne["athlete"])
        arm = "right" if ath == "A" else "left"
        bi_v5 = None
        bd_v5 = 1e9
        for i, tr in enumerate(v5_tr):
            if i in used_v5 or str(tr.get("arm") or "").lower() != arm:
                continue
            dt = abs(float(tr.get("t_sec") or 0.0) - ts)
            if dt <= match_window_sec and dt < bd_v5:
                bd_v5 = dt
                bi_v5 = i
        if bi_v5 is not None:
            used_v5.add(bi_v5)
            used_n.add(j)
            kept.append({**ne, "arb_source": "agreed"})
            stats["majority_2way"] += 1

    (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(kept, cv_ev, trajectory)
    return (pa, pb), clean, {**stats, **sup}


def run_single_match_tier3_carbon(
    record: dict[str, Any],
    cv_ev: CVMatchEvidence,
    neon_sanitized_events: list[dict[str, Any]],
    d1_verdicts: list[dict[str, Any]],
    *,
    cache_dir: Path,
    client: Any,
    model: str = CARBON_MODEL_ID,
    thinking_level: str = "medium",
    service_tier: str = "standard",
    budget_guard: BudgetGuard | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Runs Tier-3 gemini-4-carbon agentic forensic audit on one masked match with atomic caching."""
    safe_uri = assert_masked_calibration_record(record)
    match_id = str(record["match_id"])
    cache_path = cache_dir / f"{match_id}.json"

    if cache_path.is_file() and not force_refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached["from_cache"] = True
        return cached

    if budget_guard is not None:
        budget_guard.check_can_spend(reserve_usd=0.20)

    with tempfile.TemporaryDirectory(prefix=f"rm_t3_{match_id[:14]}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        raw_dl_path = tmp_dir / "masked_src.mp4"
        upload_path = tmp_dir / "upload_masked_noaudio.mp4"
        up_name = ""
        try:
            download_masked_gcs_video(safe_uri, raw_dl_path)
            prepare_mode_b_video(raw_dl_path, upload_path, max_mb=38.0, target_height=720, target_fps=15)
            with contextlib.suppress(OSError):
                raw_dl_path.unlink()

            prompt = build_tier3_carbon_forensic_prompt(cv_ev, neon_sanitized_events, d1_verdicts)

            t0 = time.perf_counter()
            uploaded = _upload_wait_active(client, upload_path)
            up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
            up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

            gen_cfg: dict[str, Any] = {"temperature": 0.1}
            if thinking_level:
                gen_cfg["thinking_level"] = thinking_level

            kwargs: dict[str, Any] = {
                "model": model,
                "input": [
                    {
                        "type": "video",
                        "uri": up_uri,
                        "mime_type": "video/mp4",
                        "processing": "agentic",
                    },
                    {"type": "text", "text": prompt},
                ],
                "generation_config": gen_cfg,
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": CARBON_TIER3_RESPONSE_SCHEMA,
                },
                "background": True,
            }
            req_tier = (service_tier or "standard").strip().lower()
            actual_tier = req_tier if req_tier in ("flex", "priority") else "standard"
            if actual_tier in ("flex", "priority"):
                kwargs["service_tier"] = actual_tier

            try:
                interaction = _call_with_retries(lambda: client.interactions.create(**kwargs))
            except Exception as exc:
                if actual_tier == "flex" and _is_transient_error(exc):
                    logger.warning("Carbon flex tier unavailable (%s); falling back to standard.", exc)
                    std_kwargs = {k: v for k, v in kwargs.items() if k != "service_tier"}
                    actual_tier = "standard"
                    interaction = _call_with_retries(lambda: client.interactions.create(**std_kwargs))
                else:
                    raise

            status = str(_interaction_field(interaction, "status") or "").strip().lower()
            iid = str(_interaction_field(interaction, "id") or "").strip()
            deadline = time.monotonic() + 900.0
            while status and status != "completed" and iid:
                if status in _TERMINAL_POLL_STATUSES:
                    raise RuntimeError(f"Carbon interaction {iid} terminated with status={status}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Carbon interaction {iid} timed out (last status={status})")
                time.sleep(3.5)
                interaction = _call_with_retries(lambda _id=iid: client.interactions.get(id=_id))
                status = str(_interaction_field(interaction, "status") or "").strip().lower()

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            raw_text = extract_interaction_text(interaction)
            parsed = parse_json_lenient(raw_text)
            in_tok, out_tok, th_tok = extract_interaction_usage(interaction)

            if budget_guard is not None:
                costs = budget_guard.record_usage(model, in_tok, out_tok, th_tok, service_tier=actual_tier)
            else:
                pr = get_model_pricing(model)
                mult = 0.5 if actual_tier in ("flex", "deferred") else 1.0
                costs = {
                    "estimated_cost_usd": estimate_gemini_cost_usd(model, in_tok, out_tok, actual_tier),
                    "pricing_table_cost_usd": round(
                        mult
                        * (
                            (in_tok / 1_000_000.0) * pr.input_usd_per_1m_tokens
                            + (out_tok / 1_000_000.0) * pr.output_usd_per_1m_tokens
                        ),
                        6,
                    ),
                }

            sanitized = sanitize_carbon_events(parsed, cv_ev.duration_sec)
            result = {
                "match_id": match_id,
                "mode": "tier3_carbon",
                "gcs_masked_uri": safe_uri,
                "model": model,
                "thinking_level": thinking_level,
                "service_tier": actual_tier,
                "latency_ms": latency_ms,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "thought_tokens": th_tok,
                "estimated_cost_usd": costs["estimated_cost_usd"],
                "pricing_table_cost_usd": costs["pricing_table_cost_usd"],
                "raw_parsed": parsed,
                "sanitized_events": sanitized,
                "from_cache": False,
            }
            _atomic_write_json(cache_path, result)
            return result
        finally:
            if up_name:
                with contextlib.suppress(Exception):
                    client.files.delete(name=up_name)
            for p in (raw_dl_path, upload_path):
                with contextlib.suppress(OSError):
                    if p.exists():
                        p.unlink()


def convolve_ibjjf_bernoulli_l1_median(items: list[tuple[int, float]]) -> int:
    """Computes the exact Bayes-optimal L1 median over IBJJF-legal scores (`S != 1`).

    Each item is `(pts, keep_prob)` with `pts in {2, 3, 4}`. Convolving independent
    Bernoulli events gives the exact discrete posterior PMF with `P(S = 1) = 0`.
    """
    valid_items = [(int(p), float(np.clip(pr, 0.0, 1.0))) for p, pr in items if int(p) in VALID_POINT_VALUES]
    if not valid_items:
        return 0
    max_s = sum(p for p, _ in valid_items)
    pmf = np.zeros(max_s + 1, dtype=np.float64)
    pmf[0] = 1.0
    for pts, pr in valid_items:
        nxt = pmf * (1.0 - pr)
        nxt[pts:] += pmf[:-pts] * pr
        pmf = nxt
    pmf[1] = 0.0
    total_mass = float(pmf.sum())
    if total_mass > 0.0:
        pmf /= total_mass

    vals = np.arange(len(pmf), dtype=np.float64)
    best_s = 0
    best_loss = 1e18
    for s in range(len(pmf)):
        if s == 1:
            continue
        loss = float(np.sum(pmf * np.abs(vals - s)))
        if loss < best_loss - 1e-12:
            best_loss = loss
            best_s = s
    return best_s


def fuse_v5_and_neon_l1_marginal(
    cv_ev: CVMatchEvidence,
    raw_neon_parsed: dict[str, Any],
    *,
    match_window_sec: float = 7.0,
    fx_veto_p_pts: float = 0.05,
    p_neon_low_fx: float = 0.15,
    p_neon_hi_fx: float = 0.72,
    p_neon_no_fx: float = 0.68,
    p_v5_hi: float = 0.75,
    p_v5_lo: float = 0.30,
    v5_hi_conf: float = 0.97,
) -> tuple[tuple[int, int], dict[str, Any]]:
    """Layer 2 probabilistic marginal fuser using Bernoulli event convolution + IBJJF L1 median."""
    san = sanitize_neon_events(raw_neon_parsed, cv_ev.duration_sec, dedup_same_pts_sec=3.5)
    v5_tr = [
        tr for tr in cv_ev.v4_transitions if int(tr.get("pts", 0) or 0) in VALID_POINT_VALUES
    ]
    used_v5: set[int] = set()
    side_items: dict[str, list[tuple[int, float]]] = {"A": [], "B": []}

    for ne in san:
        ts = float(ne["timestamp_sec"])
        ath = str(ne["athlete"])
        arm = "right" if ath == "A" else "left"
        n_pts = int(ne["points"])
        n_conf = float(ne["confidence"])
        n_ref = bool(ne["referee_confirmed"])

        best_i: int | None = None
        best_dt = 1e9
        for i, tr in enumerate(v5_tr):
            if i in used_v5 or str(tr.get("arm") or "").lower() != arm:
                continue
            dt = abs(float(tr.get("t_sec") or 0.0) - ts)
            if dt <= match_window_sec and dt < best_dt:
                best_dt = dt
                best_i = i

        if best_i is not None:
            used_v5.add(best_i)
            tr = v5_tr[best_i]
            cv_p = int(tr.get("pts") or n_pts)
            tr_t = float(tr.get("t_sec") or ts)
            chosen = n_pts
            if cv_p != n_pts:
                near_tr = [
                    c
                    for c in cv_ev.candidate_raises
                    if c.arm == arm and (c.t_start - 3.0) <= tr_t <= (c.t_end + 3.0)
                ]
                if near_tr:
                    br = max(near_tr, key=lambda c: c.p_points_max)
                    p_map = {2: br.p_2, 3: br.p_3, 4: br.p_4}
                    if p_map[cv_p] >= 0.78 and float(tr.get("confidence") or 0.0) >= 0.96 and n_conf <= 0.96:
                        chosen = cv_p
            side_items[ath].append((chosen, 0.98))
        else:
            near_ne = [
                c
                for c in cv_ev.candidate_raises
                if c.arm == arm and (c.t_start - 5.0) <= ts <= (c.t_end + 5.0)
            ]
            if near_ne and cv_ev.ref_visible_pct >= 85.0 and (not any(c.v4_accepted for c in near_ne)):
                pr = p_neon_low_fx if max(c.p_points_max for c in near_ne) < fx_veto_p_pts else p_neon_hi_fx
            elif near_ne:
                pr = p_neon_hi_fx
            else:
                pr = p_neon_no_fx
            if not n_ref:
                pr *= 0.72
            side_items[ath].append((n_pts, pr))

    for i, tr in enumerate(v5_tr):
        if i in used_v5:
            continue
        cv_c = float(tr.get("confidence") or 0.0)
        arm = str(tr.get("arm") or "right").lower()
        ath = "A" if arm == "right" else "B"
        ts = float(tr.get("t_sec") or 0.0)
        near_r = [
            c
            for c in cv_ev.candidate_raises
            if c.arm == arm and (c.t_start - 3.5) <= ts <= (c.t_end + 3.5)
        ]
        max_p = max((c.p_points_max for c in near_r), default=0.0)
        if cv_c >= v5_hi_conf and max_p >= 0.80:
            pr = p_v5_hi
        elif cv_c >= 0.90 and max_p >= 0.70:
            pr = p_v5_lo
        else:
            pr = 0.10
        side_items[ath].append((int(tr.get("pts") or 2), pr))

    pa = convolve_ibjjf_bernoulli_l1_median(side_items["A"])
    pb = convolve_ibjjf_bernoulli_l1_median(side_items["B"])
    return (pa, pb), {"items_a": side_items["A"], "items_b": side_items["B"]}


def evaluate_oof_router_pareto(
    records: list[dict[str, Any]],
    cv_rows_by_id: dict[str, dict[str, Any]],
    l2_rows_by_id: dict[str, dict[str, Any]],
    priority_scores: np.ndarray,
    group_key: str,
    escalation_fracs: tuple[float, ...] = (0.0, 0.25, 0.30, 0.50, 0.65, 0.75, 0.85, 1.0),
) -> list[dict[str, Any]]:
    """Evaluates a Layer 1 + Layer 2 router strictly out-of-fold by `group_key` (`video_id` or `hud_template`).

    For every target escalation fraction, the threshold is fit strictly on the training folds
    (`group != held_out_group`) and applied untouched to the held-out fold.
    """
    n = len(records)
    if n == 0:
        return []
    groups = sorted({str(r[group_key]) for r in records})
    curve: list[dict[str, Any]] = []
    for frac in escalation_fracs:
        blended: list[dict[str, Any]] = []
        escalated_n = 0
        for g in groups:
            tr_idx = [i for i, r in enumerate(records) if str(r[group_key]) != g]
            te_idx = [i for i, r in enumerate(records) if str(r[group_key]) == g]
            if frac <= 0.0:
                thr = float("inf")
            elif frac >= 1.0:
                thr = float("-inf")
            else:
                thr = float(np.quantile(priority_scores[tr_idx], 1.0 - frac))
            for i in te_idx:
                mid = str(records[i]["match_id"])
                if float(priority_scores[i]) >= thr and mid in l2_rows_by_id:
                    escalated_n += 1
                    blended.append(l2_rows_by_id[mid])
                else:
                    blended.append(cv_rows_by_id[mid])
        agg = aggregate_metrics(blended)
        curve.append(
            {
                "target_escalation_pct": round(100.0 * frac, 1),
                "actual_escalated": escalated_n,
                "actual_escalation_pct": round(100.0 * escalated_n / n, 1),
                **agg,
            }
        )
    return curve


# =============================================================================
# Multi-Chunk 2 fps High-Resolution VAR (`chunked_var`) for Blowout Matches
# =============================================================================

CHUNKED_VAR_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "chunk_start_sec": {"type": "number"},
        "chunk_end_sec": {"type": "number"},
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "local_timestamp_sec": {"type": "number"},
                    "timestamp_sec": {"type": "number"},
                    "athlete": {"type": "string", "enum": ["A", "B"]},
                    "ref_arm": {"type": "string", "enum": ["right", "left", "unclear"]},
                    "event_type": {
                        "type": "string",
                        "enum": [
                            "takedown",
                            "sweep",
                            "knee_on_belly",
                            "guard_pass",
                            "mount",
                            "back_control",
                            "back_mount",
                        ],
                    },
                    "points": {"type": "integer", "enum": [2, 3, 4]},
                    "referee_confirmed": {"type": "boolean"},
                    "is_resignal_reminder": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "local_timestamp_sec",
                    "timestamp_sec",
                    "athlete",
                    "ref_arm",
                    "event_type",
                    "points",
                    "referee_confirmed",
                    "is_resignal_reminder",
                    "confidence",
                    "evidence",
                ],
            },
        },
        "chunk_notes": {"type": "string"},
    },
    "required": ["chunk_start_sec", "chunk_end_sec", "events", "chunk_notes"],
}


def compute_chunked_var_priority(
    cv_ev: CVMatchEvidence,
    neon_sanitized_events: list[dict[str, Any]],
    d1_pts: tuple[int, int],
    t3_pts: tuple[int, int] | None = None,
) -> tuple[float, list[str]]:
    """Strictly causal pre-chunked blowout priority score (zero ground-truth access).

    Targets suspected high-scoring blowout bouts where whole-match low-fps compression
    under-counts rapid scoring chains: high predicted total (`max_pred >= 10/12/14`),
    high scoring density (`pts/min`), dense CV raise activity (`n_episodes`), strong
    cross-model disagreement, and low referee visibility on active bouts.
    """
    reasons: list[str] = []
    v5_a, v5_b = cv_ev.cv_pts_a, cv_ev.cv_pts_b
    v5_tot = v5_a + v5_b
    na, nb = sum_event_points(neon_sanitized_events)
    n_tot = na + nb
    d1_tot = int(d1_pts[0]) + int(d1_pts[1])
    t3_tot = (int(t3_pts[0]) + int(t3_pts[1])) if t3_pts is not None else d1_tot

    max_pred = max(v5_tot, n_tot, d1_tot, t3_tot)
    dur_min = max(float(cv_ev.duration_sec) / 60.0, 1.0)
    pts_per_min = float(max_pred) / dur_min
    tot_dis = abs(v5_tot - n_tot)

    score = 0.0
    if max_pred >= 14:
        score += 18.0 + 1.1 * float(max_pred - 14)
        reasons.append(f"blowout_tier(max_pred={max_pred})")
    elif max_pred >= 12:
        score += 13.5 + 1.0 * float(max_pred - 12)
        reasons.append(f"high_score(max_pred={max_pred})")
    elif max_pred >= 10:
        score += 8.5 + 0.8 * float(max_pred - 10)
        reasons.append(f"elevated_score(max_pred={max_pred})")
    elif max_pred >= 7:
        score += 3.0 + 0.5 * float(max_pred - 7)
        reasons.append(f"active_score(max_pred={max_pred})")

    if pts_per_min >= 2.2 and max_pred >= 8:
        score += 2.5 * min(pts_per_min - 2.0, 4.0)
        reasons.append(f"rapid_pace({pts_per_min:.1f}ppm)")

    if cv_ev.n_episodes >= 28 and max_pred >= 6:
        score += 4.5 + 0.10 * float(min(cv_ev.n_episodes - 28, 40))
        reasons.append(f"dense_raises(ep={cv_ev.n_episodes})")

    if tot_dis >= 4 and max_pred >= 8:
        score += 3.0 + 0.4 * float(tot_dis - 4)
        reasons.append(f"disagreement(diff={tot_dis})")

    if (v5_a > v5_b and na < nb) or (v5_a < v5_b and na > nb):
        score += 4.5
        reasons.append("winner_flip")

    if cv_ev.ref_visible_pct < 65.0 and max_pred >= 6:
        score += 4.0
        reasons.append(f"low_ref_vis({cv_ev.ref_visible_pct:.0f}%)")

    score += 0.15 * float(cv_ev.posterior_mean_right + cv_ev.posterior_mean_left)
    return round(score, 4), reasons


def compute_tier4_causal_risk_score(
    cv_ev: CVMatchEvidence,
    precall_features: PreCallCVFeatures,
    neon_sanitized_events: list[dict[str, Any]],
    t3_pts: tuple[int, int],
    trajectory: Any | None = None,
) -> tuple[float, list[str]]:
    """Unified zero-leakage Causal Tier-4 Risk Score for 2fps Chunked VAR routing.

    Combines observable pre-Tier-4 signals targeting BOTH major remaining error buckets
    (15+ point blowouts AND off-camera/occluded referees on active bouts):
    predicted score complexity, cross-model side disagreement, winner flip, unmatched
    active grappling windows, referee occlusion duration, low referee visibility, ground
    grappling density, rapid scoring pace, CV raise episode density, Pillar 4 positional
    transitions, and bout duration. Never reads ground truth.
    """
    reasons: list[str] = []
    v5_a, v5_b = cv_ev.cv_pts_a, cv_ev.cv_pts_b
    na, nb = sum_event_points(neon_sanitized_events)
    t3_a, t3_b = int(t3_pts[0]), int(t3_pts[1])
    max_pred = max(v5_a + v5_b, na + nb, t3_a + t3_b)
    side_dis = 0.5 * (abs(v5_a - na) + abs(v5_b - nb))
    winner_flip = int((v5_a > v5_b and na < nb) or (v5_a < v5_b and na > nb))

    p4_trans = 0
    if trajectory is not None and hasattr(trajectory, "position") and trajectory.position is not None:
        pos = np.asarray(trajectory.position)[::6]
        if len(pos) > 1:
            st = np.argmax(pos, axis=1) if pos.ndim == 2 else pos
            p4_trans = int(np.sum(st[1:] != st[:-1]))

    dur_min = max(float(cv_ev.duration_sec) / 60.0, 1.0)
    ppm = float(max_pred) / dur_min

    risk = (
        1.25 * float(max_pred)
        + 3.20 * float(side_dis)
        + 5.50 * float(winner_flip)
        + 1.35 * float(min(precall_features.n_unmatched_active_windows, 8.0))
        + 0.08 * float(min(precall_features.longest_ref_occlusion_sec, 120.0))
        + (4.5 if (cv_ev.ref_visible_pct < 75.0 and max_pred >= 4) else 0.0)
        + 4.00 * float(precall_features.ground_grappling_frac if max_pred >= 4 else 0.0)
        + (2.5 * min(ppm - 2.0, 4.0) if (ppm >= 2.0 and max_pred >= 6) else 0.0)
        + (0.20 * float(min(cv_ev.n_episodes - 15, 45)) if (cv_ev.n_episodes >= 15 and max_pred >= 4) else 0.0)
        + 0.15 * float(min(p4_trans, 40))
        + 0.01 * float(min(float(cv_ev.duration_sec), 600.0))
    )

    if max_pred >= 12:
        reasons.append(f"blowout_risk(max={max_pred})")
    if side_dis >= 1.5:
        reasons.append(f"side_disagree({side_dis:.1f})")
    if winner_flip:
        reasons.append("winner_flip")
    if cv_ev.ref_visible_pct < 75.0 and max_pred >= 4:
        reasons.append(f"low_ref_vis({cv_ev.ref_visible_pct:.0f}%)")
    if precall_features.longest_ref_occlusion_sec >= 30.0:
        reasons.append(f"ref_occ({precall_features.longest_ref_occlusion_sec:.0f}s)")
    if precall_features.n_unmatched_active_windows >= 3.0:
        reasons.append(f"unmatched_act({int(precall_features.n_unmatched_active_windows)})")
    if p4_trans >= 12:
        reasons.append(f"p4_trans({p4_trans})")
    return round(risk, 4), reasons


def build_overlapping_chunk_schedule(
    duration_sec: float,
    *,
    chunk_sec: float = 60.0,
    stride_sec: float = 50.0,
    min_tail_sec: float = 12.0,
) -> list[tuple[float, float]]:
    """Builds deterministic overlapping `[t0, t1]` windows covering `[0, duration_sec]`.

    Default `chunk_sec=60.0`, `stride_sec=50.0` produces 10-second overlap seams so no
    3-second stabilization or referee arm raise is sliced cleanly in half across chunks.
    """
    dur = max(1.0, float(duration_sec))
    if dur <= chunk_sec + min_tail_sec:
        return [(0.0, round(dur, 2))]

    windows: list[tuple[float, float]] = []
    t0 = 0.0
    while t0 < dur:
        t1 = min(dur, t0 + chunk_sec)
        rem = dur - t1
        if 0.0 < rem <= min_tail_sec:
            windows.append((round(t0, 2), round(dur, 2)))
            break
        windows.append((round(t0, 2), round(t1, 2)))
        if t1 >= dur - 1e-6:
            break
        t0 += stride_sec
        if dur - t0 < chunk_sec and dur - t0 > min_tail_sec:
            # Anchor final chunk cleanly to end of bout with >=10s overlap
            final_t0 = max(0.0, dur - chunk_sec)
            if windows and final_t0 <= windows[-1][0] + 1.0:
                break
            windows.append((round(final_t0, 2), round(dur, 2)))
            break
    return windows


def extract_chunk_video_2fps(
    src_mp4: Path,
    dest_mp4: Path,
    t0: float,
    t1: float,
    *,
    fps: int = 2,
    max_height: int = 720,
) -> Path:
    """Slices `[t0, t1]` from a masked MP4 at fixed `fps` (default 2 fps), `<=720p`, audio stripped (`-an`)."""
    dur = max(1.0, float(t1) - float(t0))
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, float(t0)):.2f}",
        "-i",
        str(src_mp4),
        "-t",
        f"{dur:.2f}",
        "-an",
        "-vf",
        f"fps={int(fps)},scale=-2:min({int(max_height)}\\,ih)",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "24",
        "-movflags",
        "+faststart",
        str(dest_mp4),
    ]
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if res.returncode != 0 or not dest_mp4.is_file() or dest_mp4.stat().st_size == 0:
        raise RuntimeError(
            f"ffmpeg chunk extraction failed [{t0:.1f},{t1:.1f}]: {res.stderr.strip()}"
        )
    return dest_mp4


def extract_identity_header_from_cache(mode_b_cached: dict[str, Any] | None) -> dict[str, str]:
    """Extracts Athlete A/B attire and referee wristband arm from cached Mode B output."""
    parsed = (mode_b_cached or {}).get("raw_parsed") or {}
    return {
        "athlete_a_attire": str(parsed.get("athlete_a_attire") or "Athlete A (referee right arm / wristband side)").strip(),
        "athlete_b_attire": str(parsed.get("athlete_b_attire") or "Athlete B (referee left arm / bare wrist side)").strip(),
        "wristband_arm": str(parsed.get("wristband_arm") or "right").strip().lower(),
    }


def build_chunked_var_prompt(
    cv_ev: CVMatchEvidence,
    chunk_t0: float,
    chunk_t1: float,
    chunk_idx: int,
    n_chunks: int,
    identity_header: dict[str, str],
) -> str:
    """Builds an identity-locked 60s 2fps zoomed VAR prompt with local and global timestamps."""
    chunk_dur = max(1.0, chunk_t1 - chunk_t0)
    a_attire = identity_header.get("athlete_a_attire") or "Athlete A"
    b_attire = identity_header.get("athlete_b_attire") or "Athlete B"
    wb_arm = identity_header.get("wristband_arm") or "right"

    # Inject only CV cues overlapping this chunk window (+/- 3s)
    cv_lines: list[str] = []
    for tr in cv_ev.v4_transitions:
        pts = int(tr.get("pts", 0) or 0)
        ts = float(tr.get("t_sec", 0.0) or 0.0)
        if pts in VALID_POINT_VALUES and (chunk_t0 - 3.0) <= ts <= (chunk_t1 + 3.0):
            loc = max(0.0, min(chunk_dur, ts - chunk_t0))
            arm = str(tr.get("arm") or "right").lower()
            ath = "A" if arm == "right" else "B"
            cv_lines.append(
                f"  * local {loc:4.1f}s -> global {ts:5.1f}s ({format_mmss(ts)}): "
                f"v5 detected Ath {ath} ({arm} arm) +{pts} (conf={float(tr.get('confidence', 0.0)):.2f})"
            )
    for cl in cv_ev.candidate_raises:
        if cl.p_points_max < 0.35:
            continue
        if cl.t_end >= (chunk_t0 - 3.0) and cl.t_start <= (chunk_t1 + 3.0):
            t_mid = 0.5 * (cl.t_start + cl.t_end)
            loc = max(0.0, min(chunk_dur, t_mid - chunk_t0))
            ath = "A" if cl.arm == "right" else "B"
            cv_lines.append(
                f"  * local {loc:4.1f}s -> global {t_mid:5.1f}s ({format_mmss(t_mid)}): "
                f"fx2 raise Ath {ath} ({cl.arm} arm, {cl.t_end - cl.t_start:.1f}s) "
                f"[p2={cl.p_2:.2f}, p3={cl.p_3:.2f}, p4={cl.p_4:.2f}]"
            )
    cv_block = "\n".join(cv_lines[:18]) if cv_lines else "  * (no high-prob CV raise cues in this window; still inspect visually!)"

    return (
        f"You are an IBJJF Black-Belt Video Assistant Referee (VAR) inspecting CHUNK {chunk_idx + 1}/{n_chunks} "
        f"of a masked {cv_ev.uniform} match (full duration {cv_ev.duration_sec:.1f}s).\n"
        f"THIS VIDEO CLIP IS A 2-FPS ZOOMED SEGMENT COVERING GLOBAL MATCH TIME "
        f"{chunk_t0:.1f}s ({format_mmss(chunk_t0)}) TO {chunk_t1:.1f}s ({format_mmss(chunk_t1)}) "
        f"(clip duration {chunk_dur:.1f}s; local t=0.0s corresponds to global t={chunk_t0:.1f}s).\n\n"
        "LOCKED ATHLETE IDENTITY (MANDATORY ACROSS ALL CHUNKS - NEVER SWAP A AND B):\n"
        f"- Athlete A: {a_attire}\n"
        f"- Athlete B: {b_attire}\n"
        f"- Referee scoring arm mapping: Athlete A = referee's ANATOMICAL RIGHT ARM (wristband arm: {wb_arm}); "
        "Athlete B = referee's ANATOMICAL LEFT ARM (bare wrist).\n\n"
        "FORENSIC BLOWOUT-CHAIN INSTRUCTIONS:\n"
        "1. Count EVERY distinct IBJJF scoring move (+2 takedown/sweep/knee_on_belly, +3 guard_pass, "
        "+4 mount/back_control/back_mount) stabilized for 3.0 seconds or confirmed by the foreground referee "
        "inside THIS segment, INCLUDING rapid multi-move combos (+2->+4, +3->+4, +4->+4 Mount-to-Back, "
        "or direct pass-to-mount +3 then +4 = +7).\n"
        "2. Check long referee arm raises (>3.5s) frame-by-frame: if the referee transitions from 2->3->4 "
        "or 3->4 fingers during one continuous raise, emit EACH distinct score as its own event!\n"
        "3. Do NOT count referee re-signaling reminders of an earlier score (set `is_resignal_reminder=true`), "
        "horizontal open-palm advantages, closed-fist penalties, Parou/reset waves, background-mat referees, "
        "or end-of-match winner hand-raises.\n"
        "4. For EVERY event, return BOTH `local_timestamp_sec` (0.0 to "
        f"{chunk_dur:.1f}) AND `timestamp_sec` = {chunk_t0:.1f} + local_timestamp_sec (global match seconds "
        f"between {chunk_t0:.1f} and {chunk_t1:.1f}).\n\n"
        "ADVISORY CV CUES IN THIS WINDOW:\n"
        f"{cv_block}\n\n"
        "Return strict JSON matching the schema. If zero scoring events occur in this segment, return `events: []`."
    )


def normalize_chunk_events_to_global(
    chunk_parsed: dict[str, Any],
    chunk_t0: float,
    chunk_t1: float,
    chunk_idx: int,
) -> list[dict[str, Any]]:
    """Maps one chunk's raw parsed events into validated global match timestamps."""
    chunk_dur = max(1.0, chunk_t1 - chunk_t0)
    raw_evs = chunk_parsed.get("events") if isinstance(chunk_parsed, dict) else []
    out: list[dict[str, Any]] = []
    for raw in raw_evs or []:
        if not isinstance(raw, dict):
            continue
        if bool(raw.get("is_resignal_reminder", False)):
            continue
        pts = int(raw.get("points", 0) or 0)
        if pts not in VALID_POINT_VALUES:
            continue
        ath = str(raw.get("athlete") or "").strip().upper()
        if ath not in ("A", "B"):
            continue
        loc_raw = raw.get("local_timestamp_sec")
        glb_raw = raw.get("timestamp_sec")
        loc_ts = float(loc_raw) if loc_raw is not None else -1.0
        glb_ts = float(glb_raw) if glb_raw is not None else -1.0

        # Safeguard: if model emitted local seconds inside timestamp_sec on chunk >= 1, remap cleanly
        if chunk_t0 - 2.0 <= glb_ts <= chunk_t1 + 2.0:
            global_ts = glb_ts
        elif 0.0 <= loc_ts <= chunk_dur + 2.0:
            global_ts = chunk_t0 + loc_ts
        elif 0.0 <= glb_ts <= chunk_dur + 2.0:
            global_ts = chunk_t0 + glb_ts
        else:
            global_ts = max(chunk_t0, min(chunk_t1, glb_ts if glb_ts >= 0.0 else chunk_t0))

        global_ts = round(max(chunk_t0, min(chunk_t1, global_ts)), 2)
        edge_dist = min(global_ts - chunk_t0, chunk_t1 - global_ts)
        out.append(
            {
                "timestamp_sec": global_ts,
                "athlete": ath,
                "ref_arm": str(raw.get("ref_arm") or ("right" if ath == "A" else "left")).lower(),
                "event_type": str(raw.get("event_type") or "sweep").lower(),
                "points": pts,
                "referee_confirmed": bool(raw.get("referee_confirmed", True)),
                "confidence": round(float(np.clip(float(raw.get("confidence", 0.85)), 0.0, 1.0)), 3),
                "evidence": str(raw.get("evidence") or "")[:240],
                "chunk_idx": int(chunk_idx),
                "chunk_t0": round(float(chunk_t0), 2),
                "chunk_t1": round(float(chunk_t1), 2),
                "edge_dist_sec": round(max(0.0, float(edge_dist)), 2),
            }
        )
    return out


def deduplicate_chunked_seam_events(
    chunk_outputs: list[dict[str, Any]],
    duration_sec: float,
    *,
    seam_window_sec: float = 8.0,
    same_chunk_dedup_sec: float = 3.5,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Stitches overlapping chunk outputs into one deduplicated global IBJJF timeline.

    Deduplicates:
    1. Cross-chunk seam duplicates on the same athlete within `seam_window_sec` (default 8.0s)
       when they share the same point value or same event type (or both are mount/back/pass
       observations of the same action across the 10s overlap), preferring the interior-chunk
       observation (`edge_dist_sec`) and higher confidence.
    2. Within-chunk identical-point echo duplicates within `same_chunk_dedup_sec` (3.5s), while
       strictly preserving distinct rapid combo chains (e.g. +2 -> +4 or +3 -> +4).
    """
    all_evs: list[dict[str, Any]] = []
    for ch in sorted(chunk_outputs, key=lambda c: int(c.get("chunk_idx", 0))):
        all_evs.extend(
            normalize_chunk_events_to_global(
                ch.get("raw_parsed") or {},
                float(ch.get("chunk_t0", 0.0)),
                float(ch.get("chunk_t1", duration_sec)),
                int(ch.get("chunk_idx", 0)),
            )
        )
    all_evs.sort(key=lambda e: (float(e["timestamp_sec"]), int(e["chunk_idx"]), -int(e["points"])))

    deduped: list[dict[str, Any]] = []
    stats = {"raw_chunk_events": len(all_evs), "seam_deduped": 0, "intra_chunk_deduped": 0}

    def _score_pref(ev: dict[str, Any]) -> tuple[float, float, float]:
        return (
            1.0 if bool(ev.get("referee_confirmed")) else 0.0,
            min(float(ev.get("edge_dist_sec", 0.0)), 10.0),
            float(ev.get("confidence", 0.0)),
        )

    for ev in all_evs:
        ts = float(ev["timestamp_sec"])
        if ts < 0.0 or ts > duration_sec + 3.0:
            continue
        matched_idx: int | None = None
        matched_reason = ""
        for idx in range(len(deduped) - 1, -1, -1):
            prev = deduped[idx]
            dt = abs(ts - float(prev["timestamp_sec"]))
            if dt > seam_window_sec:
                break
            if prev["athlete"] != ev["athlete"]:
                continue
            diff_chunk = int(prev["chunk_idx"]) != int(ev["chunk_idx"])
            same_pts = int(prev["points"]) == int(ev["points"])
            same_type = str(prev["event_type"]) == str(ev["event_type"])
            # Cross-chunk overlap seam duplicate
            if diff_chunk and dt <= seam_window_sec and (same_pts or same_type or dt <= 4.0):
                matched_idx = idx
                matched_reason = "seam"
                break
            # Same-chunk identical-value echo duplicate (preserves distinct +2/+3/+4 combo chains)
            if not diff_chunk and dt <= same_chunk_dedup_sec and same_pts:
                matched_idx = idx
                matched_reason = "intra"
                break

        if matched_idx is not None:
            if matched_reason == "seam":
                stats["seam_deduped"] += 1
            else:
                stats["intra_chunk_deduped"] += 1
            # Keep the stronger / more interior chunk observation
            if _score_pref(ev) > _score_pref(deduped[matched_idx]):
                deduped[matched_idx] = ev
        else:
            deduped.append(ev)

    deduped.sort(key=lambda e: float(e["timestamp_sec"]))
    stats["stitched_events"] = len(deduped)
    return deduped, stats


def fuse_chunked_var_with_stack(
    cv_ev: CVMatchEvidence,
    t3_pts: tuple[int, int],
    t3_events: list[dict[str, Any]],
    chunked_events: list[dict[str, Any]],
    trajectory: Any | None = None,
    *,
    mode: str = "chunked_layer2a_sg",
    arb_config: EventArbitrationConfig | None = None,
    union_window_sec: float = 8.0,
    union_min_conf: float = 0.85,
) -> tuple[tuple[int, int], list[dict[str, Any]], dict[str, int]]:
    """Combines stitched 2fps chunked VAR events with the Tier-3 stack under IBJJF legality (`S != 1`).

    Modes:
    - `noop_keep_t3`: preserves the Tier-3 Carbon stack unchanged.
    - `chunked_direct`: stitched chunked events + whole-match IBJJF state constraints.
    - `chunked_ref_only`: stitched chunked events with `referee_confirmed == True` + state constraints.
    - `chunked_layer2a_sg`: feeds stitched chunked events through Layer 2A (`arbitrate_v5_and_neon_events`)
      + whole-match `SoftIBJJFStateGraph`.
    - `chunked_blowout_upgrade`: adopts `chunked_layer2a_sg` when chunked VAR recovers strictly more
      points than `t3` on a high-activity bout (`chunked_tot > t3_tot` and `chunked_tot >= 10`),
      otherwise preserves `t3_pts`.
    - `chunked_union_with_t3`: adds high-confidence referee-confirmed chunked events missed by `t3`
      (outside `union_window_sec` of any existing `t3` event on that athlete) + `SoftIBJJFStateGraph`.
    - `chunked_blowout_leader_union`: same as `chunked_union_with_t3`, restricted to `confidence >= 0.90`
      events on an athlete who already has active blowout scoring (`t3_pts[athlete] >= 9`), preventing
      inter-chunk identity-swap hallucinations on trailing athletes.
    - `chunked_leader_or_cv_corroborated_union`: combines `chunked_blowout_leader_union` with
      combo-aware 2-way multimodal corroboration (appending a referee-confirmed chunked event with
      `confidence >= 0.85` when `v5` CV independently detected the exact same point value on the
      same arm within 6.0s, preserving distinct rapid `+2 -> +4` / `+3 -> +4` combos separated by >2s).
    - `chunked_leader_or_occluded_union`: extends `chunked_blowout_leader_union` to also append
      high-confidence (`>= 0.92`) referee-confirmed chunked events on active athletes (`t3_pts[athlete] >= 2`)
      when referee visibility is degraded (`ref_visible_pct < 75%` or `longest_ref_occlusion_sec >= 40s`).
    - `chunked_hi_conf_union_95`: appends ultra-high-confidence (`>= 0.95`) referee-confirmed chunked
      events on any active athlete (`t3_pts[athlete] >= 2`) or occluded match (`ref_visible_pct < 85%`).
    """
    if mode == "noop_keep_t3":
        return (int(t3_pts[0]), int(t3_pts[1])), list(t3_events), {"noop": 1}

    cfg = arb_config or EventArbitrationConfig()
    if mode == "chunked_direct":
        tagged = [{**e, "arb_source": "chunked_direct"} for e in chunked_events]
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(tagged, cv_ev, trajectory)
        return (pa, pb), clean, {"chunked_events": len(clean), **sup}

    if mode == "chunked_ref_only":
        tagged = [
            {**e, "arb_source": "chunked_direct"}
            for e in chunked_events
            if bool(e.get("referee_confirmed"))
        ]
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(tagged, cv_ev, trajectory)
        return (pa, pb), clean, {"chunked_events": len(clean), **sup}

    if mode in ("chunked_layer2a_sg", "chunked_blowout_upgrade"):
        synth_parsed = {"wristband_arm": "right", "events": list(chunked_events)}
        _, k0, st_a = arbitrate_v5_and_neon_events(cv_ev, synth_parsed, config=cfg)
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(k0, cv_ev, trajectory)
        if mode == "chunked_blowout_upgrade":
            t3_tot = int(t3_pts[0]) + int(t3_pts[1])
            ch_tot = pa + pb
            if not (ch_tot > t3_tot and ch_tot >= 10):
                return (int(t3_pts[0]), int(t3_pts[1])), list(t3_events), {"kept_t3_not_blowout_upgrade": 1}
        return (pa, pb), clean, {**st_a, **sup}

    if mode in (
        "chunked_union_with_t3",
        "chunked_blowout_leader_union",
        "chunked_leader_or_cv_corroborated_union",
        "chunked_leader_or_occluded_union",
        "chunked_hi_conf_union_95",
    ):
        merged = [{**e, "arb_source": str(e.get("arb_source") or "t3_base")} for e in t3_events]
        v5_tr = [
            tr for tr in cv_ev.v4_transitions if int(tr.get("pts", 0) or 0) in VALID_POINT_VALUES
        ]
        added = 0
        is_occluded = cv_ev.ref_visible_pct < 75.0
        for ce in chunked_events:
            if not bool(ce.get("referee_confirmed")):
                continue
            conf = float(ce.get("confidence", 0.0))
            ts = float(ce["timestamp_sec"])
            ath = str(ce["athlete"])
            arm = "right" if ath == "A" else "left"
            c_pts = int(ce["points"])
            side_base = int(t3_pts[0]) if ath == "A" else int(t3_pts[1])
            cv_corrob = False

            if mode == "chunked_union_with_t3":
                if conf < union_min_conf:
                    continue
            elif mode == "chunked_blowout_leader_union":
                if conf < max(union_min_conf, 0.90) or side_base < 9:
                    continue
            elif mode == "chunked_leader_or_cv_corroborated_union":
                leader_ok = conf >= max(union_min_conf, 0.90) and side_base >= 9
                cv_corrob = conf >= 0.85 and any(
                    str(tr.get("arm") or "").lower() == arm
                    and int(tr.get("pts") or 0) == c_pts
                    and abs(float(tr.get("t_sec") or 0.0) - ts) <= 6.0
                    for tr in v5_tr
                )
                if not (leader_ok or cv_corrob):
                    continue
            elif mode == "chunked_leader_or_occluded_union":
                leader_ok = conf >= max(union_min_conf, 0.90) and side_base >= 9
                occ_ok = is_occluded and conf >= 0.92 and side_base >= 2
                if not (leader_ok or occ_ok):
                    continue
            elif mode == "chunked_hi_conf_union_95" and not (
                conf >= 0.95 and (side_base >= 2 or cv_ev.ref_visible_pct < 85.0)
            ):
                continue

            already = any(
                str(me.get("athlete")) == ath
                and abs(float(me.get("timestamp_sec", 0.0)) - ts) <= union_window_sec
                and (
                    int(me.get("points", 0) or 0) == c_pts
                    or abs(float(me.get("timestamp_sec", 0.0)) - ts) <= 2.0
                    or not cv_corrob
                )
                for me in t3_events
            )
            if not already:
                merged.append({**ce, "arb_source": "agreed" if cv_corrob else "chunked_added"})
                added += 1
        merged.sort(key=lambda e: float(e.get("timestamp_sec", 0.0)))
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(merged, cv_ev, trajectory)
        return (pa, pb), clean, {"chunked_union_added": added, **sup}

    raise ValueError(f"Unknown chunked VAR fusion mode: {mode}")


def run_single_match_chunked_var(
    record: dict[str, Any],
    cv_ev: CVMatchEvidence,
    identity_header: dict[str, str],
    *,
    cache_dir: Path,
    client: Any,
    model: str = "gemini-4-neon",
    thinking_level: str = "medium",
    service_tier: str = "standard",
    chunk_sec: float = 60.0,
    stride_sec: float = 50.0,
    fps: int = 2,
    chunk_concurrency: int = 3,
    budget_guard: BudgetGuard | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Runs multi-chunk 2fps overlapping VAR on one masked calibration match with atomic caching."""
    safe_uri = assert_masked_calibration_record(record)
    match_id = str(record["match_id"])
    cache_path = cache_dir / f"{match_id}.json"

    if cache_path.is_file() and not force_refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached["from_cache"] = True
        return cached

    windows = build_overlapping_chunk_schedule(
        cv_ev.duration_sec, chunk_sec=chunk_sec, stride_sec=stride_sec
    )
    if budget_guard is not None:
        per_ch_res = 0.022 if (service_tier or "").strip().lower() == "flex" else 0.04
        budget_guard.check_can_spend(reserve_usd=per_ch_res * len(windows))

    t_match0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"rm_cvar_{match_id[:12]}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        raw_dl_path = tmp_dir / "masked_src.mp4"
        chunk_files: list[Path] = []
        try:
            download_masked_gcs_video(safe_uri, raw_dl_path)
            for idx, (t0, t1) in enumerate(windows):
                ch_path = tmp_dir / f"chunk_{idx:02d}.mp4"
                extract_chunk_video_2fps(raw_dl_path, ch_path, t0, t1, fps=fps, max_height=720)
                chunk_files.append(ch_path)
            with contextlib.suppress(OSError):
                raw_dl_path.unlink()

            def _run_one_chunk(idx: int) -> dict[str, Any]:
                t0_sec, t1_sec = windows[idx]
                ch_path = chunk_files[idx]
                up_name = ""
                try:
                    if budget_guard is not None:
                        budget_guard.check_can_spend(reserve_usd=0.03)
                    t_c0 = time.perf_counter()
                    uploaded = _upload_wait_active(client, ch_path)
                    up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
                    up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

                    prompt = build_chunked_var_prompt(
                        cv_ev, t0_sec, t1_sec, idx, len(windows), identity_header
                    )
                    gen_cfg: dict[str, Any] = {"temperature": 0.1}
                    if thinking_level:
                        gen_cfg["thinking_level"] = thinking_level

                    kwargs: dict[str, Any] = {
                        "model": model,
                        "input": [
                            {
                                "type": "video",
                                "uri": up_uri,
                                "mime_type": "video/mp4",
                                "processing": "agentic",
                            },
                            {"type": "text", "text": prompt},
                        ],
                        "generation_config": gen_cfg,
                        "response_format": {
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": CHUNKED_VAR_RESPONSE_SCHEMA,
                        },
                        "background": True,
                    }
                    req_tier = (service_tier or "standard").strip().lower()
                    actual_tier = req_tier if req_tier in ("flex", "priority") else "standard"
                    if actual_tier in ("flex", "priority"):
                        kwargs["service_tier"] = actual_tier

                    def _submit_and_poll(call_kw: dict[str, Any], poll_timeout_s: float) -> Any:
                        inter = _call_with_retries(lambda: client.interactions.create(**call_kw))
                        st = str(_interaction_field(inter, "status") or "").strip().lower()
                        cur_id = str(_interaction_field(inter, "id") or "").strip()
                        dl = time.monotonic() + poll_timeout_s
                        while st and st != "completed" and cur_id:
                            if st in _TERMINAL_POLL_STATUSES:
                                raise RuntimeError(f"Chunked VAR interaction {cur_id} terminated status={st}")
                            if time.monotonic() >= dl:
                                raise TimeoutError(f"Chunked VAR interaction {cur_id} timed out")
                            time.sleep(2.5)
                            inter = _call_with_retries(lambda _id=cur_id: client.interactions.get(id=_id))
                            st = str(_interaction_field(inter, "status") or "").strip().lower()
                        return inter

                    try:
                        poll_s = 300.0 if actual_tier == "flex" else 600.0
                        interaction = _submit_and_poll(kwargs, poll_s)
                    except Exception as exc:
                        if actual_tier == "flex":
                            logger.warning(
                                "Chunk %d flex tier failed/timed out (%s); retrying on standard.",
                                idx,
                                exc,
                            )
                            std_kwargs = {k: v for k, v in kwargs.items() if k != "service_tier"}
                            actual_tier = "standard"
                            interaction = _submit_and_poll(std_kwargs, 600.0)
                        else:
                            raise

                    lat_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)
                    raw_text = extract_interaction_text(interaction)
                    parsed = parse_json_lenient(raw_text)
                    in_tok, out_tok, th_tok = extract_interaction_usage(interaction)

                    if budget_guard is not None:
                        costs = budget_guard.record_usage(model, in_tok, out_tok, th_tok, service_tier=actual_tier)
                    else:
                        pr = get_model_pricing(model)
                        mult = 0.5 if actual_tier in ("flex", "deferred") else 1.0
                        costs = {
                            "estimated_cost_usd": estimate_gemini_cost_usd(model, in_tok, out_tok, actual_tier),
                            "pricing_table_cost_usd": round(
                                mult
                                * (
                                    (in_tok / 1_000_000.0) * pr.input_usd_per_1m_tokens
                                    + (out_tok / 1_000_000.0) * pr.output_usd_per_1m_tokens
                                ),
                                6,
                            ),
                        }
                    return {
                        "chunk_idx": idx,
                        "chunk_t0": t0_sec,
                        "chunk_t1": t1_sec,
                        "service_tier": actual_tier,
                        "latency_ms": lat_ms,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "thought_tokens": th_tok,
                        "estimated_cost_usd": costs["estimated_cost_usd"],
                        "pricing_table_cost_usd": costs["pricing_table_cost_usd"],
                        "raw_parsed": parsed,
                    }
                finally:
                    if up_name:
                        with contextlib.suppress(Exception):
                            client.files.delete(name=up_name)
                    with contextlib.suppress(OSError):
                        if ch_path.exists():
                            ch_path.unlink()

            chunk_results: list[dict[str, Any]] = []
            max_w = max(1, min(int(chunk_concurrency), len(windows)))
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                futs = {pool.submit(_run_one_chunk, i): i for i in range(len(windows))}
                for fut in as_completed(futs):
                    chunk_results.append(fut.result())

            chunk_results.sort(key=lambda c: int(c["chunk_idx"]))
            stitched_events, stitch_stats = deduplicate_chunked_seam_events(
                chunk_results, cv_ev.duration_sec
            )
            result = {
                "match_id": match_id,
                "mode": "chunked_var_2fps",
                "gcs_masked_uri": safe_uri,
                "model": model,
                "thinking_level": thinking_level,
                "fps": int(fps),
                "chunk_sec": float(chunk_sec),
                "stride_sec": float(stride_sec),
                "n_chunks": len(windows),
                "identity_header": identity_header,
                "latency_ms": round((time.perf_counter() - t_match0) * 1000.0, 2),
                "input_tokens": sum(int(c["input_tokens"]) for c in chunk_results),
                "output_tokens": sum(int(c["output_tokens"]) for c in chunk_results),
                "thought_tokens": sum(int(c["thought_tokens"]) for c in chunk_results),
                "estimated_cost_usd": round(sum(float(c["estimated_cost_usd"]) for c in chunk_results), 6),
                "pricing_table_cost_usd": round(sum(float(c["pricing_table_cost_usd"]) for c in chunk_results), 6),
                "chunks": chunk_results,
                "stitched_events": stitched_events,
                "stitch_stats": stitch_stats,
                "from_cache": False,
            }
            _atomic_write_json(cache_path, result)
            return result
        finally:
            for p in [raw_dl_path, *chunk_files]:
                with contextlib.suppress(OSError):
                    if p.exists():
                        p.unlink()


# =============================================================================
# Dec10 v7 Agentic High-FPS (5 fps) + High-Thinking Composite Referee-Zoom VAR
# =============================================================================

LOCKED_DEC10_HELDOUT_VIDEO_IDS: frozenset[str] = frozenset(
    {
        "9HbgUSGukyQ",
        "LJaD3OXjecM",
        "htAqXZc6p_E",
        "rUXoseEaeuk",
        "sbbnwGeUhfI",
        "yKYIlLbQMvk",
    }
)

_SCORING_STATE_TRANSITIONS: frozenset[str] = frozenset(
    {
        "takedown",
        "sweep",
        "guard_pass",
        "mount_entry",
        "back_take",
        "mount",
        "back_control",
        "knee_on_belly",
    }
)

_SCORING_TO_STATES: frozenset[str] = frozenset(
    {
        "mount",
        "back_control",
        "back_mount",
        "side_control",
        "knee_on_belly",
    }
)

HIGHFPS_VAR_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "window_idx": {"type": "integer"},
                    "timestamp_sec": {"type": "number"},
                    "athlete": {"type": "string", "enum": ["A", "B"]},
                    "ref_arm": {"type": "string", "enum": ["right", "left", "unclear"]},
                    "event_type": {
                        "type": "string",
                        "enum": [
                            "takedown",
                            "sweep",
                            "knee_on_belly",
                            "guard_pass",
                            "mount",
                            "back_control",
                            "back_mount",
                        ],
                    },
                    "points": {"type": "integer", "enum": [2, 3, 4]},
                    "position_transition": {"type": "string"},
                    "fingers_seen": {"type": "string"},
                    "referee_confirmed": {"type": "boolean"},
                    "is_resignal_reminder": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "window_idx",
                    "timestamp_sec",
                    "athlete",
                    "ref_arm",
                    "event_type",
                    "points",
                    "position_transition",
                    "fingers_seen",
                    "referee_confirmed",
                    "is_resignal_reminder",
                    "confidence",
                    "evidence",
                ],
            },
        },
        "points_a": {"type": "integer"},
        "points_b": {"type": "integer"},
        "audit_notes": {"type": "string"},
    },
    "required": ["events", "points_a", "points_b", "audit_notes"],
}


def assert_not_dec10_heldout(record: dict[str, Any]) -> None:
    """Hard safety gate rejecting any Dec10_Data_Pin heldout record or locked heldout stream."""
    split = str(record.get("split") or "").strip().lower()
    vid = str(record.get("video_id") or "").strip()
    mid = str(record.get("match_id") or "").strip()
    if split == "heldout" or vid in LOCKED_DEC10_HELDOUT_VIDEO_IDS or any(
        h in mid for h in LOCKED_DEC10_HELDOUT_VIDEO_IDS
    ):
        raise ValueError(f"Blocked Dec10 heldout access: match_id={mid!r}, video_id={vid!r}, split={split!r}")


def propose_agentic_candidate_windows(
    cv_ev: CVMatchEvidence,
    neon_events: list[dict[str, Any]],
    carbon_events: list[dict[str, Any]] | None = None,
    state_changes: list[dict[str, Any]] | None = None,
    *,
    max_windows: int = 6,
    max_total_sec: float = 72.0,
    pre_sec: float = 5.0,
    post_sec: float = 6.0,
    merge_gap_sec: float = 3.0,
    max_window_sec: float = 18.0,
) -> list[dict[str, Any]]:
    """Proposes merged, non-overlapping candidate scoring windows from causal CV + state + VLM cues.

    Zero ground-truth access. Merges overlapping or adjacent windows up to `max_window_sec`,
    ranks by accumulated multi-source priority, caps total stitched duration at `max_total_sec`,
    and sorts chronologically with strict non-overlapping bounds (`t0 >= prev_t1`).
    """
    dur = max(1.0, float(cv_ev.duration_sec))
    cands: list[tuple[float, float, str]] = []

    for tr in cv_ev.v4_transitions:
        if int(tr.get("pts", 0) or 0) in VALID_POINT_VALUES:
            cands.append((3.0 + float(tr.get("confidence", 0.5)), float(tr["t_sec"]), "v5"))
    for ne in neon_events:
        cands.append((3.2 + float(ne.get("confidence", 0.5)), float(ne["timestamp_sec"]), "neon"))
    for ce in carbon_events or []:
        cands.append((3.4 + float(ce.get("confidence", 0.5)), float(ce["timestamp_sec"]), "carbon"))
    for cl in cv_ev.candidate_raises:
        if cl.p_points_max >= 0.25:
            span = float(cl.t_end) - float(cl.t_start)
            if span >= 4.0:
                # Tile prolonged referee raises (e.g. 6s to 18s continuous multi-move chains)
                # so neither end of the finger sequence is clipped by a single midpoint window.
                step = max(8.0, max_window_sec - pre_sec - post_sec + 4.0)
                t_cur = float(cl.t_start) + 2.0
                t_last = max(t_cur, float(cl.t_end) - 2.0)
                sub_anchors = 0
                while t_cur <= t_last + 1e-6 and sub_anchors < 4:
                    cands.append((2.4 + 2.2 * float(cl.p_points_max), t_cur, "fx2_prolonged"))
                    t_cur += step
                    sub_anchors += 1
                if sub_anchors == 0 or (t_last - (t_cur - step)) > 3.0:
                    cands.append((2.4 + 2.2 * float(cl.p_points_max), t_last, "fx2_prolonged"))
            else:
                t_mid = 0.5 * (cl.t_start + cl.t_end)
                cands.append((1.8 + 2.0 * float(cl.p_points_max), t_mid, "fx2"))
    for sc in state_changes or []:
        tt = str(sc.get("transition_type") or "").strip().lower()
        to_st = str(sc.get("to_state") or "").strip().lower()
        if tt in _SCORING_STATE_TRANSITIONS:
            cands.append((1.6 + float(sc.get("confidence", 0.3)), float(sc.get("t_sec", 0.0)), f"state:{tt}"))
        elif to_st in _SCORING_TO_STATES and float(sc.get("confidence", 0.0)) >= 0.35:
            cands.append((1.0 + float(sc.get("confidence", 0.3)), float(sc.get("t_sec", 0.0)), f"to:{to_st}"))

    if not cands:
        return [{"window_idx": 0, "t0": 0.0, "t1": round(min(dur, 24.0), 1), "priority": 0.0, "sources": ["fallback"]}]

    raw_ivs: list[list[Any]] = []
    for pr, tc, src in cands:
        a = max(0.0, tc - pre_sec)
        b = min(dur, tc + post_sec)
        if b - a >= 1.0:
            raw_ivs.append([a, b, pr, [src]])
    raw_ivs.sort(key=lambda x: x[0])

    merged: list[list[Any]] = []
    for a, b, pr, srcs in raw_ivs:
        if merged and a <= merged[-1][1] + merge_gap_sec and (max(merged[-1][1], b) - merged[-1][0]) <= max_window_sec:
            merged[-1][1] = max(merged[-1][1], b)
            merged[-1][2] += pr
            merged[-1][3].extend(srcs)
        else:
            merged.append([a, b, pr, list(srcs)])

    # Rank by accumulated priority and pack within max_windows and max_total_sec
    merged.sort(key=lambda x: (-float(x[2]), float(x[0])))
    chosen: list[list[Any]] = []
    acc_sec = 0.0
    for iv in merged:
        if len(chosen) >= max_windows:
            break
        span = float(iv[1]) - float(iv[0])
        if chosen and acc_sec + span > max_total_sec:
            continue
        chosen.append(iv)
        acc_sec += span

    chosen.sort(key=lambda x: float(x[0]))
    out: list[dict[str, Any]] = []
    prev_end = 0.0
    for iv in chosen:
        t0 = max(prev_end, float(iv[0]))
        t1 = float(iv[1])
        if t1 - t0 < 1.5:
            continue
        uniq_src = sorted(set(iv[3]))[:6]
        out.append(
            {
                "window_idx": len(out),
                "t0": round(t0, 1),
                "t1": round(t1, 1),
                "priority": round(float(iv[2]), 2),
                "sources": uniq_src,
            }
        )
        prev_end = t1
    return out or [{"window_idx": 0, "t0": 0.0, "t1": round(min(dur, 24.0), 1), "priority": 0.0, "sources": ["fallback"]}]


def load_fx2_referee_boxes(match_id: str, fx_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Loads `(t, ref_box)` arrays from `fx2-student-v2-6fps/hudmask_v{1,2}/{match_id}/features.npz`."""
    for sub in ("hudmask_v2", "hudmask_v1", ""):
        cand = (fx_dir / sub / match_id / "features.npz") if sub else (fx_dir / match_id / "features.npz")
        if cand.is_file():
            try:
                z = np.load(cand, allow_pickle=True)
                if "t" in z.files and "ref_box" in z.files:
                    return np.asarray(z["t"], dtype=np.float64), np.asarray(z["ref_box"], dtype=np.float32)
            except (OSError, ValueError, KeyError) as exc:
                logger.warning("Failed reading fx2 ref_box for %s: %s", match_id, exc)
    return None


def compute_smooth_referee_crop_box(
    frame_w: int,
    frame_h: int,
    ref_box: np.ndarray | None,
    ema_state: tuple[float, float, float] | None,
    *,
    alpha: float = 0.30,
) -> tuple[tuple[int, int, int, int], tuple[float, float, float]]:
    """Computes a smooth square crop biased upward to capture raised referee hands without clipping top border."""
    if ema_state is None:
        ema_cx, ema_cy, ema_sz = frame_w * 0.5, frame_h * 0.38, min(frame_w, frame_h) * 0.55
        step_alpha = 1.0
    else:
        ema_cx, ema_cy, ema_sz = ema_state
        step_alpha = alpha

    if ref_box is not None and len(ref_box) >= 4:
        x1, y1, x2, y2 = [float(v) for v in ref_box[:4]]
        bw = x2 - x1
        bh = y2 - y1
        if bw > 10.0 and bh > 10.0:
            cx = 0.5 * (x1 + x2)
            # Bias crop top upward by 35% of referee height so overhead raised fingers stay inside frame
            top_target = max(0.0, y1 - 0.35 * bh)
            sz = max(bh * 1.55, bw * 2.4, frame_h * 0.42)
            sz = min(sz, float(min(frame_w, frame_h)) * 0.88)
            cy = top_target + 0.5 * sz
            ema_cx = step_alpha * cx + (1.0 - step_alpha) * ema_cx
            ema_cy = step_alpha * cy + (1.0 - step_alpha) * ema_cy
            ema_sz = step_alpha * sz + (1.0 - step_alpha) * ema_sz

    side = int(max(64, min(frame_w, frame_h, round(ema_sz))))
    x0 = int(max(0, min(frame_w - side, round(ema_cx - 0.5 * side))))
    y0 = int(max(0, min(frame_h - side, round(ema_cy - 0.5 * side))))
    return (x0, y0, x0 + side, y0 + side), (ema_cx, ema_cy, ema_sz)


def render_composite_refzoom_reel_5fps(
    src_mp4: Path,
    dest_mp4: Path,
    windows: list[dict[str, Any]],
    ref_tracks: tuple[np.ndarray, np.ndarray] | None,
    *,
    fps: int = 5,
    left_size: int = 512,
    right_width: int = 768,
    divider_sec: float = 0.4,
    save_sample_frame_path: Path | None = None,
) -> dict[str, Any]:
    """Renders one stitched 5fps split-screen composite MP4 (Left: ref zoom; Right: full masked mat, `-an`)."""
    out_w = int(left_size) + int(right_width)
    out_h = int(left_size)
    div_frames = max(1, round(float(divider_sec) * float(fps)))
    fx_t, fx_rb = ref_tracks if ref_tracks is not None else (None, None)

    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            str(int(fps)),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None

    total_frames = 0
    window_reel_map: list[dict[str, Any]] = []
    sample_saved = False
    tmp_seg_dir = dest_mp4.parent

    try:
        for w_i, win in enumerate(windows):
            t0 = float(win["t0"])
            t1 = float(win["t1"])
            seg_dur = max(1.0, t1 - t0)
            seg_path = tmp_seg_dir / f"_seg5_{w_i:02d}.mp4"
            try:
                res = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-ss",
                        f"{t0:.2f}",
                        "-i",
                        str(src_mp4),
                        "-t",
                        f"{seg_dur:.2f}",
                        "-an",
                        "-vf",
                        f"fps={int(fps)}",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-crf",
                        "18",
                        str(seg_path),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if res.returncode != 0 or not seg_path.is_file():
                    raise RuntimeError(f"ffmpeg 5fps segment failed [{t0:.1f},{t1:.1f}]: {res.stderr.strip()}")

                # Emit short dark chapter divider between windows
                if w_i > 0:
                    div = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                    cv2.putText(
                        div,
                        f"WINDOW {w_i} | GLOBAL {t0:.1f}s - {t1:.1f}s ({format_mmss(t0)} - {format_mmss(t1)})",
                        (80, out_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.05,
                        (240, 240, 240),
                        2,
                    )
                    for _ in range(div_frames):
                        proc.stdin.write(div.tobytes())
                        total_frames += 1

                reel_t0 = total_frames / float(fps)
                cap = cv2.VideoCapture(str(seg_path))
                fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                ema_state: tuple[float, float, float] | None = None
                f_idx = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    cur_t = t0 + f_idx / float(fps)
                    rb_cur: np.ndarray | None = None
                    if fx_t is not None and fx_rb is not None and len(fx_t) > 0:
                        j = int(np.argmin(np.abs(fx_t - cur_t)))
                        if abs(float(fx_t[j]) - cur_t) <= 1.0:
                            rb_cur = fx_rb[j]
                    (x0, y0, x1, y1), ema_state = compute_smooth_referee_crop_box(fw, fh, rb_cur, ema_state)
                    crop = frame[y0:y1, x0:x1]
                    left = cv2.resize(crop, (left_size, out_h), interpolation=cv2.INTER_CUBIC)
                    right = cv2.resize(frame, (right_width, out_h), interpolation=cv2.INTER_AREA)
                    comp = np.hstack([left, right])
                    cv2.putText(
                        comp,
                        f"W{w_i} t={cur_t:.1f}s | REF ZOOM",
                        (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (0, 255, 255),
                        2,
                    )
                    cv2.putText(
                        comp,
                        f"FULL MASKED MAT ({fps}fps)",
                        (left_size + 12, 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (0, 255, 255),
                        2,
                    )
                    if save_sample_frame_path is not None and not sample_saved and f_idx >= max(1, int(fps * 2)):
                        save_sample_frame_path.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(save_sample_frame_path), comp)
                        sample_saved = True
                    proc.stdin.write(comp.tobytes())
                    total_frames += 1
                    f_idx += 1
                cap.release()
                reel_t1 = total_frames / float(fps)
                window_reel_map.append(
                    {
                        "window_idx": w_i,
                        "global_t0": round(t0, 2),
                        "global_t1": round(t1, 2),
                        "reel_t0": round(reel_t0, 2),
                        "reel_t1": round(reel_t1, 2),
                        "n_frames": f_idx,
                    }
                )
            finally:
                with contextlib.suppress(OSError):
                    if seg_path.exists():
                        seg_path.unlink()
    finally:
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg composite reel encode failed (rc={rc})")

    return {
        "fps": int(fps),
        "width": out_w,
        "height": out_h,
        "total_frames": total_frames,
        "reel_duration_sec": round(total_frames / float(fps), 2),
        "reel_bytes": int(dest_mp4.stat().st_size) if dest_mp4.is_file() else 0,
        "window_reel_map": window_reel_map,
    }


def build_agentic_highfps_var_prompt(
    cv_ev: CVMatchEvidence,
    windows: list[dict[str, Any]],
    window_reel_map: list[dict[str, Any]],
    identity_header: dict[str, str],
    neon_events: list[dict[str, Any]],
    carbon_events: list[dict[str, Any]] | None = None,
    *,
    fps: int = 5,
) -> str:
    """Builds the 4-step high-thinking forensic VAR prompt for a stitched 5fps referee-zoom reel."""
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
        f"You are the Chief IBJJF Black-Belt Video Assistant Referee (VAR) conducting a HIGH-FPS ({fps} fps, "
        f"200ms frame spacing) forensic split-screen review of {len(windows)} candidate scoring windows from "
        f"a masked {cv_ev.uniform} bout (full bout duration {cv_ev.duration_sec:.1f}s).\n\n"
        "SPLIT-SCREEN LAYOUT:\n"
        "- LEFT PANEL: Zoomed tracking view centered on the foreground referee's upper body and raised hands.\n"
        "- RIGHT PANEL: Full masked mat showing both athletes' grappling positions and 3.0s stabilizations.\n"
        "- The yellow banner at the top-left displays `W{k} t=XXX.Xs` (the exact GLOBAL match timestamp in seconds).\n\n"
        "LOCKED ATHLETE IDENTITY (MANDATORY ACROSS ALL WINDOWS):\n"
        f"- Athlete A: {a_attire}\n"
        f"- Athlete B: {b_attire}\n"
        f"- Referee arm mapping: Athlete A = foreground referee's ANATOMICAL RIGHT ARM (wristband arm: {wb_arm}); "
        "Athlete B = foreground referee's ANATOMICAL LEFT ARM (bare wrist).\n\n"
        "MANDATORY 4-STEP VERIFICATION PER WINDOW:\n"
        "1. RIGHT PANEL POSITION CHECK: Identify the exact IBJJF scoring transition (+2 takedown/sweep/knee_on_belly, "
        "+3 guard_pass, +4 mount/back_control/back_mount) and confirm 3.0s stabilization.\n"
        "2. LEFT PANEL 5-FPS FINGER AUDIT: Inspect every 200ms frame of the referee's raised hand. Count the exact "
        "fingers displayed (2, 3, or 4). Watch closely for brief 0.2s-0.6s arm drops or ascending finger shifts "
        "inside rapid combos (such as +3 guard_pass followed immediately by +4 mount = +7, or +2 sweep -> +4 mount = +6, "
        "or +4 mount -> +4 back_control = +8). Emit EACH distinct score as its own chronological event!\n"
        "3. ARM / ATHLETE CHECK: Confirm anatomical right (A) vs anatomical left (B) matching the grappling top athlete.\n"
        "4. DUPLICATE / NON-SCORING EXCLUSION: Reject horizontal open-palm advantages, closed-fist penalties, "
        "Parou/reset gestures, background-mat referees, winner hand-raises, and repeat re-signal reminders "
        "(mark repeat reminders `is_resignal_reminder=true`).\n\n"
        "CANDIDATE WINDOWS IN THIS REEL:\n"
        + "\n".join(map_lines)
        + "\n\nReturn strict JSON matching the schema. Use exact GLOBAL match seconds from the `t=XXX.Xs` overlay "
        "for `timestamp_sec`, and sum only non-reminder valid IBJJF point events ({2, 3, 4}) into `points_a` and `points_b`."
    )


def run_agentic_highfps_var(
    record: dict[str, Any],
    cv_ev: CVMatchEvidence,
    identity_header: dict[str, str],
    neon_events: list[dict[str, Any]],
    *,
    fx_dir: Path,
    cache_dir: Path,
    client: Any,
    carbon_events: list[dict[str, Any]] | None = None,
    state_changes: list[dict[str, Any]] | None = None,
    model: str = "gemini-4-neon",
    fps: int = 5,
    media_resolution: str = "high",
    thinking_level: str = "high",
    service_tier: str = "standard",
    api_mode: str = "interactions_static_fps",
    max_windows: int = 6,
    max_total_sec: float = 72.0,
    budget_guard: BudgetGuard | None = None,
    sample_frame_path: Path | None = None,
    force_refresh: bool = False,
    allow_heldout: bool = False,
) -> dict[str, Any]:
    """Runs high-FPS (5fps) composite referee-zoom VAR with `thinking_level="high"` on one masked match."""
    if allow_heldout:
        if record.get("leakage_check_passed") is not True:
            raise ValueError(
                f"Zero-leakage violation: leakage_check_passed is not True for {record.get('match_id')}."
            )
        safe_uri = assert_masked_uri(str(record.get("gcs_masked_uri") or ""))
        if not safe_uri.startswith("gs://"):
            raise ValueError(f"Expected gs:// masked URI, got {safe_uri!r}.")
    else:
        assert_not_dec10_heldout(record)
        safe_uri = assert_masked_calibration_record(record)
    match_id = str(record["match_id"])
    cache_path = cache_dir / f"{match_id}.json"

    if cache_path.is_file() and not force_refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached["from_cache"] = True
        return cached

    windows = propose_agentic_candidate_windows(
        cv_ev,
        neon_events,
        carbon_events=carbon_events,
        state_changes=state_changes,
        max_windows=max_windows,
        max_total_sec=max_total_sec,
    )
    if budget_guard is not None:
        reserve = 0.16 if (service_tier or "").strip().lower() == "flex" else 0.28
        budget_guard.check_can_spend(reserve_usd=reserve)

    ref_tracks = load_fx2_referee_boxes(match_id, fx_dir)
    t_match0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"rm_hfvar_{match_id[:12]}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        raw_dl_path = tmp_dir / "masked_src.mp4"
        reel_path = tmp_dir / "composite_5fps_noaudio.mp4"
        up_name = ""
        try:
            download_masked_gcs_video(safe_uri, raw_dl_path)
            reel_meta = render_composite_refzoom_reel_5fps(
                raw_dl_path,
                reel_path,
                windows,
                ref_tracks,
                fps=fps,
                save_sample_frame_path=sample_frame_path,
            )
            with contextlib.suppress(OSError):
                raw_dl_path.unlink()

            prompt = build_agentic_highfps_var_prompt(
                cv_ev,
                windows,
                reel_meta["window_reel_map"],
                identity_header,
                neon_events,
                carbon_events=carbon_events,
                fps=fps,
            )

            t_api0 = time.perf_counter()
            uploaded = _upload_wait_active(client, reel_path)
            up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
            up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

            req_tier = (service_tier or "standard").strip().lower()
            actual_tier = req_tier if req_tier in ("flex", "priority") else "standard"

            if api_mode == "generate_content_video_metadata":
                from google.genai import types as gtypes

                res_enum = getattr(
                    gtypes.MediaResolution,
                    f"MEDIA_RESOLUTION_{(media_resolution or 'high').strip().upper()}",
                    gtypes.MediaResolution.MEDIA_RESOLUTION_HIGH,
                )
                resp = _call_with_retries(
                    lambda: client.models.generate_content(
                        model=model,
                        contents=[
                            gtypes.Part(
                                file_data=gtypes.FileData(file_uri=up_uri, mime_type="video/mp4"),
                                video_metadata=gtypes.VideoMetadata(fps=float(fps)),
                            ),
                            prompt,
                        ],
                        config=gtypes.GenerateContentConfig(
                            temperature=0.1,
                            response_mime_type="application/json",
                            response_schema=HIGHFPS_VAR_RESPONSE_SCHEMA,
                            media_resolution=res_enum,
                            thinking_config=gtypes.ThinkingConfig(
                                thinking_level=(thinking_level or "high").strip().upper()
                            ),
                        ),
                    )
                )
                actual_tier = "standard"
                raw_text = resp.text or ""
                um = resp.usage_metadata
                in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
                cand_tok = int(getattr(um, "candidates_token_count", 0) or 0)
                th_tok = int(getattr(um, "thoughts_token_count", 0) or 0)
                out_tok = cand_tok + th_tok
            else:
                # Default: Interactions API with explicit StaticMediaProcessingParam(fps=5.0) + resolution + thinking_level=high
                video_input: dict[str, Any] = {
                    "type": "video",
                    "uri": up_uri,
                    "mime_type": "video/mp4",
                    "processing": {"fps": float(fps), "content_layers": ["frames"]},
                    "resolution": (media_resolution or "high").strip().lower(),
                }
                gen_cfg: dict[str, Any] = {
                    "temperature": 0.1,
                    "thinking_level": (thinking_level or "high").strip().lower(),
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
                            raise RuntimeError(f"High-FPS VAR interaction {cur_id} terminated status={st}")
                        if time.monotonic() >= dl:
                            raise TimeoutError(f"High-FPS VAR interaction {cur_id} timed out")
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
                            "High-FPS VAR flex tier failed/timed out on %s (%s); retrying on standard.",
                            match_id,
                            exc,
                        )
                        std_kwargs = {k: v for k, v in kwargs.items() if k != "service_tier"}
                        actual_tier = "standard"
                        interaction = _submit_and_poll(std_kwargs, 600.0)
                    else:
                        raise

                raw_text = extract_interaction_text(interaction)
                in_tok, out_tok, th_tok = extract_interaction_usage(interaction)

            api_latency_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
            parsed = parse_json_lenient(raw_text)
            sanitized = sanitize_carbon_events(parsed, cv_ev.duration_sec)

            if budget_guard is not None:
                costs = budget_guard.record_usage(model, in_tok, out_tok, th_tok, service_tier=actual_tier)
            else:
                pr = get_model_pricing(model)
                mult = 0.5 if actual_tier in ("flex", "deferred") else 1.0
                costs = {
                    "estimated_cost_usd": estimate_gemini_cost_usd(model, in_tok, out_tok, actual_tier),
                    "pricing_table_cost_usd": round(
                        mult
                        * (
                            (in_tok / 1_000_000.0) * pr.input_usd_per_1m_tokens
                            + (out_tok / 1_000_000.0) * pr.output_usd_per_1m_tokens
                        ),
                        6,
                    ),
                }

            result = {
                "match_id": match_id,
                "mode": "agentic_highfps_refzoom_var",
                "api_mode": api_mode,
                "gcs_masked_uri": safe_uri,
                "model": model,
                "fps": int(fps),
                "media_resolution": (media_resolution or "high").strip().lower(),
                "thinking_level": (thinking_level or "high").strip().lower(),
                "service_tier": actual_tier,
                "windows": windows,
                "reel_meta": reel_meta,
                "identity_header": identity_header,
                "latency_ms": round((time.perf_counter() - t_match0) * 1000.0, 2),
                "api_latency_ms": api_latency_ms,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "thought_tokens": th_tok,
                "estimated_cost_usd": costs["estimated_cost_usd"],
                "pricing_table_cost_usd": costs["pricing_table_cost_usd"],
                "raw_parsed": parsed,
                "sanitized_events": sanitized,
                "from_cache": False,
            }
            _atomic_write_json(cache_path, result)
            return result
        finally:
            if up_name:
                with contextlib.suppress(Exception):
                    client.files.delete(name=up_name)
            for p in (raw_dl_path, reel_path):
                with contextlib.suppress(OSError):
                    if p.exists():
                        p.unlink()


def fuse_highfps_var_with_stack(
    cv_ev: CVMatchEvidence,
    base_pts: tuple[int, int],
    base_events: list[dict[str, Any]],
    highfps_events: list[dict[str, Any]],
    trajectory: Any | None = None,
    *,
    mode: str = "highfps_leader_or_cv_combo_union",
    chunked_events: list[dict[str, Any]] | None = None,
    arb_config: EventArbitrationConfig | None = None,
    union_window_sec: float = 8.0,
) -> tuple[tuple[int, int], list[dict[str, Any]], dict[str, int]]:
    """Fuses 5fps composite referee-zoom VAR events onto a base stack under strict IBJJF legality (`S != 1`).

    Modes:
    - `noop_keep_base`: preserves the base stack prediction unchanged.
    - `highfps_dual_var_combo_rescue`: rescues missed rapid scoring combos (+3 -> +4, +2 -> +4)
      inside an 8s band around an existing base event when BOTH 5fps Referee-Zoom VAR (`conf >= 0.90`)
      and 2fps Chunked VAR (`conf >= 0.85`) independently detect strictly more referee-confirmed
      events in that band than the base stack, without ever overriding standalone Decision-1 vetoes.
    - `highfps_direct`: sanitized high-FPS events + whole-match IBJJF state constraints.
    - `highfps_layer2a_sg`: high-FPS events arbitrated with v5 CV + whole-match state constraints.
    - `highfps_leader_or_cv_combo_union`: appends referee-confirmed high-FPS events (and rapid combo
      events >2s apart with distinct point value) when either (a) athlete is an active scorer
      (`base_pts[ath] >= 9`, `conf >= 0.88`) or (b) corroborated by v5 CV within 6s (`conf >= 0.85`).
    - `highfps_union_combo_all_active`: appends high-confidence (`>= 0.90`) referee-confirmed high-FPS
      events (preserving rapid distinct-value combos >2s apart) for any active athlete (`base_pts[ath] >= 2`)
      or low-visibility bout (`ref_visible_pct < 80%`).
    - `highfps_blowout_upgrade_or_veto`: adopts `highfps_layer2a_sg` when high-FPS VAR resolves a
      blowout under-count (`hf_tot > base_tot` and `hf_tot >= 10`) or high-confidence false positive
      on low-ref-visibility bouts (`ref_visible_pct < 65%`), else preserves base.
    """
    if mode == "noop_keep_base":
        return (int(base_pts[0]), int(base_pts[1])), list(base_events), {"noop": 1}

    if mode == "highfps_dual_var_combo_rescue":
        ch_evs = list(chunked_events or [])
        if not ch_evs:
            return (int(base_pts[0]), int(base_pts[1])), list(base_events), {"dual_var_combo_added": 0}
        merged = [{**e, "arb_source": str(e.get("arb_source") or "base")} for e in base_events]
        added = 0
        for he in highfps_events:
            if not bool(he.get("referee_confirmed")) or float(he.get("confidence", 0.0)) < 0.90:
                continue
            ts = float(he["timestamp_sec"])
            ath = str(he["athlete"])
            h_pts = int(he["points"])
            near_base = [
                me
                for me in base_events
                if str(me.get("athlete")) == ath and abs(float(me.get("timestamp_sec", 0.0)) - ts) <= union_window_sec
            ]
            if not near_base:
                continue
            ch_match = [
                ce
                for ce in ch_evs
                if str(ce["athlete"]) == ath
                and bool(ce.get("referee_confirmed"))
                and float(ce.get("confidence", 0.0)) >= 0.85
                and abs(float(ce["timestamp_sec"]) - ts) <= 3.5
            ]
            if not ch_match:
                continue
            n_ch_band = sum(
                1 for ce in ch_evs if str(ce["athlete"]) == ath and abs(float(ce["timestamp_sec"]) - ts) <= union_window_sec
            )
            n_hf_band = sum(
                1 for x in highfps_events if str(x["athlete"]) == ath and abs(float(x["timestamp_sec"]) - ts) <= union_window_sec
            )
            same_pts_near = any(
                int(me.get("points", 0) or 0) == h_pts and abs(float(me.get("timestamp_sec", 0.0)) - ts) <= 4.0
                for me in near_base
            )
            if same_pts_near or not (n_ch_band > len(near_base) and n_hf_band > len(near_base)):
                continue
            merged.append({**he, "arb_source": "agreed"})
            added += 1
        merged.sort(key=lambda e: float(e.get("timestamp_sec", 0.0)))
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(merged, cv_ev, trajectory)
        return (pa, pb), clean, {"dual_var_combo_added": added, **sup}

    cfg = arb_config or EventArbitrationConfig()
    if mode == "highfps_direct":
        tagged = [{**e, "arb_source": "highfps_direct"} for e in highfps_events]
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(tagged, cv_ev, trajectory)
        return (pa, pb), clean, {"highfps_events": len(clean), **sup}

    if mode in ("highfps_layer2a_sg", "highfps_blowout_upgrade_or_veto"):
        synth = {"wristband_arm": "right", "events": list(highfps_events)}
        _, k0, st_a = arbitrate_v5_and_neon_events(cv_ev, synth, config=cfg)
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(k0, cv_ev, trajectory)
        if mode == "highfps_blowout_upgrade_or_veto":
            base_tot = int(base_pts[0]) + int(base_pts[1])
            hf_tot = pa + pb
            is_upgrade = hf_tot > base_tot and hf_tot >= 10
            is_low_vis_fix = cv_ev.ref_visible_pct < 65.0 and hf_tot < base_tot
            if not (is_upgrade or is_low_vis_fix):
                return (int(base_pts[0]), int(base_pts[1])), list(base_events), {"kept_base": 1}
        return (pa, pb), clean, {**st_a, **sup}

    if mode in ("highfps_leader_or_cv_combo_union", "highfps_union_combo_all_active"):
        merged = [{**e, "arb_source": str(e.get("arb_source") or "base")} for e in base_events]
        v5_tr = [tr for tr in cv_ev.v4_transitions if int(tr.get("pts", 0) or 0) in VALID_POINT_VALUES]
        added = 0
        for he in highfps_events:
            if not bool(he.get("referee_confirmed")):
                continue
            conf = float(he.get("confidence", 0.0))
            ts = float(he["timestamp_sec"])
            ath = str(he["athlete"])
            arm = "right" if ath == "A" else "left"
            h_pts = int(he["points"])
            side_base = int(base_pts[0]) if ath == "A" else int(base_pts[1])
            cv_corrob = conf >= 0.85 and any(
                str(tr.get("arm") or "").lower() == arm
                and int(tr.get("pts") or 0) == h_pts
                and abs(float(tr.get("t_sec") or 0.0) - ts) <= 6.0
                for tr in v5_tr
            )

            if mode == "highfps_leader_or_cv_combo_union":
                leader_ok = conf >= 0.88 and side_base >= 9
                if not (leader_ok or cv_corrob):
                    continue
            elif not (cv_corrob or (conf >= 0.90 and (side_base >= 2 or cv_ev.ref_visible_pct < 80.0))):
                continue

            # Preserve distinct rapid combos (>2s apart, different point value) while deduplicating echoes
            already = any(
                str(me.get("athlete")) == ath
                and abs(float(me.get("timestamp_sec", 0.0)) - ts) <= union_window_sec
                and (
                    int(me.get("points", 0) or 0) == h_pts
                    or abs(float(me.get("timestamp_sec", 0.0)) - ts) <= 2.0
                )
                for me in base_events
            )
            if not already:
                merged.append({**he, "arb_source": "agreed" if cv_corrob else "highfps_added"})
                added += 1
        merged.sort(key=lambda e: float(e.get("timestamp_sec", 0.0)))
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(merged, cv_ev, trajectory)
        return (pa, pb), clean, {"highfps_union_added": added, **sup}

    raise ValueError(f"Unknown high-FPS VAR fusion mode: {mode}")


# =============================================================================
# Dec10 v7.1 Intelligent Adaptive Sampling VAR (Uncapped 6->14w + 8fps Combos)
# =============================================================================


def compute_adaptive_window_budget(
    cv_ev: CVMatchEvidence,
    neon_events: list[dict[str, Any]],
    carbon_events: list[dict[str, Any]] | None = None,
    state_changes: list[dict[str, Any]] | None = None,
    *,
    normal_max_windows: int = 6,
    normal_max_total_sec: float = 72.0,
    blowout_max_windows: int = 14,
    blowout_max_total_sec: float = 168.0,
) -> dict[str, Any]:
    """Determines strictly causal adaptive window budget (normal 6w/72s vs blowout 14w/168s).

    Uses ONLY blind CV + Tier-2 Neon (+ optional cached Carbon/state_changes) signals.
    Expands dynamically to `blowout_max_windows` when `max(cv_total_pts, l2_total_pts) >= 8`,
    or `n_candidate_bursts >= 5`, or any prolonged scoring raise (`dur >= 5.0s, p_max >= 0.50`)
    is observed.
    """
    cv_tot = int(cv_ev.cv_pts_a) + int(cv_ev.cv_pts_b)
    na, nb = sum_event_points(neon_events)
    l2_tot = na + nb
    max_cv_l2 = max(cv_tot, l2_tot)

    prolonged_raises = [
        cl
        for cl in cv_ev.candidate_raises
        if (float(cl.t_end) - float(cl.t_start)) >= 5.0 and float(cl.p_points_max) >= 0.50
    ]
    probe_windows = propose_agentic_candidate_windows(
        cv_ev,
        neon_events,
        carbon_events=carbon_events,
        state_changes=state_changes,
        max_windows=blowout_max_windows,
        max_total_sec=blowout_max_total_sec,
    )
    n_bursts = len(probe_windows)
    is_blowout = (max_cv_l2 >= 8) or (n_bursts >= 5) or (len(prolonged_raises) >= 1)
    if is_blowout:
        windows = probe_windows
        max_w = blowout_max_windows
        max_s = blowout_max_total_sec
    else:
        windows = propose_agentic_candidate_windows(
            cv_ev,
            neon_events,
            carbon_events=carbon_events,
            state_changes=state_changes,
            max_windows=normal_max_windows,
            max_total_sec=normal_max_total_sec,
        )
        max_w = normal_max_windows
        max_s = normal_max_total_sec

    return {
        "is_blowout_budget": is_blowout,
        "max_windows": max_w,
        "max_total_sec": max_s,
        "max_cv_l2_pts": max_cv_l2,
        "n_candidate_bursts": n_bursts,
        "n_prolonged_raises": len(prolonged_raises),
        "max_prolonged_raise_sec": round(
            max(((float(c.t_end) - float(c.t_start)) for c in prolonged_raises), default=0.0), 2
        ),
        "windows": windows,
    }


def select_rapid_combo_windows(
    cv_ev: CVMatchEvidence,
    neon_events: list[dict[str, Any]],
    windows: list[dict[str, Any]],
    carbon_events: list[dict[str, Any]] | None = None,
    *,
    min_gap_sec: float = 1.5,
    max_gap_sec: float = 8.0,
    prolonged_raise_sec: float = 5.0,
    max_combo_windows: int = 5,
) -> list[dict[str, Any]]:
    """Identifies candidate windows needing 8fps micro-zoom for rapid combos or prolonged raises.

    Strictly causal: triggers when either (a) >= 2 distinct same-source scoring bursts
    (`v5/v7`, `neon`, `carbon`) are separated by `[min_gap_sec, max_gap_sec]` (`< 8s` apart),
    or (b) a prolonged scoring raise (`dur >= prolonged_raise_sec`, `p_points_max >= 0.50`)
    overlaps the window.
    """
    src_lists = [
        sorted(
            float(tr["t_sec"])
            for tr in cv_ev.v4_transitions
            if int(tr.get("pts", 0) or 0) in VALID_POINT_VALUES
        ),
        sorted(float(ne["timestamp_sec"]) for ne in neon_events),
        sorted(float(ce["timestamp_sec"]) for ce in (carbon_events or [])),
    ]
    rapid_pairs: list[tuple[float, float]] = []
    for ts_list in src_lists:
        for i in range(len(ts_list) - 1):
            dt = ts_list[i + 1] - ts_list[i]
            if min_gap_sec <= dt <= max_gap_sec:
                rapid_pairs.append((ts_list[i], ts_list[i + 1]))

    prolonged_spans = [
        (float(cl.t_start), float(cl.t_end))
        for cl in cv_ev.candidate_raises
        if (float(cl.t_end) - float(cl.t_start)) >= prolonged_raise_sec
        and float(cl.p_points_max) >= 0.50
    ]

    flagged: list[dict[str, Any]] = []
    for w in windows:
        t0, t1 = float(w["t0"]), float(w["t1"])
        has_pair = any(a <= t1 and b >= t0 for a, b in rapid_pairs)
        has_prol = any(a <= t1 and b >= t0 for a, b in prolonged_spans)
        if has_pair or has_prol:
            reason = "pair+prolonged" if (has_pair and has_prol) else ("prolonged" if has_prol else "rapid_pair")
            flagged.append({**w, "combo_reason": reason})

    if len(flagged) > max_combo_windows:
        flagged.sort(key=lambda w: -float(w.get("priority", 0.0)))
        flagged = sorted(flagged[:max_combo_windows], key=lambda w: float(w["t0"]))
    return flagged


def compute_tier5_adaptive_risk_score(
    cv_ev: CVMatchEvidence,
    precall_features: PreCallCVFeatures,
    neon_sanitized_events: list[dict[str, Any]],
    t3_pts: tuple[int, int],
    *,
    disputes: list[dict[str, Any]] | None = None,
    trajectory: Any | None = None,
    state_changes: list[dict[str, Any]] | None = None,
) -> tuple[float, list[str]]:
    """Widened strictly causal Tier-5 blowout escalation router (zero ground-truth access).

    Extends `compute_tier4_causal_risk_score` with blind blowout under-count indicators:
    prolonged continuous referee arm raises (`>= 5s` / `>= 10s`), CV vs L2 agreed point-value
    disagreements (`+4` vs `+2`), high raise-episode volume on long active matches, unmatched
    CV raise surplus vs L2 event count, and fast-paced active bouts with scoring state changes.
    """
    base_risk, reasons = compute_tier4_causal_risk_score(
        cv_ev, precall_features, neon_sanitized_events, t3_pts, trajectory
    )
    reasons = list(reasons)
    cv_tot = int(cv_ev.cv_pts_a) + int(cv_ev.cv_pts_b)
    na, nb = sum_event_points(neon_sanitized_events)
    max_cv_l2 = max(cv_tot, na + nb)

    prolonged = [
        cl
        for cl in cv_ev.candidate_raises
        if (float(cl.t_end) - float(cl.t_start)) >= 5.0 and float(cl.p_points_max) >= 0.50
    ]
    max_prol_dur = max(((float(c.t_end) - float(c.t_start)) for c in prolonged), default=0.0)
    n_val_dis = sum(1 for d in (disputes or []) if d.get("dispute_kind") == "agreed_val_disagree")
    n_fx2_25 = sum(1 for c in cv_ev.candidate_raises if float(c.p_points_max) >= 0.25)
    raise_gap = max(0, n_fx2_25 - len(neon_sanitized_events))
    dur_min = max(float(cv_ev.duration_sec) / 60.0, 1.0)
    ppm = float(max_cv_l2) / dur_min
    n_sc_score = sum(
        1
        for s in (state_changes or [])
        if str(s.get("transition_type") or "").strip().lower() in _SCORING_STATE_TRANSITIONS
    )

    extra = 0.0
    if max_cv_l2 >= 6 and max_prol_dur >= 5.0:
        extra += 2.5
        reasons.append(f"prolonged_raise({max_prol_dur:.1f}s)")
    if max_cv_l2 >= 6 and max_prol_dur >= 10.0:
        extra += 1.5
        reasons.append("mega_prolonged_raise")
    if max_cv_l2 >= 6 and n_val_dis >= 1:
        extra += 2.8
        reasons.append(f"val_disagree({n_val_dis})")
    if max_cv_l2 >= 6 and cv_ev.n_episodes >= 25 and float(cv_ev.duration_sec) >= 300.0:
        extra += 2.0
        reasons.append(f"long_active_ep({cv_ev.n_episodes})")
    if max_cv_l2 >= 6 and raise_gap >= 1:
        extra += 0.75 * float(min(raise_gap, 4))
        reasons.append(f"raise_surplus({raise_gap})")
    if max_cv_l2 >= 7 and ppm >= 2.0 and n_sc_score >= 3:
        extra += 2.0
        reasons.append(f"fast_pace_states({ppm:.1f}ppm)")

    return round(base_risk + extra, 4), reasons


def build_adaptive_highfps_var_prompt(
    cv_ev: CVMatchEvidence,
    windows: list[dict[str, Any]],
    window_reel_map: list[dict[str, Any]],
    identity_header: dict[str, str],
    neon_events: list[dict[str, Any]],
    carbon_events: list[dict[str, Any]] | None = None,
    *,
    fps: int = 5,
    combo_window_idxs: set[int] | None = None,
) -> str:
    """Builds the adaptive 5fps/8fps composite referee-zoom prompt with prolonged-raise combo focus."""
    base_prompt = build_agentic_highfps_var_prompt(
        cv_ev,
        windows,
        window_reel_map,
        identity_header,
        neon_events,
        carbon_events=carbon_events,
        fps=fps,
    )
    frame_ms = round(1000.0 / max(1, int(fps)))
    combo_note = ""
    if combo_window_idxs:
        tags = ", ".join(f"W{i}" for i in sorted(combo_window_idxs))
        combo_note = (
            f"\nHIGH-PRIORITY RAPID-COMBO / PROLONGED-RAISE WINDOWS ({tags}, {frame_ms}ms spacing):\n"
            "- In these flagged windows, the referee holds their arm up for >=5s or flashes consecutive "
            "scoring signals <8s apart (such as +2 sweep -> +3 pass -> +4 mount -> +4 back_control).\n"
            "- Inspect EVERY frame across the entire raised-arm duration on the LEFT zoomed panel: if "
            "the referee's finger count changes (2->3, 2->4, 3->4) or drops briefly for 0.2s-0.6s and "
            "re-raises for a new stabilized position (e.g. mount to back control +4 -> +4), emit EACH "
            "distinct scoring transition as its own chronological event!\n"
        )
    return base_prompt.replace("200ms frame spacing", f"{frame_ms}ms frame spacing") + combo_note


def merge_adaptive_var_events(
    prior_events: list[dict[str, Any]],
    new_events: list[dict[str, Any]],
    new_windows: list[dict[str, Any]],
    *,
    new_fps: int = 5,
    prior_fps: int = 5,
    dedup_window_sec: float = 3.5,
) -> list[dict[str, Any]]:
    """Merges cached 5fps VAR events with incremental uncapped/8fps VAR events cleanly.

    Inside any window re-inspected at strictly higher fps (`new_fps > prior_fps`), the
    higher-fps micro-zoom events supersede prior lower-fps events for that window so rapid
    combo splits (`+3` -> `+3, +4`) are preserved without echo duplication. Outside upgraded
    windows, prior cached events are preserved untouched and newly unlocked delta events are
    appended with same-athlete identical-point deduplication.
    """
    supersede_spans = (
        [(float(w["t0"]) - 1.0, float(w["t1"]) + 1.0) for w in new_windows]
        if int(new_fps) > int(prior_fps)
        else []
    )
    kept: list[dict[str, Any]] = []
    for pe in prior_events:
        ts = float(pe.get("timestamp_sec", 0.0))
        if any(a <= ts <= b for a, b in supersede_spans):
            continue
        kept.append({**pe, "var_fps": int(pe.get("var_fps") or prior_fps)})

    for ne in new_events:
        ts = float(ne.get("timestamp_sec", 0.0))
        ath = str(ne.get("athlete") or "").upper()
        pts = int(ne.get("points", 0) or 0)
        dup_idx: int | None = None
        for i, ke in enumerate(kept):
            if str(ke.get("athlete") or "").upper() != ath:
                continue
            dt = abs(float(ke.get("timestamp_sec", 0.0)) - ts)
            if dt <= dedup_window_sec and int(ke.get("points", 0) or 0) == pts:
                dup_idx = i
                break
        tagged = {**ne, "var_fps": int(new_fps)}
        if dup_idx is not None:
            if float(ne.get("confidence", 0.0)) >= float(kept[dup_idx].get("confidence", 0.0)):
                kept[dup_idx] = tagged
        else:
            kept.append(tagged)

    kept.sort(key=lambda e: (float(e.get("timestamp_sec", 0.0)), -int(e.get("points", 0))))
    return kept


def plan_adaptive_var_windows(
    cv_ev: CVMatchEvidence,
    neon_events: list[dict[str, Any]],
    *,
    carbon_events: list[dict[str, Any]] | None = None,
    state_changes: list[dict[str, Any]] | None = None,
    prior_cached: dict[str, Any] | None = None,
    base_fps: int = 5,
    combo_fps: int = 8,
    max_8fps_total_sec: float = 90.0,
) -> dict[str, Any]:
    """Plans zero-waste incremental adaptive windows and target FPS (5fps vs 8fps) for one match."""
    budget = compute_adaptive_window_budget(
        cv_ev, neon_events, carbon_events=carbon_events, state_changes=state_changes
    )
    all_windows: list[dict[str, Any]] = list(budget["windows"])
    combo_windows = select_rapid_combo_windows(
        cv_ev, neon_events, all_windows, carbon_events=carbon_events
    )
    combo_orig_idxs = {int(w["window_idx"]) for w in combo_windows}
    prior_wins = list((prior_cached or {}).get("windows") or [])

    delta_windows = [
        w
        for w in all_windows
        if not any(
            float(cw["t0"]) - 2.0 <= 0.5 * (float(w["t0"]) + float(w["t1"])) <= float(cw["t1"]) + 2.0
            for cw in prior_wins
        )
    ]

    if prior_cached is None:
        target_windows = all_windows
        plan_kind = "new_uncapped" if budget["is_blowout_budget"] else "new_standard"
    elif (budget["max_cv_l2_pts"] >= 10 or budget["n_prolonged_raises"] >= 1) and (
        delta_windows or combo_windows
    ):
        t_ids = {int(w["window_idx"]) for w in delta_windows} | combo_orig_idxs
        target_windows = [w for w in all_windows if int(w["window_idx"]) in t_ids]
        if delta_windows and combo_windows:
            plan_kind = "delta_plus_8fps"
        elif combo_windows:
            plan_kind = "combo_8fps_only"
        else:
            plan_kind = "delta_uncapped_only"
    else:
        target_windows = []
        plan_kind = "reuse_prior_cache"

    # Re-index target windows 0..k-1 while tracking which ones are combo windows
    reindexed: list[dict[str, Any]] = []
    target_combo_idxs: set[int] = set()
    for w in target_windows:
        new_i = len(reindexed)
        if int(w["window_idx"]) in combo_orig_idxs:
            target_combo_idxs.add(new_i)
        reindexed.append({**w, "window_idx": new_i})

    tot_sec = round(sum(float(w["t1"]) - float(w["t0"]) for w in reindexed), 2)
    chosen_fps = (
        int(combo_fps)
        if (target_combo_idxs and tot_sec <= float(max_8fps_total_sec))
        else int(base_fps)
    )
    return {
        "plan_kind": plan_kind,
        "budget": budget,
        "all_windows": all_windows,
        "target_windows": reindexed,
        "target_combo_idxs": sorted(target_combo_idxs),
        "n_delta_windows": len(delta_windows),
        "n_combo_windows": len(combo_windows),
        "target_total_sec": tot_sec,
        "chosen_fps": chosen_fps if reindexed else int((prior_cached or {}).get("fps") or base_fps),
        "needs_api_call": len(reindexed) > 0,
    }


def run_adaptive_highfps_var(
    record: dict[str, Any],
    cv_ev: CVMatchEvidence,
    identity_header: dict[str, str],
    neon_events: list[dict[str, Any]],
    *,
    fx_dir: Path,
    cache_dir: Path,
    client: Any,
    prior_hf5_cache_dir: Path | None = None,
    carbon_events: list[dict[str, Any]] | None = None,
    state_changes: list[dict[str, Any]] | None = None,
    model: str = "gemini-4-neon",
    base_fps: int = 5,
    combo_fps: int = 8,
    media_resolution: str = "medium",
    thinking_level: str = "high",
    service_tier: str = "standard",
    budget_guard: BudgetGuard | None = None,
    sample_frame_path: Path | None = None,
    force_refresh: bool = False,
    allow_heldout: bool = False,
) -> dict[str, Any]:
    """Runs Dec10 v7.1 Intelligent Adaptive Sampling VAR (uncapped 6->14w + 8fps rapid combos).

    Reuses `prior_hf5_cache_dir` so API spend goes strictly to newly unlocked blowout windows
    and 8fps micro-zoom rapid-combo windows. Enforces strict masked-video zero-leakage and
    cleanup in `finally:`.
    """
    if allow_heldout:
        if record.get("leakage_check_passed") is not True:
            raise ValueError(
                f"Zero-leakage violation: leakage_check_passed is not True for {record.get('match_id')}."
            )
        safe_uri = assert_masked_uri(str(record.get("gcs_masked_uri") or ""))
        if not safe_uri.startswith("gs://"):
            raise ValueError(f"Expected gs:// masked URI, got {safe_uri!r}.")
    else:
        assert_not_dec10_heldout(record)
        safe_uri = assert_masked_calibration_record(record)

    match_id = str(record["match_id"])
    cache_path = cache_dir / f"{match_id}.json"
    if cache_path.is_file() and not force_refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached["from_cache"] = True
        return cached

    prior_cached: dict[str, Any] | None = None
    if prior_hf5_cache_dir is not None:
        pp = prior_hf5_cache_dir / f"{match_id}.json"
        if pp.is_file():
            prior_cached = json.loads(pp.read_text(encoding="utf-8"))

    plan = plan_adaptive_var_windows(
        cv_ev,
        neon_events,
        carbon_events=carbon_events,
        state_changes=state_changes,
        prior_cached=prior_cached,
        base_fps=base_fps,
        combo_fps=combo_fps,
    )

    if not plan["needs_api_call"] and prior_cached is not None:
        reused = {
            **prior_cached,
            "mode": "adaptive_highfps_var_v71",
            "plan_kind": plan["plan_kind"],
            "is_blowout_budget": bool(plan["budget"]["is_blowout_budget"]),
            "n_all_windows": len(plan["all_windows"]),
            "used_8fps": False,
            "incremental_cost_pricing_table_usd": 0.0,
            "incremental_cost_conservative_usd": 0.0,
            "reused_prior_cache": True,
            "from_cache": False,
        }
        _atomic_write_json(cache_path, reused)
        return reused

    chosen_fps = int(plan["chosen_fps"])
    target_windows = list(plan["target_windows"])
    combo_idxs = set(plan["target_combo_idxs"])
    if budget_guard is not None:
        reserve = 0.09 if (service_tier or "").strip().lower() == "flex" else 0.16
        budget_guard.check_can_spend(reserve_usd=reserve)

    ref_tracks = load_fx2_referee_boxes(match_id, fx_dir)
    t_match0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"rm_avar_{match_id[:12]}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        raw_dl_path = tmp_dir / "masked_src.mp4"
        reel_path = tmp_dir / f"composite_{chosen_fps}fps_noaudio.mp4"
        up_name = ""
        try:
            download_masked_gcs_video(safe_uri, raw_dl_path)
            reel_meta = render_composite_refzoom_reel_5fps(
                raw_dl_path,
                reel_path,
                target_windows,
                ref_tracks,
                fps=chosen_fps,
                save_sample_frame_path=sample_frame_path,
            )
            with contextlib.suppress(OSError):
                raw_dl_path.unlink()

            prompt = build_adaptive_highfps_var_prompt(
                cv_ev,
                target_windows,
                reel_meta["window_reel_map"],
                identity_header,
                neon_events,
                carbon_events=carbon_events,
                fps=chosen_fps,
                combo_window_idxs=combo_idxs,
            )

            t_api0 = time.perf_counter()
            uploaded = _upload_wait_active(client, reel_path)
            up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
            up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

            req_tier = (service_tier or "standard").strip().lower()
            actual_tier = req_tier if req_tier in ("flex", "priority") else "standard"

            video_input: dict[str, Any] = {
                "type": "video",
                "uri": up_uri,
                "mime_type": "video/mp4",
                "processing": {"fps": float(chosen_fps), "content_layers": ["frames"]},
                "resolution": (media_resolution or "medium").strip().lower(),
            }
            kwargs: dict[str, Any] = {
                "model": model,
                "input": [video_input, {"type": "text", "text": prompt}],
                "generation_config": {
                    "temperature": 0.1,
                    "thinking_level": (thinking_level or "high").strip().lower(),
                },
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
                        raise RuntimeError(f"Adaptive VAR interaction {cur_id} terminated status={st}")
                    if time.monotonic() >= dl:
                        raise TimeoutError(f"Adaptive VAR interaction {cur_id} timed out")
                    time.sleep(3.0)
                    inter = _call_with_retries(lambda _id=cur_id: client.interactions.get(id=_id))
                    st = str(_interaction_field(inter, "status") or "").strip().lower()
                return inter

            try:
                poll_s = 150.0 if actual_tier == "flex" else 600.0
                interaction = _submit_and_poll(kwargs, poll_s)
            except Exception as exc:
                if actual_tier == "flex":
                    logger.warning(
                        "Adaptive VAR flex tier failed/timed out on %s (%s); retrying on standard.",
                        match_id,
                        exc,
                    )
                    std_kwargs = {k: v for k, v in kwargs.items() if k != "service_tier"}
                    actual_tier = "standard"
                    interaction = _submit_and_poll(std_kwargs, 600.0)
                else:
                    raise

            api_latency_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
            raw_text = extract_interaction_text(interaction)
            in_tok, out_tok, th_tok = extract_interaction_usage(interaction)
            parsed = parse_json_lenient(raw_text)
            new_sanitized = sanitize_carbon_events(parsed, cv_ev.duration_sec)

            if budget_guard is not None:
                costs = budget_guard.record_usage(model, in_tok, out_tok, th_tok, service_tier=actual_tier)
            else:
                pr = get_model_pricing(model)
                mult = 0.5 if actual_tier in ("flex", "deferred") else 1.0
                costs = {
                    "estimated_cost_usd": estimate_gemini_cost_usd(model, in_tok, out_tok, actual_tier),
                    "pricing_table_cost_usd": round(
                        mult
                        * (
                            (in_tok / 1_000_000.0) * pr.input_usd_per_1m_tokens
                            + (out_tok / 1_000_000.0) * pr.output_usd_per_1m_tokens
                        ),
                        6,
                    ),
                }

            prior_evs = list((prior_cached or {}).get("sanitized_events") or [])
            prior_fps = int((prior_cached or {}).get("fps") or base_fps)
            merged_events = (
                merge_adaptive_var_events(
                    prior_evs,
                    new_sanitized,
                    target_windows,
                    new_fps=chosen_fps,
                    prior_fps=prior_fps,
                )
                if prior_cached is not None
                else [{**e, "var_fps": chosen_fps} for e in new_sanitized]
            )

            prior_tbl = float((prior_cached or {}).get("pricing_table_cost_usd", 0.0))
            prior_cons = float((prior_cached or {}).get("estimated_cost_usd", 0.0))
            result = {
                "match_id": match_id,
                "mode": "adaptive_highfps_var_v71",
                "plan_kind": plan["plan_kind"],
                "gcs_masked_uri": safe_uri,
                "model": model,
                "fps": chosen_fps,
                "used_8fps": chosen_fps >= int(combo_fps),
                "is_blowout_budget": bool(plan["budget"]["is_blowout_budget"]),
                "n_all_windows": len(plan["all_windows"]),
                "n_target_windows": len(target_windows),
                "target_combo_idxs": sorted(combo_idxs),
                "media_resolution": (media_resolution or "medium").strip().lower(),
                "thinking_level": (thinking_level or "high").strip().lower(),
                "service_tier": actual_tier,
                "windows": plan["all_windows"],
                "target_windows": target_windows,
                "reel_meta": reel_meta,
                "identity_header": identity_header,
                "latency_ms": round((time.perf_counter() - t_match0) * 1000.0, 2),
                "api_latency_ms": api_latency_ms,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "thought_tokens": th_tok,
                "incremental_cost_conservative_usd": costs["estimated_cost_usd"],
                "incremental_cost_pricing_table_usd": costs["pricing_table_cost_usd"],
                "estimated_cost_usd": round(prior_cons + costs["estimated_cost_usd"], 6),
                "pricing_table_cost_usd": round(prior_tbl + costs["pricing_table_cost_usd"], 6),
                "raw_parsed": parsed,
                "new_sanitized_events": new_sanitized,
                "sanitized_events": merged_events,
                "reused_prior_cache": prior_cached is not None,
                "from_cache": False,
            }
            _atomic_write_json(cache_path, result)
            return result
        finally:
            if up_name:
                with contextlib.suppress(Exception):
                    client.files.delete(name=up_name)
            for p in (raw_dl_path, reel_path):
                with contextlib.suppress(OSError):
                    if p.exists():
                        p.unlink()


def fuse_adaptive_highfps_var_with_stack(
    cv_ev: CVMatchEvidence,
    base_pts: tuple[int, int],
    base_events: list[dict[str, Any]],
    adaptive_var_result: dict[str, Any],
    trajectory: Any | None = None,
    *,
    mode: str = "adaptive_uncapped_combo_union",
    chunked_events: list[dict[str, Any]] | None = None,
    arb_config: EventArbitrationConfig | None = None,
    union_window_sec: float = 8.0,
) -> tuple[tuple[int, int], list[dict[str, Any]], dict[str, int]]:
    """Fuses Dec10 v7.1 adaptive 5-8fps uncapped VAR events onto a base stack under IBJJF legality.

    Modes:
    - All modes from `fuse_highfps_var_with_stack` (`noop_keep_base`, `highfps_dual_var_combo_rescue`,
      `highfps_leader_or_cv_combo_union`, `highfps_layer2a_sg`, `highfps_direct`, etc.).
    - `adaptive_uncapped_combo_union`: starts from `highfps_dual_var_combo_rescue` and additionally
      appends high-confidence (`>= 0.92`, `referee_confirmed`) events discovered by `8 fps` micro-zoom
      or uncapped blowout reels (`n_all_windows >= 7`) on an active scoring athlete (`base_pts[ath] >= 6`),
      preserving distinct rapid combo chains (`> 1.5s` apart or inside an 8fps prolonged raise).
    - `adaptive_uncapped_or_new_blowout_union`: extends `adaptive_uncapped_combo_union` to newly
      escalated matches without 2fps chunks (`not chunked_events`) when `8 fps` or uncapped `5 fps`
      detects high-confidence (`>= 0.92`) referee-confirmed events on an active scorer (`base_pts[ath] >= 4`).
    - `adaptive_direct_uncapped_blowout`: adopts `highfps_layer2a_sg` directly on uncapped blowout
      matches (`n_all_windows >= 7` or `used_8fps`) when adaptive VAR recovers strictly more points
      (`hf_tot > base_tot` and `hf_tot >= 10`), else falls back to `highfps_dual_var_combo_rescue`.
    - `adaptive_direct_if_7plus_windows`: directly adopts `highfps_direct` + state graph when
      `n_all_windows >= 7`, else falls back to `highfps_dual_var_combo_rescue`.
    """
    hf_events = list(adaptive_var_result.get("sanitized_events") or [])
    n_all_w = int(adaptive_var_result.get("n_all_windows") or len(adaptive_var_result.get("windows") or []))
    used_8fps = bool(adaptive_var_result.get("used_8fps", False))

    if mode in (
        "noop_keep_base",
        "highfps_dual_var_combo_rescue",
        "highfps_leader_or_cv_combo_union",
        "highfps_union_combo_all_active",
        "highfps_blowout_upgrade_or_veto",
        "highfps_layer2a_sg",
        "highfps_direct",
    ):
        return fuse_highfps_var_with_stack(
            cv_ev,
            base_pts,
            base_events,
            hf_events,
            trajectory,
            mode=mode,
            chunked_events=chunked_events,
            arb_config=arb_config,
            union_window_sec=union_window_sec,
        )

    if mode in ("adaptive_uncapped_combo_union", "adaptive_uncapped_or_new_blowout_union"):
        # Step 1: Apply proven zero-regression dual-VAR combo rescue first
        (cur_a, cur_b), cur_evs, st_dual = fuse_highfps_var_with_stack(
            cv_ev,
            base_pts,
            base_events,
            hf_events,
            trajectory,
            mode="highfps_dual_var_combo_rescue",
            chunked_events=chunked_events,
            arb_config=arb_config,
            union_window_sec=union_window_sec,
        )
        hf_a, hf_b = sum_event_points(hf_events)
        merged = [{**e, "arb_source": str(e.get("arb_source") or "base")} for e in cur_evs]
        added = 0
        refined = 0
        has_chunked = bool(chunked_events)
        cv_tr = [tr for tr in cv_ev.v4_transitions if int(tr.get("pts", 0) or 0) in VALID_POINT_VALUES]
        prolonged_spans = [
            (float(cl.t_start) - 2.0, float(cl.t_end) + 2.0)
            for cl in cv_ev.candidate_raises
            if (float(cl.t_end) - float(cl.t_start)) >= 5.0 and float(cl.p_points_max) >= 0.50
        ]
        for he in hf_events:
            if not bool(he.get("referee_confirmed")):
                continue
            conf = float(he.get("confidence", 0.0))
            ts = float(he["timestamp_sec"])
            ath = str(he["athlete"])
            arm = "right" if ath == "A" else "left"
            h_pts = int(he["points"])
            ev_fps = int(he.get("var_fps") or adaptive_var_result.get("fps") or 5)
            side_base = int(cur_a) if ath == "A" else int(cur_b)
            side_hf = int(hf_a) if ath == "A" else int(hf_b)
            # Anti-double-count monotonicity invariant: never add points to a side when
            # adaptive VAR's own total for that side is already <= current stack total.
            if side_hf <= side_base:
                continue
            side_cv = int(cv_ev.cv_pts_a) if ath == "A" else int(cv_ev.cv_pts_b)
            in_prolonged = any(a <= ts <= b for a, b in prolonged_spans)
            cv_corrob = (side_cv > side_base) and conf >= 0.85 and any(
                str(tr.get("arm") or "").lower() == arm
                and int(tr.get("pts") or 0) == h_pts
                and abs(float(tr.get("t_sec") or 0.0) - ts) <= 6.0
                for tr in cv_tr
            )
            cv_corrob_any_pts = (side_cv > side_base) and conf >= 0.90 and any(
                str(tr.get("arm") or "").lower() == arm
                and abs(float(tr.get("t_sec") or 0.0) - ts) <= 6.0
                for tr in cv_tr
            )

            # Qualification: strictly causal 2-way multimodal or 8fps prolonged-raise evidence.
            # Never allow a lone uncorroborated 5fps event to override unanimous CV + Neon.
            qual_8fps_combo = (ev_fps >= 8) and (conf >= 0.92) and (side_base >= 6 or (in_prolonged and side_base >= 4))
            qual_new_escalated = (
                mode == "adaptive_uncapped_or_new_blowout_union"
                and (not has_chunked)
                and (
                    cv_corrob
                    or cv_corrob_any_pts
                    or ((ev_fps >= 8) and (conf >= 0.92) and (side_base >= 4) and in_prolonged)
                )
            )
            if not (qual_8fps_combo or qual_new_escalated):
                continue

            # Check if 8fps micro-zoom refines a point value on the NEAREST existing prolonged-raise event
            if ev_fps >= 8 and in_prolonged and conf >= 0.94:
                upgraded_idx: int | None = None
                best_dt = 2.5
                for idx_m, me in enumerate(merged):
                    if str(me.get("athlete")) != ath:
                        continue
                    dt = abs(float(me.get("timestamp_sec", 0.0)) - ts)
                    if dt <= best_dt:
                        best_dt = dt
                        upgraded_idx = idx_m
                if upgraded_idx is not None and int(merged[upgraded_idx].get("points", 0) or 0) < h_pts:
                    merged[upgraded_idx] = {**merged[upgraded_idx], "points": h_pts, "arb_source": "agreed"}
                    refined += 1
                    continue

            h_type = str(he.get("event_type") or "").lower()
            already = any(
                str(me.get("athlete")) == ath
                and abs(float(me.get("timestamp_sec", 0.0)) - ts) <= union_window_sec
                and (
                    (
                        int(me.get("points", 0) or 0) == h_pts
                        and not (
                            ev_fps >= 8
                            and abs(float(me.get("timestamp_sec", 0.0)) - ts) >= 3.0
                            and str(me.get("event_type") or "").lower() != h_type
                            and h_pts == 4
                        )
                    )
                    or abs(float(me.get("timestamp_sec", 0.0)) - ts) <= 1.8
                    or (not in_prolonged and ev_fps < 8 and not cv_corrob)
                )
                for me in cur_evs
            )
            if not already:
                merged.append({**he, "arb_source": "agreed" if (cv_corrob or (ev_fps >= 8 and in_prolonged)) else "adaptive_added"})
                added += 1

        if added == 0 and refined == 0:
            return (cur_a, cur_b), cur_evs, {**st_dual, "adaptive_added": 0, "adaptive_refined": 0}
        merged.sort(key=lambda e: float(e.get("timestamp_sec", 0.0)))
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(merged, cv_ev, trajectory)
        return (pa, pb), clean, {**st_dual, "adaptive_added": added, "adaptive_refined": refined, **sup}

    if mode == "adaptive_direct_uncapped_blowout":
        if n_all_w >= 7 or used_8fps:
            (pa, pb), clean, st = fuse_highfps_var_with_stack(
                cv_ev,
                base_pts,
                base_events,
                hf_events,
                trajectory,
                mode="highfps_layer2a_sg",
                arb_config=arb_config,
            )
            if (pa + pb) > (int(base_pts[0]) + int(base_pts[1])) and (pa + pb) >= 10:
                return (pa, pb), clean, {"direct_uncapped_adopted": 1, **st}
        return fuse_highfps_var_with_stack(
            cv_ev,
            base_pts,
            base_events,
            hf_events,
            trajectory,
            mode="highfps_dual_var_combo_rescue",
            chunked_events=chunked_events,
            arb_config=arb_config,
            union_window_sec=union_window_sec,
        )

    if mode == "adaptive_direct_if_7plus_windows":
        if n_all_w >= 7:
            return fuse_highfps_var_with_stack(
                cv_ev,
                base_pts,
                base_events,
                hf_events,
                trajectory,
                mode="highfps_direct",
                arb_config=arb_config,
            )
        return fuse_highfps_var_with_stack(
            cv_ev,
            base_pts,
            base_events,
            hf_events,
            trajectory,
            mode="highfps_dual_var_combo_rescue",
            chunked_events=chunked_events,
            arb_config=arb_config,
            union_window_sec=union_window_sec,
        )

    raise ValueError(f"Unknown adaptive high-FPS VAR fusion mode: {mode}")
