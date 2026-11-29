"""RollMetrics Eval v2 Tier 1: Temporal Action-Clip Benchmark (`rollmetrics-clips-v1`) schema & kappa metrics."""

from __future__ import annotations

from collections import Counter
from typing import Literal

from pydantic import BaseModel, Field

ClipEventClass = Literal[
    "takedown",
    "sweep",
    "guard_pass",
    "knee_on_belly",
    "mount",
    "back_take",
    "back_control_hooks",
    "submission_attempt",
    "no_score_scramble",
    "advantage_near_miss",
]

HardSliceTag = Literal[
    "3s_near_miss",
    "strict_hooks_or_kob",
    "matching_uniform_occlusion",
    "high_tempo_burst",
    "identity_swap_risk",
]


class RefereeVote(BaseModel):
    """Blind independent ruling from one IBJJF referee or black-belt coach."""

    referee_id: str
    event_class: ClipEventClass
    athlete: Literal["A", "B", "none"] = "A"
    ibjjf_points: int = Field(default=0, ge=0, le=4)
    ibjjf_advantage: int = Field(default=0, ge=0, le=1)
    hold_duration_sec: float = Field(default=0.0, ge=0.0)
    notes: str = ""


class TemporalClipEntry(BaseModel):
    """Single 3-10s scoreboard-masked action clip in `rollmetrics-clips-v1`."""

    clip_id: str
    match_id: str
    video_id: str
    url: str
    split: Literal["calibration", "dev", "heldout"] = "calibration"
    overlay_preset: str = "flograppling_lower_bar"
    clip_start_sec: float = Field(..., ge=0.0)
    clip_end_sec: float = Field(..., gt=0.0)
    t_entry_sec: float = Field(..., ge=0.0)
    t_stabilized_sec: float | None = Field(default=None, ge=0.0)
    hold_duration_sec: float = Field(default=0.0, ge=0.0)
    event_class: ClipEventClass
    athlete: Literal["A", "B", "none"] = "A"
    ibjjf_points: int = Field(default=0, ge=0, le=4)
    ibjjf_advantage: int = Field(default=0, ge=0, le=1)
    hard_slice_tags: list[HardSliceTag] = Field(default_factory=list)
    referee_votes: list[RefereeVote] = Field(default_factory=list)
    consensus_status: Literal["unanimous", "majority", "disputed", "unreviewed"] = "unreviewed"
    leakage_verified: bool = False


def compute_cohen_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Computes pairwise Cohen's kappa between two raters over aligned clip labels."""
    if not labels_a or len(labels_a) != len(labels_b):
        raise ValueError("labels_a and labels_b must be non-empty and equal length")
    n = len(labels_a)
    p_o = sum(a == b for a, b in zip(labels_a, labels_b, strict=True)) / n
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    cats = set(ca) | set(cb)
    p_e = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    if p_e >= 1.0:
        return 1.0 if p_o >= 1.0 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def compute_fleiss_kappa(ratings_per_item: list[list[str]]) -> float:
    """Computes Fleiss' kappa for N items each rated independently by k raters."""
    if not ratings_per_item:
        raise ValueError("ratings_per_item must be non-empty")
    k = len(ratings_per_item[0])
    if k < 2:
        raise ValueError("Fleiss' kappa requires at least 2 raters per item")
    if any(len(row) != k for row in ratings_per_item):
        raise ValueError("Every item must have the same number of rater votes")

    n_items = len(ratings_per_item)
    cats = sorted({lbl for row in ratings_per_item for lbl in row})
    cat_counts: Counter[str] = Counter()
    p_i_sum = 0.0
    for row in ratings_per_item:
        c = Counter(row)
        cat_counts.update(c)
        p_i = (sum(v * v for v in c.values()) - k) / (k * (k - 1))
        p_i_sum += p_i

    p_bar = p_i_sum / n_items
    p_e = sum((cat_counts[cat] / (n_items * k)) ** 2 for cat in cats)
    if p_e >= 1.0:
        return 1.0 if p_bar >= 1.0 else 0.0
    return round((p_bar - p_e) / (1.0 - p_e), 4)


def classify_consensus_status(votes: list[RefereeVote]) -> Literal["unanimous", "majority", "disputed", "unreviewed"]:
    """Assigns consensus tier based on independent referee event_class + athlete agreement."""
    if not votes:
        return "unreviewed"
    sigs = [f"{v.event_class}:{v.athlete}" for v in votes]
    _, top_cnt = Counter(sigs).most_common(1)[0]
    if top_cnt == len(votes):
        return "unanimous"
    if top_cnt > len(votes) / 2.0:
        return "majority"
    return "disputed"
