"""Strictly nested calibrated event-level multi-voter meta-combiner for IBJJF scoring.

Combines independent cached perception voters (Pure-CV v5/v7/v8, Layer-2 Neon,
Layer-3 Carbon, gemini-decision-1 V2, Targeted 8 fps Dispute Zoom, Adaptive 5-8 fps
Ref-Zoom VAR, 2 fps Chunked VAR, Track 1 Full-Match 3-4 fps Ref-Zoom, Track 4
Dual-Evidence Off-Camera, and optional Wave 2a Whole-Match 2-3 fps Ref-Zoom) into:
  1. Multi-voter Match-Level and Event-Level Oracle Ceilings.
  2. Model M2: Strictly Nested Event-Level L2 Logistic Meta-Arbitrator.
  3. Model M3: Strictly Nested Match-Level + Event-Level Hybrid / Shrinkage Combiner
     with exact IBJJF legal-score projection (0 or >= 2, never 1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from rollmetrics.video.cv_neon_hybrid import (
    aggregate_metrics,
    compute_match_score_metrics,
)

VALID_POINT_VALUES: tuple[int, ...] = (2, 3, 4)

DEFAULT_VOTER_VALUE_WEIGHTS: dict[str, float] = {
    "zoom8": 3.2,
    "v71": 2.3,
    "wmrz2": 2.2,
    "carbon": 2.1,
    "mode_b": 1.9,
    "fmrz3": 1.6,
    "cvar2": 1.4,
    "dual": 1.3,
    "v8": 1.4,
    "v7": 1.4,
    "v5": 1.2,
}

STANDALONE_FEATURE_NAMES: tuple[str, ...] = (
    "in_base_v71",
    "cv_frac",
    "in_mode_b",
    "in_v7_v8_both",
    "d1v2_nz_dev",
    "d1v2_lowcv_veto",
    "zoom8_yes",
    "zoom8_no",
    "carbon_confirm",
    "carbon_veto_mb_only",
    "v71_yes",
    "cvar2_yes",
    "fmrz3_yes",
    "fmrz3_near_seam",
    "fmrz3_zero_side_veto",
    "dual_offscreen_yes",
    "wmrz2_yes",
    "side_prior_high",
    "ref_vis_at_t",
)

RESIDUAL_FEATURE_NAMES: tuple[str, ...] = (
    "in_anchor",
    "v7_v8_both_outside_anchor_hi",
    "cv_all3_outside_anchor",
    "mb_and_v71_outside_anchor",
    "fmrz3_outside_anchor_hi",
    "wmrz2_outside_anchor",
    "wmrz2_veto_anchor",
    "zoom8_no_in_anchor",
)

REGIME_AWARE_FEATURE_NAMES: tuple[str, ...] = (
    "has_wmrz2",
    "has_carbon",
    "has_arbiter8",
    "has_d1v2",
    "has_fmrz3",
    "frac_available_vlms_agree",
    "frac_available_cv_agree",
    "arbiter8_score_prob_dev",
    "d1v2_p_nonzero_dev",
    "wmrz2_conf",
    "carbon_conf",
    "v8_p",
    "is_near_existing_event_12s",
    "ref_vis_at_t",
    "in_base_v71",
)


def project_ibjjf_legal_score(score: float) -> int:
    """Projects a continuous or integer score onto legal IBJJF totals ({0, 2, 3, ...}).

    Under IBJJF rules, valid point awards are +2, +3, and +4, so a score of 1 is
    mathematically impossible. Values below 1.0 map to 0, values in [1.0, 2.5) map
    to 2, and values >= 2.5 round to the nearest integer.
    """
    val = float(score)
    if not math.isfinite(val) or val < 1.0:
        return 0
    if val < 2.5:
        return 2
    return round(val)


def project_ibjjf_legal_pair(pts_a: float, pts_b: float) -> tuple[int, int]:
    """Applies exact IBJJF legal-score projection to an (A, B) score pair."""
    return project_ibjjf_legal_score(pts_a), project_ibjjf_legal_score(pts_b)


@dataclass
class VoterEvent:
    """Normalized scoring event emitted by one perception voter."""

    voter: str
    timestamp_sec: float
    athlete: str
    points: int
    confidence: float = 0.85
    referee_confirmed: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class EventCluster:
    """Candidate scoring event clustered across independent voters."""

    cluster_id: int
    athlete: str
    timestamp_sec: float
    timestamps: list[float] = field(default_factory=list)
    voters: dict[str, VoterEvent] = field(default_factory=dict)
    d1_v2: dict[str, Any] | None = None
    d1_v1: dict[str, Any] | None = None
    zoom8: dict[str, Any] | None = None
    v71_window_covered: bool = False
    fmrz3_near_seam: bool = False
    ref_vis_at_t: float = 0.85
    match_prior_pts: float = 0.0
    side_prior_pts: float = 0.0
    pred_points: int = 2
    is_unanimous: bool = False


@dataclass
class MatchVoterBundle:
    """All strictly causal cached voter outputs for one match."""

    match_id: str
    video_id: str
    hud_template: str
    hd_height: int
    duration_sec: float
    start_sec: float
    ref_visible_pct: float
    events_by_voter: dict[str, list[VoterEvent]]
    match_points_by_voter: dict[str, tuple[int, int]]
    d1_v2_verdicts: list[dict[str, Any]] = field(default_factory=list)
    d1_v1_verdicts: list[dict[str, Any]] = field(default_factory=list)
    zoom8_verdicts: list[dict[str, Any]] = field(default_factory=list)
    v71_windows: list[dict[str, Any]] = field(default_factory=list)
    available_voters: set[str] = field(default_factory=set)
    clusters: list[EventCluster] = field(default_factory=list)
    m1_points: tuple[int, int] = (0, 0)
    base_v71_points: tuple[int, int] = (0, 0)
    track2_points: tuple[int, int] = (0, 0)


def cluster_multi_voter_events(
    events_by_voter: dict[str, list[VoterEvent]],
    *,
    dt_tol_sec: float = 6.0,
) -> list[EventCluster]:
    """Clusters events within dt_tol_sec on the same athlete across voters.

    Two events from the same voter are never collapsed into the same cluster, which
    preserves rapid back-to-back IBJJF scoring combinations (such as a +2 takedown
    followed 2.5 seconds later by a +3 guard pass).
    """
    flattened: list[tuple[float, str, str, VoterEvent]] = []
    for voter_name, evs in events_by_voter.items():
        for ev in evs:
            if ev.points not in VALID_POINT_VALUES or ev.athlete not in ("A", "B"):
                continue
            flattened.append((float(ev.timestamp_sec), ev.athlete, voter_name, ev))
    flattened.sort(key=lambda item: (item[1], item[0], item[2]))

    clusters: list[EventCluster] = []
    for ts, athlete, voter_name, ev in flattened:
        best_cluster: EventCluster | None = None
        best_dt = float("inf")
        for cl in clusters:
            if cl.athlete != athlete or voter_name in cl.voters:
                continue
            dt = abs(cl.timestamp_sec - ts)
            if dt <= dt_tol_sec and dt < best_dt:
                best_dt = dt
                best_cluster = cl
        if best_cluster is None:
            clusters.append(
                EventCluster(
                    cluster_id=len(clusters),
                    athlete=athlete,
                    timestamp_sec=ts,
                    timestamps=[ts],
                    voters={voter_name: ev},
                )
            )
        else:
            best_cluster.timestamps.append(ts)
            best_cluster.timestamp_sec = float(np.mean(best_cluster.timestamps))
            best_cluster.voters[voter_name] = ev

    clusters.sort(key=lambda c: (c.timestamp_sec, c.athlete))
    for idx, cl in enumerate(clusters):
        cl.cluster_id = idx
    return clusters


def predict_cluster_points(
    cluster: EventCluster,
    *,
    anchor_voter: str | None = None,
    voter_weights: dict[str, float] | None = None,
    ignore_voters: tuple[str, ...] = ("m1", "base_v71"),
) -> int:
    """Predicts point value (2, 3, or 4) for a cluster using weighted voter voting."""
    if anchor_voter and anchor_voter in cluster.voters:
        return int(cluster.voters[anchor_voter].points)
    if (
        "zoom8" in cluster.voters
        and float(cluster.voters["zoom8"].confidence) >= 0.92
        and cluster.voters["zoom8"].points in VALID_POINT_VALUES
    ):
        return int(cluster.voters["zoom8"].points)
    if "base_v71" in cluster.voters and anchor_voter == "base_v71":
        return int(cluster.voters["base_v71"].points)

    weights = voter_weights or DEFAULT_VOTER_VALUE_WEIGHTS
    scores: dict[int, float] = {2: 0.0, 3: 0.0, 4: 0.0}
    for vn, ev in cluster.voters.items():
        if vn in ignore_voters or ev.points not in VALID_POINT_VALUES:
            continue
        scores[int(ev.points)] += float(weights.get(vn, 1.0)) * max(0.5, float(ev.confidence))

    if cluster.d1_v2 is not None and isinstance(cluster.d1_v2.get("clip_points_probs"), dict):
        cp = cluster.d1_v2["clip_points_probs"]
        for p_val in VALID_POINT_VALUES:
            scores[p_val] += 0.5 * float(cp.get(str(p_val), 0.0))

    if max(scores.values()) <= 0.0:
        for fallback in ("m1", "base_v71"):
            if fallback in cluster.voters:
                return int(cluster.voters[fallback].points)
        return 2

    return max(VALID_POINT_VALUES, key=lambda p: (scores[p], -p))


def attach_cluster_context(
    bundle: MatchVoterBundle,
    *,
    ref_vis_fn: Any | None = None,
    anchor_voter: str | None = "m1",
    dt_tol_sec: float = 6.0,
) -> list[EventCluster]:
    """Builds and enriches all candidate event clusters for one match bundle."""
    clusters = cluster_multi_voter_events(bundle.events_by_voter, dt_tol_sec=dt_tol_sec)

    always_on_keys = [k for k in ("v5", "v7", "v8", "mode_b") if k in bundle.match_points_by_voter]
    if always_on_keys:
        match_prior = float(
            np.mean([sum(bundle.match_points_by_voter[k]) for k in always_on_keys])
        )
        side_prior = {
            "A": float(np.mean([bundle.match_points_by_voter[k][0] for k in always_on_keys])),
            "B": float(np.mean([bundle.match_points_by_voter[k][1] for k in always_on_keys])),
        }
    else:
        match_prior = 0.0
        side_prior = {"A": 0.0, "B": 0.0}

    for cl in clusters:
        ts = cl.timestamp_sec
        ath = cl.athlete

        cl.d1_v2 = min(
            (
                d
                for d in bundle.d1_v2_verdicts
                if str(d.get("athlete")) == ath
                and abs(float(d.get("timestamp_sec", 0.0)) - ts) <= 6.0
            ),
            key=lambda d: abs(float(d.get("timestamp_sec", 0.0)) - ts),
            default=None,
        )
        cl.d1_v1 = min(
            (
                d
                for d in bundle.d1_v1_verdicts
                if str(d.get("athlete")) == ath
                and abs(float(d.get("timestamp_sec", 0.0)) - ts) <= 6.0
            ),
            key=lambda d: abs(float(d.get("timestamp_sec", 0.0)) - ts),
            default=None,
        )

        z8_cands: list[tuple[float, dict[str, Any]]] = []
        for zv in bundle.zoom8_verdicts:
            z_ath = str(zv.get("athlete") or "")
            if z_ath not in (ath, "none"):
                parts = str(zv.get("dispute_key") or "").split("__")
                if len(parts) < 2 or parts[1] != ath:
                    continue
            dt = abs(float(zv.get("timestamp_sec", 0.0)) - ts)
            if dt <= 6.5:
                z8_cands.append((dt, zv))
        cl.zoom8 = min(z8_cands, key=lambda x: x[0])[1] if z8_cands else None

        cl.v71_window_covered = any(
            float(w.get("t0", 0.0)) - 2.0 <= ts <= float(w.get("t1", 0.0)) + 2.0
            for w in bundle.v71_windows
        )
        rem = ts % 40.0
        cl.fmrz3_near_seam = ("fmrz3" in cl.voters) and (rem <= 5.0 or rem >= 35.0)
        cl.ref_vis_at_t = (
            float(ref_vis_fn(bundle.match_id, ts))
            if ref_vis_fn is not None
            else float(bundle.ref_visible_pct) / 100.0
        )
        cl.match_prior_pts = match_prior
        cl.side_prior_pts = side_prior[ath]
        cl.pred_points = predict_cluster_points(cl, anchor_voter=anchor_voter)

        cv_cnt = sum(1 for k in ("v5", "v7", "v8") if k in cl.voters)
        z8_rejected = (
            cl.zoom8 is not None
            and (not cl.zoom8.get("is_valid_new_score") or int(cl.zoom8.get("points", 0) or 0) == 0)
            and float(cl.zoom8.get("confidence", 0.9)) >= 0.85
        )
        cl.is_unanimous = (
            "base_v71" in cl.voters
            and cv_cnt >= 2
            and "mode_b" in cl.voters
            and not z8_rejected
        )

    bundle.clusters = clusters
    return clusters


def extract_cluster_features(
    cluster: EventCluster,
    bundle: MatchVoterBundle,
    *,
    mode: str = "standalone",
    anchor_voter: str = "m1",
) -> np.ndarray:
    """Extracts strictly causal cluster feature vector for L2 logistic arbitration."""
    v = cluster.voters
    ath = cluster.athlete
    si = 0 if ath == "A" else 1

    in_b71 = 1.0 if "base_v71" in v else 0.0
    in_anchor = 1.0 if anchor_voter in v else 0.0
    in_v5 = 1.0 if "v5" in v else 0.0
    in_v7 = 1.0 if "v7" in v else 0.0
    in_v8 = 1.0 if "v8" in v else 0.0
    cv_cnt = in_v5 + in_v7 + in_v8
    in_mb = 1.0 if "mode_b" in v else 0.0
    in_cb = 1.0 if "carbon" in v else 0.0
    in_v71 = 1.0 if "v71" in v else 0.0
    in_cvar2 = 1.0 if "cvar2" in v else 0.0
    in_fm = 1.0 if "fmrz3" in v else 0.0
    in_dual = 1.0 if "dual" in v else 0.0
    in_wmrz2 = 1.0 if "wmrz2" in v else 0.0
    in_v78 = 1.0 if (in_v7 > 0 and in_v8 > 0) else 0.0

    z8 = cluster.zoom8
    z8_yes = (
        float(z8.get("confidence", 0.9))
        if (
            z8 is not None
            and z8.get("is_valid_new_score")
            and int(z8.get("points", 0) or 0) in VALID_POINT_VALUES
        )
        else 0.0
    )
    z8_no = (
        float(z8.get("confidence", 0.9))
        if (
            z8 is not None
            and (not z8.get("is_valid_new_score") or int(z8.get("points", 0) or 0) == 0)
        )
        else 0.0
    )

    v5_pts = bundle.match_points_by_voter.get("v5", (0, 0))
    cv_tot_v5 = int(v5_pts[0]) + int(v5_pts[1])
    mb_pts = bundle.match_points_by_voter.get("mode_b", (0, 0))
    fm_pts = bundle.match_points_by_voter.get("fmrz3")
    bpts = bundle.base_v71_points

    d1v2 = cluster.d1_v2
    d1_nz_dev = (float(d1v2.get("p_non_zero", 0.58)) - 0.58) if d1v2 is not None else 0.0
    d1_low_veto = (
        max(0.0, 0.66 - float(d1v2.get("p_non_zero", 0.5)))
        if (d1v2 is not None and in_mb > 0 and in_v5 == 0 and cv_tot_v5 <= 6)
        else 0.0
    )

    cb_confirm = 1.0 if (in_cb > 0 and (in_mb > 0 or cv_cnt >= 1)) else 0.0
    cb_veto = (
        1.0
        if ("carbon" in bundle.available_voters and in_cb == 0 and in_mb > 0 and cv_cnt == 0)
        else 0.0
    )
    fm_zero_veto = (
        1.0
        if (
            fm_pts is not None
            and fm_pts[si] == 0
            and mb_pts[si] == 0
            and bpts[1 - si] >= 6
            and bpts[si] <= 3
        )
        else 0.0
    )
    dual_off = (
        1.0
        if (
            in_dual > 0
            and bool(v["dual"].extra.get("cv_ref_offscreen_overlap"))
            and float(v["dual"].confidence) >= 0.85
        )
        else 0.0
    )
    hi_side = 1.0 if cluster.side_prior_pts >= 6.0 else 0.0

    if mode == "residual":
        wmrz2_veto = (
            1.0
            if (
                "wmrz2" in bundle.available_voters
                and in_wmrz2 == 0
                and in_anchor > 0
                and cv_cnt == 0
            )
            else 0.0
        )
        return np.array(
            [
                in_anchor,
                in_v78 * (1.0 - in_anchor) * hi_side,
                (1.0 if cv_cnt == 3 else 0.0) * (1.0 - in_anchor),
                (1.0 if (in_mb > 0 and in_v71 > 0) else 0.0) * (1.0 - in_anchor),
                in_fm * (1.0 - in_anchor) * hi_side,
                in_wmrz2 * (1.0 - in_anchor),
                wmrz2_veto,
                z8_no * in_anchor,
            ],
            dtype=np.float64,
        )

    if mode == "standalone":
        return np.array(
            [
                in_b71,
                cv_cnt / 3.0,
                in_mb,
                in_v78,
                d1_nz_dev,
                d1_low_veto,
                z8_yes,
                z8_no,
                cb_confirm,
                cb_veto,
                in_v71,
                in_cvar2,
                in_fm,
                1.0 if cluster.fmrz3_near_seam else 0.0,
                fm_zero_veto,
                dual_off,
                in_wmrz2,
                hi_side,
                float(cluster.ref_vis_at_t),
            ],
            dtype=np.float64,
        )

    raise ValueError(f"Unsupported feature mode: {mode}")


def label_clusters_from_gt_timeline(
    clusters: list[EventCluster],
    gt_a: int,
    gt_b: int,
    timeline_events: list[dict[str, Any]],
    start_sec: float,
    ref_pts_a: int,
    ref_pts_b: int,
    *,
    anchor_voter: str | None = "m1",
) -> list[int]:
    """Labels candidate clusters as real (1) vs false positive (0) strictly inside training folds.

    Handles both single-event OCR jumps (+2/+3/+4) and batched OCR updates (+5..+14)
    via exact subset-sum dynamic programming weighted by temporal proximity to GT
    timeline events and multi-voter support.
    """
    swapped = (abs(gt_a - ref_pts_b) + abs(gt_b - ref_pts_a)) < (
        abs(gt_a - ref_pts_a) + abs(gt_b - ref_pts_b)
    )
    gt_side = {"A": gt_b if swapped else gt_a, "B": gt_a if swapped else gt_b}
    labels = [0] * len(clusters)

    for ath in ("A", "B"):
        idxs = [i for i, cl in enumerate(clusters) if cl.athlete == ath]
        target = int(gt_side[ath])
        if target <= 0 or not idxs:
            continue

        orig_ath = ("B" if ath == "A" else "A") if swapped else ath
        gt_evs = sorted(
            [
                (
                    float(e.get("video_sec", start_sec)) - float(start_sec),
                    int(e.get("pts_delta", e.get("point_delta", 0)) or 0),
                )
                for e in timeline_events
                if str(e.get("athlete", e.get("side", ""))) == orig_ath
                and int(e.get("pts_delta", e.get("point_delta", 0)) or 0) > 0
            ],
            key=lambda item: item[0],
        )

        c_scores: list[float] = []
        for idx in idxs:
            cl = clusters[idx]
            ts = cl.timestamp_sec
            in_anchor_bonus = 0.6 if (anchor_voter and anchor_voter in cl.voters) else 0.0
            n_voters = sum(1 for k in cl.voters if k not in ("m1", "base_v71"))
            best_prox = 0.0
            for t_gt, d_gt in gt_evs:
                dt = t_gt - ts
                if -8.0 <= dt <= 25.0:
                    prox = math.exp(-abs(dt - 3.0) / 10.0)
                elif d_gt >= 5 and -8.0 <= dt <= 60.0:
                    prox = 0.6 * math.exp(-abs(dt - 15.0) / 25.0)
                else:
                    prox = 0.05 * math.exp(-abs(dt) / 60.0)
                best_prox = max(best_prox, prox)
            c_scores.append(best_prox + 0.15 * n_voters + in_anchor_bonus)

        dp: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
        for local_i, idx in enumerate(idxs):
            pts = int(clusters[idx].pred_points)
            sc = c_scores[local_i]
            nxt = dict(dp)
            for s, (tot_sc, chosen) in dp.items():
                ns = s + pts
                if ns <= target + 4:
                    cand = (tot_sc + sc, chosen + (local_i,))
                    if ns not in nxt or cand[0] > nxt[ns][0]:
                        nxt[ns] = cand
            dp = nxt

        best_sum = min(dp.keys(), key=lambda s: (abs(s - target), -dp[s][0]))
        for local_i in dp[best_sum][1]:
            labels[idxs[local_i]] = 1

    return labels


def _subset_sum_closest(value_sets: list[set[int]], target: int) -> int:
    """Computes closest achievable sum to target given allowed point options per cluster."""
    reachable: set[int] = {0}
    cap = int(target) + 6
    for vals in value_sets:
        nxt: set[int] = set()
        for s in reachable:
            for v in vals:
                ns = s + v
                if ns <= cap:
                    nxt.add(ns)
        reachable = nxt
    return min(reachable, key=lambda s: (abs(s - target), s))


def _majority_cluster_points(cluster: EventCluster, ignore: tuple[str, ...] = ("m1", "base_v71")) -> int:
    vals = [int(ev.points) for vn, ev in cluster.voters.items() if vn not in ignore and ev.points in VALID_POINT_VALUES]
    if not vals:
        vals = [int(ev.points) for ev in cluster.voters.values() if ev.points in VALID_POINT_VALUES]
    if not vals:
        return 2
    return max(set(vals), key=lambda x: (vals.count(x), -x))


def compute_multi_voter_oracles(
    bundles: list[MatchVoterBundle],
    gt_by_id: dict[str, tuple[int, int]],
    *,
    raw_voter_names: tuple[str, ...] = (
        "v5",
        "v7",
        "v8",
        "mode_b",
        "carbon",
        "cvar2",
        "hf5",
        "v71",
        "fmrz3",
        "dual",
        "wmrz2",
    ),
    core_voter_names: tuple[str, ...] = ("v5", "v7", "v8", "mode_b", "carbon"),
) -> dict[str, Any]:
    """Computes exact Match-Level and Event-Level Oracle ceilings across cached voters."""

    def _match_oracle(voter_subset: tuple[str, ...]) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        unsolved: list[dict[str, Any]] = []
        for b in bundles:
            gt_a, gt_b = gt_by_id[b.match_id]
            best_err = float("inf")
            best_voter = ""
            best_pts = (0, 0)
            present: dict[str, list[int]] = {}
            for vn in voter_subset:
                if vn in b.match_points_by_voter:
                    pts = b.match_points_by_voter[vn]
                    present[vn] = [int(pts[0]), int(pts[1])]
                    err = float(compute_match_score_metrics(gt_a, gt_b, pts[0], pts[1])["err_best"])
                    if err < best_err - 1e-9:
                        best_err = err
                        best_voter = vn
                        best_pts = pts
            m = compute_match_score_metrics(gt_a, gt_b, best_pts[0], best_pts[1])
            rows.append(
                {
                    "match_id": b.match_id,
                    "video_id": b.video_id,
                    "hud_template": b.hud_template,
                    "gt_pts": [gt_a, gt_b],
                    "pred_pts": [int(best_pts[0]), int(best_pts[1])],
                    **m,
                }
            )
            if best_err > 0.0:
                unsolved.append(
                    {
                        "match_id": b.match_id,
                        "hud_template": b.hud_template,
                        "gt_pts": [gt_a, gt_b],
                        "best_voter": best_voter,
                        "best_pts": [int(best_pts[0]), int(best_pts[1])],
                        "err_best": round(best_err, 2),
                        "voters": present,
                    }
                )
        unsolved.sort(key=lambda x: (-float(x["err_best"]), x["match_id"]))
        agg = aggregate_metrics(rows)
        return {
            "mean_mae_best": round(float(agg["mean_mae_best"]), 4),
            "exact_match_pct": round(float(agg["exact_match_pct"]), 1),
            "le_1pt_pct": round(float(agg["le_1pt_pct"]), 1),
            "le_2pt_pct": round(float(agg["le_2pt_pct"]), 1),
            "gt_2pt_count": sum(1 for r in rows if float(r["err_best"]) > 2.0),
            "error_sum": round(sum(float(r["err_best"]) for r in rows), 1),
            "n_unsolved": len(unsolved),
            "unsolved_top": unsolved[:25],
        }

    # Event-Level Oracle: evaluate keep/drop across raw voter clusters (excluding m1/base_v71)
    rows_ev_any: list[dict[str, Any]] = []
    rows_ev_maj: list[dict[str, Any]] = []
    ev_unsolved: list[dict[str, Any]] = []
    total_raw_clusters = 0

    for b in bundles:
        gt_a, gt_b = gt_by_id[b.match_id]
        raw_clusters = [
            cl
            for cl in b.clusters
            if any(vn not in ("m1", "base_v71") for vn in cl.voters)
        ]
        total_raw_clusters += len(raw_clusters)

        vals_a_any = [
            {0} | {int(ev.points) for vn, ev in cl.voters.items() if vn not in ("m1", "base_v71")}
            for cl in raw_clusters
            if cl.athlete == "A"
        ]
        vals_b_any = [
            {0} | {int(ev.points) for vn, ev in cl.voters.items() if vn not in ("m1", "base_v71")}
            for cl in raw_clusters
            if cl.athlete == "B"
        ]
        vals_a_maj = [
            {0, _majority_cluster_points(cl)}
            for cl in raw_clusters
            if cl.athlete == "A"
        ]
        vals_b_maj = [
            {0, _majority_cluster_points(cl)}
            for cl in raw_clusters
            if cl.athlete == "B"
        ]

        # Best over normal vs side-swapped alignment
        pa1, pb1 = _subset_sum_closest(vals_a_any, gt_a), _subset_sum_closest(vals_b_any, gt_b)
        pa2, pb2 = _subset_sum_closest(vals_a_any, gt_b), _subset_sum_closest(vals_b_any, gt_a)
        m1_ev = compute_match_score_metrics(gt_a, gt_b, pa1, pb1)
        m2_ev = compute_match_score_metrics(gt_a, gt_b, pb2, pa2)
        if float(m2_ev["err_best"]) < float(m1_ev["err_best"]):
            best_any_pts, best_any_m = (pb2, pa2), m2_ev
        else:
            best_any_pts, best_any_m = (pa1, pb1), m1_ev

        pa1m, pb1m = _subset_sum_closest(vals_a_maj, gt_a), _subset_sum_closest(vals_b_maj, gt_b)
        pa2m, pb2m = _subset_sum_closest(vals_a_maj, gt_b), _subset_sum_closest(vals_b_maj, gt_a)
        m1_maj = compute_match_score_metrics(gt_a, gt_b, pa1m, pb1m)
        m2_maj = compute_match_score_metrics(gt_a, gt_b, pb2m, pa2m)
        if float(m2_maj["err_best"]) < float(m1_maj["err_best"]):
            best_maj_pts, best_maj_m = (pb2m, pa2m), m2_maj
        else:
            best_maj_pts, best_maj_m = (pa1m, pb1m), m1_maj

        rows_ev_any.append(
            {
                "match_id": b.match_id,
                "video_id": b.video_id,
                "hud_template": b.hud_template,
                "gt_pts": [gt_a, gt_b],
                "pred_pts": [int(best_any_pts[0]), int(best_any_pts[1])],
                **best_any_m,
            }
        )
        rows_ev_maj.append(
            {
                "match_id": b.match_id,
                "video_id": b.video_id,
                "hud_template": b.hud_template,
                "gt_pts": [gt_a, gt_b],
                "pred_pts": [int(best_maj_pts[0]), int(best_maj_pts[1])],
                **best_maj_m,
            }
        )
        if float(best_any_m["err_best"]) > 0.0:
            max_a = sum(max(v) for v in vals_a_any)
            max_b = sum(max(v) for v in vals_b_any)
            ev_unsolved.append(
                {
                    "match_id": b.match_id,
                    "hud_template": b.hud_template,
                    "hd_height": b.hd_height,
                    "ref_visible_pct": round(b.ref_visible_pct, 1),
                    "gt_pts": [gt_a, gt_b],
                    "best_reachable_pts": [int(best_any_pts[0]), int(best_any_pts[1])],
                    "max_proposed_pts": [int(max_a), int(max_b)],
                    "missing_pts_total": max(0, (gt_a + gt_b) - (max_a + max_b)),
                    "err_best": round(float(best_any_m["err_best"]), 2),
                    "n_clusters": len(raw_clusters),
                    "has_carbon": "carbon" in b.available_voters,
                    "has_highfps": bool(
                        {"v71", "hf5", "fmrz3", "wmrz2"} & b.available_voters
                    ),
                }
            )

    ev_unsolved.sort(key=lambda x: (-float(x["err_best"]), x["match_id"]))
    agg_any = aggregate_metrics(rows_ev_any)
    agg_maj = aggregate_metrics(rows_ev_maj)

    return {
        "n_matches": len(bundles),
        "total_raw_clusters": total_raw_clusters,
        "mean_clusters_per_match": round(total_raw_clusters / max(1, len(bundles)), 2),
        "match_level_oracle_raw": _match_oracle(raw_voter_names),
        "match_level_oracle_raw_plus_base": _match_oracle(raw_voter_names + ("base_v71",)),
        "match_level_oracle_core5": _match_oracle(core_voter_names),
        "event_level_oracle_proposed_val": {
            "mean_mae_best": round(float(agg_any["mean_mae_best"]), 4),
            "exact_match_pct": round(float(agg_any["exact_match_pct"]), 1),
            "le_1pt_pct": round(float(agg_any["le_1pt_pct"]), 1),
            "le_2pt_pct": round(float(agg_any["le_2pt_pct"]), 1),
            "gt_2pt_count": sum(1 for r in rows_ev_any if float(r["err_best"]) > 2.0),
            "error_sum": round(sum(float(r["err_best"]) for r in rows_ev_any), 1),
            "n_unsolved": len(ev_unsolved),
            "unsolved_matches": ev_unsolved,
        },
        "event_level_oracle_majority_val": {
            "mean_mae_best": round(float(agg_maj["mean_mae_best"]), 4),
            "exact_match_pct": round(float(agg_maj["exact_match_pct"]), 1),
            "le_1pt_pct": round(float(agg_maj["le_1pt_pct"]), 1),
            "le_2pt_pct": round(float(agg_maj["le_2pt_pct"]), 1),
            "gt_2pt_count": sum(1 for r in rows_ev_maj if float(r["err_best"]) > 2.0),
            "error_sum": round(sum(float(r["err_best"]) for r in rows_ev_maj), 1),
        },
    }


class NestedEventMetaArbitrator:
    """Strictly nested L2-regularized event-level logistic meta-arbitrator (Model M2)."""

    def __init__(
        self,
        *,
        mode: str = "residual",
        anchor_voter: str = "m1",
        c_grid: tuple[float, ...] = (0.15, 0.5, 1.5, 5.0),
        tau_drop_grid: tuple[float, ...] = (0.10, 0.25, 0.40),
        tau_add_grid: tuple[float, ...] = (0.55, 0.65, 0.75, 0.85, 0.92),
        symm_tau_grid: tuple[float, ...] = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65),
        n_inner_folds: int = 4,
    ) -> None:
        self.mode = mode
        self.anchor_voter = anchor_voter
        self.c_grid = c_grid
        self.tau_drop_grid = tau_drop_grid
        self.tau_add_grid = tau_add_grid
        self.symm_tau_grid = symm_tau_grid
        self.n_inner_folds = n_inner_folds

    def _feature_dim(self) -> int:
        return len(RESIDUAL_FEATURE_NAMES) if self.mode == "residual" else len(STANDALONE_FEATURE_NAMES)

    def _decode_match(
        self,
        bundle: MatchVoterBundle,
        probs: np.ndarray,
        tau_drop: float,
        tau_add: float,
    ) -> tuple[tuple[int, int], tuple[float, float]]:
        pa = 0
        pb = 0
        ea = 0.0
        eb = 0.0
        for cl, p in zip(bundle.clusters, probs, strict=True):
            pf = float(p)
            pts = int(cl.pred_points)
            if cl.athlete == "A":
                ea += pf * pts
            else:
                eb += pf * pts

            if self.mode == "residual":
                keep = (pf >= tau_drop) if (self.anchor_voter in cl.voters) else (pf >= tau_add)
            else:
                keep = True if cl.is_unanimous else (pf >= tau_add)

            if keep:
                if cl.athlete == "A":
                    pa += pts
                else:
                    pb += pts
        return project_ibjjf_legal_pair(pa, pb), (ea, eb)

    def _fit_clf(self, X: np.ndarray, y: np.ndarray, c_val: float) -> LogisticRegression | None:
        if len(X) == 0 or len(np.unique(y)) < 2:
            return None
        clf = LogisticRegression(C=float(c_val), max_iter=500, random_state=42)
        clf.fit(X, y)
        return clf

    def _predict_probs(
        self,
        clf: LogisticRegression | None,
        bundle: MatchVoterBundle,
        feat_matrix: np.ndarray,
    ) -> np.ndarray:
        if len(feat_matrix) == 0:
            return np.zeros((0,), dtype=np.float64)
        if clf is None:
            return np.array(
                [1.0 if self.anchor_voter in cl.voters else 0.0 for cl in bundle.clusters],
                dtype=np.float64,
            )
        probs = clf.predict_proba(feat_matrix)[:, 1]
        if self.mode == "standalone":
            probs = np.array(
                [1.0 if cl.is_unanimous else float(p) for cl, p in zip(bundle.clusters, probs, strict=True)],
                dtype=np.float64,
            )
        return probs

    def evaluate_nested(
        self,
        bundles: list[MatchVoterBundle],
        gt_by_id: dict[str, tuple[int, int]],
        timelines_by_id: dict[str, list[dict[str, Any]]],
        *,
        group_key: str = "video_id",
    ) -> dict[str, Any]:
        """Runs strictly nested outer CV (LOVO or LOFO) with inner stream-grouped tuning."""
        n_dim = self._feature_dim()
        feat_by_idx: list[np.ndarray] = []
        label_by_idx: list[list[int]] = []

        for b in bundles:
            if b.clusters:
                mat = np.vstack(
                    [
                        extract_cluster_features(
                            cl, b, mode=self.mode, anchor_voter=self.anchor_voter
                        )
                        for cl in b.clusters
                    ]
                )
            else:
                mat = np.zeros((0, n_dim), dtype=np.float64)
            feat_by_idx.append(mat)

            gt_a, gt_b = gt_by_id[b.match_id]
            v5_a, v5_b = b.match_points_by_voter.get("v5", (0, 0))
            label_by_idx.append(
                label_clusters_from_gt_timeline(
                    b.clusters,
                    gt_a,
                    gt_b,
                    timelines_by_id.get(b.match_id, []),
                    b.start_sec,
                    v5_a,
                    v5_b,
                    anchor_voter=self.anchor_voter if self.mode == "residual" else "base_v71",
                )
            )

        groups = sorted({str(getattr(b, group_key)) for b in bundles})
        oof_preds: dict[str, tuple[int, int]] = {}
        oof_expected: dict[str, tuple[float, float]] = {}
        oof_cluster_probs: dict[str, list[float]] = {}
        fold_configs: list[dict[str, Any]] = []
        fold_coefs: list[np.ndarray] = []

        for g in groups:
            tr_idx = [i for i, b in enumerate(bundles) if str(getattr(b, group_key)) != g]
            te_idx = [i for i, b in enumerate(bundles) if str(getattr(b, group_key)) == g]

            # Inner grouped CV strictly inside outer training fold
            inner_vids = sorted({bundles[i].video_id for i in tr_idx})
            k_inner = max(2, min(self.n_inner_folds, len(inner_vids)))
            vid_to_f = {vid: idx % k_inner for idx, vid in enumerate(inner_vids)}

            best_cfg: tuple[float, float, float] = (1.0, 0.25, 0.70)
            best_inner_mae = float("inf")

            for c_val in self.c_grid:
                inner_probs: dict[int, np.ndarray] = {}
                for kf in range(k_inner):
                    itr = [i for i in tr_idx if vid_to_f[bundles[i].video_id] != kf]
                    ite = [i for i in tr_idx if vid_to_f[bundles[i].video_id] == kf]
                    Xi_list, yi_list = [], []
                    for i in itr:
                        for j, cl in enumerate(bundles[i].clusters):
                            if self.mode == "standalone" and cl.is_unanimous:
                                continue
                            Xi_list.append(feat_by_idx[i][j])
                            yi_list.append(label_by_idx[i][j])
                    Xi = np.array(Xi_list, dtype=np.float64) if Xi_list else np.zeros((0, n_dim))
                    yi = np.array(yi_list, dtype=np.int64) if yi_list else np.zeros((0,), dtype=np.int64)
                    clf_i = self._fit_clf(Xi, yi, c_val)
                    for i in ite:
                        inner_probs[i] = self._predict_probs(clf_i, bundles[i], feat_by_idx[i])

                if self.mode == "residual":
                    # Order conservatively so exact inner-CV ties keep wider hysteresis margin
                    pairs = [
                        (td, ta)
                        for ta in sorted(self.tau_add_grid, reverse=True)
                        for td in sorted(self.tau_drop_grid)
                    ]
                else:
                    pairs = [(tau, tau) for tau in self.symm_tau_grid]

                for td, ta in pairs:
                    tot_err = 0.0
                    for i in tr_idx:
                        (pa, pb), _ = self._decode_match(bundles[i], inner_probs[i], td, ta)
                        gt_a, gt_b = gt_by_id[bundles[i].match_id]
                        tot_err += float(compute_match_score_metrics(gt_a, gt_b, pa, pb)["err_best"])
                    mae = tot_err / max(1, len(tr_idx))
                    if mae < best_inner_mae - 1e-9:
                        best_inner_mae = mae
                        best_cfg = (float(c_val), float(td), float(ta))

            c_best, td_best, ta_best = best_cfg
            fold_configs.append(
                {"fold": g, "C": c_best, "tau_drop": td_best, "tau_add": ta_best}
            )

            Xtr_list, ytr_list = [], []
            for i in tr_idx:
                for j, cl in enumerate(bundles[i].clusters):
                    if self.mode == "standalone" and cl.is_unanimous:
                        continue
                    Xtr_list.append(feat_by_idx[i][j])
                    ytr_list.append(label_by_idx[i][j])
            Xtr = np.array(Xtr_list, dtype=np.float64) if Xtr_list else np.zeros((0, n_dim))
            ytr = np.array(ytr_list, dtype=np.int64) if ytr_list else np.zeros((0,), dtype=np.int64)
            clf_outer = self._fit_clf(Xtr, ytr, c_best)
            if clf_outer is not None:
                fold_coefs.append(clf_outer.coef_[0].copy())

            for i in te_idx:
                mid = bundles[i].match_id
                ps = self._predict_probs(clf_outer, bundles[i], feat_by_idx[i])
                pts, exp_pts = self._decode_match(bundles[i], ps, td_best, ta_best)
                oof_preds[mid] = pts
                oof_expected[mid] = exp_pts
                oof_cluster_probs[mid] = [round(float(x), 4) for x in ps]

        feat_names = RESIDUAL_FEATURE_NAMES if self.mode == "residual" else STANDALONE_FEATURE_NAMES
        mean_weights = (
            {k: round(float(v), 4) for k, v in zip(feat_names, np.mean(fold_coefs, axis=0), strict=True)}
            if fold_coefs
            else {}
        )
        return {
            "oof_preds": oof_preds,
            "oof_expected": oof_expected,
            "oof_cluster_probs": oof_cluster_probs,
            "fold_configs": fold_configs,
            "mean_feature_weights": mean_weights,
        }


class NestedHybridShrinkageCombiner:
    """Strictly nested match-level + event-level hybrid shrinkage combiner (Model M3).

    Combines M1, M2 event-level decoded & expected scores, and agreeing multi-voter
    consensus (Pure-CV v5/v7/v8, Layer-2 Neon, Carbon, Tier-5 v71, Full-Match 3fps,
    and optional Wave 2a Whole-Match 2-3fps) via strictly nested low-DOF simplex
    shrinkage with exact IBJJF legal-score projection.
    """

    def __init__(
        self,
        *,
        w_m2_grid: tuple[float, ...] = (0.0, 0.20, 0.35, 0.50),
        w_exp_grid: tuple[float, ...] = (0.0, 0.15, 0.30),
        w_consensus_grid: tuple[float, ...] = (0.0, 0.15, 0.30),
        w_v78_pull_grid: tuple[float, ...] = (0.0, 0.50, 0.75),
    ) -> None:
        self.w_m2_grid = w_m2_grid
        self.w_exp_grid = w_exp_grid
        self.w_consensus_grid = w_consensus_grid
        self.w_v78_pull_grid = w_v78_pull_grid

    @staticmethod
    def _voter_consensus_side(bundle: MatchVoterBundle, side_idx: int) -> float:
        """Computes median consensus across available strong voters on one side."""
        vals: list[float] = []
        for vn in ("mode_b", "carbon", "v71", "fmrz3", "wmrz2"):
            if vn in bundle.match_points_by_voter:
                vals.append(float(bundle.match_points_by_voter[vn][side_idx]))
        cv_vals = [
            float(bundle.match_points_by_voter[vn][side_idx])
            for vn in ("v5", "v7", "v8")
            if vn in bundle.match_points_by_voter
        ]
        if cv_vals:
            vals.append(float(np.median(cv_vals)))
        if not vals:
            return float(bundle.m1_points[side_idx])
        return float(np.median(vals))

    def _predict_match(
        self,
        bundle: MatchVoterBundle,
        m2_pts: tuple[int, int],
        m2_exp: tuple[float, float],
        w_m2: float,
        w_exp: float,
        w_cons: float,
        w_v78_pull: float,
    ) -> tuple[int, int]:
        w_m1 = max(0.0, 1.0 - w_m2 - w_exp - w_cons)
        out: list[int] = []
        v7 = bundle.match_points_by_voter.get("v7")
        v8 = bundle.match_points_by_voter.get("v8")

        for si in (0, 1):
            m1_s = float(bundle.m1_points[si])
            cons_s = self._voter_consensus_side(bundle, si)
            val = (
                w_m1 * m1_s
                + w_m2 * float(m2_pts[si])
                + w_exp * float(m2_exp[si])
                + w_cons * cons_s
            )
            if (
                w_v78_pull > 0.0
                and v7 is not None
                and v8 is not None
                and abs(int(v7[si]) - int(v8[si])) <= 1
                and 0.5 * (int(v7[si]) + int(v8[si])) >= val + 2.0
                and val >= 5.0
            ):
                val = (1.0 - w_v78_pull) * val + w_v78_pull * 0.5 * (int(v7[si]) + int(v8[si]))
            out.append(project_ibjjf_legal_score(val))
        return out[0], out[1]

    def evaluate_nested(
        self,
        bundles: list[MatchVoterBundle],
        gt_by_id: dict[str, tuple[int, int]],
        m2_preds: dict[str, tuple[int, int]],
        m2_expected: dict[str, tuple[float, float]],
        *,
        group_key: str = "video_id",
    ) -> dict[str, Any]:
        """Fits M3 shrinkage weights strictly inside each outer LOVO/LOFO fold."""
        groups = sorted({str(getattr(b, group_key)) for b in bundles})
        oof_preds: dict[str, tuple[int, int]] = {}
        fold_configs: list[dict[str, Any]] = []

        candidates: list[tuple[float, float, float, float]] = []
        for wm2 in self.w_m2_grid:
            for wexp in self.w_exp_grid:
                for wcons in self.w_consensus_grid:
                    if wm2 + wexp + wcons > 0.80:
                        continue
                    for wv78 in self.w_v78_pull_grid:
                        candidates.append((wm2, wexp, wcons, wv78))

        for g in groups:
            tr_bundles = [b for b in bundles if str(getattr(b, group_key)) != g]
            te_bundles = [b for b in bundles if str(getattr(b, group_key)) == g]

            best_cfg = (0.0, 0.0, 0.0, 0.0)
            best_mae = float("inf")
            for cfg in candidates:
                tot_err = 0.0
                for b in tr_bundles:
                    pa, pb = self._predict_match(
                        b, m2_preds[b.match_id], m2_expected[b.match_id], *cfg
                    )
                    gt_a, gt_b = gt_by_id[b.match_id]
                    tot_err += float(compute_match_score_metrics(gt_a, gt_b, pa, pb)["err_best"])
                # Mild L2 preference for simplicity on ties
                reg = 1e-4 * sum(x * x for x in cfg)
                score = (tot_err / max(1, len(tr_bundles))) + reg
                if score < best_mae - 1e-9:
                    best_mae = score
                    best_cfg = cfg

            fold_configs.append(
                {
                    "fold": g,
                    "w_m2": best_cfg[0],
                    "w_exp": best_cfg[1],
                    "w_consensus": best_cfg[2],
                    "w_v78_pull": best_cfg[3],
                }
            )
            for b in te_bundles:
                oof_preds[b.match_id] = self._predict_match(
                    b, m2_preds[b.match_id], m2_expected[b.match_id], *best_cfg
                )

        return {
            "oof_preds": oof_preds,
            "fold_configs": fold_configs,
        }


def classify_error_root_cause(
    bundle: MatchVoterBundle,
    gt_pts: tuple[int, int],
    pred_pts: tuple[int, int],
) -> str:
    """Categorizes a match's remaining prediction error into an actionable root cause."""
    gt_tot = int(gt_pts[0]) + int(gt_pts[1])
    pred_tot = int(pred_pts[0]) + int(pred_pts[1])

    if pred_tot > gt_tot:
        return "false_positive"
    if bundle.ref_visible_pct < 80.0 and pred_tot < gt_tot:
        return "off_camera"
    if gt_tot >= 15 and pred_tot < gt_tot:
        return "blowout_under_count"
    has_highfps = bool({"v71", "hf5", "fmrz3", "wmrz2"} & bundle.available_voters)
    if not has_highfps and gt_tot >= 6 and pred_tot < gt_tot:
        return "missing_highfps"
    if "carbon" not in bundle.available_voters and pred_tot != gt_tot:
        return "missing_carbon"
    if pred_tot < gt_tot:
        return "blowout_under_count" if gt_tot >= 10 else "missing_highfps"
    return "false_positive"


def compute_bucket_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes standard Cal v2.4 score-bucket and resolution MAE breakdown."""
    out: dict[str, Any] = {}
    for bname, lo, hi in (
        ("low_0_2", 0, 2),
        ("mid_3_7", 3, 7),
        ("mid_8_9", 8, 9),
        ("high_10_14", 10, 14),
        ("blowout_15p", 15, 999),
    ):
        sub = [
            r for r in rows if lo <= (int(r["gt_pts"][0]) + int(r["gt_pts"][1])) <= hi
        ]
        if sub:
            agg = aggregate_metrics(sub)
            out[bname] = {
                "n": len(sub),
                "mean_mae_best": round(float(agg["mean_mae_best"]), 4),
                "exact_match_pct": round(float(agg["exact_match_pct"]), 1),
                "gt_2pt_count": sum(1 for r in sub if float(r["err_best"]) > 2.0),
            }
    for res_name, cond in (
        ("res_720p", lambda h: h <= 720),
        ("res_1080p", lambda h: h > 720),
    ):
        sub = [r for r in rows if cond(int(r.get("hd_height", 1080)))]
        if sub:
            agg = aggregate_metrics(sub)
            out[res_name] = {
                "n": len(sub),
                "mean_mae_best": round(float(agg["mean_mae_best"]), 4),
                "exact_match_pct": round(float(agg["exact_match_pct"]), 1),
            }
    return out


def compute_full_slice_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes full score-bucket, resolution, age_group, and HUD-family breakdowns."""
    out = compute_bucket_breakdown(rows)
    for age in ("adult_master", "kids"):
        sub = [r for r in rows if str(r.get("age_group") or "") == age]
        if sub:
            agg = aggregate_metrics(sub)
            out[f"age_{age}"] = {
                "n": len(sub),
                "mean_mae_best": round(float(agg["mean_mae_best"]), 4),
                "exact_match_pct": round(float(agg["exact_match_pct"]), 1),
                "gt_2pt_count": sum(1 for r in sub if float(r["err_best"]) > 2.0),
            }
    for hud in ("cbjj_hud", "ibjjf_hud", "smoothcomp_pbjjf", "smoothcomp_sauevents"):
        sub = [r for r in rows if str(r.get("hud_template") or "") == hud]
        if sub:
            agg = aggregate_metrics(sub)
            out[f"hud_{hud}"] = {
                "n": len(sub),
                "mean_mae_best": round(float(agg["mean_mae_best"]), 4),
                "exact_match_pct": round(float(agg["exact_match_pct"]), 1),
                "gt_2pt_count": sum(1 for r in sub if float(r["err_best"]) > 2.0),
            }
    return out


def extract_regime_aware_features(
    cluster: EventCluster,
    cluster_idx: int,
    bundle: MatchVoterBundle,
    arb8_verdict: dict[str, Any] | None = None,
) -> np.ndarray:
    """Extracts regime-aware cluster features with explicit masks & normalized agreement."""
    v = cluster.voters
    ts = float(cluster.timestamp_sec)
    ath = cluster.athlete

    has_wm = 1.0 if "wmrz2" in bundle.available_voters else 0.0
    has_cb = 1.0 if "carbon" in bundle.available_voters else 0.0
    has_fm = 1.0 if "fmrz3" in bundle.available_voters else 0.0
    has_d1 = 1.0 if cluster.d1_v2 is not None else 0.0
    has_arb8 = 1.0 if arb8_verdict is not None else 0.0

    if arb8_verdict is not None:
        aconf = float(arb8_verdict.get("confidence", 0.9))
        is_score = (
            str(arb8_verdict.get("verdict") or "") == "score_new"
            and int(arb8_verdict.get("points", 0) or 0) in VALID_POINT_VALUES
        )
        arb8_prob = aconf if is_score else (1.0 - aconf)
    else:
        arb8_prob = 0.5

    avail_vlms = [
        k
        for k in ("mode_b", "carbon", "wmrz2", "v71", "cvar2", "fmrz3", "dual")
        if k in bundle.available_voters
    ]
    frac_vlm = sum(1 for k in avail_vlms if k in v) / max(1, len(avail_vlms))
    avail_cvs = [k for k in ("v5", "v7", "v8") if k in bundle.available_voters]
    frac_cv = sum(1 for k in avail_cvs if k in v) / max(1, len(avail_cvs))

    d1_pnz = float(cluster.d1_v2.get("p_non_zero", 0.5)) if cluster.d1_v2 is not None else 0.5
    wm_conf = float(v["wmrz2"].confidence) if "wmrz2" in v else 0.0
    cb_conf = float(v["carbon"].confidence) if "carbon" in v else 0.0
    v8_p = float(v["v8"].confidence) if "v8" in v else 0.0
    near_12s = (
        1.0
        if any(
            k != cluster_idx
            and bundle.clusters[k].athlete == ath
            and abs(float(bundle.clusters[k].timestamp_sec) - ts) <= 12.0
            for k in range(len(bundle.clusters))
        )
        else 0.0
    )
    in_b71 = 1.0 if "base_v71" in v else 0.0

    return np.array(
        [
            has_wm,
            has_cb,
            has_arb8,
            has_d1,
            has_fm,
            frac_vlm,
            frac_cv,
            (arb8_prob - 0.5) * has_arb8,
            (d1_pnz - 0.5) * has_d1,
            wm_conf,
            cb_conf,
            v8_p,
            near_12s,
            float(cluster.ref_vis_at_t),
            in_b71,
        ],
        dtype=np.float64,
    )


class RegimeAwareEventCombiner:
    """Strictly nested Regime-Aware Event-Level Logistic Combiner (C3) & Hybrid (C4)."""

    def __init__(
        self,
        *,
        c_grid: tuple[float, ...] = (0.15, 0.5, 1.5, 4.0),
        tau_grid: tuple[float, ...] = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65),
        hybrid_band_grid: tuple[tuple[float, float], ...] = (
            (0.05, 0.95),
            (0.15, 0.85),
            (0.20, 0.80),
            (0.25, 0.75),
        ),
        n_inner_folds: int = 4,
    ) -> None:
        self.c_grid = c_grid
        self.tau_grid = tau_grid
        self.hybrid_band_grid = hybrid_band_grid
        self.n_inner_folds = n_inner_folds

    @staticmethod
    def _match_arb8_for_cluster(
        bundle: MatchVoterBundle,
        cl: EventCluster,
        arb8_by_mid: dict[str, list[dict[str, Any]]],
    ) -> dict[str, Any] | None:
        arbs = arb8_by_mid.get(bundle.match_id) or []
        if not arbs:
            return None
        ts = float(cl.timestamp_sec)
        return min(
            (
                a
                for a in arbs
                if str(a.get("athlete_expected") or "") == cl.athlete
                and abs(float(a.get("timestamp_sec", 0.0)) - ts) <= 5.0
            ),
            key=lambda a: abs(float(a.get("timestamp_sec", 0.0)) - ts),
            default=None,
        )

    def evaluate_nested(
        self,
        bundles: list[MatchVoterBundle],
        gt_by_id: dict[str, tuple[int, int]],
        timelines_by_id: dict[str, list[dict[str, Any]]],
        arb8_by_mid: dict[str, list[dict[str, Any]]],
        c2_preds: dict[str, tuple[int, int]],
        c2_evs: dict[str, list[dict[str, Any]]],
        *,
        group_key: str = "video_id",
    ) -> dict[str, Any]:
        """Evaluates C3 (Regime-Aware Logistic) and C4 (C2+C3 Hybrid) strictly out-of-fold."""
        n_dim = len(REGIME_AWARE_FEATURE_NAMES)
        feats_by_i: list[np.ndarray] = []
        inc2_by_i: list[list[bool]] = []
        labels_by_i: list[list[int]] = []

        for b in bundles:
            gt_a, gt_b = gt_by_id[b.match_id]
            v5_a, v5_b = b.match_points_by_voter.get("v5", (0, 0))
            labels_by_i.append(
                label_clusters_from_gt_timeline(
                    b.clusters,
                    gt_a,
                    gt_b,
                    timelines_by_id.get(b.match_id, []),
                    b.start_sec,
                    v5_a,
                    v5_b,
                    anchor_voter="m1",
                )
            )
            fl: list[np.ndarray] = []
            icl: list[bool] = []
            match_c2_evs = c2_evs.get(b.match_id) or []
            for j, cl in enumerate(b.clusters):
                av = self._match_arb8_for_cluster(b, cl, arb8_by_mid)
                fl.append(extract_regime_aware_features(cl, j, b, av))
                icl.append(
                    any(
                        str(e.get("athlete")) == cl.athlete
                        and abs(float(e.get("timestamp_sec", 0.0)) - float(cl.timestamp_sec)) <= 5.0
                        for e in match_c2_evs
                    )
                )
            feats_by_i.append(np.array(fl, dtype=np.float64) if fl else np.zeros((0, n_dim)))
            inc2_by_i.append(icl)

        groups = sorted({str(getattr(b, group_key)) for b in bundles})
        oof_c3: dict[str, tuple[int, int]] = {}
        oof_c4: dict[str, tuple[int, int]] = {}
        fold_c3_cfgs: list[dict[str, Any]] = []
        fold_c4_cfgs: list[dict[str, Any]] = []
        fold_coefs: list[np.ndarray] = []

        for g in groups:
            tr_idx = [i for i, b in enumerate(bundles) if str(getattr(b, group_key)) != g]
            te_idx = [i for i, b in enumerate(bundles) if str(getattr(b, group_key)) == g]
            inner_vids = sorted({bundles[i].video_id for i in tr_idx})
            k_inner = max(2, min(self.n_inner_folds, len(inner_vids)))
            vid_to_f = {vid: idx % k_inner for idx, vid in enumerate(inner_vids)}

            best_c3 = (1.0, 0.50)
            best_c3_mae = float("inf")
            best_c4 = (1.0, 0.05, 0.95)
            best_c4_mae = float("inf")

            for c_val in self.c_grid:
                ip: dict[int, list[float]] = {}
                for kf in range(k_inner):
                    itr = [i for i in tr_idx if vid_to_f[bundles[i].video_id] != kf]
                    ite = [i for i in tr_idx if vid_to_f[bundles[i].video_id] == kf]
                    Xi_list = [
                        feats_by_i[i][j]
                        for i in itr
                        for j, cl in enumerate(bundles[i].clusters)
                        if not cl.is_unanimous
                    ]
                    yi_list = [
                        labels_by_i[i][j]
                        for i in itr
                        for j, cl in enumerate(bundles[i].clusters)
                        if not cl.is_unanimous
                    ]
                    clf_i = (
                        LogisticRegression(C=float(c_val), max_iter=500, random_state=42).fit(
                            np.array(Xi_list), np.array(yi_list)
                        )
                        if Xi_list and len(set(yi_list)) >= 2
                        else None
                    )
                    for i in ite:
                        ps: list[float] = []
                        for j, cl in enumerate(bundles[i].clusters):
                            if cl.is_unanimous:
                                ps.append(1.0)
                            elif clf_i is None:
                                ps.append(0.5)
                            else:
                                ps.append(float(clf_i.predict_proba(feats_by_i[i][j : j + 1])[0, 1]))
                        ip[i] = ps

                for tau in self.tau_grid:
                    tot = 0.0
                    for i in tr_idx:
                        pa = sum(
                            cl.pred_points
                            for cl, p in zip(bundles[i].clusters, ip[i], strict=True)
                            if p >= tau and cl.athlete == "A"
                        )
                        pb = sum(
                            cl.pred_points
                            for cl, p in zip(bundles[i].clusters, ip[i], strict=True)
                            if p >= tau and cl.athlete == "B"
                        )
                        pa, pb = project_ibjjf_legal_pair(pa, pb)
                        gt_a, gt_b = gt_by_id[bundles[i].match_id]
                        tot += float(compute_match_score_metrics(gt_a, gt_b, pa, pb)["err_best"])
                    if tot / max(1, len(tr_idx)) < best_c3_mae - 1e-9:
                        best_c3_mae = tot / max(1, len(tr_idx))
                        best_c3 = (float(c_val), float(tau))

                for td, ta in self.hybrid_band_grid:
                    tot = 0.0
                    for i in tr_idx:
                        b = bundles[i]
                        pa0, pb0 = c2_preds[b.match_id]
                        da = 0
                        db = 0
                        for cl, p, ic in zip(b.clusters, ip[i], inc2_by_i[i], strict=True):
                            if cl.is_unanimous:
                                continue
                            if ic and p < td:
                                if cl.athlete == "A":
                                    da -= cl.pred_points
                                else:
                                    db -= cl.pred_points
                            elif (not ic) and p >= ta:
                                if cl.athlete == "A":
                                    da += cl.pred_points
                                else:
                                    db += cl.pred_points
                        na, nb = project_ibjjf_legal_pair(max(0, pa0 + da), max(0, pb0 + db))
                        gt_a, gt_b = gt_by_id[b.match_id]
                        tot += float(compute_match_score_metrics(gt_a, gt_b, na, nb)["err_best"])
                    if tot / max(1, len(tr_idx)) < best_c4_mae - 1e-9:
                        best_c4_mae = tot / max(1, len(tr_idx))
                        best_c4 = (float(c_val), float(td), float(ta))

            fold_c3_cfgs.append({"fold": g, "C": best_c3[0], "tau": best_c3[1]})
            fold_c4_cfgs.append(
                {"fold": g, "C": best_c4[0], "tau_drop": best_c4[1], "tau_add": best_c4[2]}
            )

            Xtr_list = [
                feats_by_i[i][j]
                for i in tr_idx
                for j, cl in enumerate(bundles[i].clusters)
                if not cl.is_unanimous
            ]
            ytr_list = [
                labels_by_i[i][j]
                for i in tr_idx
                for j, cl in enumerate(bundles[i].clusters)
                if not cl.is_unanimous
            ]
            clf3 = (
                LogisticRegression(C=best_c3[0], max_iter=500, random_state=42).fit(
                    np.array(Xtr_list), np.array(ytr_list)
                )
                if Xtr_list and len(set(ytr_list)) >= 2
                else None
            )
            clf4 = (
                LogisticRegression(C=best_c4[0], max_iter=500, random_state=42).fit(
                    np.array(Xtr_list), np.array(ytr_list)
                )
                if Xtr_list and len(set(ytr_list)) >= 2
                else None
            )
            if clf3 is not None:
                fold_coefs.append(clf3.coef_[0].copy())

            for i in te_idx:
                b = bundles[i]
                mid = b.match_id
                pa3 = 0
                pb3 = 0
                pa4, pb4 = c2_preds[mid]
                da4 = 0
                db4 = 0
                for j, (cl, ic) in enumerate(zip(b.clusters, inc2_by_i[i], strict=True)):
                    p3 = (
                        1.0
                        if cl.is_unanimous
                        else (
                            float(clf3.predict_proba(feats_by_i[i][j : j + 1])[0, 1])
                            if clf3 is not None
                            else 0.5
                        )
                    )
                    if p3 >= best_c3[1]:
                        if cl.athlete == "A":
                            pa3 += cl.pred_points
                        else:
                            pb3 += cl.pred_points

                    if not cl.is_unanimous:
                        p4 = (
                            float(clf4.predict_proba(feats_by_i[i][j : j + 1])[0, 1])
                            if clf4 is not None
                            else 0.5
                        )
                        if ic and p4 < best_c4[1]:
                            if cl.athlete == "A":
                                da4 -= cl.pred_points
                            else:
                                db4 -= cl.pred_points
                        elif (not ic) and p4 >= best_c4[2]:
                            if cl.athlete == "A":
                                da4 += cl.pred_points
                            else:
                                db4 += cl.pred_points

                oof_c3[mid] = project_ibjjf_legal_pair(pa3, pb3)
                oof_c4[mid] = project_ibjjf_legal_pair(max(0, pa4 + da4), max(0, pb4 + db4))

        mean_weights = (
            {
                k: round(float(v), 4)
                for k, v in zip(REGIME_AWARE_FEATURE_NAMES, np.mean(fold_coefs, axis=0), strict=True)
            }
            if fold_coefs
            else {}
        )
        return {
            "c3_oof_preds": oof_c3,
            "c4_oof_preds": oof_c4,
            "c3_fold_configs": fold_c3_cfgs,
            "c4_fold_configs": fold_c4_cfgs,
            "c3_mean_feature_weights": mean_weights,
        }


def classify_recoverability_tier(
    bundle: MatchVoterBundle,
    gt_pts: tuple[int, int],
    pred_pts: tuple[int, int],
    event_oracle_err: float,
) -> str:
    """Separates remaining errors into recoverable vs irreducible perceptual ceiling."""
    err = float(
        compute_match_score_metrics(gt_pts[0], gt_pts[1], pred_pts[0], pred_pts[1])["err_best"]
    )
    gt_tot = int(gt_pts[0]) + int(gt_pts[1])
    pred_tot = int(pred_pts[0]) + int(pred_pts[1])

    # If Event-Level Oracle beats our prediction by >= 1.0 pt, cached signals already hold the answer
    if float(event_oracle_err) <= err - 1.0:
        return "recoverable_arbiter_split"

    # Missing whole-match ref-zoom or high-FPS coverage on an under-counted match
    has_wm = "wmrz2" in bundle.available_voters
    has_hf = bool({"v71", "hf5", "fmrz3", "wmrz2"} & bundle.available_voters)
    if (not has_wm or not has_hf) and pred_tot < gt_tot and bundle.ref_visible_pct >= 75.0:
        return "recoverable_missing_voter"

    # Off-camera referee blindspot where no voter saw the score
    if bundle.ref_visible_pct < 75.0 and float(event_oracle_err) >= 1.5:
        return "irreducible_off_camera"

    # All 12 cached voters unanimously disagree with HUD (unclicked table score / phantom gesture / rapid cap)
    if float(event_oracle_err) >= 1.5:
        return "irreducible_unanimous_hud_disagree"

    return "recoverable_arbiter_split"
