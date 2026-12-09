#!/usr/bin/env python3
"""Forensic tail decomposition for high-scoring BJJ combo under-counting on v2.4 clean calibration bouts.

Strictly calibration-only (zero heldout access). Compares `cache_v23_fx2_temporal_v3/shards/`
against `fx2-student-v2-6fps` features and `event_labels_v1.jsonl` ground-truth timelines across
the top-30 highest-error clean v2.4 Gold matches (`gold_hd_singlecam_ocr_clean == True`).

Classifies every missed or mismatched GT scoring event into 5 mutually exclusive root causes:
  (a) No hand crop captured (zero `r_frame`/`dr_t` raises within `[-25s, +3s]` of `hud_t`)
  (b) Merged into a neighboring cluster / refractory suppression
  (c) Captured raise scored below DP emission threshold (records `p_points`, `q_val`, `pred_value`)
  (d) Wrong finger value (matched in time, wrong `{2, 3, 4}` value)
  (e) Merged HUD dump (`>= +5` single jump)

Outputs concise Markdown and JSON reports to:
  - `knowledge_base/evals/scoreboard_v2/combo_tail_audit.md`
  - `knowledge_base/evals/scoreboard_v2/combo_tail_audit.json`
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "backend") not in sys.path:
    sys.path.insert(0, str(REPO / "backend"))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from rollmetrics.video.temporal_match_decoder import (
    DEFAULT_TEMPORAL_MODEL_REL,
    CandidateRaiseEpisode,
    NumpyTemporalEpisodeClassifier,
    SoftIBJJFStateGraph,
    _episode_award_time,
    apply_cross_arm_cooccurrence_potentials,
    apply_soft_state_graph_potentials,
    cluster_arm_episodes,
    extract_candidate_episodes,
)
from train_temporal_decoder import (
    fast_load_bout_features,
    load_refined_train_events,
    resolve_bout_npz_path,
)

DEFAULT_DATASET = REPO / "knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl"
DEFAULT_SHARDS_DIR = REPO / "benchmarks/scoreboard_v2/cloud_runs/cache_v23_fx2_temporal_v3/shards"
DEFAULT_CACHE_DIR = REPO / "data/runtime/feature_cache/fx2-student-v2-6fps"
DEFAULT_MODEL_PATH = REPO / DEFAULT_TEMPORAL_MODEL_REL
DEFAULT_OUT_MD = REPO / "knowledge_base/evals/scoreboard_v2/combo_tail_audit.md"
DEFAULT_OUT_JSON = REPO / "knowledge_base/evals/scoreboard_v2/combo_tail_audit.json"

POINT_KIND_TO_VAL: dict[str, int] = {
    "two_fingers_vertical": 2,
    "three_fingers_vertical": 3,
    "four_fingers_vertical": 4,
}

ROOT_CAUSE_KEYS: tuple[str, ...] = (
    "a_no_hand_crop",
    "b_merged_or_refractory",
    "c_below_dp_threshold",
    "d_wrong_finger_value",
    "e_merged_hud_dump",
)

ROOT_CAUSE_LABELS: dict[str, str] = {
    "a_no_hand_crop": "(a) No hand crop captured",
    "b_merged_or_refractory": "(b) Merged into neighboring cluster / refractory suppression",
    "c_below_dp_threshold": "(c) Captured raise scored below DP emission threshold",
    "d_wrong_finger_value": "(d) Wrong finger value",
    "e_merged_hud_dump": "(e) Merged HUD dump (>= +5 single jump)",
}


def compute_error_distribution(errors: list[float]) -> dict[str, Any]:
    """Computes Median, p75, p90, Exact %, <= 1pt %, <= 2pt %, and Mean MAE."""
    if not errors:
        return {
            "count": 0,
            "median": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "exact_count": 0,
            "exact_pct": 0.0,
            "le_1pt_count": 0,
            "le_1pt_pct": 0.0,
            "le_2pt_count": 0,
            "le_2pt_pct": 0.0,
            "mean_mae": 0.0,
        }
    arr = np.asarray(errors, dtype=np.float64)
    n = len(arr)
    exact_c = int(np.sum(arr == 0.0))
    le1_c = int(np.sum(arr <= 1.0))
    le2_c = int(np.sum(arr <= 2.0))
    return {
        "count": n,
        "median": round(float(np.median(arr)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "exact_count": exact_c,
        "exact_pct": round(100.0 * exact_c / n, 1),
        "le_1pt_count": le1_c,
        "le_1pt_pct": round(100.0 * le1_c / n, 1),
        "le_2pt_count": le2_c,
        "le_2pt_pct": round(100.0 * le2_c / n, 1),
        "mean_mae": round(float(np.mean(arr)), 4),
    }


def best_side_mae(gt_a: int, gt_b: int, cv_a: int, cv_b: int) -> float:
    """Computes arm-permutation-invariant per-athlete point MAE."""
    return float(min(0.5 * (abs(cv_a - gt_a) + abs(cv_b - gt_b)), 0.5 * (abs(cv_a - gt_b) + abs(cv_b - gt_a))))


def match_events_closest(
    gt_evs: list[dict[str, Any]],
    cv_evs: list[dict[str, Any]],
    lo: float = -25.0,
    hi: float = 3.0,
    primary_lo: float = -12.0,
) -> dict[int, int]:
    """One-to-one event matching preferring `[primary_lo, hi]` first, then `[lo, primary_lo)`, closest to `-1.5s` lead."""
    pairs: list[tuple[int, float, int, int]] = []
    for gi, g in enumerate(gt_evs):
        gt_t = float(g["t"])
        for ci, c in enumerate(cv_evs):
            dt = float(c["t"]) - gt_t
            if lo <= dt <= hi:
                tier = 0 if primary_lo <= dt <= hi else 1
                pairs.append((tier, abs(dt + 1.5), gi, ci))
    pairs.sort()
    used_g: set[int] = set()
    used_c: set[int] = set()
    matched: dict[int, int] = {}
    for _, _, gi, ci in pairs:
        if gi in used_g or ci in used_c:
            continue
        used_g.add(gi)
        used_c.add(ci)
        matched[gi] = ci
    return matched


def load_clean_v24_rows(dataset_path: Path) -> list[dict[str, Any]]:
    """Loads strictly calibration-split `gold_hd_singlecam_ocr_clean == True` rows (zero heldout access)."""
    clean: list[dict[str, Any]] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get("split") or "") != "calibration":
            raise ValueError(f"Refusing non-calibration row {row.get('match_id')} (split={row.get('split')})")
        if row.get("gold_hd_singlecam_ocr_clean") is True:
            clean.append(row)
    return clean


def _gt_events_for_row(row: dict[str, Any], refined_map: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    mid = str(row["match_id"])
    if refined_map.get(mid):
        return sorted(refined_map[mid], key=lambda e: float(e["t"]))
    off = float(row.get("start_sec", 0.0))
    evs: list[dict[str, Any]] = []
    for g in row.get("ground_truth", {}).get("timeline_events") or []:
        delta = int(g.get("pts_delta", g.get("point_delta", 0)) or 0)
        if delta > 0:
            evs.append({
                "t": float(g["video_sec"]) - off,
                "side": str(g.get("athlete") or g.get("side") or "A"),
                "value": delta,
                "merged": delta not in (2, 3, 4),
            })
    evs.sort(key=lambda e: float(e["t"]))
    return evs


def _episode_student_stats(
    ep: CandidateRaiseEpisode,
    r_t: np.ndarray,
    r_ps: np.ndarray,
    r_pv: np.ndarray,
    r_tok: np.ndarray,
) -> dict[str, Any]:
    if len(r_t) == 0:
        return {"max_p_points": 0.0, "mean_p_points": 0.0, "pred_value": 0, "distinct_values": [], "has_value_transition": False}
    mask = (r_t >= ep.t0 - 0.1) & (r_t <= ep.t1 + 0.1) & r_tok
    if not np.any(mask):
        return {"max_p_points": 0.0, "mean_p_points": 0.0, "pred_value": 0, "distinct_values": [], "has_value_transition": False}
    p_pts = r_ps[mask, 0]
    pv = r_pv[mask]
    max_p = float(np.max(p_pts))
    mean_p = float(np.mean(p_pts))
    w_pv = np.sum(pv * np.clip(p_pts, 0.05, 1.0)[:, None], axis=0)
    pred_v = int(np.argmax(w_pv)) + 2
    hi = p_pts >= 0.45
    distinct_vals: list[int] = []
    has_transition = False
    if np.any(hi):
        hi_v = np.argmax(pv[hi], axis=1) + 2
        hi_pmax = np.max(pv[hi], axis=1)
        # Count values that are clearly held for >= 3 frames (>= 0.5s at 6fps)
        val_counts = Counter(int(v) for v, pm in zip(hi_v.tolist(), hi_pmax.tolist()) if pm >= 0.55)
        distinct_vals = sorted(v for v, cnt in val_counts.items() if cnt >= 2)
        held_vals = [v for v, cnt in val_counts.items() if cnt >= 3]
        has_transition = len(held_vals) >= 2
    return {
        "max_p_points": round(max_p, 3),
        "mean_p_points": round(mean_p, 3),
        "pred_value": pred_v,
        "distinct_values": distinct_vals,
        "has_value_transition": has_transition,
    }


def classify_match_events(
    *,
    match_id: str,
    hud_template: str,
    gt_evs: list[dict[str, Any]],
    cv_evs: list[dict[str, Any]],
    r_t: np.ndarray,
    r_ps: np.ndarray,
    r_pv: np.ndarray,
    r_tok: np.ndarray,
    dr_t: np.ndarray,
    dr_ps: np.ndarray,
    dr_pv: np.ndarray,
    dr_tok: np.ndarray,
    episodes: list[CandidateRaiseEpisode],
    p4_list: list[np.ndarray],
    kept_eis: set[int],
    post_p4_by_ei: dict[int, np.ndarray],
) -> list[dict[str, Any]]:
    """Classifies every GT scoring event in one match into exact mutually exclusive root causes."""
    matched_map = match_events_closest(gt_evs, cv_evs, lo=-25.0, hi=3.0, primary_lo=-12.0)

    # Map each emitted CV event to its nearest fx2 candidate episode
    cv_to_ei: dict[int, int] = {}
    for ci, c in enumerate(cv_evs):
        best_ei: int | None = None
        best_dt = 999.0
        for ei, ep in enumerate(episodes):
            if ep.arm != c["arm"]:
                continue
            dt = min(
                abs(_episode_award_time(ep) - float(c["t"])),
                abs(ep.t0 - float(c["t"])),
                abs(ep.t1 - float(c.get("t_end", c["t"]))),
            )
            if ep.t0 - 1.5 <= float(c["t"]) <= ep.t1 + 1.5:
                dt = min(dt, 0.0)
            if dt < best_dt:
                best_dt = dt
                best_ei = ei
        if best_ei is not None and best_dt <= 2.5:
            cv_to_ei[ci] = best_ei

    consumed_eis = {cv_to_ei[ci] for ci in matched_map.values() if ci in cv_to_ei}
    ep_stats = [_episode_student_stats(ep, r_t, r_ps, r_pv, r_tok) for ep in episodes]

    # Track unconsumed episodes already assigned to an earlier missed atomic event (to detect 2+ missed events in 1 merged episode)
    claimed_unconsumed_ep: dict[int, int] = {}

    results: list[dict[str, Any]] = []
    for gi, g in enumerate(gt_evs):
        ht = float(g["t"])
        val = int(g["value"])
        side = str(g["side"])
        is_merged_hud = bool(g.get("merged", False)) or val >= 5
        ci = matched_map.get(gi)

        mr = (r_t >= ht - 25.0) & (r_t <= ht + 3.0) if len(r_t) else np.zeros(0, dtype=bool)
        mdr = (dr_t >= ht - 25.0) & (dr_t <= ht + 3.0) if len(dr_t) else np.zeros(0, dtype=bool)
        n_r_win = int(np.sum(mr))
        n_dr_win = int(np.sum(mdr))

        ppts_r = r_ps[mr & r_tok, 0] if (len(r_t) and np.any(mr & r_tok)) else np.zeros(0, dtype=np.float32)
        ppts_dr = dr_ps[mdr & dr_tok, 0] if (len(dr_t) and np.any(mdr & dr_tok)) else np.zeros(0, dtype=np.float32)
        win_max_ppts = float(max(np.max(ppts_r) if len(ppts_r) else 0.0, np.max(ppts_dr) if len(ppts_dr) else 0.0))

        win_eis = [ei for ei, ep in enumerate(episodes) if ep.t1 >= ht - 25.0 and ep.t0 <= ht + 3.0]
        near_eis = [ei for ei in win_eis if episodes[ei].t1 >= ht - 12.0 and episodes[ei].t0 <= ht + 3.0]

        base_rec: dict[str, Any] = {
            "match_id": match_id,
            "hud_template": hud_template,
            "gt_idx": gi,
            "hud_t": round(ht, 2),
            "side": side,
            "gt_value": val,
            "n_r_frame_win": n_r_win,
            "n_dr_t_win": n_dr_win,
            "win_max_p_points_v2": round(win_max_ppts, 3),
        }

        # (e) Merged HUD dump (>= +5 single jump)
        if is_merged_hud:
            emitted_val = int(cv_evs[ci]["value"]) if ci is not None else 0
            deficit = max(0, val - emitted_val)
            has_val_trans = any(ep_stats[ei]["has_value_transition"] for ei in win_eis)
            long_ep = any(episodes[ei].dur >= 3.5 and ep_stats[ei]["max_p_points"] >= 0.45 for ei in win_eis)
            if n_r_win == 0 and n_dr_win == 0:
                sub_cause = "e_no_hand_crop"
            elif has_val_trans or long_ep:
                sub_cause = "e_merged_combo_episode"
            elif emitted_val > 0:
                sub_cause = "e_partial_emit_missing_partner"
            else:
                sub_cause = "e_below_dp_threshold"
            results.append({
                **base_rec,
                "status": "error" if deficit > 0 else "exact_tp",
                "root_cause": "e_merged_hud_dump",
                "sub_cause": sub_cause,
                "emitted_value": emitted_val,
                "pts_deficit": deficit,
                "has_value_transition_in_ep": has_val_trans,
            })
            continue

        # Matched atomic event -> exact TP or (d) Wrong finger value
        if ci is not None:
            cv_e = cv_evs[ci]
            emitted_val = int(cv_e["value"])
            matched_ei = cv_to_ei.get(ci)
            st_info = ep_stats[matched_ei] if matched_ei is not None else {}
            if emitted_val == val:
                results.append({
                    **base_rec,
                    "status": "exact_tp",
                    "root_cause": "exact_tp",
                    "emitted_value": emitted_val,
                    "emitted_t": round(float(cv_e["t"]), 2),
                    "pts_deficit": 0,
                })
            else:
                results.append({
                    **base_rec,
                    "status": "error",
                    "root_cause": "d_wrong_finger_value",
                    "emitted_value": emitted_val,
                    "emitted_t": round(float(cv_e["t"]), 2),
                    "pts_deficit": abs(val - emitted_val),
                    "signed_pts_diff": emitted_val - val,
                    "student_v2_pred_value": st_info.get("pred_value", 0),
                    "student_v2_p_points": st_info.get("max_p_points", 0.0),
                })
            continue

        # Unmatched atomic {2, 3, 4} event:
        # (a) No hand crop captured (zero r_frame and zero dr_t within [-25s, +3s])
        if n_r_win == 0 and n_dr_win == 0:
            results.append({
                **base_rec,
                "status": "error",
                "root_cause": "a_no_hand_crop",
                "emitted_value": 0,
                "pts_deficit": val,
            })
            continue

        # (b) Merged into a neighboring cluster / refractory suppression
        merged_consumed = [ei for ei in near_eis if ei in consumed_eis]
        nms_suppressed = [
            ei
            for ei in near_eis
            if ei not in kept_eis
            and (ep_stats[ei]["max_p_points"] >= 0.35 or (1.0 - float(p4_list[ei][0])) >= 0.25)
        ]
        # Same-side duplicate-pin potential suppression (e.g. Mount +4 -> Back +4 within 16s)
        dup_pin_suppressed = False
        if val in (3, 4):
            for c in cv_evs:
                if (
                    int(c["value"]) == val
                    and 0.0 < (ht - float(c["t"])) <= 16.0
                    and any(ep_stats[ei]["max_p_points"] >= 0.45 and ei not in consumed_eis for ei in near_eis)
                ):
                    dup_pin_suppressed = True
                    break
        # Shared single merged episode covering 2+ consecutive unmatched GT events on the same side
        shared_unconsumed_ep = [
            ei
            for ei in near_eis
            if ei in claimed_unconsumed_ep
            and episodes[ei].dur >= 3.0
            and abs(ht - float(gt_evs[claimed_unconsumed_ep[ei]]["t"])) <= 6.5
            and gt_evs[claimed_unconsumed_ep[ei]]["side"] == side
        ]
        near_emitted_cv = [
            c
            for c in cv_evs
            if (ht - 6.5 <= float(c["t"]) <= ht + 3.0) or (float(c["t"]) - 1.5 <= ht <= float(c.get("t_end", c["t"])) + 3.0)
        ]

        if merged_consumed or nms_suppressed or dup_pin_suppressed or shared_unconsumed_ep or near_emitted_cv:
            if merged_consumed:
                has_vt = any(ep_stats[ei]["has_value_transition"] for ei in merged_consumed)
                sub_b = "b_single_episode_value_transition" if has_vt else "b_episode_merged_with_neighbor"
            elif dup_pin_suppressed:
                sub_b = "b_dup_pin_state_graph_suppression"
            elif nms_suppressed:
                sub_b = "b_nms_refractory_suppression"
            elif shared_unconsumed_ep:
                sub_b = "b_shared_long_episode_two_events"
            else:
                sub_b = "b_close_neighbor_emitted_absorption"
            best_b_ei = (merged_consumed or nms_suppressed or shared_unconsumed_ep or near_eis or win_eis)[0]
            results.append({
                **base_rec,
                "status": "error",
                "root_cause": "b_merged_or_refractory",
                "sub_cause": sub_b,
                "emitted_value": 0,
                "pts_deficit": val,
                "p_points": ep_stats[best_b_ei]["max_p_points"],
                "distinct_values_in_ep": ep_stats[best_b_ei]["distinct_values"],
                "ep_dur_sec": round(episodes[best_b_ei].dur, 2),
            })
            continue

        # (c) Captured raise scored below DP emission threshold
        cand_eis = [ei for ei in near_eis if ei not in consumed_eis]
        if not cand_eis:
            cand_eis = [ei for ei in win_eis if ei not in consumed_eis]
        best_ei_c: int | None = None
        best_score_c = (-1.0, -1.0)
        for ei in cand_eis:
            p4_eff = post_p4_by_ei.get(ei, p4_list[ei])
            q_val = 1.0 - float(p4_eff[0])
            sc = (ep_stats[ei]["max_p_points"], q_val)
            if sc > best_score_c:
                best_score_c = sc
                best_ei_c = ei

        if best_ei_c is not None:
            claimed_unconsumed_ep[best_ei_c] = gi
            p4_eff = post_p4_by_ei.get(best_ei_c, p4_list[best_ei_c])
            q_val = round(1.0 - float(p4_eff[0]), 3)
            q_raw = round(1.0 - float(p4_list[best_ei_c][0]), 3)
            pred_val_dec = int(np.argmax(p4_eff[1:4])) + 2
            st_c = ep_stats[best_ei_c]
            ep_c = episodes[best_ei_c]
            sub_c = "c_high_student_ppts_ge_040" if st_c["max_p_points"] >= 0.40 else "c_weak_or_flicker_ppts_lt_040"
            results.append({
                **base_rec,
                "status": "error",
                "root_cause": "c_below_dp_threshold",
                "sub_cause": sub_c,
                "emitted_value": 0,
                "pts_deficit": val,
                "p_points": st_c["max_p_points"],
                "p_points_mean": st_c["mean_p_points"],
                "q_val": q_val,
                "q_val_pre_potentials": q_raw,
                "pred_value": st_c["pred_value"],
                "decoder_pred_value": pred_val_dec,
                "ep_t0": round(ep_c.t0, 2),
                "ep_t1": round(ep_c.t1, 2),
                "ep_dur_sec": round(ep_c.dur, 2),
            })
        else:
            # Raises existed in window only on episodes already consumed outside near_eis
            results.append({
                **base_rec,
                "status": "error",
                "root_cause": "c_below_dp_threshold",
                "sub_cause": "c_weak_or_flicker_ppts_lt_040",
                "emitted_value": 0,
                "pts_deficit": val,
                "p_points": round(win_max_ppts, 3),
                "p_points_mean": 0.0,
                "q_val": 0.0,
                "q_val_pre_potentials": 0.0,
                "pred_value": 0,
                "decoder_pred_value": 0,
            })

    return results


def run_audit(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    shards_dir: Path = DEFAULT_SHARDS_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    top_k: int = 30,
) -> dict[str, Any]:
    """Runs the full forensic tail decomposition on clean v2.4 calibration bouts."""
    clean_rows = load_clean_v24_rows(dataset_path)
    allowed_mids = {str(r["match_id"]) for r in clean_rows}
    refined_map = load_refined_train_events(allowed_mids)

    match_records: list[dict[str, Any]] = []
    for row in clean_rows:
        mid = str(row["match_id"])
        shard_path = shards_dir / f"{mid}.json"
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing v3 shard for calibration match {mid}: {shard_path}")
        sh = json.loads(shard_path.read_text(encoding="utf-8"))
        ga = int(row.get("in_clip_verified_points_a", row["ground_truth"]["points_a"]))
        gb = int(row.get("in_clip_verified_points_b", row["ground_truth"]["points_b"]))
        ca, cb = int(sh["cv_pts"][0]), int(sh["cv_pts"][1])
        err = best_side_mae(ga, gb, ca, cb)
        match_records.append({
            "match_id": mid,
            "hud_template": str(row.get("hud_template", sh.get("hud_template", "unknown"))),
            "gt_a": ga,
            "gt_b": gb,
            "gt_total": ga + gb,
            "cv_a": ca,
            "cv_b": cb,
            "cv_total": ca + cb,
            "signed_total_diff": (ca + cb) - (ga + gb),
            "pts_mae": err,
            "ref_visible_pct": float(sh.get("ref_visible_pct", 0.0)),
            "row": row,
            "shard": sh,
        })

    match_records.sort(key=lambda x: (-x["pts_mae"], -x["gt_total"], x["match_id"]))
    top_matches = match_records[:top_k]
    rest_matches = match_records[top_k:]

    all_errs = [m["pts_mae"] for m in match_records]
    top_errs = [m["pts_mae"] for m in top_matches]
    rest_errs = [m["pts_mae"] for m in rest_matches]
    high_score_errs = [m["pts_mae"] for m in match_records if m["gt_total"] >= 10]
    low_score_errs = [m["pts_mae"] for m in match_records if m["gt_total"] < 10]

    by_family_dist: dict[str, dict[str, Any]] = {}
    fam_groups: dict[str, list[float]] = defaultdict(list)
    for m in match_records:
        fam_groups[m["hud_template"]].append(m["pts_mae"])
    for fam in sorted(fam_groups):
        by_family_dist[fam] = compute_error_distribution(fam_groups[fam])

    clf = NumpyTemporalEpisodeClassifier.load(model_path)

    all_events: list[dict[str, Any]] = []
    top_match_summaries: list[dict[str, Any]] = []
    total_phantom_events = 0
    total_phantom_pts = 0

    for rank, m in enumerate(top_matches, 1):
        mid = m["match_id"]
        row = m["row"]
        sh = m["shard"]
        gt_evs = _gt_events_for_row(row, refined_map)
        cv_evs = sorted(
            [
                {
                    "t": float(e["t_start"]),
                    "t_end": float(e["t_end"]),
                    "dur": float(e["duration_sec"]),
                    "value": POINT_KIND_TO_VAL[e["kind"]],
                    "arm": str(e["arm"]),
                    "confidence": float(e["confidence"]),
                }
                for e in sh.get("events", [])
                if e.get("kind") in POINT_KIND_TO_VAL
            ],
            key=lambda x: x["t"],
        )

        matched_map = match_events_closest(gt_evs, cv_evs, lo=-25.0, hi=3.0, primary_lo=-12.0)
        matched_cis = set(matched_map.values())
        phantoms = [c for ci, c in enumerate(cv_evs) if ci not in matched_cis]
        total_phantom_events += len(phantoms)
        total_phantom_pts += sum(int(c["value"]) for c in phantoms)

        npz_path = resolve_bout_npz_path(row, cache_dir)
        bf = fast_load_bout_features(npz_path)
        fps = float(bf.meta.get("fps", 6.0))
        sg = SoftIBJJFStateGraph.run_on_arrays(bf.arrays, bf.frame_hw, fps=fps)
        episodes, _ = extract_candidate_episodes(bf.arrays, bf.frame_hw, fps=fps, state_graph=sg)
        p4_list = clf.predict_episodes(episodes)

        r_raw = [(i, _episode_award_time(episodes[i]), p4_list[i]) for i in range(len(episodes)) if episodes[i].arm == "right"]
        l_raw = [(i, _episode_award_time(episodes[i]), p4_list[i]) for i in range(len(episodes)) if episodes[i].arm == "left"]
        r_cl = cluster_arm_episodes(r_raw)
        l_cl = cluster_arm_episodes(l_raw)
        kept_eis = {int(c["best_ei"]) for c in r_cl + l_cl}
        r_cl2, l_cl2 = apply_cross_arm_cooccurrence_potentials(r_cl, l_cl)
        r_cl3 = apply_soft_state_graph_potentials(r_cl2, episodes, sg)
        l_cl3 = apply_soft_state_graph_potentials(l_cl2, episodes, sg)
        post_p4_by_ei = {int(c["best_ei"]): c["p4"] for c in r_cl3 + l_cl3}

        t_arr = bf.arrays["t"]
        r_frame = bf.arrays["r_frame"]
        r_t = t_arr[r_frame] if len(r_frame) else np.zeros(0, dtype=np.float64)
        ev_rows = classify_match_events(
            match_id=mid,
            hud_template=m["hud_template"],
            gt_evs=gt_evs,
            cv_evs=cv_evs,
            r_t=r_t,
            r_ps=bf.arrays["r_ps"],
            r_pv=bf.arrays["r_pv"],
            r_tok=bf.arrays["r_tile_ok"].astype(bool),
            dr_t=bf.arrays.get("dr_t", np.zeros(0, dtype=np.float64)),
            dr_ps=bf.arrays.get("dr_ps", np.zeros((0, 5), dtype=np.float32)),
            dr_pv=bf.arrays.get("dr_pv", np.zeros((0, 3), dtype=np.float32)),
            dr_tok=bf.arrays.get("dr_tile_ok", np.zeros(0, dtype=bool)).astype(bool),
            episodes=episodes,
            p4_list=p4_list,
            kept_eis=kept_eis,
            post_p4_by_ei=post_p4_by_ei,
        )
        all_events.extend(ev_rows)

        rc_counts = Counter(e["root_cause"] for e in ev_rows if e["status"] == "error")
        top_match_summaries.append({
            "rank": rank,
            "match_id": mid,
            "hud_template": m["hud_template"],
            "pts_mae": m["pts_mae"],
            "gt_pts": [m["gt_a"], m["gt_b"]],
            "cv_pts": [m["cv_a"], m["cv_b"]],
            "gt_total": m["gt_total"],
            "cv_total": m["cv_total"],
            "signed_total_diff": m["signed_total_diff"],
            "ref_visible_pct": m["ref_visible_pct"],
            "n_gt_events": len(gt_evs),
            "n_cv_events": len(cv_evs),
            "n_phantom_events": len(phantoms),
            "error_root_causes": dict(rc_counts),
        })

    error_events = [e for e in all_events if e["status"] == "error"]
    exact_tp_events = [e for e in all_events if e["status"] == "exact_tp"]
    total_error_events = len(error_events)
    total_pts_deficit = sum(int(e["pts_deficit"]) for e in error_events)

    root_cause_summary: dict[str, dict[str, Any]] = {}
    for k in ROOT_CAUSE_KEYS:
        evs_k = [e for e in error_events if e["root_cause"] == k]
        cnt = len(evs_k)
        pts_d = sum(int(e["pts_deficit"]) for e in evs_k)
        sub_counts = Counter(str(e.get("sub_cause", "")) for e in evs_k if e.get("sub_cause"))
        entry: dict[str, Any] = {
            "label": ROOT_CAUSE_LABELS[k],
            "event_count": cnt,
            "event_pct_of_errors": round(100.0 * cnt / max(1, total_error_events), 1),
            "pts_deficit": pts_d,
            "pts_deficit_pct": round(100.0 * pts_d / max(1, total_pts_deficit), 1),
            "sub_causes": dict(sub_counts),
        }
        if k == "c_below_dp_threshold" and evs_k:
            p_vals = [float(e.get("p_points", 0.0)) for e in evs_k]
            q_vals = [float(e.get("q_val", 0.0)) for e in evs_k]
            entry["median_p_points_v2"] = round(float(np.median(p_vals)), 3)
            entry["mean_p_points_v2"] = round(float(np.mean(p_vals)), 3)
            entry["median_q_val"] = round(float(np.median(q_vals)), 3)
            entry["high_p_points_ge_040_count"] = sum(1 for p in p_vals if p >= 0.40)
            entry["high_p_points_ge_040_pts"] = sum(int(e["pts_deficit"]) for e in evs_k if float(e.get("p_points", 0.0)) >= 0.40)
        root_cause_summary[k] = entry

    # Also summarize merged HUD dumps where student_v2 captured a value transition or long combo episode
    e_evs = [e for e in error_events if e["root_cause"] == "e_merged_hud_dump"]
    e_merged_combo_pts = sum(int(e["pts_deficit"]) for e in e_evs if e.get("sub_cause") == "e_merged_combo_episode")
    e_no_crop_pts = sum(int(e["pts_deficit"]) for e in e_evs if e.get("sub_cause") == "e_no_hand_crop")

    b_pts = root_cause_summary["b_merged_or_refractory"]["pts_deficit"]
    c_pts = root_cause_summary["c_below_dp_threshold"]["pts_deficit"]
    combined_bc_plus_e_combo_pts = b_pts + c_pts + e_merged_combo_pts

    return {
        "protocol": "strict_calibration_only_v24_gold_clean (zero heldout access)",
        "dataset": str(dataset_path.relative_to(REPO)) if dataset_path.is_relative_to(REPO) else str(dataset_path),
        "shards_dir": str(shards_dir.relative_to(REPO)) if shards_dir.is_relative_to(REPO) else str(shards_dir),
        "feature_cache_dir": str(cache_dir.relative_to(REPO)) if cache_dir.is_relative_to(REPO) else str(cache_dir),
        "distributions": {
            "all_clean_216": compute_error_distribution(all_errs),
            "top_30_tail": compute_error_distribution(top_errs),
            "remaining_186": compute_error_distribution(rest_errs),
            "high_scoring_ge_10pts": compute_error_distribution(high_score_errs),
            "low_mid_scoring_lt_10pts": compute_error_distribution(low_score_errs),
            "by_family": by_family_dist,
        },
        "tail_error_share": {
            "total_mae_sum_all_216": round(float(sum(all_errs)), 2),
            "total_mae_sum_top_30": round(float(sum(top_errs)), 2),
            "top_30_share_of_total_mae_pct": round(100.0 * sum(top_errs) / max(1e-9, sum(all_errs)), 1),
            "undercount_matches_in_top_30": sum(1 for m in top_matches if m["signed_total_diff"] < 0),
            "overcount_matches_in_top_30": sum(1 for m in top_matches if m["signed_total_diff"] > 0),
        },
        "event_totals_top_30": {
            "total_gt_events": len(all_events),
            "exact_tp_events": len(exact_tp_events),
            "missed_or_mismatched_events": total_error_events,
            "total_pts_deficit": total_pts_deficit,
            "phantom_cv_events": total_phantom_events,
            "phantom_cv_pts": total_phantom_pts,
        },
        "root_causes": root_cause_summary,
        "actionable_combo_leverage": {
            "b_plus_c_pts_deficit": b_pts + c_pts,
            "b_plus_c_pct_of_deficit": round(100.0 * (b_pts + c_pts) / max(1, total_pts_deficit), 1),
            "e_merged_combo_episode_pts": e_merged_combo_pts,
            "e_no_hand_crop_pts": e_no_crop_pts,
            "b_plus_c_plus_e_combo_pts": combined_bc_plus_e_combo_pts,
            "b_plus_c_plus_e_combo_pct": round(100.0 * combined_bc_plus_e_combo_pts / max(1, total_pts_deficit), 1),
        },
        "top_30_matches": top_match_summaries,
        "events": all_events,
    }


def _fmt_dist_row(label: str, d: dict[str, Any]) -> str:
    return (
        f"| {label} | {d['count']} | {d['median']:.2f} | {d['p75']:.2f} | {d['p90']:.2f} | "
        f"{d['exact_pct']:.1f}% ({d['exact_count']}) | {d['le_1pt_pct']:.1f}% | "
        f"{d['le_2pt_pct']:.1f}% | {d['mean_mae']:.4f} |"
    )


def render_markdown(report: dict[str, Any]) -> str:
    """Renders a concise Markdown forensic report (zero em-dashes, zero contrast tropes)."""
    dists = report["distributions"]
    share = report["tail_error_share"]
    etot = report["event_totals_top_30"]
    rc = report["root_causes"]
    lev = report["actionable_combo_leverage"]

    lines: list[str] = [
        "# RollMetrics Combo Tail Forensic Audit (v2.4 Clean Calibration)",
        "",
        f"- **Protocol**: `{report['protocol']}`",
        f"- **Baseline Shards**: `{report['shards_dir']}` (strict 12-fold LOVO OOF)",
        f"- **Feature Cache**: `{report['feature_cache_dir']}` (`hand_student_v2` 6fps crops + embeddings)",
        f"- **Tail Concentration**: Top 30 matches account for **{share['top_30_share_of_total_mae_pct']:.1f}%** of all point MAE across 216 clean matches ({share['total_mae_sum_top_30']:.2f} / {share['total_mae_sum_all_216']:.2f}), with **{share['undercount_matches_in_top_30']}/30 under-counted** and {share['overcount_matches_in_top_30']}/30 over-counted.",
        "",
        "## 1. Error Distribution Summary (v2.4 Clean Calibration, n=216)",
        "",
        "| Slice | N | Median | p75 | p90 | Exact (0.0) | <= 1.0 pt | <= 2.0 pts | Mean MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _fmt_dist_row("**All Clean Calibration**", dists["all_clean_216"]),
        _fmt_dist_row("Top 30 Highest-Error Tail", dists["top_30_tail"]),
        _fmt_dist_row("Remaining 186 Matches", dists["remaining_186"]),
        _fmt_dist_row("High-Scoring (`GT >= 10` pts)", dists["high_scoring_ge_10pts"]),
        _fmt_dist_row("Low/Mid-Scoring (`GT < 10` pts)", dists["low_mid_scoring_lt_10pts"]),
        "",
        "### Per-Family Distribution (Clean Calibration, n=216)",
        "",
        "| HUD Family | N | Median | p75 | p90 | Exact (0.0) | <= 1.0 pt | <= 2.0 pts | Mean MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fam, d in dists["by_family"].items():
        lines.append(_fmt_dist_row(f"`{fam}`", d))

    lines.extend([
        "",
        "## 2. Mutually Exclusive Root-Cause Decomposition (Top 30 Matches)",
        "",
        f"Across the top 30 matches there are **{etot['total_gt_events']}** GT scoring events: **{etot['exact_tp_events']}** exact TP matches and **{etot['missed_or_mismatched_events']}** missed or mismatched events totaling **{etot['total_pts_deficit']} pts** of deficit (plus {etot['phantom_cv_events']} unmatched CV events / {etot['phantom_cv_pts']} phantom pts).",
        "",
        "| Root Cause | Events | % of Errors | Pts Deficit | % of Deficit | Key Sub-Causes |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ])

    for k in ROOT_CAUSE_KEYS:
        entry = rc[k]
        subs = ", ".join(f"`{sk}`={sv}" for sk, sv in sorted(entry["sub_causes"].items(), key=lambda x: -x[1])) or "-"
        lines.append(
            f"| {entry['label']} | {entry['event_count']} | {entry['event_pct_of_errors']:.1f}% | "
            f"{entry['pts_deficit']} | {entry['pts_deficit_pct']:.1f}% | {subs} |"
        )

    lines.extend([
        "",
        "### Actionable Leverage Summary",
        "",
        f"- Direct **(b) + (c)** account for **{lev['b_plus_c_pts_deficit']} / {etot['total_pts_deficit']} pts ({lev['b_plus_c_pct_of_deficit']:.1f}%)** of atomic tail deficit.",
        f"- Inside **(e) Merged HUD dumps**, **{lev['e_merged_combo_episode_pts']} pts** occur inside captured long combo episodes where `hand_student_v2` saw distinct finger transitions (`+2->+4`, `+3->+4`, `+2->+3`) collapsed into 1 single episode, while **{lev['e_no_hand_crop_pts']} pts** had zero captured raises.",
        f"- Combining **(b) + (c) + captured (e) merged combo episodes** covers **{lev['b_plus_c_plus_e_combo_pts']} / {etot['total_pts_deficit']} pts ({lev['b_plus_c_plus_e_combo_pct']:.1f}%)** of all tail deficit without needing new video capture.",
        "",
        "## 3. Category (c) Below-Threshold Raises (`hand_student_v2` Signal Audit)",
        "",
        "| Match | `hud_t` | GT Pts | `p_points` (v2 max) | `p_points` (mean) | `q_val` (v3 clf) | `pred_value` (v2) | Ep Dur (s) | Sub-Cause |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    c_evs = sorted(
        [e for e in report["events"] if e["root_cause"] == "c_below_dp_threshold"],
        key=lambda x: (-float(x.get("p_points", 0.0)), -float(x.get("q_val", 0.0))),
    )
    for e in c_evs:
        lines.append(
            f"| `{e['match_id']}` | {e['hud_t']:.1f} | +{e['gt_value']} | {e.get('p_points', 0.0):.3f} | "
            f"{e.get('p_points_mean', 0.0):.3f} | {e.get('q_val', 0.0):.3f} | +{e.get('pred_value', 0)} | "
            f"{e.get('ep_dur_sec', 0.0):.1f} | `{e.get('sub_cause', '')}` |"
        )

    lines.extend([
        "",
        "## 4. Top 30 Highest-Error Clean Calibration Matches",
        "",
        "| Rank | Match | Family | MAE | GT `[A,B]` | CV `[A,B]` | Diff | Ref Vis % | Error Root Causes |",
        "| ---: | --- | --- | ---: | --- | --- | ---: | ---: | --- |",
    ])
    for m in report["top_30_matches"]:
        rc_str = ", ".join(f"{k[0]}:{v}" for k, v in sorted(m["error_root_causes"].items())) or "overcount_only"
        lines.append(
            f"| {m['rank']} | `{m['match_id']}` | `{m['hud_template']}` | {m['pts_mae']:.2f} | "
            f"`{m['gt_pts']}` | `{m['cv_pts']}` | {m['signed_total_diff']:+d} | {m['ref_visible_pct']:.1f}% | {rc_str} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Forensic combo-tail decomposition on v2.4 clean calibration bouts.")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--top-k", type=int, default=30)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    report = run_audit(
        dataset_path=args.dataset,
        shards_dir=args.shards_dir,
        cache_dir=args.cache_dir,
        model_path=args.model_path,
        top_k=args.top_k,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_text = render_markdown(report)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md_text, encoding="utf-8")

    d_all = report["distributions"]["all_clean_216"]
    print(
        f"[combo_tail_audit] n={d_all['count']} | Median={d_all['median']:.2f} p75={d_all['p75']:.2f} "
        f"p90={d_all['p90']:.2f} Exact={d_all['exact_pct']:.1f}% <=1pt={d_all['le_1pt_pct']:.1f}% "
        f"<=2pt={d_all['le_2pt_pct']:.1f}% MeanMAE={d_all['mean_mae']:.4f}"
    )
    for k in ROOT_CAUSE_KEYS:
        r = report["root_causes"][k]
        print(
            f"  {r['label']:58s} | events={r['event_count']:2d} ({r['event_pct_of_errors']:4.1f}%) "
            f"| pts_deficit={r['pts_deficit']:3d} ({r['pts_deficit_pct']:4.1f}%)"
        )
    print(f"Wrote {args.out_md} and {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
