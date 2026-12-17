#!/usr/bin/env python3
"""Stage 1 ($0 API): Harvest existing fx4, Step 6B Decision 2, and Step 7 points signals.

Produces a 100% causal, zero-GT signal bundle for all 409 intact matches (Train-322 + Dev-Val-87),
asserting 0 Heldout-103 and 0 quarantined access, and evaluates ONLY Train-322 (39-fold LOVO)
for the $0 baseline and the vlm_only_3witness_uncapped_step7 points-only refinement check.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP3_DIR = UNIFORM_DIR / "step3_adaptive_zoom_v3"
STEP4_DIR = UNIFORM_DIR / "step4_micro_var"
STEP5_DIR = UNIFORM_DIR / "step5_fast_cv_v4"
STEP6_DIR = UNIFORM_DIR / "step6_v4_vlm"
STEP6B_DIR = UNIFORM_DIR / "step6b_decision2"
STEP7_DIR = UNIFORM_DIR / "step7_agentic_blowout"
SPRINT1_DIR = UNIFORM_DIR / "phase2_sprint1_full_signals"
FX4_LOCAL_DIR = REPO_ROOT / "data/runtime/feature_cache/fx4_fast_cv_train322_dev87"

for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    UNIFORM_DIR,
    STEP3_DIR,
    STEP4_DIR,
    STEP5_DIR,
    STEP6_DIR,
    STEP6B_DIR,
    STEP7_DIR,
    SPRINT1_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import (
    FX4_IDX_ADVANTAGE,
    FX4_IDX_PENALTY,
    FX4_IDX_POINTS,
    assert_masked_uri,
    bootstrap_mae,
    err_best_pair,
    err_side_pair,
    evaluate_5_endpoints,
    load_sprint1_split,
    nominal_regulation_sec,
    paired_bootstrap_mae_delta,
    simulate_ibjjf_match,
)
from eval_step3_combined import _l1_pair_dist, load_episode_signals, load_zoom_v3_docs
from eval_step4_micro_var import _median_3, _pair_eq
from eval_step6_v4_vlm import _micro_var_v4_confirmed_new_raise
from eval_step7 import _aligned_median_list, predict_step7_policy
from rollmetrics.video.cv_neon_hybrid import _atomic_write_json
from step4_micro_var import load_hero_t5_map, select_micro_var_targets
from step6_micro_var_v4 import (
    load_fx4_bout_bundle,
    load_step4_docs,
    load_v4_predictions,
    select_step6_v4_targets,
)
from step7_blowout_runner import load_decision2_docs, load_step6_docs, select_step7_targets

STAGE1_SIGNALS_JSON = SPRINT1_DIR / "stage1_zero_dollar_signals.json"
STAGE1_TRAIN322_REPORT_JSON = SPRINT1_DIR / "stage1_train322_benchmark.json"


def _vlm_only_3w_dispute(
    z_pair: tuple[int, int],
    h_pair: tuple[int, int],
    var_pair: tuple[int, int],
) -> tuple[int, int]:
    if _pair_eq(var_pair, h_pair):
        return h_pair
    if _pair_eq(var_pair, z_pair):
        return z_pair
    return _median_3(z_pair, h_pair, var_pair)


def predict_vlm_only_3witness_uncapped_step7(
    z_pair: tuple[int, int],
    h_pair: tuple[int, int],
    m4_doc: dict[str, Any] | None,
    t4_info: dict[str, Any] | None,
    m6_doc: dict[str, Any] | None,
    t6_info: dict[str, Any] | None,
    s7_doc: dict[str, Any] | None,
    t7_info: dict[str, Any] | None,
) -> tuple[int, int]:
    """VLM-only 3-witness points policy: Fast-CV v4 acts strictly as trigger/proposal, never casts an integer vote."""
    trig_a = _l1_pair_dist(h_pair[0], h_pair[1], z_pair[0], z_pair[1]) > 0.0
    (int(m4_doc["points_a"]), int(m4_doc["points_b"])) if m4_doc is not None else None
    m6_pair = (int(m6_doc["points_a"]), int(m6_doc["points_b"])) if m6_doc is not None else None
    s7_pair = (int(s7_doc["points_a"]), int(s7_doc["points_b"])) if s7_doc is not None else None

    # Base 3-witness VLM consensus prior to Step 7
    base_var_doc = m6_doc if (m6_doc is not None and t6_info is not None) else m4_doc
    base_var_pair = (
        (int(base_var_doc["points_a"]), int(base_var_doc["points_b"]))
        if base_var_doc is not None
        else None
    )
    if trig_a and base_var_pair is not None:
        p6_3w = _vlm_only_3w_dispute(z_pair, h_pair, base_var_pair)
    elif (
        (not trig_a)
        and m6_doc is not None
        and t6_info is not None
        and bool(t6_info.get("trig_v4a"))
        and m6_pair is not None
        and (_pair_eq(m6_pair, z_pair) or _micro_var_v4_confirmed_new_raise(m6_doc))
    ):
        p6_3w = m6_pair
    else:
        p6_3w = z_pair

    if s7_doc is None or t7_info is None or s7_pair is None:
        return p6_3w

    # On Step 7 uncapped targets, combine only the 3 VLM witnesses {Step 7, Hero T5, Zoom v3}
    if sum(s7_pair) > sum(p6_3w):
        return _aligned_median_list(s7_pair, [s7_pair, h_pair, z_pair])
    if trig_a:
        return _vlm_only_3w_dispute(z_pair, h_pair, s7_pair)
    if _pair_eq(s7_pair, z_pair) or _micro_var_v4_confirmed_new_raise(s7_doc):
        return s7_pair
    return z_pair


def infer_match_armband_polarity(
    fx: dict[str, np.ndarray],
    d2_doc: dict[str, Any] | None,
) -> dict[str, Any]:
    """Infers whether referee left arm or right arm wears the colored IBJJF scoring wristband."""
    # Accumulate (p_armband - p_no_armband) separately for left (arm=0) and right (arm=1)
    scores = {"left": 0.0, "right": 0.0}
    weights = {"left": 0.0, "right": 0.0}

    for arm_k, ph_k, ok_k, ps_k in (
        ("r_arm", "r_phand", "r_tile_ok", "r_ps"),
        ("dr_arm", "dr_phand", "dr_tile_ok", "dr_ps"),
    ):
        if arm_k not in fx or ph_k not in fx or ok_k not in fx:
            continue
        arms = fx[arm_k]
        ph = fx[ph_k].astype(np.float64)
        ok = fx[ok_k].astype(bool)
        ps = fx[ps_k].astype(np.float64) if ps_k in fx else None
        for i in np.where(ok)[0]:
            sig_w = 1.0
            if ps is not None:
                sig_w = float(max(0.15, ps[i, FX4_IDX_POINTS] + ps[i, FX4_IDX_ADVANTAGE] + ps[i, FX4_IDX_PENALTY]))
            diff = float(ph[i, 0] - ph[i, 1])
            conf = abs(diff)
            if conf < 0.15:
                continue
            ak = "right" if int(arms[i]) == 1 else "left"
            w = sig_w * conf
            scores[ak] += w * diff
            weights[ak] += w

    # Weight calibrated Decision 2 wristband reads strongly
    for ep in (d2_doc or {}).get("episodes") or []:
        hp = ep.get("hand_probs") or {}
        pa = float(hp.get("armband", 0.0) or 0.0)
        pn = float(hp.get("no_armband", 0.0) or 0.0)
        diff = pa - pn
        if abs(diff) < 0.20:
            continue
        ak = "right" if str(ep.get("arm") or "").lower() == "right" else "left"
        w = 4.0 * abs(diff)
        scores[ak] += w * diff
        weights[ak] += w

    left_mean = scores["left"] / weights["left"] if weights["left"] > 0 else 0.0
    right_mean = scores["right"] / weights["right"] if weights["right"] > 0 else 0.0
    sep = right_mean - left_mean
    if sep > 0.08:
        armband_arm = "right"
    elif sep < -0.08:
        armband_arm = "left"
    else:
        armband_arm = "unknown"
    return {
        "armband_arm": armband_arm,
        "left_armband_score": round(left_mean, 4),
        "right_armband_score": round(right_mean, 4),
        "sep": round(sep, 4),
    }


def extract_fx4_nonpoint_clusters(
    bundle: dict[str, Any],
    *,
    class_idx: int,
    p_thr: float = 0.25,
    cluster_gap_sec: float = 2.8,
) -> list[dict[str, Any]]:
    """Extracts causal temporal clusters of advantage (idx=1) or penalty (idx=2) from fx4."""
    fx = bundle["fx"]
    t_6 = fx["t"].astype(np.float64)
    hij = bundle["hijack"]
    n_f = len(t_6)

    samples: list[dict[str, Any]] = []
    if "r_frame" in fx and "r_ps" in fx and "r_tile_ok" in fx:
        r_ok = fx["r_tile_ok"].astype(bool)
        r_fr = fx["r_frame"].astype(np.int64)
        r_ps = fx["r_ps"].astype(np.float32)
        r_arm = fx["r_arm"].astype(np.int8)
        r_ph = fx["r_phand"].astype(np.float32)
        for ri in np.where(r_ok & (r_ps[:, class_idx] >= p_thr))[0]:
            fk = int(r_fr[ri])
            if 0 <= fk < n_f and float(hij[fk]) < 0.5:
                samples.append(
                    {
                        "t": float(t_6[fk]),
                        "p": float(r_ps[ri, class_idx]),
                        "p_pts": float(r_ps[ri, FX4_IDX_POINTS]),
                        "p_adv": float(r_ps[ri, FX4_IDX_ADVANTAGE]),
                        "p_pen": float(r_ps[ri, FX4_IDX_PENALTY]),
                        "arm": "right" if int(r_arm[ri]) == 1 else "left",
                        "ph": [float(r_ph[ri, 0]), float(r_ph[ri, 1]), float(r_ph[ri, 2])],
                        "src": "r6",
                    }
                )

    if "dr_t" in fx and "dr_ps" in fx and "dr_tile_ok" in fx:
        dr_ok = fx["dr_tile_ok"].astype(bool)
        dr_t = fx["dr_t"].astype(np.float64)
        dr_ps = fx["dr_ps"].astype(np.float32)
        dr_arm = fx["dr_arm"].astype(np.int8)
        dr_ph = fx["dr_phand"].astype(np.float32)
        for di in np.where(dr_ok & (dr_ps[:, class_idx] >= p_thr))[0]:
            ts = float(dr_t[di])
            if n_f > 0:
                fk = int(np.clip(np.searchsorted(t_6, ts), 0, n_f - 1))
                if float(hij[fk]) >= 0.5:
                    continue
            samples.append(
                {
                    "t": ts,
                    "p": float(dr_ps[di, class_idx]),
                    "p_pts": float(dr_ps[di, FX4_IDX_POINTS]),
                    "p_adv": float(dr_ps[di, FX4_IDX_ADVANTAGE]),
                    "p_pen": float(dr_ps[di, FX4_IDX_PENALTY]),
                    "arm": "right" if int(dr_arm[di]) == 1 else "left",
                    "ph": [float(dr_ph[di, 0]), float(dr_ph[di, 1]), float(dr_ph[di, 2])],
                    "src": "dr15",
                }
            )

    if not samples:
        return []

    samples.sort(key=lambda x: x["t"])
    clusters: list[list[dict[str, Any]]] = [[samples[0]]]
    for s in samples[1:]:
        if s["t"] - clusters[-1][-1]["t"] <= cluster_gap_sec:
            clusters[-1].append(s)
        else:
            clusters.append([s])

    out: list[dict[str, Any]] = []
    for cl in clusters:
        ts_arr = np.array([x["t"] for x in cl], dtype=np.float64)
        p_arr = np.array([x["p"] for x in cl], dtype=np.float64)
        p_pts_arr = np.array([x["p_pts"] for x in cl], dtype=np.float64)
        ph_arr = np.array([x["ph"] for x in cl], dtype=np.float64)
        top_k = np.sort(p_arr)[-min(3, len(p_arr)) :]
        pk_i = int(np.argmax(p_arr))
        arms = [x["arm"] for x in cl]
        arm_maj = "right" if arms.count("right") > arms.count("left") else "left"
        w = p_arr / max(1e-6, float(p_arr.sum()))
        ph_w = (ph_arr * w[:, None]).sum(axis=0)
        out.append(
            {
                "t0": round(float(ts_arr[0]), 2),
                "t1": round(float(ts_arr[-1]), 2),
                "t_peak": round(float(ts_arr[pk_i]), 2),
                "dur": round(float(ts_arr[-1] - ts_arr[0]), 2),
                "arm": arm_maj,
                "p_max": round(float(p_arr.max()), 4),
                "p_top3": round(float(top_k.mean()), 4),
                "p_mean": round(float(p_arr.mean()), 4),
                "p_pts_max": round(float(p_pts_arr.max()), 4),
                "n_samples": len(cl),
                "ph_armband": round(float(ph_w[0]), 4),
                "ph_no_armband": round(float(ph_w[1]), 4),
                "ph_both": round(float(ph_w[2]), 4),
                "source": "fx4_ps",
            }
        )
    return out


def extract_side_arm_geometry_clusters(
    bundle: dict[str, Any],
    *,
    min_deg: float = 15.0,
    max_deg: float = 65.0,
    min_dur_sec: float = 0.50,
    cluster_gap_sec: float = 1.5,
) -> list[dict[str, Any]]:
    """Scans fx4 ref_kp for sustained 15 to 65 deg side-arm extensions (IBJJF advantage posture)."""
    fx = bundle["fx"]
    if "ref_kp" not in fx or "ref_sc" not in fx or "ref_has_kp" not in fx:
        return []
    t_6 = fx["t"].astype(np.float64)
    hij = bundle["hijack"]
    kp = fx["ref_kp"][:, :17, :]
    sc = fx["ref_sc"][:, :17]
    has_kp = fx["ref_has_kp"].astype(bool)

    hits: list[tuple[float, str, float, float]] = []
    for fi in np.where(has_kp & (hij < 0.5))[0]:
        sh_w = (
            float(np.hypot(kp[fi, 5, 0] - kp[fi, 6, 0], kp[fi, 5, 1] - kp[fi, 6, 1]))
            if (float(sc[fi, 5]) >= 0.30 and float(sc[fi, 6]) >= 0.30)
            else 36.0
        )
        sh_w = max(16.0, sh_w)
        for arm_name, sh_i, el_i, wr_i in (("left", 5, 7, 9), ("right", 6, 8, 10)):
            if float(sc[fi, sh_i]) < 0.35 or float(sc[fi, wr_i]) < 0.35:
                continue
            dx = abs(float(kp[fi, wr_i, 0] - kp[fi, sh_i, 0]))
            # Image y grows downward; positive dy_down means wrist below shoulder (typical 15-65 deg side-arm)
            dy_down = float(kp[fi, wr_i, 1] - kp[fi, sh_i, 1])
            dist = float(np.hypot(dx, dy_down))
            if dist < 0.70 * sh_w:
                continue
            # Angle from horizontal (either slight upward or slight downward side extension)
            abs_ang = float(np.degrees(np.arctan2(abs(dy_down), max(1.0, dx))))
            # Require extended forearm/arm outward (not tucked against hip)
            if dx < 0.45 * sh_w:
                continue
            if float(sc[fi, el_i]) >= 0.30:
                ex = abs(float(kp[fi, el_i, 0] - kp[fi, sh_i, 0]))
                if dx < ex * 0.85:
                    continue
            if min_deg <= abs_ang <= max_deg:
                hits.append((float(t_6[fi]), arm_name, abs_ang, dist / sh_w))

    if not hits:
        return []

    out: list[dict[str, Any]] = []
    for arm_name in ("left", "right"):
        ah = [h for h in hits if h[1] == arm_name]
        if not ah:
            continue
        clusters: list[list[tuple[float, str, float, float]]] = [[ah[0]]]
        for item in ah[1:]:
            if item[0] - clusters[-1][-1][0] <= cluster_gap_sec:
                clusters[-1].append(item)
            else:
                clusters.append([item])
        for cl in clusters:
            dur = cl[-1][0] - cl[0][0]
            if dur < min_dur_sec or len(cl) < 3:
                continue
            ts_mid = 0.5 * (cl[0][0] + cl[-1][0])
            mean_ext = float(np.mean([x[3] for x in cl]))
            mean_ang = float(np.mean([x[2] for x in cl]))
            out.append(
                {
                    "t0": round(float(cl[0][0]), 2),
                    "t1": round(float(cl[-1][0]), 2),
                    "t_peak": round(float(ts_mid), 2),
                    "dur": round(float(dur), 2),
                    "arm": arm_name,
                    "mean_angle_deg": round(mean_ang, 1),
                    "mean_ext_ratio": round(mean_ext, 3),
                    "n_frames": len(cl),
                    "source": "ref_kp_side_arm",
                }
            )
    out.sort(key=lambda x: x["t0"])
    return out


def harvest_all_409_stage1_signals() -> dict[str, Any]:
    """Harvests zero-GT $0 signals for all 409 intact matches and saves atomically."""
    sp = load_sprint1_split()
    train_ids: list[str] = sp["train_ids"]
    dev_ids: list[str] = sp["dev_ids"]
    heldout_ids: set[str] = sp["heldout_ids"]
    quarantined_ids: set[str] = sp["quarantined_ids"]
    allowed_ids: set[str] = sp["allowed_ids"]
    gold: dict[str, dict[str, Any]] = sp["gold_by_id"]

    hero_map = load_hero_t5_map()
    zoom_docs = load_zoom_v3_docs(train_ids, dev_ids)
    eps_by_mid = load_episode_signals(train_ids, dev_ids)
    s4_targets, _ = select_micro_var_targets(train_ids, dev_ids, zoom_docs, hero_map, eps_by_mid)
    s4_docs = load_step4_docs(allowed_ids, heldout_ids)
    v4_preds = load_v4_predictions(train_ids, dev_ids, heldout_ids)
    s6_targets, _ = select_step6_v4_targets(
        train_ids, dev_ids, zoom_docs, hero_map, s4_docs, s4_targets, v4_preds, max_combined=145
    )
    s6_docs = load_step6_docs(allowed_ids, heldout_ids)
    d2_docs = load_decision2_docs(allowed_ids, heldout_ids)
    targets7, _ = select_step7_targets(
        train_ids, dev_ids, zoom_docs, hero_map, v4_preds, s4_docs, s6_docs, trigger_mode="broad"
    )
    s7_docs: dict[str, dict[str, Any]] = {}
    for fp in sorted((STEP7_DIR / "cache").glob("*.json")):
        if fp.name.startswith("_"):
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        mid = str(d.get("match_id") or fp.stem)
        assert mid not in heldout_ids, f"HELDOUT-103 BLOCKED: {mid}"
        if mid in allowed_ids and d.get("points_a") is not None:
            s7_docs[mid] = d

    per_match: dict[str, dict[str, Any]] = {}
    for mid in train_ids + dev_ids:
        rec = gold[mid]
        assert_masked_uri(str(rec.get("gcs_masked_uri") or ""), mid, heldout_ids, quarantined_ids)
        z_pair = (int(zoom_docs[mid]["points_a"]), int(zoom_docs[mid]["points_b"]))
        h_pair = hero_map[mid]
        v4_pair = (int(v4_preds[mid]["pred_pts"][0]), int(v4_preds[mid]["pred_pts"][1]))

        p_s7_champ = predict_step7_policy(
            "s7_upper_median_high_tempo",
            z_pair,
            h_pair,
            v4_pair,
            s4_docs.get(mid),
            s4_targets.get(mid),
            s6_docs.get(mid),
            s6_targets.get(mid),
            s7_docs.get(mid),
            targets7.get(mid),
        )
        p_vlm_3w = predict_vlm_only_3witness_uncapped_step7(
            z_pair,
            h_pair,
            s4_docs.get(mid),
            s4_targets.get(mid),
            s6_docs.get(mid),
            s6_targets.get(mid),
            s7_docs.get(mid),
            targets7.get(mid),
        )

        bundle = load_fx4_bout_bundle(mid, rec)
        d2_doc = d2_docs.get(mid)
        polarity = infer_match_armband_polarity(bundle["fx"], d2_doc)
        fx4_adv = extract_fx4_nonpoint_clusters(bundle, class_idx=FX4_IDX_ADVANTAGE, p_thr=0.25)
        fx4_pen = extract_fx4_nonpoint_clusters(bundle, class_idx=FX4_IDX_PENALTY, p_thr=0.25)
        kp_side = extract_side_arm_geometry_clusters(bundle)

        # Harvest existing Step 6B Decision 2 adv/pen posteriors
        d2_adv_eps: list[dict[str, Any]] = []
        d2_pen_eps: list[dict[str, Any]] = []
        d2_covered_windows: list[list[float]] = []
        for ep in (d2_doc or {}).get("episodes") or []:
            t0_e = float(ep.get("t0", 0.0) or 0.0)
            t1_e = float(ep.get("t1", 0.0) or 0.0)
            d2_covered_windows.append([round(t0_e, 2), round(t1_e, 2)])
            cp = ep.get("class_probs") or {}
            hp = ep.get("hand_probs") or {}
            p_adv = float(cp.get("advantage_flat_palm", 0.0) or 0.0)
            p_pen = float(cp.get("penalty", 0.0) or 0.0)
            item = {
                "t0": round(t0_e, 2),
                "t1": round(t1_e, 2),
                "t_award": round(float(ep.get("t_award", t0_e) or t0_e), 2),
                "arm": str(ep.get("arm") or "unknown"),
                "p_adv": round(p_adv, 5),
                "p_pen": round(p_pen, 5),
                "p_pts": round(
                    sum(float(cp.get(k, 0.0) or 0.0) for k in ("points_2", "points_3", "points_4")), 5
                ),
                "dup_noul": round(float(ep.get("dup_of_prev_noul", 0.0) or 0.0), 5),
                "hand_choice": str(ep.get("hand_choice") or "unclear"),
                "p_armband": round(float(hp.get("armband", 0.0) or 0.0), 5),
                "p_no_armband": round(float(hp.get("no_armband", 0.0) or 0.0), 5),
            }
            if p_adv >= 0.15:
                d2_adv_eps.append(item)
            if p_pen >= 0.15:
                d2_pen_eps.append(item)

        dur_sec = float(bundle["duration_sec"])
        nom_reg_sec = nominal_regulation_sec(rec)
        per_match[mid] = {
            "split_v2": "train_322" if mid in sp["train_set"] else "dev_val_87",
            "duration_sec": round(dur_sec, 2),
            "nominal_reg_sec": round(nom_reg_sec, 1),
            "dur_over_nominal": round(dur_sec / max(60.0, nom_reg_sec), 4),
            "pts_s7_champ": [int(p_s7_champ[0]), int(p_s7_champ[1])],
            "pts_vlm_3w": [int(p_vlm_3w[0]), int(p_vlm_3w[1])],
            "pts_zoom": [int(z_pair[0]), int(z_pair[1])],
            "pts_hero": [int(h_pair[0]), int(h_pair[1])],
            "pts_v4": [int(v4_pair[0]), int(v4_pair[1])],
            "has_s7": mid in s7_docs,
            "polarity": polarity,
            "fx4_adv_clusters": fx4_adv,
            "fx4_pen_clusters": fx4_pen,
            "kp_side_arm_clusters": kp_side,
            "d2_adv_eps": d2_adv_eps,
            "d2_pen_eps": d2_pen_eps,
            "d2_covered_windows": d2_covered_windows,
        }

    SPRINT1_DIR.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(STAGE1_SIGNALS_JSON, per_match)
    return per_match


def _side_from_hand_and_polarity(
    p_armband: float,
    p_no_armband: float,
    arm: str,
    armband_arm: str,
) -> str:
    if p_armband - p_no_armband >= 0.12:
        return "A"
    if p_no_armband - p_armband >= 0.12:
        return "B"
    if armband_arm in ("left", "right") and arm in ("left", "right"):
        return "A" if arm == armband_arm else "B"
    return "A"


def decode_stage1_baseline_match(
    rec: dict[str, Any],
    sig: dict[str, Any],
    *,
    adv_thr: float,
    pen_thr: float,
    sub_ratio_thr: float,
    use_vlm3w_pts: bool = False,
) -> dict[str, Any]:
    """Decodes one match using ONLY $0 Stage 1 signals + IBJJFRefereeEngine."""
    pts = sig["pts_vlm_3w"] if use_vlm3w_pts else sig["pts_s7_champ"]
    armband_arm = str((sig.get("polarity") or {}).get("armband_arm") or "unknown")

    # Advantages from fx4 + existing Step 6B Decision 2 (deduplicated within 6s per side)
    adv_cands: list[tuple[float, float, str]] = []
    max_adv_score = 0.0
    for ep in sig.get("d2_adv_eps") or []:
        sc = float(ep["p_adv"]) * (1.0 - 0.7 * float(ep.get("dup_noul", 0.0)))
        max_adv_score = max(max_adv_score, sc)
        if sc >= adv_thr:
            side = _side_from_hand_and_polarity(
                float(ep["p_armband"]), float(ep["p_no_armband"]), str(ep["arm"]), armband_arm
            )
            adv_cands.append((float(ep["t_award"]), sc, side))
    for cl in sig.get("fx4_adv_clusters") or []:
        sc = float(cl["p_top3"]) * (0.9 if int(cl["n_samples"]) >= 2 else 0.75)
        max_adv_score = max(max_adv_score, sc)
        if sc >= adv_thr and int(cl["n_samples"]) >= 2:
            side = _side_from_hand_and_polarity(
                float(cl["ph_armband"]), float(cl["ph_no_armband"]), str(cl["arm"]), armband_arm
            )
            adv_cands.append((float(cl["t_peak"]), sc, side))

    adv_cands.sort(key=lambda x: x[0])
    adv_events: list[dict[str, Any]] = []
    for ts, sc, side in adv_cands:
        if any(e["athlete"] == side and abs(ts - e["timestamp_sec"]) <= 6.5 for e in adv_events):
            continue
        adv_events.append({"timestamp_sec": ts, "athlete": side, "confidence": sc})

    # Penalties from fx4 + existing Step 6B Decision 2 (deduplicated within 10s per side)
    pen_cands: list[tuple[float, float, str, bool]] = []
    max_pen_score = 0.0
    for ep in sig.get("d2_pen_eps") or []:
        sc = float(ep["p_pen"]) * (1.0 - 0.7 * float(ep.get("dup_noul", 0.0)))
        max_pen_score = max(max_pen_score, sc)
        if sc >= pen_thr:
            side = _side_from_hand_and_polarity(
                float(ep["p_armband"]), float(ep["p_no_armband"]), str(ep["arm"]), armband_arm
            )
            pen_cands.append((float(ep["t_award"]), sc, side, False))
    for cl in sig.get("fx4_pen_clusters") or []:
        sc = float(cl["p_top3"]) * (0.95 if int(cl["n_samples"]) >= 2 else 0.75)
        max_pen_score = max(max_pen_score, sc)
        if sc >= pen_thr and int(cl["n_samples"]) >= 2:
            is_both = float(cl["ph_both"]) >= 0.45
            side = _side_from_hand_and_polarity(
                float(cl["ph_armband"]), float(cl["ph_no_armband"]), str(cl["arm"]), armband_arm
            )
            pen_cands.append((float(cl["t_peak"]), sc, side, is_both))

    pen_cands.sort(key=lambda x: x[0])
    pen_events: list[dict[str, Any]] = []
    for ts, sc, side, is_both in pen_cands:
        if any(abs(ts - e["timestamp_sec"]) <= 10.0 and (is_both or e["athlete"] == side) for e in pen_events):
            continue
        pen_events.append(
            {"timestamp_sec": ts, "athlete": side, "confidence": sc, "double_stalling": is_both}
        )

    # Blind duration ratio submission score (strictly 0 HUD clock!)
    dur_ratio = float(sig["dur_over_nominal"])
    sub_prob = float(np.clip(1.0 - dur_ratio, 0.0, 1.0))
    sub_pred = dur_ratio < sub_ratio_thr

    sim = simulate_ibjjf_match(
        rec,
        points_a=int(pts[0]),
        points_b=int(pts[1]),
        advantage_events=adv_events,
        penalty_events=pen_events,
        submission_detected=sub_pred,
    )
    sim["adv_score"] = round(max_adv_score, 4)
    sim["pen_score"] = round(max_pen_score, 4)
    sim["sub_prob"] = round(sub_prob, 4)
    return sim


def run_train322_stage1_benchmark(signals: dict[str, Any]) -> dict[str, Any]:
    """Runs strict 39-fold LOVO on Train-322 ONLY for Stage 1 $0 baseline & points check."""
    sp = load_sprint1_split()
    train_ids: list[str] = sp["train_ids"]
    gold: dict[str, dict[str, Any]] = sp["gold_by_id"]

    by_stream: dict[str, list[str]] = defaultdict(list)
    for m in train_ids:
        by_stream[str(gold[m]["video_id"])].append(m)
    streams = sorted(by_stream.keys())
    assert len(streams) == 39

    # 1. Points-only $0 architectural check: s7_upper_median_high_tempo vs vlm_only_3witness_uncapped_step7
    eb_s7 = [
        err_best_pair(
            signals[m]["pts_s7_champ"][0],
            signals[m]["pts_s7_champ"][1],
            int(gold[m]["final_points_a"]),
            int(gold[m]["final_points_b"]),
        )
        for m in train_ids
    ]
    es_s7 = [
        err_side_pair(
            signals[m]["pts_s7_champ"][0],
            signals[m]["pts_s7_champ"][1],
            int(gold[m]["final_points_a"]),
            int(gold[m]["final_points_b"]),
        )
        for m in train_ids
    ]
    eb_v3 = [
        err_best_pair(
            signals[m]["pts_vlm_3w"][0],
            signals[m]["pts_vlm_3w"][1],
            int(gold[m]["final_points_a"]),
            int(gold[m]["final_points_b"]),
        )
        for m in train_ids
    ]
    es_v3 = [
        err_side_pair(
            signals[m]["pts_vlm_3w"][0],
            signals[m]["pts_vlm_3w"][1],
            int(gold[m]["final_points_a"]),
            int(gold[m]["final_points_b"]),
        )
        for m in train_ids
    ]

    # 2. 39-fold LOVO fit for Stage 1 $0 baseline thresholds (adv_thr, pen_thr, sub_ratio_thr)
    adv_grid = (0.75, 0.85, 0.90, 0.94, 0.97, 0.99, 1.05)
    pen_grid = (0.70, 0.82, 0.88, 0.93, 0.96, 0.985, 1.05)
    sub_grid = (0.65, 0.72, 0.78, 0.84, 0.90, 0.95)

    # Pre-cache single-endpoint errors on Train-322 for fast exact 39-fold LOVO
    adv_errs_by_thr: dict[float, dict[str, float]] = {}
    for at in adv_grid:
        adv_errs_by_thr[at] = {}
        for m in train_ids:
            pr = decode_stage1_baseline_match(gold[m], signals[m], adv_thr=at, pen_thr=1.05, sub_ratio_thr=0.0)
            adv_errs_by_thr[at][m] = err_best_pair(
                pr["adv_a"], pr["adv_b"], int(gold[m]["final_adv_a"]), int(gold[m]["final_adv_b"])
            )

    pen_errs_by_thr: dict[float, dict[str, float]] = {}
    for pt in pen_grid:
        pen_errs_by_thr[pt] = {}
        for m in train_ids:
            pr = decode_stage1_baseline_match(gold[m], signals[m], adv_thr=1.05, pen_thr=pt, sub_ratio_thr=0.0)
            pen_errs_by_thr[pt][m] = err_best_pair(
                pr["pen_a"], pr["pen_b"], int(gold[m]["final_pen_a"]), int(gold[m]["final_pen_b"])
            )

    sub_f1_by_thr_cache: dict[float, dict[str, tuple[int, int]]] = {}
    for st in sub_grid:
        sub_f1_by_thr_cache[st] = {
            m: (
                1 if str(gold[m]["end_method"]) == "submission" else 0,
                1 if float(signals[m]["dur_over_nominal"]) < st else 0,
            )
            for m in train_ids
        }

    def _f1_for_ids(th: float, mids: list[str]) -> float:
        tp = fp = fn = 0
        for m in mids:
            yt, yp = sub_f1_by_thr_cache[th][m]
            if yt == 1 and yp == 1:
                tp += 1
            elif yt == 0 and yp == 1:
                fp += 1
            elif yt == 1 and yp == 0:
                fn += 1
        return (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    lovo_preds: dict[str, dict[str, Any]] = {}
    for fold_st in streams:
        in_mids = [m for m in train_ids if str(gold[m]["video_id"]) != fold_st]
        best_at = min(adv_grid, key=lambda t: float(np.mean([adv_errs_by_thr[t][m] for m in in_mids])))
        best_pt = min(pen_grid, key=lambda t: float(np.mean([pen_errs_by_thr[t][m] for m in in_mids])))
        best_st = max(sub_grid, key=lambda t: _f1_for_ids(t, in_mids))
        for m in by_stream[fold_st]:
            lovo_preds[m] = decode_stage1_baseline_match(
                gold[m], signals[m], adv_thr=best_at, pen_thr=best_pt, sub_ratio_thr=best_st
            )

    # Also compute trivial all-zero baseline for Advantages and Penalties reference
    zero_preds = {
        m: simulate_ibjjf_match(
            gold[m],
            points_a=signals[m]["pts_s7_champ"][0],
            points_b=signals[m]["pts_s7_champ"][1],
        )
        for m in train_ids
    }
    for m in train_ids:
        zero_preds[m]["adv_score"] = 0.0
        zero_preds[m]["pen_score"] = 0.0
        zero_preds[m]["sub_prob"] = 0.0

    eval_s1 = evaluate_5_endpoints(train_ids, gold, lovo_preds)
    eval_z = evaluate_5_endpoints(train_ids, gold, zero_preds)
    eval_s1.pop("_raw", None)
    eval_z.pop("_raw", None)

    best_at_full = min(adv_grid, key=lambda t: float(np.mean([adv_errs_by_thr[t][m] for m in train_ids])))
    best_pt_full = min(pen_grid, key=lambda t: float(np.mean([pen_errs_by_thr[t][m] for m in train_ids])))
    best_st_full = max(sub_grid, key=lambda t: _f1_for_ids(t, train_ids))

    report = {
        "split": "train_322_lovo_only",
        "dev_val_touched": False,
        "heldout_103_touched": 0,
        "points_refinement_train322": {
            "s7_upper_median_high_tempo_err_best": bootstrap_mae(eb_s7),
            "s7_upper_median_high_tempo_err_side": bootstrap_mae(es_s7),
            "vlm_only_3witness_uncapped_step7_err_best": bootstrap_mae(eb_v3),
            "vlm_only_3witness_uncapped_step7_err_side": bootstrap_mae(es_v3),
            "delta_vlm3w_vs_s7_champ_err_best": paired_bootstrap_mae_delta(eb_v3, eb_s7),
            "delta_vlm3w_vs_s7_champ_err_side": paired_bootstrap_mae_delta(es_v3, es_s7),
        },
        "stage1_frozen_train322_params": {
            "adv_thr": best_at_full,
            "pen_thr": best_pt_full,
            "sub_ratio_thr": best_st_full,
        },
        "stage1_zero_dollar_baseline_train322_lovo": eval_s1,
        "all_zero_nonpoints_reference_train322": eval_z,
    }
    _atomic_write_json(STAGE1_TRAIN322_REPORT_JSON, report)
    return report


def main() -> int:
    print("[Stage 1] Harvesting $0 signals across 409 intact matches (0 Heldout, 0 Dev-Val print)...", flush=True)
    signals = harvest_all_409_stage1_signals()
    rep = run_train322_stage1_benchmark(signals)

    pr = rep["points_refinement_train322"]
    s1 = rep["stage1_zero_dollar_baseline_train322_lovo"]
    z0 = rep["all_zero_nonpoints_reference_train322"]

    print("\n=== STAGE 1 TRAIN-322 LOVO BENCHMARK ($0 API) ===", flush=True)
    print(
        f"Points s7_upper_median_high_tempo : err_best={pr['s7_upper_median_high_tempo_err_best']['mean_mae']:.4f} +/- {pr['s7_upper_median_high_tempo_err_best']['se']:.4f} "
        f"(Exact {pr['s7_upper_median_high_tempo_err_best']['exact_pct']:.1f}%) | err_side={pr['s7_upper_median_high_tempo_err_side']['mean_mae']:.4f} +/- {pr['s7_upper_median_high_tempo_err_side']['se']:.4f}"
    )
    print(
        f"Points vlm_only_3witness_step7    : err_best={pr['vlm_only_3witness_uncapped_step7_err_best']['mean_mae']:.4f} +/- {pr['vlm_only_3witness_uncapped_step7_err_best']['se']:.4f} "
        f"(Exact {pr['vlm_only_3witness_uncapped_step7_err_best']['exact_pct']:.1f}%) | delta={pr['delta_vlm3w_vs_s7_champ_err_best']['delta_mae']:+.4f} (p2={pr['delta_vlm3w_vs_s7_champ_err_best']['p_two_sided']:.4f})"
    )
    print(
        f"All-Zero Non-Points Ref           : Adv MAE={z0['advantages_err_best']['mean_mae']:.4f} (Exact {z0['advantages_err_best']['exact_pct']:.1f}%) | "
        f"Pen MAE={z0['penalties_err_best']['mean_mae']:.4f} (Exact {z0['penalties_err_best']['exact_pct']:.1f}%) | "
        f"EndMethod={z0['end_method_accuracy']['accuracy_pct']:.1f}% | Winner={z0['winner_side_accuracy']['accuracy_pct']:.1f}%"
    )
    print(
        f"Stage 1 $0 Baseline (Train LOVO)  : "
        f"Adv MAE={s1['advantages_err_best']['mean_mae']:.4f} +/- {s1['advantages_err_best']['se']:.4f} (Exact {s1['advantages_err_best']['exact_pct']:.1f}%, Any-Adv F1={s1['any_advantage']['f1']:.3f}) | "
        f"Pen MAE={s1['penalties_err_best']['mean_mae']:.4f} +/- {s1['penalties_err_best']['se']:.4f} (Exact {s1['penalties_err_best']['exact_pct']:.1f}%, Any-Pen F1={s1['any_penalty']['f1']:.3f})"
    )
    print(
        f"Stage 1 $0 Sub & Winner (Train)   : "
        f"Sub F1={s1['submission']['f1']:.3f} (P={s1['submission']['precision']:.3f}, R={s1['submission']['recall']:.3f}, AUROC={s1['submission']['auroc']:.3f}) | "
        f"EndMethod={s1['end_method_accuracy']['accuracy_pct']:.1f}% | "
        f"Winner={s1['winner_side_accuracy']['accuracy_pct']:.1f}% (NonSub={s1['winner_nonsub_accuracy']['accuracy_pct']:.1f}%, Sub={s1['winner_sub_accuracy']['accuracy_pct']:.1f}%)"
    )
    print(f"Frozen Stage 1 Train-322 params   : {rep['stage1_frozen_train322_params']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
