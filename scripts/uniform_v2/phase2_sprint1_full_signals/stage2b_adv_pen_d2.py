#!/usr/bin/env python3
"""Stage 2B: Dedicated Advantage + Penalty Referee Gesture Expansion via gemini-decision-2.

Scans fx4 (r_ps/dr_ps + ref_kp 15 to 65 deg side-arm extensions) across all 409 intact matches
for ALL uncovered advantage and penalty candidate gestures not already scored by Step 6B
(which only inspected high-p_pts bursts). Extracts up to 8 new 3-frame [START | PEAK | END]
dual-crop strips (336px hand + 224px torso/armband from 100% masked fx4 crops.npz when
present, or Direct HTTP-Range masked video 3x referee hand+torso crop for kp side-arm
candidates outside crops.npz), and scores all strips per match in ONE `gemini-decision-2`
v1beta call into `cache_adv_pen_d2/{mid}.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from google import genai

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP3_DIR = UNIFORM_DIR / "step3_adaptive_zoom_v3"
STEP6_DIR = UNIFORM_DIR / "step6_v4_vlm"
STEP6B_DIR = UNIFORM_DIR / "step6b_decision2"
SPRINT1_DIR = UNIFORM_DIR / "phase2_sprint1_full_signals"
FX4_LOCAL_DIR = REPO_ROOT / "data/runtime/feature_cache/fx4_fast_cv_train322_dev87"
CACHE_ADV_PEN_DIR = SPRINT1_DIR / "cache_adv_pen_d2"
SMOKE_ADV_PEN_DIR = SPRINT1_DIR / "smoke_adv_pen_train322"

GCS_RAW_FX4_PREFIX = "gs://rollmetrics-model-vault/models/fast_cv_v4_train322/fx4_raw_409"
MODEL_NAME = "gemini-decision-2"

for _p in (
    REPO_ROOT / "backend",
    UNIFORM_DIR,
    STEP3_DIR,
    STEP6_DIR,
    STEP6B_DIR,
    SPRINT1_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from budget_guard import UnifiedCycleBudgetGuard
from common import (
    FX4_IDX_ADVANTAGE,
    FX4_IDX_PENALTY,
    assert_masked_uri,
    extract_http_range_clip_frames,
    load_sprint1_split,
)
from rollmetrics.video.cv_neon_hybrid import _atomic_write_json
from run_stage2_score_409 import GCSHttpHelper
from step3_adaptive_zoom_v3 import apply_selective_glare_recovery
from step6_micro_var_v4 import GcsTokenCache, load_fx4_bout_bundle
from strip_utils import (
    HAND_SIZE,
    TORSO_SIZE,
    compose_dual_crop_strip,
    decode_jpeg_bytes,
    encode_strip_jpeg,
    load_gemini_api_key,
    pick_three_indices,
)


def select_uncovered_adv_pen_candidates(
    sig: dict[str, Any],
    *,
    max_strips: int = 8,
    p_adv_thr: float = 0.30,
    p_pen_thr: float = 0.30,
) -> list[dict[str, Any]]:
    """Selects up to max_strips uncovered advantage & penalty gesture windows (zero GT)."""
    covered = list(sig.get("d2_covered_windows") or [])

    def _is_covered(t_mid: float) -> bool:
        return any((float(w[0]) - 1.0 <= t_mid <= float(w[1]) + 1.0) for w in covered)

    raw_cands: list[dict[str, Any]] = []

    for cl in sig.get("fx4_pen_clusters") or []:
        p_top = float(cl.get("p_top3", 0.0) or 0.0)
        p_max = float(cl.get("p_max", 0.0) or 0.0)
        if max(p_top, p_max) < p_pen_thr:
            continue
        tp = float(cl["t_peak"])
        if _is_covered(tp):
            continue
        raw_cands.append(
            {
                "t0": float(cl["t0"]),
                "t1": float(cl["t1"]),
                "t_peak": tp,
                "arm": str(cl["arm"]),
                "reason": "fx4_pen",
                "fx4_p_pen": round(max(p_top, p_max), 4),
                "fx4_p_adv": 0.0,
                "n_samples": int(cl.get("n_samples", 1)),
                # Prioritize rare high-confidence penalties first
                "priority": 2.0 + 0.7 * p_top + 0.3 * p_max + (0.15 if int(cl.get("n_samples", 1)) >= 2 else 0.0),
            }
        )

    for cl in sig.get("fx4_adv_clusters") or []:
        p_top = float(cl.get("p_top3", 0.0) or 0.0)
        p_max = float(cl.get("p_max", 0.0) or 0.0)
        if max(p_top, p_max) < p_adv_thr:
            continue
        tp = float(cl["t_peak"])
        if _is_covered(tp):
            continue
        raw_cands.append(
            {
                "t0": float(cl["t0"]),
                "t1": float(cl["t1"]),
                "t_peak": tp,
                "arm": str(cl["arm"]),
                "reason": "fx4_adv",
                "fx4_p_pen": 0.0,
                "fx4_p_adv": round(max(p_top, p_max), 4),
                "n_samples": int(cl.get("n_samples", 1)),
                "priority": 1.0 + 0.7 * p_top + 0.3 * p_max + (0.15 if int(cl.get("n_samples", 1)) >= 2 else 0.0),
            }
        )

    for cl in sig.get("kp_side_arm_clusters") or []:
        dur = float(cl.get("dur", 0.0) or 0.0)
        ext = float(cl.get("mean_ext_ratio", 0.0) or 0.0)
        if dur < 0.55 or ext < 0.80:
            continue
        tp = float(cl["t_peak"])
        if _is_covered(tp):
            continue
        raw_cands.append(
            {
                "t0": float(cl["t0"]),
                "t1": float(cl["t1"]),
                "t_peak": tp,
                "arm": str(cl["arm"]),
                "reason": "kp_side_arm",
                "fx4_p_pen": 0.0,
                "fx4_p_adv": 0.0,
                "n_samples": int(cl.get("n_frames", 3)),
                "priority": 0.35 + min(0.45, 0.20 * dur) + min(0.20, 0.15 * ext),
            }
        )

    if not raw_cands:
        return []

    # Merge overlapping/nearby candidates within 2.5s before top-K capping
    raw_cands.sort(key=lambda x: (-float(x["priority"]), float(x["t_peak"])))
    deduped: list[dict[str, Any]] = []
    for c in raw_cands:
        hit = None
        for ex in deduped:
            if abs(float(c["t_peak"]) - float(ex["t_peak"])) <= 2.5:
                hit = ex
                break
        if hit is not None:
            hit["t0"] = min(float(hit["t0"]), float(c["t0"]))
            hit["t1"] = max(float(hit["t1"]), float(c["t1"]))
            hit["fx4_p_pen"] = max(float(hit["fx4_p_pen"]), float(c["fx4_p_pen"]))
            hit["fx4_p_adv"] = max(float(hit["fx4_p_adv"]), float(c["fx4_p_adv"]))
            if c["reason"] not in hit["reason"]:
                hit["reason"] = f"{hit['reason']}+{c['reason']}"
            continue
        deduped.append(dict(c))
        if len(deduped) >= max_strips:
            break

    deduped.sort(key=lambda x: (float(x["t0"]), str(x["arm"])))
    return deduped


def _build_strip_from_crops_npz_adv_pen(
    cz: Any,
    farrs: dict[str, np.ndarray],
    *,
    strip_idx: int,
    cand: dict[str, Any],
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Extracts 3-frame [START | PEAK | END] dual-crop strip from masked fx4 crops.npz."""
    t0, t1 = float(cand["t0"]), float(cand["t1"])
    arm_str = str(cand["arm"]).lower()
    arm_i = 1 if arm_str == "right" else 0
    pref_col = FX4_IDX_PENALTY if "pen" in str(cand["reason"]) else FX4_IDX_ADVANTAGE

    dr_t = cz["dr_t"]
    dr_arm = cz["dr_arm"]
    dr_ok = cz["dr_tile_ok"].astype(bool)
    dr_mask = dr_ok & (dr_arm == arm_i) & (dr_t >= t0 - 0.30) & (dr_t <= t1 + 0.30)
    dr_idxs = np.where(dr_mask)[0]

    r_t = cz["r_t"]
    r_arm = cz["r_arm"]
    r_ok = cz["r_tile_ok"].astype(bool)
    r_mask = r_ok & (r_arm == arm_i) & (r_t >= t0 - 0.30) & (r_t <= t1 + 0.30)
    r_idxs = np.where(r_mask)[0]

    # If exact arm not found in crops.npz, check either arm inside window
    if len(dr_idxs) == 0 and len(r_idxs) == 0:
        dr_idxs = np.where(dr_ok & (dr_t >= t0 - 0.30) & (dr_t <= t1 + 0.30))[0]
        r_idxs = np.where(r_ok & (r_t >= t0 - 0.30) & (r_t <= t1 + 0.30))[0]

    use_dr = len(dr_idxs) >= 3 or (len(dr_idxs) >= len(r_idxs) and len(dr_idxs) > 0)
    if use_dr:
        sel = dr_idxs[np.argsort(dr_t[dr_idxs])]
        ts_arr = dr_t[sel]
        h_off, h_buf = cz["dr_hand336_off"], cz["dr_hand336_jpeg"]
        t_off, t_buf = cz["dr_torso224_off"], cz["dr_torso224_jpeg"]
        ps = farrs.get("dr_ps")
        scores = np.nan_to_num(ps[sel, pref_col], nan=0.0) if (ps is not None and len(ps) == len(dr_t)) else None
        src_name = "crops_dr15"
    elif len(r_idxs) > 0:
        sel = r_idxs[np.argsort(r_t[r_idxs])]
        ts_arr = r_t[sel]
        h_off, h_buf = cz["r_hand336_off"], cz["r_hand336_jpeg"]
        t_off, t_buf = cz["r_torso224_off"], cz["r_torso224_jpeg"]
        ps = farrs.get("r_ps")
        scores = np.nan_to_num(ps[sel, pref_col], nan=0.0) if (ps is not None and len(ps) == len(r_t)) else None
        src_name = "crops_r6"
    else:
        return None, {"source": "none", "n_avail": 0}

    valid_pos = [pos for pos, oi in enumerate(sel) if int(h_off[oi + 1]) > int(h_off[oi])]
    if not valid_pos:
        return None, {"source": src_name, "n_avail": 0}

    sel_v = sel[valid_pos]
    ts_v = ts_arr[valid_pos]
    sc_v = scores[valid_pos] if scores is not None else None
    i0, i1, i2 = pick_three_indices(len(sel_v), scores=sc_v)

    hands: list[np.ndarray] = []
    torsos: list[np.ndarray | None] = []
    chosen_ts: list[float] = []
    for pos in (i0, i1, i2):
        oi = int(sel_v[pos])
        chosen_ts.append(round(float(ts_v[pos]), 2))
        hb = h_buf[int(h_off[oi]) : int(h_off[oi + 1])].tobytes()
        im_h = decode_jpeg_bytes(hb, HAND_SIZE)
        if im_h is None:
            im_h = np.zeros((HAND_SIZE, HAND_SIZE, 3), dtype=np.uint8)
        hands.append(im_h)
        tb = t_buf[int(t_off[oi]) : int(t_off[oi + 1])].tobytes()
        im_t = decode_jpeg_bytes(tb, TORSO_SIZE) if tb else None
        torsos.append(im_t)

    dur = max(0.0, t1 - t0)
    header = f"STRIP #{strip_idx} | t={t0:.1f}s-{t1:.1f}s ({dur:.1f}s) | {arm_str.upper()} ARM"
    flbls = (f"START {chosen_ts[0]:.1f}s", f"PEAK {chosen_ts[1]:.1f}s", f"END {chosen_ts[2]:.1f}s")
    strip = compose_dual_crop_strip(hands, torsos, header_text=header, frame_labels=flbls)
    return strip, {"source": src_name, "n_avail": len(sel_v), "chosen_ts": chosen_ts}


def _crop_square_pad(img: np.ndarray, cx: float, cy: float, side: float, out_size: int) -> np.ndarray:
    fh, fw = img.shape[:2]
    s = max(48, round(side))
    x0 = round(cx - s / 2.0)
    y0 = round(cy - s / 2.0)
    out = np.zeros((s, s, 3), dtype=np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(fw, x0 + s), min(fh, y0 + s)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = img[sy0:sy1, sx0:sx1]
    interp = cv2.INTER_CUBIC if s < out_size else cv2.INTER_AREA
    res = cv2.resize(out, (out_size, out_size), interpolation=interp)
    rec, _ = apply_selective_glare_recovery(res)
    return rec


def _build_strip_from_http_range(
    safe_uri: str,
    bundle: dict[str, Any],
    token_cache: GcsTokenCache,
    *,
    strip_idx: int,
    cand: dict[str, Any],
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Builds a 3-frame 3x zoomed referee hand + torso strip via Direct HTTP-Range (-an)."""
    t0, t1, tp = float(cand["t0"]), float(cand["t1"]), float(cand["t_peak"])
    arm_str = str(cand["arm"]).lower()
    target_ts = [max(0.1, t0), max(0.1, tp), max(0.1, t1)]
    win_start = max(0.0, t0 - 0.5)
    win_dur = max(1.2, (t1 - win_start) + 0.8)
    frames = extract_http_range_clip_frames(
        safe_uri, win_start, win_dur, target_ts, token_cache, decode_fps=4.0
    )
    if all(f is None for f in frames):
        return None, {"source": "http_range_failed", "n_avail": 0}

    fx = bundle["fx"]
    fx_t = fx["t"].astype(np.float64)
    kp_all = fx["ref_kp"][:, :17, :]
    sc_all = fx["ref_sc"][:, :17]
    rb_all = fx["ref_box"]
    wr_i, el_i, sh_i = (10, 8, 6) if arm_str == "right" else (9, 7, 5)

    hands: list[np.ndarray] = []
    torsos: list[np.ndarray | None] = []
    for frm, ts in zip(frames, target_ts, strict=True):
        if frm is None:
            hands.append(np.zeros((HAND_SIZE, HAND_SIZE, 3), dtype=np.uint8))
            torsos.append(np.zeros((TORSO_SIZE, TORSO_SIZE, 3), dtype=np.uint8))
            continue
        fh, fw = frm.shape[:2]
        j = int(np.argmin(np.abs(fx_t - ts))) if len(fx_t) > 0 else 0
        rb = rb_all[j] if len(rb_all) > j else np.array([0.3 * fw, 0.2 * fh, 0.7 * fw, 0.8 * fh])
        if np.all(np.isfinite(rb[:4])) and (rb[2] - rb[0]) > 14.0 and (rb[3] - rb[1]) > 14.0:
            x1, y1, x2, y2 = [float(v) for v in rb[:4]]
            bh = y2 - y1
            rcx, rcy = 0.5 * (x1 + x2), y1 + 0.38 * bh
            torso_side = max(bh * 1.10, (x2 - x1) * 1.65, 96.0)
        else:
            rcx, rcy, bh, torso_side = 0.5 * fw, 0.45 * fh, 0.40 * fh, 0.45 * fh

        # Hand crop centered at wrist + forearm extrapolation when keypoints are valid
        if len(kp_all) > j and float(sc_all[j, wr_i]) >= 0.30:
            wx, wy = float(kp_all[j, wr_i, 0]), float(kp_all[j, wr_i, 1])
            if float(sc_all[j, el_i]) >= 0.25:
                ex, ey = float(kp_all[j, el_i, 0]), float(kp_all[j, el_i, 1])
                hx, hy = wx + 0.30 * (wx - ex), wy + 0.30 * (wy - ey)
            else:
                hx, hy = wx, wy
            hand_side = max(84.0, 0.50 * bh)
            if float(sc_all[j, sh_i]) >= 0.30:
                sx, sy = float(kp_all[j, sh_i, 0]), float(kp_all[j, sh_i, 1])
                torso_side = max(torso_side, 2.2 * float(np.hypot(wx - sx, wy - sy)))
        else:
            hx, hy, hand_side = rcx, rcy - 0.12 * bh, max(96.0, 0.65 * bh)

        hands.append(_crop_square_pad(frm, hx, hy, hand_side, HAND_SIZE))
        torsos.append(_crop_square_pad(frm, rcx, rcy, torso_side, TORSO_SIZE))

    dur = max(0.0, t1 - t0)
    header = f"STRIP #{strip_idx} | t={t0:.1f}s-{t1:.1f}s ({dur:.1f}s) | {arm_str.upper()} ARM"
    flbls = (f"START {target_ts[0]:.1f}s", f"PEAK {target_ts[1]:.1f}s", f"END {target_ts[2]:.1f}s")
    strip = compose_dual_crop_strip(hands, torsos, header_text=header, frame_labels=flbls)
    return strip, {
        "source": "http_range_3x",
        "n_avail": sum(1 for f in frames if f is not None),
        "chosen_ts": [round(x, 2) for x in target_ts],
    }


def build_adv_pen_decision_payload(
    kept_strips: list[dict[str, Any]],
    *,
    armband_arm: str,
    resolution: str = "high",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    arm_hint = ""
    if armband_arm in ("left", "right"):
        arm_hint = (
            f" Consistent match wristband polarity: the referee wears the colored scoring wristband "
            f"on their anatomical {armband_arm.upper()} wrist (armband = Athlete A, bare = Athlete B)."
        )
    inputs: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "You are auditing candidate IBJJF referee ADVANTAGE and PENALTY strips from ONE single BJJ "
                "match in chronological order. Each strip shows 3 frames [START | PEAK | END]: top row is "
                "the zoomed 336px referee hand crop, bottom row is the 224px referee torso/armband/arm-angle "
                "crop. Distinguish strictly between:\n"
                "  - ADVANTAGE: referee extends ONE SINGLE arm out to the side at waist/hip/chest/shoulder level "
                "with a flat open palm (fingers together, palm horizontal/downward or angled sideways, held ~1-2s) "
                "while the OTHER arm stays relaxed down at the referee's side.\n"
                "  - PENALTY (foul or stalling): referee signals stalling (pointing/gesturing at passive athlete(s) "
                "with 1 finger or raised closed fist / sharp pointing downward or forward, or gesturing at BOTH "
                "athletes simultaneously with raised fists/pointing for double stalling).\n"
                "  - POINTS: referee raises arm vertically upward with 2, 3, or 4 clearly separated upright fingers.\n"
                "  - NON-SCORING RESET: BOTH arms extended symmetrically outward in a wide T-pose (PAROU / stop / "
                "out-of-bounds reset / lining up fighters is ALWAYS non_scoring_reset, NOT an advantage!), "
                "combate chop, clapping, adjusting gi, waving off a score, or casual walking."
                + arm_hint
            ),
        }
    ]
    questions: dict[str, Any] = {}
    for k, item in enumerate(kept_strips):
        t0, t1 = float(item["t0"]), float(item["t1"])
        dur = max(0.0, t1 - t0)
        arm_u = str(item["arm"]).upper()
        inputs.append(
            {
                "type": "text",
                "text": f"=== STRIP #{k}: t={t0:.1f}s-{t1:.1f}s (dur={dur:.1f}s), referee {arm_u} arm ===",
            }
        )
        inputs.append(
            {"type": "image", "mime_type": "image/jpeg", "data": item["b64"], "resolution": resolution}
        )
        questions[f"ep_{k}_class"] = {
            "type": "choice",
            "instructions": f"For STRIP #{k} (t={t0:.1f}s-{t1:.1f}s, {arm_u} arm) ONLY: which IBJJF signal is shown?",
            "criteria": {
                "advantage_flat_palm": (
                    "Referee deliberately extends one open flat hand/palm sideways at waist, chest, or "
                    "shoulder level to award an IBJJF advantage."
                ),
                "penalty_foul_or_stalling": (
                    "Referee issues an IBJJF penalty: raised closed fist, sharp 1-finger point at an "
                    "offending athlete (or both athletes for double stalling), or formal stalling/foul signal."
                ),
                "points_2": "Referee raises arm vertically with 2 separated fingers for 2 points.",
                "points_3": "Referee raises arm vertically with 3 separated fingers for 3 points.",
                "points_4": "Referee raises arm vertically with 4 separated fingers for 4 points.",
                "non_scoring_reset": (
                    "Procedural motion: combate/parou chop, signaling out-of-bounds reset, clapping, "
                    "waving off a score, raising match winner, or casual walking arm swing."
                ),
                "other_mat_or_unusable": (
                    "Adjacent-mat referee, athlete/spectator limb, or hand completely cut off/occluded/unreadable."
                ),
            },
        }
        questions[f"ep_{k}_is_advantage"] = {
            "type": "noul",
            "instructions": (
                f"For STRIP #{k} (t={t0:.1f}s-{t1:.1f}s) ONLY: is the center referee deliberately awarding "
                "an IBJJF ADVANTAGE with an extended flat open palm?"
            ),
            "criteria": {
                "true_description": "Deliberate IBJJF advantage flat-palm extension held by center referee.",
                "false_description": "Penalty, vertical point fingers, procedural/reset motion, casual arm movement, or unusable crop.",
            },
        }
        questions[f"ep_{k}_is_penalty"] = {
            "type": "noul",
            "instructions": (
                f"For STRIP #{k} (t={t0:.1f}s-{t1:.1f}s) ONLY: is the center referee issuing an IBJJF "
                "PENALTY (stalling call, closed fist, or sharp penalty point at one or both athletes)?"
            ),
            "criteria": {
                "true_description": "Deliberate IBJJF stalling or foul penalty call by center referee.",
                "false_description": "Advantage flat palm, vertical point fingers, procedural reset, casual gesture, or unusable crop.",
            },
        }
        questions[f"ep_{k}_hand"] = {
            "type": "choice",
            "instructions": (
                f"For STRIP #{k} ({arm_u} arm) ONLY: which wrist/side is the referee signaling for?"
            ),
            "criteria": {
                "armband": "Raised/extended arm wears the colored IBJJF scoring wristband (Athlete A).",
                "no_armband": "Raised/extended arm is bare with NO colored scoring wristband (Athlete B).",
                "both_arms_double_stalling": "Referee signals simultaneously with BOTH arms/hands (double stalling on both athletes).",
                "unclear": "Wrist is occluded, cropped out, or unreadable.",
            },
        }
        if k > 0:
            prev = kept_strips[k - 1]
            gap = max(0.0, t0 - float(prev["t1"]))
            questions[f"ep_{k}_dup_of_prev"] = {
                "type": "noul",
                "instructions": (
                    f"Is STRIP #{k} (t={t0:.1f}s-{t1:.1f}s, gap={gap:.1f}s after STRIP #{k - 1}) "
                    "a continuation, overlapping pose-duplicate, or re-show of the SAME advantage/penalty "
                    f"already shown in STRIP #{k - 1}?"
                ),
                "criteria": {
                    "true_description": "Same continuous referee gesture or immediate re-show within 8s.",
                    "false_description": "A distinct new signal or a non-scoring gesture.",
                },
            }
    return inputs, questions


def process_one_adv_pen(
    mid: str,
    rec: dict[str, Any],
    sig: dict[str, Any],
    *,
    split_v2: str,
    heldout_ids: set[str],
    quarantined_ids: set[str],
    gcs: GCSHttpHelper,
    token_cache: GcsTokenCache,
    guard: UnifiedCycleBudgetGuard,
    get_client: Any,
    out_dir: Path,
    tag: str,
    max_strips: int = 8,
    resolution: str = "high",
    save_smoke_jpgs: bool = False,
) -> dict[str, Any]:
    safe_uri = assert_masked_uri(str(rec.get("gcs_masked_uri") or ""), mid, heldout_ids, quarantined_ids)
    out_path = out_dir / f"{mid}.json"
    if out_path.is_file():
        return json.loads(out_path.read_text(encoding="utf-8"))

    cands = select_uncovered_adv_pen_candidates(sig, max_strips=max_strips)
    if not cands:
        doc = {
            "match_id": mid,
            "split_v2": split_v2,
            "model": MODEL_NAME,
            "status": "ok_empty",
            "n_strips": 0,
            "total_input_tokens": 0,
            "cost_usd": 0.0,
            "episodes": [],
            "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        _atomic_write_json(out_path, doc)
        return doc

    t_io0 = time.perf_counter()
    crop_bytes = gcs.download_bytes(f"{GCS_RAW_FX4_PREFIX}/{mid}/crops.npz")
    feat_path = FX4_LOCAL_DIR / mid / "features.npz"
    with np.load(feat_path, allow_pickle=False) as fz:
        farrs = {k: fz[k] for k in ("r_ps", "dr_ps") if k in fz.files}

    bundle: dict[str, Any] | None = None
    kept_strips: list[dict[str, Any]] = []
    with np.load(io.BytesIO(crop_bytes), allow_pickle=False) as cz:
        for cand in cands:
            s_idx = len(kept_strips)
            strip_img, info = _build_strip_from_crops_npz_adv_pen(cz, farrs, strip_idx=s_idx, cand=cand)
            if strip_img is None:
                if bundle is None:
                    bundle = load_fx4_bout_bundle(mid, rec)
                strip_img, info = _build_strip_from_http_range(
                    safe_uri, bundle, token_cache, strip_idx=s_idx, cand=cand
                )
            if strip_img is None:
                continue
            if save_smoke_jpgs and split_v2 == "train_322" and s_idx < 3:
                SMOKE_ADV_PEN_DIR.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(SMOKE_ADV_PEN_DIR / f"{mid}_strip{s_idx}_{cand['reason']}.jpg"), strip_img)
            _, b64 = encode_strip_jpeg(strip_img, quality=85)
            kept_strips.append(
                {
                    "strip_idx": s_idx,
                    "t0": round(float(cand["t0"]), 3),
                    "t1": round(float(cand["t1"]), 3),
                    "t_peak": round(float(cand["t_peak"]), 3),
                    "arm": str(cand["arm"]),
                    "reason": str(cand["reason"]),
                    "fx4_p_adv": float(cand["fx4_p_adv"]),
                    "fx4_p_pen": float(cand["fx4_p_pen"]),
                    "strip_info": info,
                    "b64": b64,
                }
            )
    io_ms = (time.perf_counter() - t_io0) * 1000.0

    if not kept_strips:
        doc = {
            "match_id": mid,
            "split_v2": split_v2,
            "model": MODEL_NAME,
            "status": "ok_no_strips",
            "n_strips": 0,
            "io_ms": round(io_ms, 1),
            "total_input_tokens": 0,
            "cost_usd": 0.0,
            "episodes": [],
            "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        _atomic_write_json(out_path, doc)
        return doc

    armband_arm = str((sig.get("polarity") or {}).get("armband_arm") or "unknown")
    inputs, questions = build_adv_pen_decision_payload(
        kept_strips, armband_arm=armband_arm, resolution=resolution
    )

    est_reserve = 0.0004 * len(kept_strips) + 0.002
    reserved = guard.reserve(est_reserve)
    resp = None
    api_ms = 0.0
    last_exc: Exception | None = None
    prohibited_batch = False
    try:
        for attempt in range(4):
            try:
                t_api0 = time.perf_counter()
                resp = get_client().decisions.create(
                    model=MODEL_NAME, input=inputs, questions=questions
                )
                api_ms = (time.perf_counter() - t_api0) * 1000.0
                break
            except Exception as exc:
                last_exc = exc
                err_s = str(exc)
                if "prohibited_content" in err_s:
                    prohibited_batch = True
                    break
                if "400" in err_s or "invalid_request" in err_s:
                    raise
                time.sleep(1.5 * (attempt + 1))

        in_tok = 0
        out_tok = 0
        ep_results: list[dict[str, Any]] = []
        prohibited_skipped = 0

        if not prohibited_batch:
            if resp is None:
                guard.release(reserved)
                raise RuntimeError(f"Decision-2 adv/pen call failed: {last_exc}")
            in_tok = int(getattr(resp.usage, "total_input_tokens", 0) or 0)
            out_tok = int(getattr(resp.usage, "total_output_tokens", 0) or 0)
            for k, item in enumerate(kept_strips):
                a_cls = resp.answers[f"ep_{k}_class"]
                a_adv = resp.answers[f"ep_{k}_is_advantage"]
                a_pen = resp.answers[f"ep_{k}_is_penalty"]
                a_hnd = resp.answers[f"ep_{k}_hand"]
                dup_noul = float(resp.answers[f"ep_{k}_dup_of_prev"].noul) if k > 0 else 0.0
                ep_results.append(
                    {
                        "strip_idx": item["strip_idx"],
                        "t0": item["t0"],
                        "t1": item["t1"],
                        "t_peak": item["t_peak"],
                        "arm": item["arm"],
                        "reason": item["reason"],
                        "fx4_p_adv": item["fx4_p_adv"],
                        "fx4_p_pen": item["fx4_p_pen"],
                        "strip_info": item["strip_info"],
                        "class_choice": str(a_cls.choice),
                        "class_probs": {
                            ck: round(float(cv), 6) for ck, cv in (a_cls.probabilities or {}).items()
                        },
                        "is_advantage_noul": round(float(a_adv.noul), 6),
                        "is_penalty_noul": round(float(a_pen.noul), 6),
                        "hand_choice": str(a_hnd.choice),
                        "hand_probs": {
                            hk: round(float(hv), 6) for hk, hv in (a_hnd.probabilities or {}).items()
                        },
                        "dup_of_prev_noul": round(dup_noul, 6),
                    }
                )
        else:
            t_fb0 = time.perf_counter()
            for item in kept_strips:
                one_in, one_q = build_adv_pen_decision_payload(
                    [item], armband_arm=armband_arm, resolution=resolution
                )
                one_resp = None
                for attempt in range(3):
                    try:
                        one_resp = get_client().decisions.create(
                            model=MODEL_NAME, input=one_in, questions=one_q
                        )
                        break
                    except Exception as exc_s:
                        if "prohibited_content" in str(exc_s):
                            prohibited_skipped += 1
                            one_resp = None
                            break
                        if "400" in str(exc_s) or "invalid_request" in str(exc_s):
                            raise
                        time.sleep(1.5 * (attempt + 1))
                if one_resp is None:
                    continue
                in_tok += int(getattr(one_resp.usage, "total_input_tokens", 0) or 0)
                out_tok += int(getattr(one_resp.usage, "total_output_tokens", 0) or 0)
                a_cls = one_resp.answers["ep_0_class"]
                a_adv = one_resp.answers["ep_0_is_advantage"]
                a_pen = one_resp.answers["ep_0_is_penalty"]
                a_hnd = one_resp.answers["ep_0_hand"]
                ep_results.append(
                    {
                        "strip_idx": item["strip_idx"],
                        "t0": item["t0"],
                        "t1": item["t1"],
                        "t_peak": item["t_peak"],
                        "arm": item["arm"],
                        "reason": item["reason"],
                        "fx4_p_adv": item["fx4_p_adv"],
                        "fx4_p_pen": item["fx4_p_pen"],
                        "strip_info": item["strip_info"],
                        "class_choice": str(a_cls.choice),
                        "class_probs": {
                            ck: round(float(cv), 6) for ck, cv in (a_cls.probabilities or {}).items()
                        },
                        "is_advantage_noul": round(float(a_adv.noul), 6),
                        "is_penalty_noul": round(float(a_pen.noul), 6),
                        "hand_choice": str(a_hnd.choice),
                        "hand_probs": {
                            hk: round(float(hv), 6) for hk, hv in (a_hnd.probabilities or {}).items()
                        },
                        "dup_of_prev_noul": 0.0,
                    }
                )
            api_ms = (time.perf_counter() - t_fb0) * 1000.0

        cost_usd = guard.record_call(
            model=MODEL_NAME,
            input_tokens=in_tok,
            output_tokens=out_tok,
            service_tier="standard",
            tag=tag,
            split_v2=split_v2,
            reserved_usd=reserved,
        )
    except Exception:
        guard.release(reserved)
        raise

    doc = {
        "match_id": mid,
        "split_v2": split_v2,
        "model": MODEL_NAME,
        "resolution": resolution,
        "status": "ok",
        "n_strips": len(kept_strips),
        "n_scored_strips": len(ep_results),
        "prohibited_fallback": prohibited_batch,
        "prohibited_skipped_strips": prohibited_skipped,
        "io_ms": round(io_ms, 1),
        "api_latency_ms": round(api_ms, 1),
        "total_input_tokens": in_tok,
        "total_output_tokens": out_tok,
        "cost_usd": round(cost_usd, 7),
        "episodes": ep_results,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    _atomic_write_json(out_path, doc)
    return doc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "batch"), required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-strips", type=int, default=8)
    ap.add_argument("--resolution", type=str, default="high")
    ap.add_argument("--budget-cap", type=float, default=10.0)
    args = ap.parse_args()

    sp = load_sprint1_split()
    train_ids: list[str] = sp["train_ids"]
    dev_ids: list[str] = sp["dev_ids"]
    heldout_ids: set[str] = sp["heldout_ids"]
    quarantined_ids: set[str] = sp["quarantined_ids"]
    gold: dict[str, dict[str, Any]] = sp["gold_by_id"]

    signals = json.loads((SPRINT1_DIR / "stage1_zero_dollar_signals.json").read_text(encoding="utf-8"))
    api_key = load_gemini_api_key(REPO_ROOT)
    gcs = GCSHttpHelper()
    token_cache = GcsTokenCache()
    guard = UnifiedCycleBudgetGuard(max_budget_usd=args.budget_cap)
    tl = threading.local()

    def _get_client() -> genai.Client:
        c = getattr(tl, "client", None)
        if c is None:
            c = genai.Client(api_key=api_key, http_options={"api_version": "v1beta", "timeout": 120_000})
            tl.client = c
        return c

    CACHE_ADV_PEN_DIR.mkdir(parents=True, exist_ok=True)

    try:
        if args.mode == "smoke":
            # Pick 2 high-adv, 2 penalty, 2 zero-adv/pen matches strictly from Train-322
            hi_adv = [
                m for m in train_ids if (int(gold[m]["final_adv_a"]) + int(gold[m]["final_adv_b"])) >= 2
            ]
            has_pen = [
                m for m in train_ids if (int(gold[m]["final_pen_a"]) + int(gold[m]["final_pen_b"])) >= 2
            ]
            zero_ap = [
                m
                for m in train_ids
                if (int(gold[m]["final_adv_a"]) + int(gold[m]["final_adv_b"])) == 0
                and (int(gold[m]["final_pen_a"]) + int(gold[m]["final_pen_b"])) == 0
                and len(select_uncovered_adv_pen_candidates(signals[m], max_strips=args.max_strips)) >= 2
            ]
            smoke_ids = hi_adv[:2] + has_pen[:2] + zero_ap[:2]
            print("[Stage 2B Smoke] Running 6 Train-322 matches (2 high-adv, 2 penalty, 2 zero-adv/pen)...", flush=True)
            for mid in smoke_ids:
                fp = CACHE_ADV_PEN_DIR / f"{mid}.json"
                if fp.is_file():
                    fp.unlink()
                doc = process_one_adv_pen(
                    mid,
                    gold[mid],
                    signals[mid],
                    split_v2="train_322",
                    heldout_ids=heldout_ids,
                    quarantined_ids=quarantined_ids,
                    gcs=gcs,
                    token_cache=token_cache,
                    guard=guard,
                    get_client=_get_client,
                    out_dir=CACHE_ADV_PEN_DIR,
                    tag="stage2b_adv_pen_smoke",
                    max_strips=args.max_strips,
                    resolution=args.resolution,
                    save_smoke_jpgs=True,
                )
                g = gold[mid]
                eps = doc.get("episodes") or []
                n_adv_hi = sum(1 for e in eps if e["is_advantage_noul"] >= 0.50)
                n_pen_hi = sum(1 for e in eps if e["is_penalty_noul"] >= 0.50)
                print(
                    f"  {mid}: GT adv=({g['final_adv_a']},{g['final_adv_b']}) pen=({g['final_pen_a']},{g['final_pen_b']}) | "
                    f"strips={doc['n_strips']} (adv>=0.5: {n_adv_hi}, pen>=0.5: {n_pen_hi}) | "
                    f"tok={doc['total_input_tokens']} cost=${doc['cost_usd']:.5f}",
                    flush=True,
                )
                for e in eps:
                    print(
                        f"      #{e['strip_idx']} t={e['t0']:.1f}-{e['t1']:.1f}s ({e['reason']}/{e['strip_info'].get('source')}) "
                        f"cls={e['class_choice']} p_adv={e['is_advantage_noul']:.3f} p_pen={e['is_penalty_noul']:.3f} "
                        f"hand={e['hand_choice']} dup={e['dup_of_prev_noul']:.2f}",
                        flush=True,
                    )
            print(f"[Stage 2B Smoke] Budget snapshot: {guard.snapshot()}", flush=True)
            return 0

        all_ids = train_ids + dev_ids
        pending = [m for m in all_ids if not (CACHE_ADV_PEN_DIR / f"{m}.json").is_file()]
        print(
            f"[Stage 2B Batch] 409 intact matches | cached={409 - len(pending)} | pending={len(pending)} "
            f"| max_strips={args.max_strips} | workers={args.workers} | budget={guard.snapshot()}",
            flush=True,
        )
        if not pending:
            print("[Stage 2B Batch] All 409 matches already cached!", flush=True)
            return 0

        lock = threading.Lock()
        done = 0
        strip_cnts: list[int] = []
        t_wall0 = time.perf_counter()

        def _run_one(mid: str) -> None:
            nonlocal done
            assert mid not in heldout_ids
            sv2 = "train_322" if mid in sp["train_set"] else "dev_val_87"
            doc = process_one_adv_pen(
                mid,
                gold[mid],
                signals[mid],
                split_v2=sv2,
                heldout_ids=heldout_ids,
                quarantined_ids=quarantined_ids,
                gcs=gcs,
                token_cache=token_cache,
                guard=guard,
                get_client=_get_client,
                out_dir=CACHE_ADV_PEN_DIR,
                tag="stage2b_adv_pen_batch",
                max_strips=args.max_strips,
                resolution=args.resolution,
                save_smoke_jpgs=False,
            )
            with lock:
                done += 1
                strip_cnts.append(int(doc.get("n_strips", 0)))
                if done % 25 == 0 or done == len(pending):
                    snap = guard.snapshot()
                    print(
                        f"  [Stage 2B] {done}/{len(pending)} done | mean_strips={np.mean(strip_cnts):.2f} "
                        f"| spent=${snap['spent_pricing_table_usd']:.4f} | elapsed={time.perf_counter() - t_wall0:.1f}s",
                        flush=True,
                    )

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_one, mid) for mid in pending]
            for f in concurrent.futures.as_completed(futs):
                f.result()

        tot_cost = 0.0
        n_ok = 0
        tot_strips = 0
        for mid in all_ids:
            fp = CACHE_ADV_PEN_DIR / f"{mid}.json"
            if fp.is_file():
                d = json.loads(fp.read_text(encoding="utf-8"))
                tot_cost += float(d.get("cost_usd", 0.0))
                tot_strips += int(d.get("n_strips", 0))
                if str(d.get("status", "")).startswith("ok"):
                    n_ok += 1
        print(
            f"[Stage 2B COMPLETE] cached={n_ok}/409 ok | total_strips={tot_strips} ({tot_strips/409:.2f}/match) "
            f"| adv_pen_cost=${tot_cost:.4f} | budget={guard.snapshot()}",
            flush=True,
        )
        return 0
    finally:
        gcs.close()


if __name__ == "__main__":
    raise SystemExit(main())
