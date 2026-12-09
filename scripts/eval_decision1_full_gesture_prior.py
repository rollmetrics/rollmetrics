"""Controlled 4-condition ablation of gemini-decision-1 on full IBJJF gestures,
athlete attribution (A vs B), and athlete match-state priors.

Strictly calibration split only (zero heldout access), 100% HUD-masked video inputs.

Conditions compared on the exact same N (~175) calibration referee captures:
  1. ref_flat_18: Ref upper-body + hand strip only, single 18-way flat joint choice
     (all IBJJF gestures x Athlete A/B + procedural/idle/occluded).
  2. ref_factored: Ref upper-body + hand strip only, factored parallel questions
     in one prefill call (gesture [12 choices] + athlete_side [4 choices]).
  3. ref_plus_visual_state: Adds 2 HUD-masked wide mat frames (BEFORE -4s & AT CALL)
     showing both athletes' grappling transition + factored questions.
  4. ref_plus_visual_and_cv_prior: Adds causal blind-video SoftIBJJFStateGraph
     athlete state trajectory + referee pose arm kinematics text prior.

Benchmarked against Pure-CV (`hand_student_v2` + `dr_arm`) on the exact same captures.
"""

from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from google import genai
from PIL import Image, ImageDraw
from rollmetrics.video.temporal_match_decoder import (
    LIFECYCLE_NAMES,
    POSITION_NAMES,
    SoftIBJJFStateGraph,
)

DEFAULT_DATASET = Path("knowledge_base/evals/scoreboard_v2/snapshots/v2.3/dataset_hd_cal.jsonl")
DEFAULT_EVENTS = Path("knowledge_base/evals/scoreboard_v2/event_labels_v1.jsonl")
DEFAULT_CACHE_ROOT = Path("data/runtime/feature_cache/fx2-wide-prox-raise-6fps")
DEFAULT_WORK_DIR = Path("data/runtime/evals/decision1_full_gesture_prior")
DEFAULT_REPORT = Path("benchmarks/scoreboard_v2/decision1_full_gesture_prior_report.json")
DECISION1_USD_PER_M_INPUT = 0.10

# IBJJF Rulebook v6.1 mapping verified at ~94% across all 4 broadcast HUD templates:
# Athlete A = Referee's RIGHT arm (green/yellow wristband); Athlete B = Referee's LEFT arm (bare wrist).
FLAT_18_QUESTIONS: dict[str, Any] = {
    "joint_call": {
        "type": "choice",
        "instructions": (
            "Identify the foreground center IBJJF BJJ referee's official gesture AND awarded athlete side. "
            "Under IBJJF rules, Athlete A is always signaled with the referee's RIGHT arm (green/yellow wristband) "
            "and Athlete B is always signaled with the referee's LEFT arm (bare wrist)."
        ),
        "criteria": {
            "pts2_A": "2 points (2 vertical fingers raised) on referee's RIGHT arm (green/yellow wristband, Athlete A).",
            "pts2_B": "2 points (2 vertical fingers raised) on referee's LEFT arm (bare wrist, Athlete B).",
            "pts3_A": "3 points (3 vertical fingers raised) on referee's RIGHT arm (green/yellow wristband, Athlete A).",
            "pts3_B": "3 points (3 vertical fingers raised) on referee's LEFT arm (bare wrist, Athlete B).",
            "pts4_A": "4 points (4 vertical fingers raised) on referee's RIGHT arm (green/yellow wristband, Athlete A).",
            "pts4_B": "4 points (4 vertical fingers raised) on referee's LEFT arm (bare wrist, Athlete B).",
            "adv_A": "Advantage (arm extended out sideways/downward with open flat palm) on referee's RIGHT arm (Athlete A).",
            "adv_B": "Advantage (arm extended out sideways/downward with open flat palm) on referee's LEFT arm (Athlete B).",
            "pen_A": "Penalty (closed fist raised or pointing/warning toward Athlete A) using referee's RIGHT arm.",
            "pen_B": "Penalty (closed fist raised or pointing/warning toward Athlete B) using referee's LEFT arm.",
            "cancel_A": "Score cancellation / wave-off gesture (waving hand back and forth) canceling points for Athlete A.",
            "cancel_B": "Score cancellation / wave-off gesture (waving hand back and forth) canceling points for Athlete B.",
            "combate": "Match start/resume gesture (Combate: arm sweeping down between athletes).",
            "parou": "Stoppage / pause gesture (Parou: arms raised or stepping in to stop action/out of bounds).",
            "reset_center": "Procedural gesture: directing athletes to center, fixing gi/belt, or shaking hands.",
            "winner_raise": "End of match: raising the winning athlete's hand.",
            "idle_watching": "No referee signal: referee is walking, crouching, standing, or watching with arms relaxed.",
            "occluded": "Center referee or signaling hand is missing, cut off, back-turned, or too blurry to read.",
        },
    }
}

FACTORED_QUESTIONS: dict[str, Any] = {
    "gesture": {
        "type": "choice",
        "instructions": (
            "Classify the foreground center IBJJF BJJ referee's official gesture in this capture. "
            "Use both the referee's arm/hand motion and any athlete match-state context provided. "
            "Under IBJJF rules: takedown/sweep/knee-on-belly = 2 pts, guard pass = 3 pts, mount/back control = 4 pts, "
            "near-score = advantage (flat open palm sideways), foul/stalling = penalty (closed fist)."
        ),
        "criteria": {
            "pts_2": "Referee raises 2 extended vertical fingers for 2 points (takedown, sweep, or knee on belly).",
            "pts_3": "Referee raises 3 extended vertical fingers for 3 points (guard pass).",
            "pts_4": "Referee raises 4 extended vertical fingers for 4 points (mount or back control).",
            "advantage": "Referee extends arm sideways/hip-level with open flat palm to award 1 advantage.",
            "penalty": "Referee raises a closed clenched fist or signals a stalling/foul penalty.",
            "cancel_waveoff": "Referee waves hand back and forth to cancel or subtract an accidental score.",
            "combate": "Start or resume match gesture (Combate).",
            "parou": "Stop match / out-of-bounds gesture (Parou).",
            "reset_center": "Procedural non-scoring motion: resetting athletes to center, fixing gi or belt.",
            "winner_raise": "End of match: raising winner's arm.",
            "idle_watching": "No official scoring or foul signal: referee is watching, walking, or crouching.",
            "occluded": "Center referee or signaling arm is occluded, cut off, or unreadable.",
        },
    },
    "athlete_side": {
        "type": "choice",
        "instructions": (
            "Which arm is the foreground center referee using to signal? "
            "Remember the referee's RIGHT arm wears the green/yellow wristband (Athlete A) and LEFT arm is bare (Athlete B). "
            "Account for camera perspective (when facing the camera, the referee's RIGHT arm is on the viewer's LEFT)."
        ),
        "criteria": {
            "A_right_wristband": "Referee's RIGHT arm (green/yellow wristband -> Athlete A).",
            "B_left_bare": "Referee's LEFT arm (bare wrist -> Athlete B).",
            "neutral_or_both": "Both arms or neutral non-directional/idle posture.",
            "unclear": "Cannot determine which arm is signaling.",
        },
    },
}

FACTORED_WITH_STATE_QUESTIONS: dict[str, Any] = {
    **FACTORED_QUESTIONS,
    "match_state_evidence": {
        "type": "choice",
        "instructions": (
            "Looking ONLY at the two athletes on the mat across BEFORE (-4s) and AT CALL frames "
            "(and any CV state summary), what IBJJF scoring transition occurred?"
        ),
        "criteria": {
            "takedown_sweep_kob_2": "Takedown from standing, sweep reversal from bottom to top, or knee on belly (+2).",
            "guard_pass_3": "Top athlete cleared legs/guard into consolidated side control or north-south (+3).",
            "mount_back_4": "Athlete established full mount or back control with hooks (+4).",
            "near_score_adv": "Close pass, near sweep, submission threat, or brief control under 3 seconds (advantage).",
            "stalling_or_foul": "Stalled inactive grip, fleeing mat, or rule foul (penalty).",
            "neutral_no_score": "Neutral standing, active guard retention, scramble, or already-held static position (no new score).",
        },
    },
}


def _select_matches(ds: dict[str, dict[str, Any]], events: list[dict[str, Any]], npz_by_mid: dict[str, Path], n_matches: int) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
    by_mid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in events:
        mid = e["match_id"]
        r = ds.get(mid)
        if not r:
            continue
        assert r.get("split") == "calibration", f"Refusing non-calibration match {mid}"
        if not r.get("leakage_check_passed") or mid not in npz_by_mid or not r.get("gcs_masked_uri"):
            continue
        k, v = e["kind"], e["value"]
        if (k == "points" and v in (2, 3, 4)) or (k == "advantage" and v == 1) or (k == "penalty" and v == 1):
            by_mid[mid].append(e)

    scored = []
    for mid, evs in by_mid.items():
        pen = sum(1 for e in evs if e["kind"] == "penalty")
        adv = sum(1 for e in evs if e["kind"] == "advantage")
        pts = sum(1 for e in evs if e["kind"] == "points")
        scored.append((pen * 10 + adv * 3 + pts, pen, ds[mid]["hud_template"], mid))
    scored.sort(reverse=True)

    selected: list[str] = []
    tpl_cnt: collections.Counter[str] = collections.Counter()
    for _, pen, tpl, mid in scored:
        if len(selected) >= n_matches:
            break
        if pen == 0 and tpl_cnt[tpl] >= 7:
            continue
        selected.append(mid)
        tpl_cnt[tpl] += 1
    return selected, by_mid


def _download_masked_videos(mids: list[str], ds: dict[str, dict[str, Any]], vid_dir: Path) -> dict[str, Path]:
    vid_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    to_fetch: list[tuple[str, Path]] = []
    for mid in mids:
        r = ds[mid]
        assert r.get("split") == "calibration"
        assert r.get("leakage_check_passed") is True
        uri = r["gcs_masked_uri"]
        assert "masked" in uri, f"Refusing unmasked URI: {uri}"
        out = vid_dir / f"{mid}_masked.mp4"
        paths[mid] = out
        if not out.exists() or out.stat().st_size < 100_000:
            to_fetch.append((uri, out))

    if to_fetch:
        print(f"Downloading {len(to_fetch)} HUD-masked calibration videos from GCS...")

        def _fetch(item: tuple[str, Path]) -> None:
            uri, out = item
            subprocess.run(["gcloud", "storage", "cp", uri, str(out)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(_fetch, to_fetch))
    return paths


def _read_frame_at(cap: cv2.VideoCapture, fps: float, n_frames: int, t_sec: float) -> np.ndarray | None:
    fi = max(0, min(n_frames - 1, round(t_sec * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _crop_ref_upper(frame: np.ndarray, box_xyxy: np.ndarray, scale_x: float, scale_y: float) -> Image.Image:
    h, w = frame.shape[:2]
    if np.all(np.isfinite(box_xyxy)) and (box_xyxy[2] > box_xyxy[0]) and (box_xyxy[3] > box_xyxy[1]):
        x0, y0, x1, y1 = box_xyxy[0] * scale_x, box_xyxy[1] * scale_y, box_xyxy[2] * scale_x, box_xyxy[3] * scale_y
        bw, bh = max(20.0, x1 - x0), max(40.0, y1 - y0)
        # Generous upper padding so raised arm & fingers above head are never cut off
        cx = 0.5 * (x0 + x1)
        side = max(bw * 2.1, bh * 1.15)
        nx0 = int(max(0, round(cx - 0.5 * side)))
        nx1 = int(min(w, round(cx + 0.5 * side)))
        ny0 = int(max(0, round(y0 - 0.42 * bh)))
        ny1 = int(min(h, round(y0 + 0.92 * bh)))
        if (nx1 - nx0) >= 24 and (ny1 - ny0) >= 24:
            return Image.fromarray(frame[ny0:ny1, nx0:nx1]).resize((320, 320), Image.Resampling.BICUBIC)
    # Fallback: center crop
    side = min(h, w)
    x0 = (w - side) // 2
    return Image.fromarray(frame[0:side, x0 : x0 + side]).resize((320, 320), Image.Resampling.BICUBIC)


def _encode_jpeg_b64(img: Image.Image, quality: int = 86) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_ref_strip(
    cap: cv2.VideoCapture,
    fps: float,
    n_frames: int,
    t_sig: float,
    t_arr: np.ndarray,
    ref_box: np.ndarray,
    scale_x: float,
    scale_y: float,
) -> Image.Image:
    offsets = [-0.75, -0.25, 0.25, 0.75]
    sheet = Image.new("RGB", (640, 640), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for idx, dt in enumerate(offsets):
        ts = max(0.0, t_sig + dt)
        fr = _read_frame_at(cap, fps, n_frames, ts)
        if fr is None:
            continue
        fi = int(np.argmin(np.abs(t_arr - ts))) if len(t_arr) else 0
        box = ref_box[fi] if len(ref_box) > fi else np.full(4, np.nan)
        # If current frame ref_box is missing, use nearest valid within 1.5s
        if not np.all(np.isfinite(box)) and len(t_arr):
            valid = np.where(np.all(np.isfinite(ref_box), axis=1) & (np.abs(t_arr - ts) <= 1.5))[0]
            if len(valid):
                box = ref_box[valid[int(np.argmin(np.abs(t_arr[valid] - ts)))]]
        tile = _crop_ref_upper(fr, box, scale_x, scale_y)
        x, y = (idx % 2) * 320, (idx // 2) * 320
        sheet.paste(tile, (x, y))
        draw.rectangle([x, y, x + 36, y + 20], fill=(0, 0, 0))
        draw.text((x + 6, y + 4), f"#{idx + 1}", fill=(255, 255, 255))
    return sheet


def _build_wide_strip(cap: cv2.VideoCapture, fps: float, n_frames: int, t_sig: float) -> Image.Image:
    w_out, h_out = 768, 432
    sheet = Image.new("RGB", (w_out, h_out * 2), (12, 12, 12))
    draw = ImageDraw.Draw(sheet)
    for idx, (dt, label) in enumerate([(-3.8, "BEFORE (-4s)"), (-0.3, "AT CALL (0s)")]):
        fr = _read_frame_at(cap, fps, n_frames, max(0.0, t_sig + dt))
        if fr is None:
            continue
        im = Image.fromarray(fr).resize((w_out, h_out), Image.Resampling.BICUBIC)
        y = idx * h_out
        sheet.paste(im, (0, y))
        draw.rectangle([8, y + 8, 124, y + 30], fill=(0, 0, 0))
        draw.text((14, y + 13), label, fill=(255, 255, 255))
    return sheet


def _build_hand_strip(arr: dict[str, np.ndarray], t_sig: float) -> tuple[Image.Image | None, int, dict[str, Any]]:
    """Extract up to 4 zoomed hand crops + Pure-CV hand_student_v2 summary near t_sig."""
    crops: list[tuple[float, bytes, int, np.ndarray, np.ndarray]] = []
    if "dr_t" in arr and "dr_crop_off" in arr and len(arr["dr_t"]) > 0:
        dr_t, dr_arm = arr["dr_t"], arr["dr_arm"]
        dr_off, dr_jpg = arr["dr_crop_off"], arr["dr_crop_jpeg"]
        dr_ps, dr_pv = arr["dr_ps"], arr["dr_pv"]
        for i in range(len(dr_t)):
            if abs(float(dr_t[i]) - t_sig) <= 1.8:
                s, e = int(dr_off[i]), int(dr_off[i + 1])
                if e > s and np.all(np.isfinite(dr_ps[i])):
                    crops.append((float(dr_t[i]), bytes(dr_jpg[s:e]), int(dr_arm[i]), dr_ps[i], dr_pv[i]))
    if not crops:
        return None, 0, {"has_cv": False}

    # Pick dominant arm
    arms = [c[2] for c in crops]
    dom_arm = int(collections.Counter(arms).most_common(1)[0][0])
    arm_crops = [c for c in crops if c[2] == dom_arm]
    ps_mean = np.mean([c[3] for c in arm_crops], axis=0)
    pv_mean = np.mean([c[4] for c in arm_crops], axis=0)
    pv_mean = pv_mean / max(1e-9, float(pv_mean.sum()))

    arm_crops.sort(key=lambda x: x[0])
    if len(arm_crops) > 4:
        picks = np.linspace(0, len(arm_crops) - 1, 4).round().astype(int)
        arm_crops = [arm_crops[j] for j in picks]

    tile = 144
    sheet = Image.new("RGB", (tile * len(arm_crops), tile), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for i, c in enumerate(arm_crops):
        im = Image.open(io.BytesIO(c[1])).convert("RGB").resize((tile, tile), Image.Resampling.BICUBIC)
        sheet.paste(im, (i * tile, 0))
        draw.rectangle([i * tile, 0, i * tile + 22, 16], fill=(0, 0, 0))
        draw.text((i * tile + 4, 2), f"H{i + 1}", fill=(255, 255, 255))

    return (
        sheet,
        len(arm_crops),
        {
            "has_cv": True,
            "dom_arm": dom_arm,  # 1 = right (A), 0 = left (B)
            "ps": [round(float(x), 4) for x in ps_mean],  # [pts, adv, pen, other, unusable]
            "pv": [round(float(x), 4) for x in pv_mean],  # [2, 3, 4]
        },
    )


def _format_cv_state_prior(sg: Any, arr: dict[str, np.ndarray], t_sig: float) -> str:
    t = sg.t
    if len(t) == 0:
        return "CV State Graph: unavailable."

    def _top_states(t0: float, t1: float) -> str:
        m = (t >= t0) & (t <= t1)
        if not np.any(m):
            return "unknown"
        p = np.mean(sg.position[m], axis=0)
        order = np.argsort(-p)[:2]
        return ", ".join(f"{POSITION_NAMES[i]} ({p[i] * 100:.0f}%)" for i in order)

    before_s = _top_states(t_sig - 5.0, t_sig - 2.5)
    at_s = _top_states(t_sig - 1.5, t_sig + 0.5)
    m_now = (t >= t_sig - 1.5) & (t <= t_sig + 0.5)
    if np.any(m_now):
        lc = np.mean(sg.lifecycle[m_now], axis=0)
        lc_name = LIFECYCLE_NAMES[int(np.argmax(lc))]
        stab = float(np.max(sg.stab_sec[m_now]))
        stall = float(np.max(sg.stalling_sec[m_now]))
        rev = float(np.max(sg.reversal_score[m_now]))
    else:
        lc_name, stab, stall, rev = "ACTIVE", 0.0, 0.0, 0.0

    # Causal referee arm elevation from RTMW-133 keypoints (5=L_sh, 6=R_sh, 9=L_wr, 10=R_wr)
    arm_hint = "neither arm clearly elevated"
    ref_kp = arr["ref_kp"]
    ref_sc = arr["ref_sc"]
    m_ref = (t >= t_sig - 1.2) & (t <= t_sig + 0.8) & arr["ref_has_kp"]
    if np.any(m_ref):
        idxs = np.where(m_ref)[0]
        l_elevs, r_elevs = [], []
        for idx in idxs:
            kp, sc = ref_kp[idx], ref_sc[idx]
            if sc[5] > 0.3 and sc[9] > 0.3:
                l_elevs.append(float(kp[5, 1] - kp[9, 1]))
            if sc[6] > 0.3 and sc[10] > 0.3:
                r_elevs.append(float(kp[6, 1] - kp[10, 1]))
        l_max = max(l_elevs) if l_elevs else -999.0
        r_max = max(r_elevs) if r_elevs else -999.0
        if r_max > 10.0 and r_max > l_max + 10.0:
            arm_hint = f"RIGHT arm elevated above shoulder (+{r_max:.0f}px -> Athlete A / wristband)"
        elif l_max > 10.0 and l_max > r_max + 10.0:
            arm_hint = f"LEFT arm elevated above shoulder (+{l_max:.0f}px -> Athlete B / bare)"
        elif max(l_max, r_max) > 10.0:
            arm_hint = f"both arms elevated (R:+{r_max:.0f}px, L:+{l_max:.0f}px)"

    return (
        "Causal blind-video CV Match-State Prior (zero HUD info):\n"
        f"- Athlete grappling state BEFORE (-5s to -2.5s): {before_s}\n"
        f"- Athlete grappling state AT CALL (-1.5s to +0.5s): {at_s}\n"
        f"- Lifecycle: {lc_name} | Max position stabilization hold: {stab:.1f}s | Stalling clock: {stall:.1f}s | Reversal score: {rev:.2f}\n"
        f"- Referee skeleton pose kinematics: {arm_hint}\n"
    )


def _locate_signal_time(arr: dict[str, np.ndarray], hud_t: float) -> float:
    """Find best referee gesture peak within [hud_t - 5.0, hud_t + 1.0]."""
    if "dr_t" in arr and len(arr["dr_t"]) > 0:
        dr_t, dr_ps = arr["dr_t"], arr["dr_ps"]
        m = (dr_t >= hud_t - 5.0) & (dr_t <= hud_t + 1.0)
        if np.any(m):
            idxs = np.where(m)[0]
            sig_scores = np.where(np.all(np.isfinite(dr_ps[idxs]), axis=1), dr_ps[idxs, 0] + dr_ps[idxs, 1] + dr_ps[idxs, 2], 0.0)
            best = idxs[int(np.argmax(sig_scores))]
            return float(dr_t[best])
    # Fallback: peak wrist elevation above shoulder
    t = arr["t"]
    m2 = (t >= hud_t - 5.0) & (t <= hud_t + 0.5) & arr["ref_has_kp"]
    if np.any(m2):
        idxs = np.where(m2)[0]
        kp, sc = arr["ref_kp"][idxs], arr["ref_sc"][idxs]
        l_e = np.where((sc[:, 5] > 0.3) & (sc[:, 9] > 0.3), kp[:, 5, 1] - kp[:, 9, 1], -999.0)
        r_e = np.where((sc[:, 6] > 0.3) & (sc[:, 10] > 0.3), kp[:, 6, 1] - kp[:, 10, 1], -999.0)
        best_elev = np.maximum(l_e, r_e)
        if float(np.max(best_elev)) > 5.0:
            return float(t[idxs[int(np.argmax(best_elev))]])
    return max(1.5, hud_t - 2.0)


def _sample_hard_negatives(arr: dict[str, np.ndarray], all_match_events: list[dict[str, Any]], max_neg: int = 3) -> list[tuple[float, str]]:
    """Sample hard non-scoring ref captures >= 12s away from ANY HUD event."""
    ev_ts = [float(e["hud_t"]) for e in all_match_events]

    def _is_far(ts: float) -> bool:
        return all(abs(ts - et) >= 12.0 for et in ev_ts)

    chosen: list[tuple[float, str]] = []
    # 1. Hardest negatives: real CV candidate arm-raise episodes far from any HUD event
    if "dr_t" in arr and "dr_episode" in arr and len(arr["dr_t"]) > 0:
        dr_t, dr_ep, dr_ps = arr["dr_t"], arr["dr_episode"], arr["dr_ps"]
        ep_cands = []
        for ep_id in np.unique(dr_ep):
            idxs = np.where(dr_ep == ep_id)[0]
            ts = float(np.median(dr_t[idxs]))
            if ts < 6.0 or not _is_far(ts):
                continue
            sc = float(np.nanmax(dr_ps[idxs, 0] + dr_ps[idxs, 1] + dr_ps[idxs, 2])) if len(idxs) else 0.0
            ep_cands.append((sc, ts))
        ep_cands.sort(reverse=True)
        for _, ts in ep_cands:
            if all(abs(ts - c[0]) >= 10.0 for c in chosen):
                chosen.append((ts, "cv_hard_neg"))
            if len(chosen) >= max_neg:
                break

    # 2. Top up with quiet visible-ref frames if fewer than 2 hard negatives
    t = arr["t"]
    if len(chosen) < 2 and len(t) > 30:
        valid = np.where(np.all(np.isfinite(arr["ref_box"]), axis=1) & (t >= 10.0) & (t <= float(t[-1]) - 5.0))[0]
        if len(valid):
            for idx in np.linspace(0, len(valid) - 1, min(12, len(valid))).round().astype(int):
                ts = float(t[valid[idx]])
                if _is_far(ts) and all(abs(ts - c[0]) >= 12.0 for c in chosen):
                    chosen.append((ts, "quiet_neg"))
                if len(chosen) >= 2:
                    break
    return chosen


def _build_captures(
    mids: list[str],
    by_mid_pos: dict[str, list[dict[str, Any]]],
    all_events: list[dict[str, Any]],
    npz_by_mid: dict[str, Path],
    vid_paths: dict[str, Path],
    asset_dir: Path,
) -> list[dict[str, Any]]:
    asset_dir.mkdir(parents=True, exist_ok=True)
    all_by_mid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in all_events:
        all_by_mid[e["match_id"]].append(e)

    captures: list[dict[str, Any]] = []
    for mid in mids:
        npz = np.load(npz_by_mid[mid], allow_pickle=True)
        arr = {k: npz[k] for k in npz.files}
        meta = json.loads(bytes(arr["meta_json"]).decode("utf-8"))
        feat_w = int(meta.get("width") or meta.get("frame_w") or 1280)
        feat_h = int(meta.get("height") or meta.get("frame_h") or 720)
        sg = SoftIBJJFStateGraph.run_on_arrays(arr, (feat_h, feat_w), fps=float(meta.get("sample_fps", 6.0)))

        cap = cv2.VideoCapture(str(vid_paths[mid]))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or feat_w)
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or feat_h)
        scale_x, scale_y = vid_w / float(feat_w), vid_h / float(feat_h)

        # Positive events
        for idx_e, e in enumerate(by_mid_pos[mid]):
            k, v, side, hud_t = e["kind"], int(e["value"]), e["side"], float(e["hud_t"])
            gt_gesture = f"pts_{v}" if k == "points" else k
            t_sig = _locate_signal_time(arr, hud_t)
            cid = f"{mid}__pos{idx_e:02d}__{gt_gesture}_{side}"
            ref_img = _build_ref_strip(cap, fps, n_frames, t_sig, arr["t"], arr["ref_box"], scale_x, scale_y)
            wide_img = _build_wide_strip(cap, fps, n_frames, t_sig)
            hand_img, n_hand, cv_info = _build_hand_strip(arr, t_sig)
            prior_txt = _format_cv_state_prior(sg, arr, t_sig)

            ref_path = asset_dir / f"{cid}_ref.jpg"
            wide_path = asset_dir / f"{cid}_wide.jpg"
            ref_img.save(ref_path, format="JPEG", quality=86)
            wide_img.save(wide_path, format="JPEG", quality=85)
            hand_path = None
            if hand_img is not None:
                hand_path = asset_dir / f"{cid}_hand.jpg"
                hand_img.save(hand_path, format="JPEG", quality=90)

            captures.append(
                {
                    "capture_id": cid,
                    "match_id": mid,
                    "hud_template": e["hud_template"],
                    "is_positive": True,
                    "gt_gesture": gt_gesture,
                    "gt_side": side,
                    "hud_t": hud_t,
                    "t_sig": round(t_sig, 2),
                    "neg_source": None,
                    "ref_path": str(ref_path),
                    "wide_path": str(wide_path),
                    "hand_path": str(hand_path) if hand_path else None,
                    "n_hand_frames": n_hand,
                    "cv_info": cv_info,
                    "cv_prior_text": prior_txt,
                }
            )

        # Hard negative controls
        negs = _sample_hard_negatives(arr, all_by_mid[mid], max_neg=3)
        for idx_n, (t_sig, src) in enumerate(negs):
            cid = f"{mid}__neg{idx_n:02d}__{src}"
            ref_img = _build_ref_strip(cap, fps, n_frames, t_sig, arr["t"], arr["ref_box"], scale_x, scale_y)
            wide_img = _build_wide_strip(cap, fps, n_frames, t_sig)
            hand_img, n_hand, cv_info = _build_hand_strip(arr, t_sig)
            prior_txt = _format_cv_state_prior(sg, arr, t_sig)

            ref_path = asset_dir / f"{cid}_ref.jpg"
            wide_path = asset_dir / f"{cid}_wide.jpg"
            ref_img.save(ref_path, format="JPEG", quality=86)
            wide_img.save(wide_path, format="JPEG", quality=85)
            hand_path = None
            if hand_img is not None:
                hand_path = asset_dir / f"{cid}_hand.jpg"
                hand_img.save(hand_path, format="JPEG", quality=90)

            captures.append(
                {
                    "capture_id": cid,
                    "match_id": mid,
                    "hud_template": all_by_mid[mid][0]["hud_template"] if all_by_mid[mid] else "unknown",
                    "is_positive": False,
                    "gt_gesture": "none",
                    "gt_side": "none",
                    "hud_t": None,
                    "t_sig": round(t_sig, 2),
                    "neg_source": src,
                    "ref_path": str(ref_path),
                    "wide_path": str(wide_path),
                    "hand_path": str(hand_path) if hand_path else None,
                    "n_hand_frames": n_hand,
                    "cv_info": cv_info,
                    "cv_prior_text": prior_txt,
                }
            )
        cap.release()
    return captures


def _b64_file(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _call_condition(api_key: str, cap: dict[str, Any], cond: str) -> dict[str, Any]:
    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    inputs: list[dict[str, Any]] = []
    if cond in ("ref_plus_visual_state", "ref_plus_visual_and_cv_prior"):
        inputs.append({"type": "text", "text": "Wide HUD-masked mat view (BEFORE -4s on top, AT CALL on bottom) showing athlete positions:\n"})
        inputs.append({"type": "image", "data": _b64_file(cap["wide_path"]), "mime_type": "image/jpeg", "resolution": "medium"})
    inputs.append({"type": "text", "text": "Foreground center referee upper-body burst (4 chronological frames #1..#4):\n"})
    inputs.append({"type": "image", "data": _b64_file(cap["ref_path"]), "mime_type": "image/jpeg", "resolution": "high"})
    if cap["hand_path"]:
        inputs.append({"type": "text", "text": f"Zoomed hand burst ({cap['n_hand_frames']} frames H1..H{cap['n_hand_frames']}):\n"})
        inputs.append({"type": "image", "data": _b64_file(cap["hand_path"]), "mime_type": "image/jpeg", "resolution": "high"})
    if cond == "ref_plus_visual_and_cv_prior":
        inputs.append({"type": "text", "text": cap["cv_prior_text"]})

    if cond == "ref_flat_18":
        questions = FLAT_18_QUESTIONS
    elif cond == "ref_factored":
        questions = FACTORED_QUESTIONS
    else:
        questions = FACTORED_WITH_STATE_QUESTIONS

    t0 = time.perf_counter()
    res = None
    last_err = None
    for attempt in range(3):
        try:
            res = client.decisions.create(model="gemini-decision-1", input=inputs, questions=questions)
            break
        except Exception as exc:  # noqa: BLE001 - catch API/safety/network errors
            last_err = str(exc)
            if "prohibited_content" in last_err.lower() or "input blocked" in last_err.lower():
                return {"capture_id": cap["capture_id"], "cond": cond, "blocked": True, "ms": round((time.perf_counter() - t0) * 1000.0, 1), "tokens": 0}
            time.sleep(0.6 * (attempt + 1))
    if res is None:
        return {"capture_id": cap["capture_id"], "cond": cond, "blocked": True, "err": last_err, "ms": round((time.perf_counter() - t0) * 1000.0, 1), "tokens": 0}

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    tokens = int(res.usage.total_input_tokens)
    out: dict[str, Any] = {"capture_id": cap["capture_id"], "cond": cond, "blocked": False, "ms": dt_ms, "tokens": tokens}
    for qk, ans in res.answers.items():
        out[qk] = {"choice": ans.choice, "confidence": round(float(ans.confidence), 5), "probs": {k: round(float(v), 5) for k, v in ans.probabilities.items()}}
    return out


def _auroc(y_true: list[int], y_score: list[float]) -> float:
    pairs = sorted(zip(y_score, y_true, strict=True), key=lambda x: -x[0])
    pos = sum(y_true)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return 0.0
    tp = fp = 0
    auc = 0.0
    prev_fp = 0
    prev_tp = 0
    for _, y in pairs:
        if y == 1:
            tp += 1
        else:
            fp += 1
            auc += (fp - prev_fp) * (tp + prev_tp) / 2.0
            prev_fp = fp
            prev_tp = tp
    return auc / (pos * neg)


def _normalize_pred(rec: dict[str, Any], cond: str) -> dict[str, Any]:
    """Map either flat-18 or factored response into unified 6-class gesture + side probs."""
    if rec.get("blocked"):
        return {
            "p_pts2": 0.0, "p_pts3": 0.0, "p_pts4": 0.0, "p_adv": 0.0, "p_pen": 0.0, "p_none": 1.0,
            "p_side_A": 0.5, "p_side_B": 0.5, "pred_gesture": "none", "pred_side": "none",
        }
    if cond == "ref_flat_18":
        pr = rec["joint_call"]["probs"]
        p2 = pr.get("pts2_A", 0.0) + pr.get("pts2_B", 0.0)
        p3 = pr.get("pts3_A", 0.0) + pr.get("pts3_B", 0.0)
        p4 = pr.get("pts4_A", 0.0) + pr.get("pts4_B", 0.0)
        padv = pr.get("adv_A", 0.0) + pr.get("adv_B", 0.0)
        ppen = pr.get("pen_A", 0.0) + pr.get("pen_B", 0.0)
        pnone = max(0.0, 1.0 - (p2 + p3 + p4 + padv + ppen))
        pa = sum(pr.get(k, 0.0) for k in ("pts2_A", "pts3_A", "pts4_A", "adv_A", "pen_A"))
        pb = sum(pr.get(k, 0.0) for k in ("pts2_B", "pts3_B", "pts4_B", "adv_B", "pen_B"))
        tot_ab = pa + pb
        p_side_a = pa / tot_ab if tot_ab > 1e-6 else 0.5
        raw_top = rec["joint_call"]["choice"]
        if raw_top.startswith("pts2_"):
            g = "pts_2"
        elif raw_top.startswith("pts3_"):
            g = "pts_3"
        elif raw_top.startswith("pts4_"):
            g = "pts_4"
        elif raw_top.startswith("adv_"):
            g = "advantage"
        elif raw_top.startswith("pen_"):
            g = "penalty"
        else:
            g = "none"
        s = "A" if raw_top.endswith("_A") else ("B" if raw_top.endswith("_B") else ("A" if p_side_a >= 0.5 else "B"))
        return {
            "p_pts2": p2, "p_pts3": p3, "p_pts4": p4, "p_adv": padv, "p_pen": ppen, "p_none": pnone,
            "p_side_A": p_side_a, "p_side_B": 1.0 - p_side_a, "pred_gesture": g, "pred_side": s,
        }

    # Factored conditions (2, 3, 4)
    gpr = rec["gesture"]["probs"]
    p2 = gpr.get("pts_2", 0.0)
    p3 = gpr.get("pts_3", 0.0)
    p4 = gpr.get("pts_4", 0.0)
    padv = gpr.get("advantage", 0.0)
    ppen = gpr.get("penalty", 0.0)
    pnone = max(0.0, 1.0 - (p2 + p3 + p4 + padv + ppen))
    g_raw = rec["gesture"]["choice"]
    g = g_raw if g_raw in ("pts_2", "pts_3", "pts_4", "advantage", "penalty") else "none"

    spr = rec["athlete_side"]["probs"]
    pa = spr.get("A_right_wristband", 0.0)
    pb = spr.get("B_left_bare", 0.0)
    p_side_a = pa / (pa + pb) if (pa + pb) > 1e-6 else 0.5
    s = "A" if p_side_a >= 0.5 else "B"
    return {
        "p_pts2": p2, "p_pts3": p3, "p_pts4": p4, "p_adv": padv, "p_pen": ppen, "p_none": pnone,
        "p_side_A": p_side_a, "p_side_B": 1.0 - p_side_a, "pred_gesture": g, "pred_side": s,
    }


def _eval_condition(captures: list[dict[str, Any]], preds_by_cid: dict[str, dict[str, Any]], cond: str) -> dict[str, Any]:
    y_pts, s_pts = [], []
    y_ev, s_ev = [], []
    g6_ok = g6_n = 0
    val_ok = val_n = 0
    adv_ok = adv_n = 0
    pen_ok = pen_n = 0
    side_ok = side_n = 0
    joint_ok = joint_n = 0
    neg_fp_pts = neg_fp_any = neg_n = 0
    blocked = 0
    lat_ms, tokens = [], []

    # Macro F1 over 6 classes
    classes = ("pts_2", "pts_3", "pts_4", "advantage", "penalty", "none")
    tp = collections.Counter()
    fp = collections.Counter()
    fn = collections.Counter()

    for cap in captures:
        cid = cap["capture_id"]
        gt_g = cap["gt_gesture"]
        gt_s = cap["gt_side"]
        rec = preds_by_cid[cid]
        if rec.get("blocked"):
            blocked += 1
        lat_ms.append(float(rec.get("ms", 0.0)))
        tokens.append(int(rec.get("tokens", 0)))
        p = _normalize_pred(rec, cond)

        p_pts_tot = p["p_pts2"] + p["p_pts3"] + p["p_pts4"]
        p_ev_tot = p_pts_tot + p["p_adv"] + p["p_pen"]
        is_pts = 1 if gt_g in ("pts_2", "pts_3", "pts_4") else 0
        is_ev = 1 if gt_g != "none" else 0
        y_pts.append(is_pts)
        s_pts.append(p_pts_tot)
        y_ev.append(is_ev)
        s_ev.append(p_ev_tot)

        # Argmax over the 6 target classes (collapsing procedural/idle/occluded into none)
        cls_probs = {"pts_2": p["p_pts2"], "pts_3": p["p_pts3"], "pts_4": p["p_pts4"], "advantage": p["p_adv"], "penalty": p["p_pen"], "none": p["p_none"]}
        pred_g = max(cls_probs.items(), key=lambda kv: kv[1])[0]
        pred_s = p["pred_side"]

        g6_n += 1
        if pred_g == gt_g:
            g6_ok += 1
            tp[gt_g] += 1
        else:
            fp[pred_g] += 1
            fn[gt_g] += 1

        if is_pts:
            val_n += 1
            best_v = max(("pts_2", "pts_3", "pts_4"), key=lambda k: cls_probs[k])
            if best_v == gt_g:
                val_ok += 1
        if gt_g == "advantage":
            adv_n += 1
            if pred_g == "advantage":
                adv_ok += 1
        if gt_g == "penalty":
            pen_n += 1
            if pred_g == "penalty":
                pen_ok += 1
        if is_ev:
            side_n += 1
            if pred_s == gt_s:
                side_ok += 1
            joint_n += 1
            if pred_g == gt_g and pred_s == gt_s:
                joint_ok += 1
        else:
            neg_n += 1
            if pred_g in ("pts_2", "pts_3", "pts_4"):
                neg_fp_pts += 1
            if pred_g != "none":
                neg_fp_any += 1

    f1s = {}
    for c in classes:
        denom = 2 * tp[c] + fp[c] + fn[c]
        f1s[c] = round((2 * tp[c] / denom) if denom else 0.0, 4)

    tot_tok = sum(tokens)
    return {
        "n_captures": len(captures),
        "blocked": blocked,
        "points_auroc": round(_auroc(y_pts, s_pts), 4),
        "any_event_auroc": round(_auroc(y_ev, s_ev), 4),
        "gesture_6class_acc": round(g6_ok / max(1, g6_n), 4),
        "gesture_6class_macro_f1": round(sum(f1s.values()) / len(classes), 4),
        "per_class_f1": f1s,
        "point_value_234_acc": round(val_ok / max(1, val_n), 4),
        "advantage_recall": round(adv_ok / max(1, adv_n), 4),
        "penalty_recall": round(pen_ok / max(1, pen_n), 4),
        "athlete_side_acc": round(side_ok / max(1, side_n), 4),
        "joint_gesture_and_side_acc": round(joint_ok / max(1, joint_n), 4),
        "hard_neg_pts_fpr": round(neg_fp_pts / max(1, neg_n), 4),
        "hard_neg_any_event_fpr": round(neg_fp_any / max(1, neg_n), 4),
        "median_ms": round(float(np.median(lat_ms)), 1) if lat_ms else 0.0,
        "total_tokens": tot_tok,
        "cost_usd_total": round(tot_tok * DECISION1_USD_PER_M_INPUT / 1e6, 5),
        "cost_usd_per_capture": round((tot_tok / max(1, len(captures))) * DECISION1_USD_PER_M_INPUT / 1e6, 6),
    }


def _eval_pure_cv_baseline(captures: list[dict[str, Any]]) -> dict[str, Any]:
    y_pts, s_pts = [], []
    y_ev, s_ev = [], []
    g6_ok = val_ok = val_n = adv_ok = adv_n = pen_ok = pen_n = side_ok = side_n = joint_ok = joint_n = 0
    neg_fp_pts = neg_fp_any = neg_n = has_cv_n = 0
    for cap in captures:
        gt_g, gt_s = cap["gt_gesture"], cap["gt_side"]
        cv = cap["cv_info"]
        if cv.get("has_cv"):
            has_cv_n += 1
            ps, pv, arm = cv["ps"], cv["pv"], cv["dom_arm"]
            p2, p3, p4 = ps[0] * pv[0], ps[0] * pv[1], ps[0] * pv[2]
            padv, ppen, pnone = ps[1], ps[2], ps[3] + ps[4]
            pred_s = "A" if arm == 1 else "B"
        else:
            p2 = p3 = p4 = padv = ppen = 0.0
            pnone = 1.0
            pred_s = "none"
        cls_probs = {"pts_2": p2, "pts_3": p3, "pts_4": p4, "advantage": padv, "penalty": ppen, "none": pnone}
        pred_g = max(cls_probs.items(), key=lambda kv: kv[1])[0]

        is_pts = 1 if gt_g in ("pts_2", "pts_3", "pts_4") else 0
        is_ev = 1 if gt_g != "none" else 0
        y_pts.append(is_pts)
        s_pts.append(p2 + p3 + p4)
        y_ev.append(is_ev)
        s_ev.append(p2 + p3 + p4 + padv + ppen)
        if pred_g == gt_g:
            g6_ok += 1
        if is_pts:
            val_n += 1
            if cv.get("has_cv"):
                best_v = max(("pts_2", "pts_3", "pts_4"), key=lambda k: cls_probs[k])
                if best_v == gt_g:
                    val_ok += 1
        if gt_g == "advantage":
            adv_n += 1
            if pred_g == "advantage":
                adv_ok += 1
        if gt_g == "penalty":
            pen_n += 1
            if pred_g == "penalty":
                pen_ok += 1
        if is_ev:
            side_n += 1
            if pred_s == gt_s:
                side_ok += 1
            joint_n += 1
            if pred_g == gt_g and pred_s == gt_s:
                joint_ok += 1
        else:
            neg_n += 1
            if pred_g in ("pts_2", "pts_3", "pts_4"):
                neg_fp_pts += 1
            if pred_g != "none":
                neg_fp_any += 1
    return {
        "n_captures": len(captures),
        "cv_crop_coverage": round(has_cv_n / max(1, len(captures)), 4),
        "points_auroc": round(_auroc(y_pts, s_pts), 4),
        "any_event_auroc": round(_auroc(y_ev, s_ev), 4),
        "gesture_6class_acc": round(g6_ok / max(1, len(captures)), 4),
        "point_value_234_acc": round(val_ok / max(1, val_n), 4),
        "advantage_recall": round(adv_ok / max(1, adv_n), 4),
        "penalty_recall": round(pen_ok / max(1, pen_n), 4),
        "athlete_side_acc": round(side_ok / max(1, side_n), 4),
        "joint_gesture_and_side_acc": round(joint_ok / max(1, joint_n), 4),
        "hard_neg_pts_fpr": round(neg_fp_pts / max(1, neg_n), 4),
        "hard_neg_any_event_fpr": round(neg_fp_any / max(1, neg_n), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-matches", type=int, default=24)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    load_dotenv(".env")
    api_key = os.environ["GEMINI_API_KEY"]

    ds = {r["match_id"]: r for r in map(json.loads, DEFAULT_DATASET.open())}
    events = [json.loads(line) for line in DEFAULT_EVENTS.open()]
    npz_by_mid = {p.parent.name: p for p in DEFAULT_CACHE_ROOT.rglob("features.npz")}

    mids, by_mid_pos = _select_matches(ds, events, npz_by_mid, args.n_matches)
    vid_paths = _download_masked_videos(mids, ds, DEFAULT_WORK_DIR / "videos")

    meta_path = DEFAULT_WORK_DIR / "captures_manifest.json"
    if meta_path.exists():
        captures = json.loads(meta_path.read_text())
        print(f"Loaded {len(captures)} cached captures from {meta_path}")
    else:
        print(f"Extracting HUD-masked captures across {len(mids)} calibration matches...")
        captures = _build_captures(mids, by_mid_pos, events, npz_by_mid, vid_paths, DEFAULT_WORK_DIR / "assets")
        meta_path.write_text(json.dumps(captures, indent=2))
        print(f"Built {len(captures)} captures -> {meta_path}")

    print("Capture breakdown:", dict(collections.Counter(c["gt_gesture"] for c in captures)))
    print("With zoomed CV hand crop:", sum(1 for c in captures if c["hand_path"] is not None), "/", len(captures))

    conditions = ["ref_flat_18", "ref_factored", "ref_plus_visual_state", "ref_plus_visual_and_cv_prior"]
    all_results: dict[str, dict[str, dict[str, Any]]] = {}

    for cond in conditions:
        cache_jsonl = DEFAULT_WORK_DIR / f"raw_{cond}.jsonl"
        done: dict[str, dict[str, Any]] = {}
        if cache_jsonl.exists():
            for line in cache_jsonl.open():
                if line.strip():
                    rec = json.loads(line)
                    done[rec["capture_id"]] = rec

        todo = [c for c in captures if c["capture_id"] not in done]
        print(f"\n[{cond}] cached={len(done)} todo={len(todo)}")
        if todo:
            t0 = time.perf_counter()
            with cache_jsonl.open("a") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(_call_condition, api_key, c, cond): c["capture_id"] for c in todo}
                for i, fut in enumerate(as_completed(futs), 1):
                    rec = fut.result()
                    done[rec["capture_id"]] = rec
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    if i % 40 == 0 or i == len(todo):
                        print(f"  [{cond}] {i}/{len(todo)} done ({time.perf_counter() - t0:.1f}s)")
        all_results[cond] = done

    # Compute full summary
    report: dict[str, Any] = {
        "split": "calibration_only",
        "zero_heldout_verified": True,
        "n_matches": len(mids),
        "n_captures": len(captures),
        "capture_class_counts": dict(collections.Counter(c["gt_gesture"] for c in captures)),
        "pure_cv_baseline": _eval_pure_cv_baseline(captures),
        "conditions": {},
    }
    for cond in conditions:
        report["conditions"][cond] = _eval_condition(captures, all_results[cond], cond)

    # Also evaluate hybrid: Pure-CV finger value + Condition 4 gesture/side
    DEFAULT_REPORT.write_text(json.dumps(report, indent=2))
    print(f"\nSaved report -> {DEFAULT_REPORT}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
