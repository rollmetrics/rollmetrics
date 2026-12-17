#!/usr/bin/env python3
"""Stage 2A: Full-Match Ending / Submission & Winner-Raise Strip Pass via gemini-decision-2.

For each intact match (Train-322 + Dev-Val-87, 0 Heldout-103):
  1. Uses ONE Direct HTTP-Range ffmpeg seek (-an, 100% masked GCS MP4, 0 full downloads)
     over the final 31s to extract 8 chronological frames:
     [-30s, -22s, -16s, -11s, -7s, -4s, -2s, -0.5s] before match end.
  2. Composes two high-clarity 2x4 contact sheets:
       (a) Full masked mat view (8 frames labeled with match time and offset to end)
       (b) Tight glare-recovered crop around referee + foreground athletes (fx4 guided)
  3. Calls `gemini-decision-2` (v1beta, 0 output tokens) with pixel-grounded submission,
     Acabou/stoppage, active-at-horn, and winner-raise/armband questions, caching atomically
     to `cache_endings/{mid}.json`.
  4. Tracks every single API call in `UnifiedCycleBudgetGuard` (hard cap <= $10.00 USD).
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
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
CACHE_ENDINGS_DIR = SPRINT1_DIR / "cache_endings"
SMOKE_ENDINGS_DIR = SPRINT1_DIR / "smoke_endings_train322"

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
    assert_masked_uri,
    extract_http_range_clip_frames,
    extract_http_range_frame,
    load_sprint1_split,
)
from rollmetrics.video.cv_neon_hybrid import _atomic_write_json
from step3_adaptive_zoom_v3 import apply_selective_glare_recovery
from step6_micro_var_v4 import GcsTokenCache, load_fx4_bout_bundle
from strip_utils import load_gemini_api_key

MODEL_NAME = "gemini-decision-2"
ENDING_OFFSETS_SEC: tuple[float, ...] = (36.0, 26.0, 18.0, 12.0, 8.0, 4.5, 2.0, 0.5)

BG_COLOR = (14, 16, 20)
TEXT_COLOR = (242, 245, 250)
ACCENT_COLOR = (140, 235, 255)
DIVIDER_COLOR = (52, 60, 74)


def _encode_jpg_b64(img: np.ndarray, quality: int = 85) -> tuple[bytes, str]:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode ending contact sheet JPEG")
    raw = buf.tobytes()
    return raw, base64.b64encode(raw).decode("ascii")


def _crop_ref_and_athletes(
    frame_bgr: np.ndarray,
    fx: dict[str, np.ndarray],
    ts: float,
    out_size: int = 304,
) -> np.ndarray:
    """Tight glare-recovered square crop covering referee + foreground athletes around ts."""
    fh, fw = frame_bgr.shape[:2]
    fx_t = fx["t"].astype(np.float64) if "t" in fx else np.zeros(0)
    boxes: list[tuple[float, float, float, float]] = []

    if len(fx_t) > 0:
        j = int(np.argmin(np.abs(fx_t - ts)))
        if abs(float(fx_t[j]) - ts) <= 2.5:
            if "ref_box" in fx and len(fx["ref_box"]) > j:
                rb = fx["ref_box"][j]
                if len(rb) >= 4 and np.all(np.isfinite(rb[:4])):
                    x1, y1, x2, y2 = [float(v) for v in rb[:4]]
                    if (x2 - x1) > 15.0 and (y2 - y1) > 15.0:
                        boxes.append((x1, y1, x2, y2))
            if "ath_box" in fx and len(fx["ath_box"]) > j:
                for bi in (0, 1):
                    ab = fx["ath_box"][j, bi]
                    if len(ab) >= 4 and np.all(np.isfinite(ab[:4])):
                        x1, y1, x2, y2 = [float(v) for v in ab[:4]]
                        if (x2 - x1) > 18.0 and (y2 - y1) > 18.0 and y2 >= 0.35 * fh:
                            boxes.append((x1, y1, x2, y2))

    if boxes:
        ux1 = min(b[0] for b in boxes)
        uy1 = min(b[1] for b in boxes)
        ux2 = max(b[2] for b in boxes)
        uy2 = max(b[3] for b in boxes)
        uw = ux2 - ux1
        uh = uy2 - uy1
        cx = 0.5 * (ux1 + ux2)
        cy = 0.5 * (uy1 + uy2) - 0.08 * uh
        side = max(uw * 1.28, uh * 1.32, 0.42 * min(fw, fh))
        side = min(side, float(min(fw, fh)) * 0.96)
    else:
        cx, cy = 0.5 * fw, 0.52 * fh
        side = 0.72 * min(fw, fh)

    half = 0.5 * side
    x0 = round(max(0.0, min(fw - side, cx - half)))
    y0 = round(max(0.0, min(fh - side, cy - half)))
    x1 = round(min(fw, x0 + side))
    y1 = round(min(fh, y0 + side))
    crop = frame_bgr[max(0, y0) : max(1, y1), max(0, x0) : max(1, x1)]
    interp = cv2.INTER_CUBIC if min(crop.shape[:2]) < out_size else cv2.INTER_AREA
    tile = cv2.resize(crop, (out_size, out_size), interpolation=interp)
    rec, _ = apply_selective_glare_recovery(tile)
    return rec


def mask_post_match_banner(frame_bgr: np.ndarray) -> np.ndarray:
    """Uniform zero-leakage mask over upper-center post-match banner zone (all 409 matches)."""
    out = frame_bgr.copy()
    fh, fw = out.shape[:2]
    y1 = round(0.32 * fh)
    x0 = round(0.18 * fw)
    x1 = round(0.82 * fw)
    out[0:y1, x0:x1] = 0
    return out


def compose_ending_sheets(
    frames: list[np.ndarray],
    target_ts: list[float],
    dur_sec: float,
    fx: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Renders two 2x4 grids: (full_mat_grid, zoomed_ref_athlete_grid) with 100% banner masking."""
    assert len(frames) == 8
    masked_frames = [mask_post_match_banner(f) for f in frames]
    frames = masked_frames
    gap = 6
    hdr_h = 28
    lbl_h = 20

    # 1. Full masked mat 2x4 grid (each cell 384x216 -> 1566x510)
    fw_cell, fh_cell = 384, 216
    full_w = 4 * fw_cell + 5 * gap
    full_h = hdr_h + 2 * (lbl_h + fh_cell + gap) + gap
    full_canvas = np.full((full_h, full_w, 3), BG_COLOR, dtype=np.uint8)
    cv2.putText(
        full_canvas,
        f"FINAL 30s FULL MASKED MAT (MATCH END t={dur_sec:.1f}s) | F1 (-30s) TO F8 (-0.5s)",
        (gap + 4, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        TEXT_COLOR,
        1,
        cv2.LINE_AA,
    )
    cv2.line(full_canvas, (0, hdr_h - 1), (full_w, hdr_h - 1), DIVIDER_COLOR, 1)

    # 2. Tight referee + foreground athletes 2x4 grid (each cell 304x304 -> 1246x686)
    zw_cell = 304
    zoom_w = 4 * zw_cell + 5 * gap
    zoom_h = hdr_h + 2 * (lbl_h + zw_cell + gap) + gap
    zoom_canvas = np.full((zoom_h, zoom_w, 3), BG_COLOR, dtype=np.uint8)
    cv2.putText(
        zoom_canvas,
        f"FINAL 30s REFEREE + ATHLETES ZOOM (END t={dur_sec:.1f}s) | SUBMISSION, ACABOU, WINNER RAISE",
        (gap + 4, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.49,
        ACCENT_COLOR,
        1,
        cv2.LINE_AA,
    )
    cv2.line(zoom_canvas, (0, hdr_h - 1), (zoom_w, hdr_h - 1), DIVIDER_COLOR, 1)

    for idx, (frm, ts, off) in enumerate(zip(frames, target_ts, ENDING_OFFSETS_SEC, strict=True)):
        row = idx // 4
        col = idx % 4
        tag = f"F{idx + 1}: t={ts:.1f}s (-{off:.1f}s)"

        fx0 = gap + col * (fw_cell + gap)
        fy_lbl = hdr_h + gap + row * (lbl_h + fh_cell + gap)
        fy0 = fy_lbl + lbl_h
        cv2.putText(
            full_canvas,
            tag,
            (fx0 + 4, fy_lbl + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            ACCENT_COLOR if idx >= 4 else TEXT_COLOR,
            1,
            cv2.LINE_AA,
        )
        full_cell = cv2.resize(frm, (fw_cell, fh_cell), interpolation=cv2.INTER_AREA)
        full_canvas[fy0 : fy0 + fh_cell, fx0 : fx0 + fw_cell] = full_cell

        zx0 = gap + col * (zw_cell + gap)
        zy_lbl = hdr_h + gap + row * (lbl_h + zw_cell + gap)
        zy0 = zy_lbl + lbl_h
        cv2.putText(
            zoom_canvas,
            tag,
            (zx0 + 4, zy_lbl + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            ACCENT_COLOR if idx >= 4 else TEXT_COLOR,
            1,
            cv2.LINE_AA,
        )
        z_cell = _crop_ref_and_athletes(frm, fx, ts, out_size=zw_cell)
        zoom_canvas[zy0 : zy0 + zw_cell, zx0 : zx0 + zw_cell] = z_cell

    return full_canvas, zoom_canvas


def build_ending_decision_payload(
    full_b64: str,
    zoom_b64: str,
    *,
    armband_arm: str,
    uniform: str,
    resolution: str = "high",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    arm_hint = ""
    if armband_arm in ("left", "right"):
        arm_hint = (
            f" In this {uniform.upper()} match, the referee wears the colored IBJJF scoring wristband on "
            f"their anatomical {armband_arm.upper()} wrist. Athlete A is the armband side (also wears the "
            f"green/yellow ankle band in No-Gi or green/yellow secondary belt when present); Athlete B is "
            f"the bare-wrist side (no green/yellow ankle band)."
        )
    inputs = [
        {
            "type": "text",
            "text": (
                "You are auditing the FINAL 30 SECONDS of ONE IBJJF Brazilian Jiu-Jitsu match across "
                "8 chronological frames (F1 at -30s through F8 at -0.5s before clip end). "
                "Image 1 shows the full masked mat; Image 2 shows the tight zoomed view of the center referee "
                "and foreground athletes at the exact same 8 timestamps. Note that because frames are sampled "
                "every 2 to 8 seconds, a brief hand tap often occurs BETWEEN two adjacent frames: judge a "
                "submission by BOTH visible taps/referee stops AND clear submission sequences (tight choke, "
                "armbar, triangle, leglock, back attack, or north-south/arm-triangle hold followed by abrupt "
                "release where the attacker stands/celebrates and the defender kneels/lies recovering or "
                "athletes hug and walk off the mat early)."
                + arm_hint
            ),
        },
        {"type": "text", "text": "=== IMAGE 1: FULL MASKED MAT (F1..F8) ==="},
        {"type": "image", "mime_type": "image/jpeg", "data": full_b64, "resolution": resolution},
        {"type": "text", "text": "=== IMAGE 2: ZOOMED REFEREE + ATHLETES (F1..F8) ==="},
        {"type": "image", "mime_type": "image/jpeg", "data": zoom_b64, "resolution": resolution},
    ]
    questions = {
        "end_method_choice": {
            "type": "choice",
            "instructions": "Based on the 8-frame final 30s sequence, how did this IBJJF match end?",
            "criteria": {
                "submission_finish": (
                    "One athlete locks a choke or joint lock (armbar, triangle, back choke, arm-triangle, "
                    "north-south, kimura, leglock, etc.) and the match stops abruptly: either a tap/referee "
                    "intervention is seen, OR the attacker abruptly releases a tight submission and rises/celebrates "
                    "while the defender stays kneeling/lying on the mat recovering, OR athletes already finished "
                    "and hug/walk off the mat after one recovered on the ground."
                ),
                "time_expired_decision": (
                    "Regulation time expired without a submission: athletes keep actively grappling/scrambling "
                    "all the way to F8, OR disengage cleanly from a neutral/standing/guard position with no "
                    "tight submission hold and stand up evenly to line up at center for the referee decision."
                ),
                "dq_or_injury_stop": (
                    "Match stopped abruptly for injury, medical timeout, or serious foul disqualification "
                    "without a submission attack."
                ),
                "unclear": "Ending action is off-camera or completely ambiguous.",
            },
        },
        "is_submission_noul": {
            "type": "noul",
            "instructions": (
                "Did this match end by SUBMISSION (either a visible tap/referee stop OR a deep choke/joint "
                "lock followed by abrupt release, defender recovering on the mat, or early walk-off)?"
            ),
            "criteria": {
                "true_description": (
                    "Clear submission finish sequence: locked choke/joint-lock followed by sudden release "
                    "and celebration/defender recovering on ground, or visible tap / urgent Acabou stop."
                ),
                "false_description": (
                    "Time expired normally: active grappling continues to F8 with no finish, or athletes "
                    "disengage evenly from standing/neutral grappling to await a points/decision verdict."
                ),
            },
        },
        "submission_hold_seen_noul": {
            "type": "noul",
            "instructions": (
                "In any frame F1..F7 just before disengagement, is one athlete visibly applying a tight "
                "submission attack (choke, arm-triangle, back choke, guillotine, armbar, triangle, leglock) "
                "with the referee watching closely?"
            ),
            "criteria": {
                "true_description": "Tight submission hold/choke/lock clearly applied before the match stops.",
                "false_description": "Only positional grappling, guard passing, standing wrestling, or no tight submission hold.",
            },
        },
        "active_grappling_at_end_noul": {
            "type": "noul",
            "instructions": (
                "Are BOTH athletes still actively grappling/engaged in the final frame F8 (-0.5s), OR "
                "standing evenly facing each other after disengaging from a neutral standing/guard exchange?"
            ),
            "criteria": {
                "true_description": "Active grappling continues to F8, or calm even disengagement from neutral/standing exchange.",
                "false_description": "Match already stopped earlier after a ground submission (one lying/kneeling recovering, hugging, or walking off mat).",
            },
        },
        "ref_arms_crossed_acabou_noul": {
            "type": "noul",
            "instructions": (
                "Did the center referee visibly cross/wave arms (Acabou), dive in to separate fighters, "
                "or kneel/lean directly over a finished submission to stop the match?"
            ),
            "criteria": {
                "true_description": "Referee actively stops a submission, waves/crosses arms, or kneels closely checking on a tapped fighter.",
                "false_description": "Referee stays upright observing normal grappling or calmly calls athletes to center for decision.",
            },
        },
        "winner_hand_raised_choice": {
            "type": "choice",
            "instructions": (
                "In any frame F1..F8, does the referee officially raise one athlete's arm in victory? "
                "If yes, which side of the IMAGE frame is the winning athlete standing on?"
            ),
            "criteria": {
                "winner_left_in_frame": "Athlete on the LEFT side of the image has their arm raised by the referee.",
                "winner_right_in_frame": "Athlete on the RIGHT side of the image has their arm raised by the referee.",
                "no_winner_raise_visible": "No official winner hand-raise occurs in frames F1..F8.",
            },
        },
        "ref_facing_at_raise_choice": {
            "type": "choice",
            "instructions": "If a winner hand-raise occurs in F1..F8, which way is the referee facing?",
            "criteria": {
                "facing_camera": "Referee's chest/front faces toward the camera.",
                "facing_away": "Referee's back faces toward the camera.",
                "not_applicable": "No winner hand-raise is visible or orientation is unclear.",
            },
        },
        "winner_armband_side_choice": {
            "type": "choice",
            "instructions": (
                "If a winner is identifiable in F1..F8 (from the referee raising their arm with the "
                "colored-wristband vs bare wrist, OR from the athlete with the green/yellow ankle band / "
                "belt vs no band winning a submission and standing up over a defeated opponent), did "
                "Athlete A (armband/green-yellow band side) or Athlete B (bare/no-band side) win?"
            ),
            "criteria": {
                "armband_side_won": (
                    "Winner was raised by referee's colored-wristband arm OR is clearly the green/yellow "
                    "ankle-band/belt athlete winning the submission while opponent recovers."
                ),
                "no_armband_side_won": (
                    "Winner was raised by referee's bare wrist arm OR is clearly the non-band athlete "
                    "winning the submission while the green/yellow band athlete recovers."
                ),
                "unclear": "Cannot reliably tell whether Athlete A or Athlete B won from F1..F8.",
            },
        },
    }
    return inputs, questions


def process_one_ending(
    mid: str,
    rec: dict[str, Any],
    sig: dict[str, Any],
    *,
    split_v2: str,
    heldout_ids: set[str],
    quarantined_ids: set[str],
    token_cache: GcsTokenCache,
    guard: UnifiedCycleBudgetGuard,
    get_client: Any,
    out_dir: Path,
    tag: str,
    resolution: str = "high",
    save_smoke_jpgs: bool = False,
) -> dict[str, Any]:
    safe_uri = assert_masked_uri(str(rec.get("gcs_masked_uri") or ""), mid, heldout_ids, quarantined_ids)
    out_path = out_dir / f"{mid}.json"
    if out_path.is_file():
        return json.loads(out_path.read_text(encoding="utf-8"))

    bundle = load_fx4_bout_bundle(mid, rec)
    dur_sec = max(4.0, float(bundle["duration_sec"]))
    target_ts = [max(0.2, dur_sec - off) for off in ENDING_OFFSETS_SEC]

    t0_io = time.perf_counter()
    win_start = max(0.0, dur_sec - 37.5)
    win_dur = max(2.0, dur_sec - win_start + 0.5)
    frames_opt = extract_http_range_clip_frames(
        safe_uri, win_start, win_dur, target_ts, token_cache, decode_fps=2.0
    )
    frames: list[np.ndarray] = []
    for ts, f_im in zip(target_ts, frames_opt, strict=True):
        if f_im is None:
            f_im = extract_http_range_frame(safe_uri, ts, token_cache)
        if f_im is None:
            f_im = np.zeros((bundle["fh"], bundle["fw"], 3), dtype=np.uint8)
        frames.append(f_im)
    io_ms = (time.perf_counter() - t0_io) * 1000.0

    full_grid, zoom_grid = compose_ending_sheets(frames, target_ts, dur_sec, bundle["fx"])
    if save_smoke_jpgs and split_v2 == "train_322":
        SMOKE_ENDINGS_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(SMOKE_ENDINGS_DIR / f"{mid}_full.jpg"), full_grid)
        cv2.imwrite(str(SMOKE_ENDINGS_DIR / f"{mid}_zoom.jpg"), zoom_grid)

    _, full_b64 = _encode_jpg_b64(full_grid, quality=84)
    _, zoom_b64 = _encode_jpg_b64(zoom_grid, quality=85)
    armband_arm = str((sig.get("polarity") or {}).get("armband_arm") or "unknown")
    inputs, questions = build_ending_decision_payload(
        full_b64,
        zoom_b64,
        armband_arm=armband_arm,
        uniform=str(rec.get("uniform") or "gi"),
        resolution=resolution,
    )

    reserved = guard.reserve(0.004)
    resp = None
    api_ms = 0.0
    last_exc: Exception | None = None
    prohibited = False
    try:
        for attempt in range(4):
            try:
                t0_api = time.perf_counter()
                resp = get_client().decisions.create(
                    model=MODEL_NAME, input=inputs, questions=questions
                )
                api_ms = (time.perf_counter() - t0_api) * 1000.0
                break
            except Exception as exc:
                last_exc = exc
                err_s = str(exc)
                if "prohibited_content" in err_s:
                    prohibited = True
                    break
                if "400" in err_s or "invalid_request" in err_s:
                    raise
                time.sleep(1.5 * (attempt + 1))

        if prohibited:
            guard.release(reserved)
            doc = {
                "match_id": mid,
                "split_v2": split_v2,
                "model": MODEL_NAME,
                "status": "prohibited_content",
                "io_ms": round(io_ms, 1),
                "api_latency_ms": 0.0,
                "total_input_tokens": 0,
                "cost_usd": 0.0,
                "armband_arm_hint": armband_arm,
                "end_method_choice": "unclear",
                "end_method_probs": {},
                "is_submission_noul": 0.5,
                "submission_hold_seen_noul": 0.0,
                "active_grappling_at_end_noul": 0.5,
                "ref_arms_crossed_acabou_noul": 0.0,
                "winner_hand_raised_choice": "no_winner_raise_visible",
                "winner_hand_raised_probs": {},
                "ref_facing_at_raise_choice": "not_applicable",
                "winner_armband_side_choice": "unclear",
                "winner_armband_side_probs": {},
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            _atomic_write_json(out_path, doc)
            return doc

        if resp is None:
            guard.release(reserved)
            raise RuntimeError(f"Decision-2 ending call failed: {last_exc}")

        in_tok = int(getattr(resp.usage, "total_input_tokens", 0) or 0)
        out_tok = int(getattr(resp.usage, "total_output_tokens", 0) or 0)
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

    ans = resp.answers
    a_em = ans["end_method_choice"]
    a_sub = ans["is_submission_noul"]
    a_sh = ans["submission_hold_seen_noul"]
    a_act = ans["active_grappling_at_end_noul"]
    a_ac = ans["ref_arms_crossed_acabou_noul"]
    a_wh = ans["winner_hand_raised_choice"]
    a_rf = ans["ref_facing_at_raise_choice"]
    a_wa = ans["winner_armband_side_choice"]

    doc = {
        "match_id": mid,
        "split_v2": split_v2,
        "model": MODEL_NAME,
        "resolution": resolution,
        "status": "ok",
        "duration_sec": round(dur_sec, 2),
        "target_ts": [round(x, 2) for x in target_ts],
        "armband_arm_hint": armband_arm,
        "io_ms": round(io_ms, 1),
        "api_latency_ms": round(api_ms, 1),
        "total_input_tokens": in_tok,
        "total_output_tokens": out_tok,
        "cost_usd": round(cost_usd, 7),
        "end_method_choice": str(a_em.choice),
        "end_method_confidence": round(float(a_em.confidence), 5),
        "end_method_probs": {k: round(float(v), 6) for k, v in (a_em.probabilities or {}).items()},
        "is_submission_noul": round(float(a_sub.noul), 6),
        "is_submission_confidence": round(float(a_sub.confidence), 5),
        "submission_hold_seen_noul": round(float(a_sh.noul), 6),
        "active_grappling_at_end_noul": round(float(a_act.noul), 6),
        "ref_arms_crossed_acabou_noul": round(float(a_ac.noul), 6),
        "ref_arms_crossed_acabou_confidence": round(float(a_ac.confidence), 5),
        "winner_hand_raised_choice": str(a_wh.choice),
        "winner_hand_raised_probs": {
            k: round(float(v), 6) for k, v in (a_wh.probabilities or {}).items()
        },
        "ref_facing_at_raise_choice": str(a_rf.choice),
        "ref_facing_at_raise_probs": {
            k: round(float(v), 6) for k, v in (a_rf.probabilities or {}).items()
        },
        "winner_armband_side_choice": str(a_wa.choice),
        "winner_armband_side_probs": {
            k: round(float(v), 6) for k, v in (a_wa.probabilities or {}).items()
        },
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    _atomic_write_json(out_path, doc)
    return doc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "batch"), required=True)
    ap.add_argument("--workers", type=int, default=8)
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
    token_cache = GcsTokenCache()
    guard = UnifiedCycleBudgetGuard(max_budget_usd=args.budget_cap)
    tl = threading.local()

    def _get_client() -> genai.Client:
        c = getattr(tl, "client", None)
        if c is None:
            c = genai.Client(api_key=api_key, http_options={"api_version": "v1beta", "timeout": 120_000})
            tl.client = c
        return c

    CACHE_ENDINGS_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode == "smoke":
        # Pick 3 submissions + 3 points/decision matches strictly from Train-322 across diverse streams
        sub_tr = [
            m
            for m in train_ids
            if str(gold[m]["end_method"]) == "submission" and str(gold[m]["winner_side"]) in ("A", "B")
        ]
        pts_tr = [
            m
            for m in train_ids
            if str(gold[m]["end_method"]) in ("points", "advantages", "referee_decision")
            and str(gold[m]["winner_side"]) in ("A", "B")
        ]
        smoke_ids = [sub_tr[0], sub_tr[1], sub_tr[len(sub_tr) // 2], pts_tr[0], pts_tr[1], pts_tr[len(pts_tr) // 2]]
        print("[Stage 2A Smoke v2] Running 6 diverse Train-322 matches (3 sub + 3 non-sub)...", flush=True)
        for mid in smoke_ids:
            fp = CACHE_ENDINGS_DIR / f"{mid}.json"
            if fp.is_file():
                fp.unlink()
            doc = process_one_ending(
                mid,
                gold[mid],
                signals[mid],
                split_v2="train_322",
                heldout_ids=heldout_ids,
                quarantined_ids=quarantined_ids,
                token_cache=token_cache,
                guard=guard,
                get_client=_get_client,
                out_dir=CACHE_ENDINGS_DIR,
                tag="stage2a_endings_smoke_v2",
                resolution=args.resolution,
                save_smoke_jpgs=True,
            )
            g = gold[mid]
            print(
                f"  {mid}: GT=({g['end_method']}, win={g['winner_side']}) | "
                f"D2=(em={doc['end_method_choice']}, p_sub={doc['is_submission_noul']:.3f}, "
                f"hold={doc['submission_hold_seen_noul']:.3f}, act_end={doc['active_grappling_at_end_noul']:.3f}, "
                f"acabou={doc['ref_arms_crossed_acabou_noul']:.3f}, raise={doc['winner_hand_raised_choice']}, "
                f"arm_win={doc['winner_armband_side_choice']}) | "
                f"tok={doc['total_input_tokens']} cost=${doc['cost_usd']:.5f}",
                flush=True,
            )
        print(f"[Stage 2A Smoke v2] Budget snapshot: {guard.snapshot()}", flush=True)
        return 0

    all_ids = train_ids + dev_ids
    pending = [m for m in all_ids if not (CACHE_ENDINGS_DIR / f"{m}.json").is_file()]
    print(
        f"[Stage 2A Batch] 409 intact matches | cached={409 - len(pending)} | pending={len(pending)} "
        f"| workers={args.workers} | budget={guard.snapshot()}",
        flush=True,
    )
    if not pending:
        print("[Stage 2A Batch] All 409 matches already cached!", flush=True)
        return 0

    lock = threading.Lock()
    done = 0
    t_wall0 = time.perf_counter()

    def _run_one(mid: str) -> None:
        nonlocal done
        assert mid not in heldout_ids
        sv2 = "train_322" if mid in sp["train_set"] else "dev_val_87"
        process_one_ending(
            mid,
            gold[mid],
            signals[mid],
            split_v2=sv2,
            heldout_ids=heldout_ids,
            quarantined_ids=quarantined_ids,
            token_cache=token_cache,
            guard=guard,
            get_client=_get_client,
            out_dir=CACHE_ENDINGS_DIR,
            tag="stage2a_endings_batch",
            resolution=args.resolution,
            save_smoke_jpgs=False,
        )
        with lock:
            done += 1
            if done % 25 == 0 or done == len(pending):
                snap = guard.snapshot()
                print(
                    f"  [Stage 2A] {done}/{len(pending)} done | spent=${snap['spent_pricing_table_usd']:.4f} "
                    f"| elapsed={time.perf_counter() - t_wall0:.1f}s",
                    flush=True,
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, mid) for mid in pending]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    tot_cost = 0.0
    n_ok = 0
    for mid in all_ids:
        fp = CACHE_ENDINGS_DIR / f"{mid}.json"
        if fp.is_file():
            d = json.loads(fp.read_text(encoding="utf-8"))
            tot_cost += float(d.get("cost_usd", 0.0))
            if d.get("status") == "ok":
                n_ok += 1
    print(
        f"[Stage 2A COMPLETE] cached={n_ok}/409 ok | endings_cost=${tot_cost:.4f} | budget={guard.snapshot()}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
