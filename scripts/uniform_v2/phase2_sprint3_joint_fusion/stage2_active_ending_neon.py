#!/usr/bin/env python3
"""Pillar 2 + Pillar 3: Targeted Active-Ending Submission & Winner Verifier via gemini-4-neon.

Renders a compact 2-clip 4 fps masked reel (<= 13s total, -an, HTTP-Range):
  - Clip 1 (ACTIVE_END, 9s): centered directly on Sprint 2's `t_last_active` grappling end
    with zoomed athlete-pair crop (left) + full masked mat (right).
  - Clip 2 (WINNER_RAISE, 4s if post-finish reset >= 4s): final 4s for referee winner hand raise,
    strictly applying Sprint 1's verified `mask_ending_banner_pixel_adaptive` Smoothcomp banner mask.

Hard Invariants:
  - Strict 3-way split (0 Heldout-103, 0 quarantined, 0 Dev-Val-87 per-match logging/inspection).
  - Trigger is 100% causal and identical across Train-322 (39-fold OOF) and Dev-Val-87 (frozen Train-322).
  - All temp files and uploaded Gemini Files deleted in finally:.
  - Thread-safe UnifiedCycleBudgetGuard enforcing <= $10.00 cumulative Sprint 3 cap.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from google import genai
from google.genai import types

SPRINT3_DIR = Path(__file__).resolve().parent
UNIFORM_DIR = SPRINT3_DIR.parent
for _p in (SPRINT3_DIR, UNIFORM_DIR / "phase2_sprint1_full_signals", UNIFORM_DIR / "phase2_sprint2_position_map"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audit_train322_pillars import build_s2_rich_features
from common import assert_masked_uri, simulate_ibjjf_match
from common_sprint3 import (
    FX4_LOCAL_DIR,
    SPRINT1_DIR,
    UnifiedCycleBudgetGuard,
    get_model_rates,
    load_all_cached_409,
    load_sprint3_split,
)
from eval_sprint1_full_signals import (
    _extract_fused_stage2_adv_pen_events,
    _infer_stage2_winner_hint,
    fit_l2_logistic,
    predict_l2_logistic,
)
from extract_athlete_crops import build_athlete_pair_tracks
from rollmetrics.config import get_settings
from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import extract_interaction_text
from rollmetrics.video.cv_neon_hybrid import (
    _TERMINAL_POLL_STATUSES,
    _atomic_write_json,
    _call_with_retries,
    _interaction_field,
    _upload_wait_active,
    download_masked_gcs_video,
)
from stage1_blind_ref_neon import _clamp_square_crop
from stage3_full_signal_neon_var import mask_ending_banner_pixel_adaptive
from step3_adaptive_zoom_v3 import NeonServiceTierTracker
from step6_micro_var_v4 import GcsTokenCache, _decode_clip_frames_pipe, gcs_https_url
from step7_blowout_runner import extract_detailed_usage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("google_genai").setLevel(logging.WARNING)
logger = logging.getLogger("stage2_active_ending_neon")

MODEL_NAME = "gemini-4-neon"
CACHE_DIR = SPRINT3_DIR / "cache_active_ending_neon"
SMOKE_DIR = SPRINT3_DIR / "smoke_active_ending_train322"
_RENDER_SEM = threading.Semaphore(4)

ACTIVE_ENDING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "submission_detected": {"type": "boolean"},
        "submission_confidence": {"type": "number"},
        "end_method": {
            "type": "string",
            "enum": ["submission", "time_expired", "dq", "unclear"],
        },
        "tap_or_stop_observed": {"type": "boolean"},
        "submission_technique": {"type": "string"},
        "winner_side_armband": {"type": "string", "enum": ["A", "B", "unclear"]},
        "winner_confidence": {"type": "number"},
        "winner_evidence": {"type": "string"},
        "audit_notes": {"type": "string"},
    },
    "required": [
        "submission_detected",
        "submission_confidence",
        "end_method",
        "tap_or_stop_observed",
        "submission_technique",
        "winner_side_armband",
        "winner_confidence",
        "winner_evidence",
        "audit_notes",
    ],
}


def build_base_joint_sub_vector(mid: str, caches: dict[str, Any]) -> np.ndarray:
    """Stream-invariant 17-dim joint submission vector (Ref + S2 + dur, zero p_win_seen)."""
    sig = caches["signals"][mid]
    ed = caches["endings"].get(mid) or {}
    s3 = caches["stage3_neon"].get(mid)
    r2 = build_s2_rich_features(mid, caches)

    p_sub = float(ed.get("is_submission_noul", 0.5) or 0.5)
    em_sub = float((ed.get("end_method_probs") or {}).get("submission_finish", p_sub) or 0.0)
    p_hold = float(ed.get("submission_hold_seen_noul", 0.0) or 0.0)
    p_act = float(ed.get("active_grappling_at_end_noul", 0.5) or 0.5)
    p_acab = float(ed.get("ref_arms_crossed_acabou_noul", 0.0) or 0.0)

    s3_p = p_sub
    s3_flag = 0.0
    if s3 is not None:
        s3_det = 1.0 if bool(s3.get("submission_detected", False)) else 0.0
        s3_conf = float(np.clip(float(s3.get("submission_confidence", 0.5) or 0.5), 0.0, 1.0))
        s3_p = s3_conf if s3_det > 0.5 else (1.0 - s3_conf)
        s3_flag = s3_p - 0.5

    dur_r = float(np.clip(float(sig.get("dur_over_nominal", 1.0) or 1.0), 0.05, 1.80))
    early_gap = max(0.0, 1.0 - dur_r)
    return np.array(
        [
            p_sub,
            em_sub,
            p_hold,
            1.0 - p_act,
            p_acab,
            r2["tail18_active_sub_noul_max"],
            r2["tail18_active_sub_noul_top2"],
            r2["tail18_active_sub_pos_max"],
            r2["match_end_sub_noul"],
            r2["post_finish_reset_sec"],
            r2["last_active_sub_prone"],
            r2["tap_drop"],
            r2["reset_after_sub"],
            s3_p,
            s3_flag,
            dur_r,
            early_gap,
        ],
        dtype=np.float64,
    )


def compute_base_sub_probs_409(sp: dict[str, Any], caches: dict[str, Any]) -> dict[str, float]:
    """Computes strict 39-fold OOF p_sub on Train-322 and frozen Train-322 p_sub on Dev-Val-87."""
    train_ids: list[str] = sp["train_ids"]
    dev_ids: list[str] = sp["dev_ids"]
    gold = sp["gold_by_id"]

    X_tr = np.vstack([build_base_joint_sub_vector(m, caches) for m in train_ids])
    y_tr = np.array([1.0 if str(gold[m]["end_method"]) == "submission" else 0.0 for m in train_ids])

    by_st: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(train_ids):
        by_st[str(gold[m]["video_id"])].append(i)

    out: dict[str, float] = {}
    for _, oidx in sorted(by_st.items()):
        oset = set(oidx)
        iidx = [i for i in range(len(train_ids)) if i not in oset]
        c, b, mu, sd = fit_l2_logistic(X_tr[iidx], y_tr[iidx], l2_reg=12.0)
        p_o = predict_l2_logistic(X_tr[oidx], c, b, mu, sd)
        for k, gi in enumerate(oidx):
            out[train_ids[gi]] = round(float(p_o[k]), 5)

    # Freeze strictly on Train-322 for Dev-Val-87 trigger scoring
    c_f, b_f, mu_f, sd_f = fit_l2_logistic(X_tr, y_tr, l2_reg=12.0)
    X_dv = np.vstack([build_base_joint_sub_vector(m, caches) for m in dev_ids])
    p_dv = predict_l2_logistic(X_dv, c_f, b_f, mu_f, sd_f)
    for i, m in enumerate(dev_ids):
        out[m] = round(float(p_dv[i]), 5)
    return out


def identify_unresolved_true_ties(sp: dict[str, Any], caches: dict[str, Any]) -> set[str]:
    """Zero-GT causal detection of 0-0 / tied scoreboard matches lacking a visual winner hint."""
    s1_res = json.loads((SPRINT1_DIR / "sprint1_results.json").read_text(encoding="utf-8"))
    s3_f = s1_res["frozen_train322_params"]["stage3"]
    gold = sp["gold_by_id"]
    out: set[str] = set()
    for m in sp["allowed_ids"]:
        sig = caches["signals"][m]
        ed = caches["endings"].get(m)
        ap = caches["adv_pen"].get(m)
        s3 = caches["stage3_neon"].get(m)
        pts = sig["pts_vlm_3w"]
        adv_evs, pen_evs, _, _ = _extract_fused_stage2_adv_pen_events(
            sig, ap, adv_cfg=s3_f["adv_cfg"], pen_cfg=s3_f["pen_cfg"]
        )
        if s3 is not None:
            s3_clips = list(s3.get("clips") or [])

            def _in_c(ts: float, _cl: list[dict[str, Any]] = s3_clips) -> bool:
                return any((float(c["w0"]) - 1.5 <= ts <= float(c["w1"]) + 1.5) for c in _cl)

            adv_evs = [e for e in adv_evs if not _in_c(float(e["timestamp_sec"]))]
            pen_evs = [e for e in pen_evs if not _in_c(float(e["timestamp_sec"]))]
            for e in s3.get("advantage_events") or []:
                if float(e.get("confidence", 0.0) or 0.0) >= float(s3_f["s3_adv_conf"]):
                    adv_evs.append(
                        {
                            "timestamp_sec": float(e["timestamp_sec"]),
                            "athlete": "A" if str(e.get("athlete")).upper() == "A" else "B",
                            "confidence": float(e["confidence"]),
                        }
                    )
            for e in s3.get("penalty_events") or []:
                if float(e.get("confidence", 0.0) or 0.0) >= float(s3_f["s3_pen_conf"]):
                    pen_evs.append(
                        {
                            "timestamp_sec": float(e["timestamp_sec"]),
                            "athlete": "A" if str(e.get("athlete")).upper() == "A" else "B",
                            "confidence": float(e["confidence"]),
                            "double_stalling": bool(e.get("double_stalling", False)),
                        }
                    )
        sim_b = simulate_ibjjf_match(
            gold[m],
            points_a=int(pts[0]),
            points_b=int(pts[1]),
            advantage_events=adv_evs,
            penalty_events=pen_evs,
        )
        if sim_b["engine_winner"] == "referee_decision":
            w3 = str((s3 or {}).get("winner_side_armband") or "unclear").upper()
            wh_s2, _ = _infer_stage2_winner_hint(ed, sig, min_prob=0.80)
            if w3 not in ("A", "B") and wh_s2 not in ("A", "B"):
                out.add(m)
    return out


def render_active_ending_reel(
    safe_uri: str,
    dest_mp4: Path,
    tmp_dir: Path,
    mid: str,
    t_last_active: float,
    dur_match: float,
    token_cache: GcsTokenCache,
    *,
    decode_fps: int = 4,
    smoke_save_dir: Path | None = None,
    smoke_prefix: str = "",
) -> dict[str, Any]:
    """Renders 1 or 2 compact 4 fps split-screen clips with uniform Smoothcomp banner masking."""
    t_r0 = time.perf_counter()
    fx = np.load(FX4_LOCAL_DIR / mid / "features.npz", allow_pickle=False)
    tracks = build_athlete_pair_tracks(fx)
    fh, fw = tracks["frame_hw"]
    fx_t = tracks["t"]
    smooth_u = tracks["smooth_union"]
    rb = np.asarray(fx["ref_box"], dtype=np.float32)

    dur = max(6.0, float(dur_match))
    t_act = float(np.clip(t_last_active, 4.0, dur))
    c1_w0 = max(0.0, t_act - 7.5)
    c1_w1 = min(dur, max(t_act + 1.5, c1_w0 + 8.5))
    clips: list[dict[str, Any]] = [
        {"tag": "ACTIVE_END", "w0": round(c1_w0, 2), "w1": round(c1_w1, 2)}
    ]
    if dur - c1_w1 >= 3.0:
        c2_w0 = max(c1_w1 + 0.5, dur - 4.5)
        c2_w1 = min(dur, c2_w0 + 4.2)
        if c2_w1 - c2_w0 >= 1.5:
            clips.append({"tag": "WINNER_RAISE", "w0": round(c2_w0, 2), "w1": round(c2_w1, 2)})

    https_url = gcs_https_url(safe_uri)
    io_mode = "http_range"
    fallback_dl: Path | None = None

    out_h = 480
    left_w = 480
    right_w = 480
    out_w = left_w + right_w

    enc_cmd = [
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
        str(decode_fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        str(dest_mp4),
    ]
    proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    written = 0
    try:
        for ci, cl in enumerate(clips):
            w0, w1, tag = float(cl["w0"]), float(cl["w1"]), str(cl["tag"])
            cdur = max(1.5, w1 - w0)
            frames = None
            if fallback_dl is None:
                for attempt in range(2):
                    tok = token_cache.get(force_refresh=(attempt > 0))
                    frames = _decode_clip_frames_pipe(
                        https_url,
                        w0,
                        cdur,
                        fw,
                        fh,
                        decode_fps=decode_fps,
                        bearer_token=tok,
                    )
                    if frames is not None and len(frames) >= 4:
                        break
                    frames = None
                if frames is None:
                    fallback_dl = tmp_dir / "masked_fallback.mp4"
                    download_masked_gcs_video(safe_uri, fallback_dl)
                    io_mode = "gcs_download_fallback"
            if frames is None:
                assert fallback_dl is not None
                frames = _decode_clip_frames_pipe(
                    str(fallback_dl), w0, cdur, fw, fh, decode_fps=decode_fps
                )
            if not frames:
                continue

            mid_i = len(frames) // 2
            for fi, frm in enumerate(frames):
                # Uniformly mask Smoothcomp upper-center post-match banner on EVERY ending frame!
                frm = mask_ending_banner_pixel_adaptive(frm)
                cur_t = w0 + fi / float(decode_fps)
                j = int(np.argmin(np.abs(fx_t - cur_t)))
                if tag == "WINNER_RAISE":
                    r = rb[j]
                    if np.all(np.isfinite(r)) and (r[2] - r[0] > 10) and (r[3] - r[1] > 10):
                        box = r
                    else:
                        box = smooth_u[j]
                    x0, y0, x1, y1 = _clamp_square_crop(box, fw, fh, pad_scale=1.75)
                else:
                    x0, y0, x1, y1 = _clamp_square_crop(smooth_u[j], fw, fh, pad_scale=1.45)

                crop = frm[y0:y1, x0:x1]
                left = cv2.resize(crop, (left_w, out_h), interpolation=cv2.INTER_CUBIC)
                right = cv2.resize(frm, (right_w, out_h), interpolation=cv2.INTER_AREA)
                comp = np.hstack([left, right])
                cv2.rectangle(comp, (0, out_h - 28), (out_w - 1, out_h - 1), (12, 16, 22), -1)
                cv2.line(comp, (left_w, 0), (left_w, out_h - 1), (45, 55, 70), 2)
                cv2.putText(
                    comp,
                    f"{tag} | t={cur_t:.1f}s",
                    (10, out_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (140, 240, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    comp,
                    f"FULL MASKED MAT | end={dur:.1f}s",
                    (left_w + 10, out_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                proc.stdin.write(comp.tobytes())
                written += 1
                if smoke_save_dir is not None and fi == mid_i:
                    smoke_save_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(smoke_save_dir / f"{smoke_prefix}_c{ci}_{tag}.jpg"), comp)
    finally:
        proc.stdin.close()
        rc = proc.wait()
        if fallback_dl is not None:
            with contextlib.suppress(OSError):
                fallback_dl.unlink(missing_ok=True)
        if rc != 0:
            raise RuntimeError(f"ffmpeg active-ending encode failed (rc={rc})")

    return {
        "io_mode": io_mode,
        "clips": clips,
        "n_frames": written,
        "render_sec": round(time.perf_counter() - t_r0, 2),
        "video_bytes": int(dest_mp4.stat().st_size) if dest_mp4.is_file() else 0,
    }


def _poll_interaction(raw_client: Any, inter_obj: Any, *, tier_try: str, timeout_sec: float) -> Any:
    iid = str(_interaction_field(inter_obj, "id") or "").strip()
    status = str(_interaction_field(inter_obj, "status") or "").strip().lower()
    t0 = time.perf_counter()
    inter = inter_obj
    poll_dt = 4.0 if tier_try == "flex" else 2.5
    while status and status != "completed" and iid:
        if status in _TERMINAL_POLL_STATUSES or status == "incomplete":
            err = _interaction_field(inter, "error")
            raise RuntimeError(f"Interaction {iid} ({tier_try}) ended with status={status}: {err}")
        if time.perf_counter() - t0 > timeout_sec:
            with contextlib.suppress(Exception):
                raw_client.interactions.cancel(id=iid)
            raise TimeoutError(f"Interaction {iid} ({tier_try}) timed out after {timeout_sec:.0f}s")
        time.sleep(poll_dt)
        inter = _call_with_retries(lambda _id=iid: raw_client.interactions.get(id=_id))
        status = str(_interaction_field(inter, "status") or "").strip().lower()
    if status != "completed":
        err = _interaction_field(inter, "error")
        raise RuntimeError(f"Interaction {iid} ({tier_try}) ended with status={status}: {err}")
    return inter


def build_active_ending_prompt(rec: dict[str, Any], sig: dict[str, Any], clips: list[dict[str, Any]]) -> str:
    arm_arm = str((sig.get("polarity") or {}).get("armband_arm") or "unknown")
    dur = float(sig.get("duration_sec", 300.0) or 300.0)
    nom = float(sig.get("nominal_reg_sec", 300.0) or 300.0)
    clip_lines = "\n".join(
        f"  - {c['tag']}: t={c['w0']:.1f}s to {c['w1']:.1f}s" for c in clips
    )
    return (
        "You are an elite IBJJF Black-Belt Referee verifying the EXACT ending of a Brazilian Jiu-Jitsu match.\n"
        "Left pane = zoomed view of the grappling pair (or referee during winner raise). Right pane = full masked mat.\n"
        "Audio is stripped and all scoreboards/banners are black-masked.\n"
        f"Division: {rec.get('uniform', 'gi')} / {rec.get('belt', 'unknown')} belt / {rec.get('age_group', 'adult')}.\n"
        f"Match clip length: {dur:.1f}s (nominal IBJJF regulation for division: {nom:.0f}s).\n"
        f"Referee wristband arm polarity: {arm_arm.upper()} wrist wears the colored IBJJF scoring wristband.\n"
        "  - Athlete A = ARMBAND side (green/yellow belt or ankle band; referee's wristband arm).\n"
        "  - Athlete B = NO-ARMBAND side (no green/yellow band; referee's bare arm).\n"
        f"Clips shown:\n{clip_lines}\n\n"
        "Verify TWO questions strictly from the video pixels:\n"
        "1. SUBMISSION VS TIME EXPIRED (`submission_detected`, `submission_confidence`, `end_method`, `tap_or_stop_observed`):\n"
        "   - Set `submission_detected=true` and `end_method='submission'` ONLY if you see a clear physical tap, "
        "verbal/referee emergency stop on a locked choke or joint lock (armbar, triangle, RNC, collar choke, kimura, "
        "footlock, wristlock), OR an unmistakable tight submission hold immediately followed by sudden release, "
        "attacker celebrating, and referee waving arms crossed ('Acabou!').\n"
        "   - Set `submission_detected=false` and `end_method='time_expired'` if athletes keep fighting in neutral "
        "standing, guard, or regular pin until the referee stops them for time expired (no locked submission/tap).\n"
        "   - Give an honest calibrated `submission_confidence` in [0.50, 0.99] representing how sure you are of "
        "your `submission_detected` boolean.\n"
        "2. WINNER SIDE (`winner_side_armband`, `winner_confidence`, `winner_evidence`):\n"
        "   - Set `'A'` or `'B'` ONLY if you clearly see EITHER (a) the referee raising one athlete's arm at the "
        "end (matching armband side A vs bare-arm side B) OR (b) the submitting attacker clearly identifiable by "
        "green/yellow band (A) vs no band (B). Otherwise return `'unclear'`.\n"
        "Return ONLY valid JSON matching the exact schema."
    )


def verify_one_ending(
    mid: str,
    rec: dict[str, Any],
    sig: dict[str, Any],
    t_last_active: float,
    trigger_reason: str,
    base_p_sub: float,
    *,
    split_v2: str,
    heldout_ids: set[str],
    quarantined_ids: set[str],
    raw_client: Any,
    token_cache: GcsTokenCache,
    neon_tier: NeonServiceTierTracker,
    guard: UnifiedCycleBudgetGuard,
    tag: str,
    save_smoke_frames: bool = False,
) -> dict[str, Any]:
    safe_uri = assert_masked_uri(str(rec.get("gcs_masked_uri") or ""), mid, heldout_ids, quarantined_ids)
    cache_path = CACHE_DIR / f"{mid}.json"
    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        d["from_cache"] = True
        return d

    in_rate, out_rate = get_model_rates(MODEL_NAME)
    est_in = 54.0 * 285.0 + 1800.0
    reserve_usd = max(0.04, 0.70 * ((est_in / 1e6) * in_rate + (1800.0 / 1e6) * out_rate))
    res_amt = guard.reserve(reserve_usd)
    released = False
    t_m0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"rm_ae_{mid[:10]}_") as td:
        tmp_dir = Path(td)
        clip_path = tmp_dir / "active_ending_4fps.mp4"
        up_name = ""
        try:
            with _RENDER_SEM:
                vmeta = render_active_ending_reel(
                    safe_uri,
                    clip_path,
                    tmp_dir,
                    mid,
                    t_last_active,
                    float(rec.get("duration_sec") or sig.get("duration_sec") or 300.0),
                    token_cache,
                    decode_fps=4,
                    smoke_save_dir=(SMOKE_DIR if (save_smoke_frames and split_v2 == "train_322") else None),
                    smoke_prefix=mid,
                )

            uploaded = _upload_wait_active(raw_client, clip_path)
            up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
            up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

            prompt = build_active_ending_prompt(rec, sig, vmeta["clips"])
            video_input = {
                "type": "video",
                "uri": up_uri,
                "mime_type": "video/mp4",
                "processing": {"fps": 4.0, "content_layers": ["frames"]},
                "resolution": "high",
            }
            base_kwargs: dict[str, Any] = {
                "model": MODEL_NAME,
                "input": [video_input, {"type": "text", "text": prompt}],
                "generation_config": {
                    "temperature": 0.1,
                    "thinking_level": "low",
                    "max_output_tokens": 4096,
                },
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": ACTIVE_ENDING_SCHEMA,
                },
                "background": True,
            }

            cur_t = neon_tier.current_tier()
            tiers_plan: tuple[str, ...] = ("flex", "standard") if cur_t == "flex" else ("standard",)
            inter = None
            actual_tier = "standard"
            last_exc: Exception | None = None
            t_api0 = time.perf_counter()

            for tier_try in tiers_plan:
                call_kw = dict(base_kwargs)
                if tier_try == "flex":
                    call_kw["service_tier"] = "flex"
                try:
                    inter_obj = _call_with_retries(lambda _kw=call_kw: raw_client.interactions.create(**_kw))
                    inter = _poll_interaction(
                        raw_client,
                        inter_obj,
                        tier_try=tier_try,
                        timeout_sec=300.0 if tier_try == "flex" else 400.0,
                    )
                    actual_tier = tier_try
                    if tier_try == "flex":
                        neon_tier.report_flex_success()
                    break
                except Exception as exc:
                    last_exc = exc
                    if tier_try == "flex":
                        msg_l = str(exc).lower()
                        hard = any(k in msg_l for k in ("503", "unavailable", "exhausted", "400"))
                        neon_tier.report_flex_failure(f"active_end: {type(exc).__name__}", hard_error=hard)
                        continue
                    raise

            if inter is None:
                assert last_exc is not None
                raise last_exc

            api_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
            parsed = parse_json_lenient(extract_interaction_text(inter))
            if not isinstance(parsed, dict):
                parsed = {}
            usage = extract_detailed_usage(inter)
            cost_usd = guard.record_call(
                model=MODEL_NAME,
                input_tokens=int(usage["billable_input_tokens"]),
                output_tokens=int(usage["total_output_tokens"]),
                thought_tokens=int(usage["total_thought_tokens"]),
                service_tier=actual_tier,
                tag=tag,
                split_v2=split_v2,
                reserved_usd=res_amt,
            )
            released = True

            res = {
                "match_id": mid,
                "split_v2": split_v2,
                "trigger_reason": trigger_reason,
                "base_p_sub": round(float(base_p_sub), 5),
                "t_last_active": round(float(t_last_active), 2),
                "video_meta": vmeta,
                "model": MODEL_NAME,
                "service_tier": actual_tier,
                "api_latency_ms": api_ms,
                "wall_ms": round((time.perf_counter() - t_m0) * 1000.0, 1),
                "usage": usage,
                "pricing_table_cost_usd": cost_usd,
                "submission_detected": bool(parsed.get("submission_detected", False)),
                "submission_confidence": float(parsed.get("submission_confidence", 0.5) or 0.5),
                "end_method": str(parsed.get("end_method") or "unclear"),
                "tap_or_stop_observed": bool(parsed.get("tap_or_stop_observed", False)),
                "submission_technique": str(parsed.get("submission_technique") or ""),
                "winner_side_armband": str(parsed.get("winner_side_armband") or "unclear"),
                "winner_confidence": float(parsed.get("winner_confidence", 0.5) or 0.5),
                "winner_evidence": str(parsed.get("winner_evidence") or ""),
                "audit_notes": str(parsed.get("audit_notes") or ""),
                "from_cache": False,
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(cache_path, res)
            return res
        finally:
            if not released:
                guard.release(res_amt)
            if up_name:
                with contextlib.suppress(Exception):
                    raw_client.files.delete(name=up_name)
            with contextlib.suppress(OSError):
                clip_path.unlink(missing_ok=True)


def select_active_ending_targets(
    sp: dict[str, Any],
    caches: dict[str, Any],
    *,
    sub_half_width: float = 0.11,
    include_true_ties: bool = True,
) -> list[tuple[str, str, str, float]]:
    """Deterministic zero-GT target selector across Train-322 and Dev-Val-87."""
    base_probs = compute_base_sub_probs_409(sp, caches)
    true_ties = identify_unresolved_true_ties(sp, caches) if include_true_ties else set()
    train_set = sp["train_set"]
    lo, hi = 0.50 - float(sub_half_width), 0.50 + float(sub_half_width)

    targets: list[tuple[str, str, str, float]] = []
    for mid in sp["allowed_ids"]:
        p = base_probs[mid]
        s3 = caches["stage3_neon"].get(mid)
        already_s3_hi = s3 is not None and float(s3.get("submission_confidence", 0.0) or 0.0) >= 0.85
        in_unc = (lo <= p <= hi) and (not already_s3_hi)
        in_tie = mid in true_ties
        if in_unc or in_tie:
            reason = "both" if (in_unc and in_tie) else ("uncertain_sub" if in_unc else "unresolved_tie")
            sv = "train_322" if mid in train_set else "dev_val_87"
            targets.append((mid, sv, reason, p))
    return targets


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "scale"), required=True)
    ap.add_argument("--sub-half-width", type=float, default=0.11)
    ap.add_argument("--include-true-ties", action="store_true", default=True)
    ap.add_argument("--no-true-ties", dest="include_true_ties", action="store_false")
    ap.add_argument("--max-total-budget", type=float, default=7.50)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    sp = load_sprint3_split()
    gold = sp["gold_by_id"]
    caches = load_all_cached_409(sp)
    heldout_ids = sp["heldout_ids"]
    quarantined_ids = sp["quarantined_ids"]

    settings = get_settings()
    raw_client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    token_cache = GcsTokenCache()
    neon_tier = NeonServiceTierTracker(raw_client)
    guard = UnifiedCycleBudgetGuard(max_budget_usd=min(args.max_total_budget, 9.50))

    targets = select_active_ending_targets(
        sp,
        caches,
        sub_half_width=args.sub_half_width,
        include_true_ties=args.include_true_ties,
    )

    if args.mode == "smoke":
        tr_targs = [t for t in targets if t[1] == "train_322"]
        # Pick 5 Train-322 uncertain matches (sorted closest to 0.50, diverse streams)
        tr_targs.sort(key=lambda x: abs(x[3] - 0.50))
        picked: list[tuple[str, str, str, float]] = []
        seen_st: set[str] = set()
        for t in tr_targs:
            st = str(gold[t[0]]["video_id"])
            if st not in seen_st:
                picked.append(t)
                seen_st.add(st)
            if len(picked) == 5:
                break

        logger.info("Running 5-match Train-322 Active-Ending smoke test...")
        smoke_cap = min(guard.spent_pricing_table_usd + 0.50, 9.50)
        smoke_guard = UnifiedCycleBudgetGuard(max_budget_usd=smoke_cap)
        res_list: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [
                pool.submit(
                    verify_one_ending,
                    mid,
                    gold[mid],
                    caches["signals"][mid],
                    float((caches["s2_timelines"][mid].get("submission_features") or {}).get("t_last_active", 300.0)),
                    reason,
                    p_sub,
                    split_v2=sv,
                    heldout_ids=heldout_ids,
                    quarantined_ids=quarantined_ids,
                    raw_client=raw_client,
                    token_cache=token_cache,
                    neon_tier=neon_tier,
                    guard=smoke_guard,
                    tag="pillar2_active_ending_smoke",
                    save_smoke_frames=True,
                )
                for mid, sv, reason, p_sub in picked
            ]
            for fut in as_completed(futs):
                res_list.append(fut.result())

        print("\n=== PILLAR 2 ACTIVE-ENDING SMOKE RESULTS (Train-322 ONLY) ===")
        ok_before = ok_after = 0
        costs = []
        for r in sorted(res_list, key=lambda x: x["match_id"]):
            mid = r["match_id"]
            g = gold[mid]
            g_sub = str(g["end_method"]) == "submission"
            p_before = float(r["base_p_sub"]) >= 0.50
            p_after = bool(r["submission_detected"])
            if p_before == g_sub:
                ok_before += 1
            if p_after == g_sub:
                ok_after += 1
            costs.append(float(r["pricing_table_cost_usd"]))
            print(
                f"  {mid} gold_sub={g_sub!s:5s} gold_w={g.get('winner_side')!s:<4s} | "
                f"base_p={r['base_p_sub']:.2f} -> neon_sub={p_after!s:5s}({r['submission_confidence']:.2f}) "
                f"neon_w={r['winner_side_armband']}({r['winner_confidence']:.2f}) "
                f"cost=${r['pricing_table_cost_usd']:.4f} | {r['audit_notes'][:80]}"
            )
        print(
            f"\nSmoke Sub Accuracy: before={ok_before}/5 -> neon={ok_after}/5 | "
            f"mean_cost=${float(np.mean(costs)):.4f}/call | total=${sum(costs):.4f}"
        )
        return 0

    n_tr = sum(1 for t in targets if t[1] == "train_322")
    n_dv = sum(1 for t in targets if t[1] == "dev_val_87")
    logger.info(
        "Scaling Pillar 2 Active-Ending Verifier: total=%d (train=%d, dev_val=%d, half_w=%.2f, ties=%s, total_cap=$%.2f)",
        len(targets),
        n_tr,
        n_dv,
        args.sub_half_width,
        args.include_true_ties,
        guard.max_budget_usd,
    )
    done = 0
    fresh = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [
            pool.submit(
                verify_one_ending,
                mid,
                gold[mid],
                caches["signals"][mid],
                float((caches["s2_timelines"][mid].get("submission_features") or {}).get("t_last_active", 300.0)),
                reason,
                p_sub,
                split_v2=sv,
                heldout_ids=heldout_ids,
                quarantined_ids=quarantined_ids,
                raw_client=raw_client,
                token_cache=token_cache,
                neon_tier=neon_tier,
                guard=guard,
                tag="pillar2_active_ending_scale",
                save_smoke_frames=False,
            )
            for mid, sv, reason, p_sub in targets
        ]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if not res.get("from_cache"):
                fresh += 1
            if done % 10 == 0 or done == len(targets):
                snap = guard.snapshot()
                logger.info(
                    "Progress %d/%d (fresh=%d) | cumulative_spent=$%.4f / $%.2f",
                    done,
                    len(targets),
                    fresh,
                    snap["spent_pricing_table_usd"],
                    snap["max_budget_usd"],
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
