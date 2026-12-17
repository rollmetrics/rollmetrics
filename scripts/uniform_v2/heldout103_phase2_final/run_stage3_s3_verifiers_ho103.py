#!/usr/bin/env python3
"""Stage 3 (~$0.80 API): Frozen Sprint 3 Joint Fusion Targeted Verifiers on Heldout-103.

Executes strictly frozen Sprint 3 causal triggers and prompts byte-for-byte on Heldout-103:
  - Stage 3A: Blind-Referee Athlete-Transition gemini-4-neon verifier (ground-athlete false-ref
    purge + bidirectional [t - 25s, t + 20s] exclusion matching stage1_blind_ref_neon.py).
  - Stage 3B: Active-Ending & Unresolved Tie-Break gemini-4-neon verifier (17-dim base logistic
    fitted strictly on Train-322, frozen sub_half_width=0.14 [0.36..0.64] + unresolved ties,
    Smoothcomp upper-center banner masked on every frame).

Strict Vault Invariants:
  - 100% masked GCS MP4s (-an), all temp files & uploaded Gemini Files deleted in finally:.
  - ZERO Heldout-103 match IDs, predictions, timelines, or errors logged anywhere.
  - Thread-safe UnifiedCycleBudgetGuard strictly enforcing <= $12.00 USD cumulative cap.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from google import genai
from google.genai import types

VAULT_DIR = Path(__file__).resolve().parent
if str(VAULT_DIR) not in sys.path:
    sys.path.insert(0, str(VAULT_DIR))

from common_vault103 import (
    CACHE_S3_ACTIVE_END_DIR,
    CACHE_S3_BLIND_REF_DIR,
    FROZEN_S3_AE_SUB_HALF_WIDTH,
    FX4_HELDOUT_LOCAL_DIR,
    HARD_MAX_BUDGET_USD,
    SPRINT1_DIR,
    UnifiedCycleBudgetGuard,
    assert_masked_vault_uri,
    call_with_rate_limit_backoff,
    get_model_rates,
    harvest_heldout103_base_caches,
    load_heldout103_context,
    load_vault_stage_caches,
)

assert VAULT_DIR.is_dir()

from common import simulate_ibjjf_match
from common_sprint3 import load_all_cached_409, load_sprint3_split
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
    _atomic_write_json,
    _call_with_retries,
    _upload_wait_active,
    download_masked_gcs_video,
)
from stage1_blind_ref_neon import (
    BLIND_REF_SCHEMA,
    _box_iou,
    _clamp_square_crop,
    _poll_interaction,
    _valid_box,
    build_blind_ref_prompt,
    counted_oncam_events,
)
from stage2_active_ending_neon import (
    ACTIVE_ENDING_SCHEMA,
    build_active_ending_prompt,
    build_base_joint_sub_vector,
)
from stage3_full_signal_neon_var import mask_ending_banner_pixel_adaptive
from step3_adaptive_zoom_v3 import NeonServiceTierTracker
from step6_micro_var_v4 import GcsTokenCache, _decode_clip_frames_pipe, gcs_https_url
from step7_blowout_runner import extract_detailed_usage

NEON_MODEL = "gemini-4-neon"
_RENDER_SEM = threading.Semaphore(4)


# ---------------------------------------------------------------------------
# Stage 3A: Blind-Referee Athlete-Transition Verifier (Heldout-103)
# ---------------------------------------------------------------------------


def compute_blind_ref_flags_ho(mid: str) -> tuple[np.ndarray, np.ndarray]:
    """Exact frozen Sprint 3 per-frame blind-referee detector on FX4_HELDOUT_LOCAL_DIR."""
    with np.load(FX4_HELDOUT_LOCAL_DIR / mid / "features.npz", allow_pickle=False) as fx:
        meta = json.loads(bytes(fx["meta_json"]).decode("utf-8"))
        fh, fw = float(meta["frame_hw"][0]), float(meta["frame_hw"][1])
        t = np.asarray(fx["t"], dtype=np.float64)
        rb = np.asarray(fx["ref_box"], dtype=np.float32)
        ab = np.asarray(fx["ath_box"], dtype=np.float32)

    n = len(t)
    blind = np.zeros(n, dtype=bool)
    for i in range(n):
        r = rb[i]
        if not _valid_box(r):
            blind[i] = True
            continue
        x1, y1, x2, y2 = float(r[0]), float(r[1]), float(r[2]), float(r[3])
        rw, rh = x2 - x1, y2 - y1
        if x1 <= 8.0 or x2 >= fw - 8.0:
            blind[i] = True
            continue
        if y1 <= 20.0 and rh >= 0.70 * fh:
            blind[i] = True
            continue
        if rw / max(1.0, rh) > 1.05:
            b0, b1 = ab[i, 0], ab[i, 1]
            v0, v1 = _valid_box(b0), _valid_box(b1)
            if v0 or v1:
                if v0 and v1:
                    u = np.array(
                        [
                            min(b0[0], b1[0]),
                            min(b0[1], b1[1]),
                            max(b0[2], b1[2]),
                            max(b0[3], b1[3]),
                        ],
                        dtype=np.float32,
                    )
                else:
                    u = b0 if v0 else b1
                if _box_iou(r, u) >= 0.35:
                    blind[i] = True
                    continue
    return t, blind


def detect_blind_ref_candidates_ho(
    mid: str,
    caches: dict[str, Any],
    *,
    min_blind_frac: float = 0.45,
    min_run_sec: float = 4.0,
) -> list[dict[str, Any]]:
    """Exact frozen Sprint 3 BLIND_REF_TRANSITION detector applied cold to Heldout-103."""
    t_fx, blind = compute_blind_ref_flags_ho(mid)
    oncam = counted_oncam_events(mid, caches)
    oncam_ts = [e["timestamp_sec"] for e in oncam]
    tl = caches["s2_timelines"][mid]
    cands: list[dict[str, Any]] = []

    for tr in tl.get("scoring_transitions") or []:
        if int(tr.get("awarded_pts", 0)) <= 0:
            continue
        t0 = float(tr["t_sec"])
        te = float(tr.get("t_end", t0 + float(tr.get("hold_dur_sec", 3.0))))
        if any((t0 - 25.0) <= ot <= (t0 + 20.0) for ot in oncam_ts):
            continue
        mw = (t_fx >= t0 - 2.0) & (t_fx <= min(te + 6.0, t0 + 22.0))
        if not np.any(mw):
            continue
        bf = float(blind[mw].mean())
        bw = blind[mw]
        tw = t_fx[mw]
        max_run = 0.0
        cur_start: float | None = None
        for idx_b, is_b in enumerate(bw):
            if is_b:
                if cur_start is None:
                    cur_start = float(tw[idx_b])
                max_run = max(max_run, float(tw[idx_b]) - cur_start)
            else:
                cur_start = None
        if bf >= min_blind_frac and max_run >= min_run_sec:
            if any(abs(t0 - c["t_trans"]) <= 18.0 for c in cands):
                continue
            cands.append(
                {
                    "match_id": mid,
                    "t_trans": round(t0, 2),
                    "t_end": round(te, 2),
                    "s2_kind": str(tr["kind"]),
                    "s2_pts": int(tr["awarded_pts"]),
                    "s2_actor_dark_light": str(tr.get("actor") or "A"),
                    "s2_hold_sec": round(float(tr.get("hold_dur_sec", 3.0)), 2),
                    "s2_conf": round(float(tr.get("confidence", 0.0)), 4),
                    "blind_frac": round(bf, 4),
                    "max_blind_run_sec": round(max_run, 2),
                    "oncam_events": oncam,
                }
            )
    return cands[:2]


def _render_athlete_transition_clip_ho(
    safe_uri: str,
    dest_mp4: Path,
    tmp_dir: Path,
    mid: str,
    t_trans: float,
    dur_match: float,
    token_cache: GcsTokenCache,
    *,
    decode_fps: float = 4.0,
) -> dict[str, Any]:
    t_r0 = time.perf_counter()
    with np.load(FX4_HELDOUT_LOCAL_DIR / mid / "features.npz", allow_pickle=False) as fx:
        tracks = build_athlete_pair_tracks(fx)
    fh, fw = tracks["frame_hw"]
    fx_t = tracks["t"]
    smooth_u = tracks["smooth_union"]

    w0 = max(0.0, float(t_trans) - 10.0)
    w1 = min(float(dur_match), float(t_trans) + 6.0)
    clip_dur = max(4.0, w1 - w0)
    near_end = w1 >= float(dur_match) - 20.0

    https_url = gcs_https_url(safe_uri)
    io_mode = "http_range"
    fallback_dl: Path | None = None

    frames = None
    for attempt in range(2):
        tok = token_cache.get(force_refresh=(attempt > 0))
        frames = _decode_clip_frames_pipe(
            https_url,
            w0,
            clip_dur,
            fw,
            fh,
            decode_fps=round(decode_fps),
            bearer_token=tok,
        )
        if frames is not None and len(frames) >= 6:
            break
        frames = None

    if frames is None:
        fallback_dl = tmp_dir / "masked_fallback.mp4"
        download_masked_gcs_video(safe_uri, fallback_dl)
        io_mode = "gcs_download_fallback"
        frames = _decode_clip_frames_pipe(
            str(fallback_dl), w0, clip_dur, fw, fh, decode_fps=round(decode_fps)
        )
        if not frames:
            raise RuntimeError("Failed to decode Heldout transition clip")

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
        f"{decode_fps:.2f}",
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
        for idx, frm in enumerate(frames):
            if near_end:
                frm = mask_ending_banner_pixel_adaptive(frm)
            cur_t = w0 + idx / float(decode_fps)
            j = int(np.argmin(np.abs(fx_t - cur_t)))
            x0, y0, x1, y1 = _clamp_square_crop(smooth_u[j], fw, fh, pad_scale=1.45)
            crop = frm[y0:y1, x0:x1]
            left = cv2.resize(crop, (left_w, out_h), interpolation=cv2.INTER_CUBIC)
            right = cv2.resize(frm, (right_w, out_h), interpolation=cv2.INTER_AREA)
            comp = np.hstack([left, right])
            cv2.rectangle(comp, (0, out_h - 28), (out_w - 1, out_h - 1), (12, 16, 22), -1)
            cv2.line(comp, (left_w, 0), (left_w, out_h - 1), (45, 55, 70), 2)
            cv2.putText(
                comp,
                f"ZOOM ATHLETES | t={cur_t:.1f}s",
                (10, out_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (140, 240, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                comp,
                f"FULL MASKED MAT | target={t_trans:.1f}s",
                (left_w + 10, out_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            proc.stdin.write(comp.tobytes())
            written += 1
    finally:
        proc.stdin.close()
        rc = proc.wait()
        if fallback_dl is not None:
            with contextlib.suppress(OSError):
                fallback_dl.unlink(missing_ok=True)
        if rc != 0:
            raise RuntimeError(f"ffmpeg blind-ref encode failed (rc={rc})")

    return {
        "io_mode": io_mode,
        "w0": round(w0, 2),
        "w1": round(w1, 2),
        "n_frames": written,
        "render_sec": round(time.perf_counter() - t_r0, 2),
        "video_bytes": int(dest_mp4.stat().st_size) if dest_mp4.is_file() else 0,
    }


def _verify_one_blind_ref_ho(
    cand: dict[str, Any],
    rec: dict[str, Any],
    sig: dict[str, Any],
    *,
    ho_set: set[str],
    non_ho_set: set[str],
    quarantined_set: set[str],
    raw_client: Any,
    token_cache: GcsTokenCache,
    neon_tier: NeonServiceTierTracker,
    guard: UnifiedCycleBudgetGuard,
) -> dict[str, Any]:
    mid = str(cand["match_id"])
    t_tr = float(cand["t_trans"])
    safe_uri = assert_masked_vault_uri(
        str(rec.get("gcs_masked_uri") or ""), mid, ho_set, non_ho_set, quarantined_set
    )
    cache_key = f"{mid}__t{round(t_tr):04d}"
    cache_path = CACHE_S3_BLIND_REF_DIR / f"{cache_key}.json"
    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        d["from_cache"] = True
        return d

    in_rate, out_rate = get_model_rates(NEON_MODEL)
    est_in = 64.0 * 285.0 + 1800.0
    reserve_usd = max(0.05, 0.70 * ((est_in / 1e6) * in_rate + (1800.0 / 1e6) * out_rate))
    res_amt = guard.reserve(reserve_usd)
    released = False
    t_m0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="rm_vault_br_") as td:
        tmp_dir = Path(td)
        clip_path = tmp_dir / "blind_ref_4fps.mp4"
        up_name = ""
        try:
            with _RENDER_SEM:
                vmeta = _render_athlete_transition_clip_ho(
                    safe_uri,
                    clip_path,
                    tmp_dir,
                    mid,
                    t_tr,
                    float(rec.get("duration_sec") or sig.get("duration_sec") or 300.0),
                    token_cache,
                    decode_fps=4.0,
                )

            uploaded = call_with_rate_limit_backoff(
                lambda: _upload_wait_active(raw_client, clip_path), label="stage3_upload"
            )
            up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
            up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

            prompt = build_blind_ref_prompt(cand, rec, sig)
            video_input = {
                "type": "video",
                "uri": up_uri,
                "mime_type": "video/mp4",
                "processing": {"fps": 4.0, "content_layers": ["frames"]},
                "resolution": "high",
            }
            base_kwargs: dict[str, Any] = {
                "model": NEON_MODEL,
                "input": [video_input, {"type": "text", "text": prompt}],
                "generation_config": {
                    "temperature": 0.1,
                    "thinking_level": "low",
                    "max_output_tokens": 4096,
                },
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": BLIND_REF_SCHEMA,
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
                    inter_obj = call_with_rate_limit_backoff(
                        lambda _kw=call_kw: _call_with_retries(
                            lambda _k2=_kw: raw_client.interactions.create(**_k2)
                        ),
                        label=f"stage3_{tier_try}",
                    )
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
                        neon_tier.report_flex_failure(
                            f"vault_s3a: {type(exc).__name__}", hard_error=hard
                        )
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
                model=NEON_MODEL,
                input_tokens=int(usage["billable_input_tokens"]),
                output_tokens=int(usage["total_output_tokens"]),
                thought_tokens=int(usage["total_thought_tokens"]),
                service_tier=actual_tier,
                stage="stage3a_blind_ref",
                tag="vault_s3a_blind_ref_neon",
                split_v2="heldout_103",
                reserved_usd=res_amt,
            )
            released = True

            res = {
                "cache_key": cache_key,
                "match_id": mid,
                "split_v2": "heldout_103",
                "t_trans": t_tr,
                "candidate": {k: v for k, v in cand.items() if k != "oncam_events"},
                "video_meta": vmeta,
                "model": NEON_MODEL,
                "service_tier": actual_tier,
                "api_latency_ms": api_ms,
                "wall_ms": round((time.perf_counter() - t_m0) * 1000.0, 1),
                "usage": usage,
                "pricing_table_cost_usd": cost_usd,
                "new_uncounted_score_confirmed": bool(
                    parsed.get("new_uncounted_score_confirmed", False)
                ),
                "event_type": str(parsed.get("event_type") or "none"),
                "points": int(parsed.get("points", 0) or 0),
                "stabilized_3s_in_bounds": bool(parsed.get("stabilized_3s_in_bounds", False)),
                "already_in_position_before_clip": bool(
                    parsed.get("already_in_position_before_clip", False)
                ),
                "referee_visible_signaling_here": bool(
                    parsed.get("referee_visible_signaling_here", False)
                ),
                "scorer_side": str(parsed.get("scorer_side") or "unclear"),
                "scorer_gi_desc": str(parsed.get("scorer_gi_desc") or ""),
                "confidence": float(parsed.get("confidence", 0.0) or 0.0),
                "evidence": str(parsed.get("evidence") or ""),
                "from_cache": False,
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            CACHE_S3_BLIND_REF_DIR.mkdir(parents=True, exist_ok=True)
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


# ---------------------------------------------------------------------------
# Stage 3B: Active-Ending & Tie-Break Verifier (Heldout-103)
# ---------------------------------------------------------------------------


def _compute_frozen_base_sub_probs_ho(
    ho_ids: list[str],
    ho_caches: dict[str, Any],
) -> dict[str, float]:
    """Fits Sprint 3's 17-dim base joint logistic strictly on Train-322 and scores Heldout-103 cold."""
    sp3 = load_sprint3_split()
    train_ids: list[str] = sp3["train_ids"]
    gold_409 = sp3["gold_by_id"]
    caches_409 = load_all_cached_409(sp3)

    X_tr = np.vstack([build_base_joint_sub_vector(m, caches_409) for m in train_ids])
    y_tr = np.array(
        [1.0 if str(gold_409[m]["end_method"]) == "submission" else 0.0 for m in train_ids],
        dtype=np.float64,
    )
    c_f, b_f, mu_f, sd_f = fit_l2_logistic(X_tr, y_tr, l2_reg=12.0)

    X_ho = np.vstack([build_base_joint_sub_vector(m, ho_caches) for m in ho_ids])
    p_ho = predict_l2_logistic(X_ho, c_f, b_f, mu_f, sd_f)
    return {m: round(float(p_ho[i]), 5) for i, m in enumerate(ho_ids)}


def _identify_unresolved_true_ties_ho(
    ho_ctx: dict[str, Any],
    ho_caches: dict[str, Any],
) -> set[str]:
    """Exact frozen Sprint 3 unresolved tie-break detector applied cold to Heldout-103."""
    s1_res = json.loads((SPRINT1_DIR / "sprint1_results.json").read_text(encoding="utf-8"))
    s3_f = s1_res["frozen_train322_params"]["stage3"]
    gold = ho_ctx["gold_by_id"]
    out: set[str] = set()
    for m in ho_ctx["heldout_ids"]:
        sig = ho_caches["signals"][m]
        ed = ho_caches["endings"].get(m)
        ap = ho_caches["adv_pen"].get(m)
        s3 = ho_caches["stage3_neon"].get(m)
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


def _render_active_ending_reel_ho(
    safe_uri: str,
    dest_mp4: Path,
    tmp_dir: Path,
    mid: str,
    t_last_active: float,
    dur_match: float,
    token_cache: GcsTokenCache,
    *,
    decode_fps: int = 4,
) -> dict[str, Any]:
    t_r0 = time.perf_counter()
    with np.load(FX4_HELDOUT_LOCAL_DIR / mid / "features.npz", allow_pickle=False) as fx:
        tracks = build_athlete_pair_tracks(fx)
        rb = np.asarray(fx["ref_box"], dtype=np.float32)
    fh, fw = tracks["frame_hw"]
    fx_t = tracks["t"]
    smooth_u = tracks["smooth_union"]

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
        for cl in clips:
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

            for fi, frm in enumerate(frames):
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


def _verify_one_active_ending_ho(
    mid: str,
    rec: dict[str, Any],
    sig: dict[str, Any],
    t_last_active: float,
    trigger_reason: str,
    base_p_sub: float,
    *,
    ho_set: set[str],
    non_ho_set: set[str],
    quarantined_set: set[str],
    raw_client: Any,
    token_cache: GcsTokenCache,
    neon_tier: NeonServiceTierTracker,
    guard: UnifiedCycleBudgetGuard,
) -> dict[str, Any]:
    safe_uri = assert_masked_vault_uri(
        str(rec.get("gcs_masked_uri") or ""), mid, ho_set, non_ho_set, quarantined_set
    )
    cache_path = CACHE_S3_ACTIVE_END_DIR / f"{mid}.json"
    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        d["from_cache"] = True
        return d

    in_rate, out_rate = get_model_rates(NEON_MODEL)
    est_in = 54.0 * 285.0 + 1800.0
    reserve_usd = max(0.04, 0.70 * ((est_in / 1e6) * in_rate + (1800.0 / 1e6) * out_rate))
    res_amt = guard.reserve(reserve_usd)
    released = False
    t_m0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="rm_vault_ae_") as td:
        tmp_dir = Path(td)
        clip_path = tmp_dir / "active_ending_4fps.mp4"
        up_name = ""
        try:
            with _RENDER_SEM:
                vmeta = _render_active_ending_reel_ho(
                    safe_uri,
                    clip_path,
                    tmp_dir,
                    mid,
                    t_last_active,
                    float(rec.get("duration_sec") or sig.get("duration_sec") or 300.0),
                    token_cache,
                    decode_fps=4,
                )

            uploaded = call_with_rate_limit_backoff(
                lambda: _upload_wait_active(raw_client, clip_path), label="stage3_upload"
            )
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
                "model": NEON_MODEL,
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
                    inter_obj = call_with_rate_limit_backoff(
                        lambda _kw=call_kw: _call_with_retries(
                            lambda _k2=_kw: raw_client.interactions.create(**_k2)
                        ),
                        label=f"stage3_{tier_try}",
                    )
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
                        neon_tier.report_flex_failure(
                            f"vault_s3b: {type(exc).__name__}", hard_error=hard
                        )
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
                model=NEON_MODEL,
                input_tokens=int(usage["billable_input_tokens"]),
                output_tokens=int(usage["total_output_tokens"]),
                thought_tokens=int(usage["total_thought_tokens"]),
                service_tier=actual_tier,
                stage="stage3b_active_end",
                tag="vault_s3b_active_end_neon",
                split_v2="heldout_103",
                reserved_usd=res_amt,
            )
            released = True

            res = {
                "match_id": mid,
                "split_v2": "heldout_103",
                "trigger_reason": trigger_reason,
                "base_p_sub": round(float(base_p_sub), 5),
                "t_last_active": round(float(t_last_active), 2),
                "video_meta": vmeta,
                "model": NEON_MODEL,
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
            CACHE_S3_ACTIVE_END_DIR.mkdir(parents=True, exist_ok=True)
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("3a", "3b", "all"), default="all")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget-cap", type=float, default=HARD_MAX_BUDGET_USD)
    args = ap.parse_args()

    ho_ctx = load_heldout103_context(verify_hero_baseline=True)
    ho_ids: list[str] = list(ho_ctx["heldout_ids"])
    ho_set: set[str] = set(ho_ctx["heldout_set"])
    gold = ho_ctx["gold_by_id"]

    base_caches = harvest_heldout103_base_caches(ho_ctx)
    stage_caches = load_vault_stage_caches(ho_set)
    ho_caches = {**base_caches, **stage_caches}
    assert len(ho_caches["endings"]) == 103, "Run Stage 1A first"
    assert len(ho_caches["adv_pen"]) == 103, "Run Stage 1B first"
    assert len(ho_caches["s2_cache"]) == 103, "Run Stage 2A first"
    assert len(ho_caches["s2_timelines"]) == 103, "Run Stage 2B first"

    settings = get_settings()
    raw_client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(api_version="v1beta", timeout=300_000),
    )
    token_cache = GcsTokenCache()
    neon_tier = NeonServiceTierTracker(raw_client, initial_tier="flex")
    guard = UnifiedCycleBudgetGuard(max_budget_usd=args.budget_cap)

    if args.stage in ("3a", "all"):
        CACHE_S3_BLIND_REF_DIR.mkdir(parents=True, exist_ok=True)
        br_tasks: list[dict[str, Any]] = []
        n_br_matches = 0
        for mid in ho_ids:
            cs = detect_blind_ref_candidates_ho(mid, ho_caches)
            if cs:
                n_br_matches += 1
                br_tasks.extend(cs)
        print(
            f"[Stage 3A Blind-Ref] candidates={len(br_tasks)} across matches={n_br_matches}/103 "
            f"| spent=${guard.spent_pricing_table_usd:.4f} / ${guard.max_budget_usd:.2f}",
            flush=True,
        )
        if br_tasks:
            done = 0
            fresh = 0
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=min(args.workers, 4)) as pool:
                futs = [
                    pool.submit(
                        _verify_one_blind_ref_ho,
                        c,
                        gold[c["match_id"]],
                        ho_caches["signals"][c["match_id"]],
                        ho_set=ho_set,
                        non_ho_set=ho_ctx["non_heldout_set"],
                        quarantined_set=ho_ctx["quarantined_set"],
                        raw_client=raw_client,
                        token_cache=token_cache,
                        neon_tier=neon_tier,
                        guard=guard,
                    )
                    for c in br_tasks
                ]
                for fut in as_completed(futs):
                    r = fut.result()
                    done += 1
                    if not r.get("from_cache"):
                        fresh += 1
                    if done % 5 == 0 or done == len(br_tasks):
                        snap = guard.snapshot()
                        print(
                            f"  [Stage 3A] done={done}/{len(br_tasks)} (fresh={fresh}) | "
                            f"spent=${snap['spent_pricing_table_usd']:.4f} | elapsed={time.perf_counter() - t0:.1f}s",
                            flush=True,
                        )
        print(f"[Stage 3A COMPLETE] budget={guard.snapshot()}", flush=True)

    if args.stage in ("3b", "all"):
        CACHE_S3_ACTIVE_END_DIR.mkdir(parents=True, exist_ok=True)
        base_probs = _compute_frozen_base_sub_probs_ho(ho_ids, ho_caches)
        true_ties = _identify_unresolved_true_ties_ho(ho_ctx, ho_caches)
        lo = 0.50 - FROZEN_S3_AE_SUB_HALF_WIDTH
        hi = 0.50 + FROZEN_S3_AE_SUB_HALF_WIDTH

        ae_targets: list[tuple[str, str, float]] = []
        n_unc = n_tie = n_both = 0
        for mid in ho_ids:
            p = base_probs[mid]
            s3 = ho_caches["stage3_neon"].get(mid)
            already_s3_hi = s3 is not None and float(s3.get("submission_confidence", 0.0) or 0.0) >= 0.85
            in_unc = (lo <= p <= hi) and (not already_s3_hi)
            in_tie = mid in true_ties
            if in_unc or in_tie:
                reason = "both" if (in_unc and in_tie) else ("uncertain_sub" if in_unc else "unresolved_tie")
                if reason == "both":
                    n_both += 1
                elif reason == "uncertain_sub":
                    n_unc += 1
                else:
                    n_tie += 1
                ae_targets.append((mid, reason, p))

        print(
            f"[Stage 3B Active-Ending] targets={len(ae_targets)}/103 "
            f"(unc_sub={n_unc}, tie={n_tie}, both={n_both}, half_w={FROZEN_S3_AE_SUB_HALF_WIDTH:.2f}) "
            f"| spent=${guard.spent_pricing_table_usd:.4f} / ${guard.max_budget_usd:.2f}",
            flush=True,
        )
        if ae_targets:
            done = 0
            fresh = 0
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [
                    pool.submit(
                        _verify_one_active_ending_ho,
                        mid,
                        gold[mid],
                        ho_caches["signals"][mid],
                        float(
                            (ho_caches["s2_timelines"][mid].get("submission_features") or {}).get(
                                "t_last_active", 300.0
                            )
                        ),
                        reason,
                        p_sub,
                        ho_set=ho_set,
                        non_ho_set=ho_ctx["non_heldout_set"],
                        quarantined_set=ho_ctx["quarantined_set"],
                        raw_client=raw_client,
                        token_cache=token_cache,
                        neon_tier=neon_tier,
                        guard=guard,
                    )
                    for mid, reason, p_sub in ae_targets
                ]
                for fut in as_completed(futs):
                    r = fut.result()
                    done += 1
                    if not r.get("from_cache"):
                        fresh += 1
                    if done % 5 == 0 or done == len(ae_targets):
                        snap = guard.snapshot()
                        print(
                            f"  [Stage 3B] done={done}/{len(ae_targets)} (fresh={fresh}) | "
                            f"spent=${snap['spent_pricing_table_usd']:.4f} | elapsed={time.perf_counter() - t0:.1f}s",
                            flush=True,
                        )
        print(f"[Stage 3B COMPLETE] budget={guard.snapshot()}", flush=True)

    print(f"[Stage 3 ALL DONE] Final budget snapshot: {guard.snapshot()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
