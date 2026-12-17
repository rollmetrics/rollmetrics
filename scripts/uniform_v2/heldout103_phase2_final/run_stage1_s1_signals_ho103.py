#!/usr/bin/env python3
"""Stage 1 (~$1.50 API): Frozen Sprint 1 Full Referee Signals on Sealed Heldout-103.

Executes strictly frozen Sprint 1 logic byte-for-byte on 103/103 unseen matches:
  - Stage 1A: Masked Endings (103/103, gemini-decision-2, Smoothcomp banner masked)
  - Stage 1B: Uncovered Advantage & Penalty Referee Strips (103/103, gemini-decision-2)
  - Stage 1C: Targeted Full-Signal 8 fps gemini-4-neon Micro-VAR (exact frozen urgency >= 3.8801)

Strict Vault Invariants:
  - 100% masked GCS MP4s (-an), all temp files & uploaded Gemini Files deleted in finally:.
  - ZERO Heldout-103 match IDs, predictions, timelines, or errors logged anywhere.
  - Thread-safe UnifiedCycleBudgetGuard strictly enforcing <= $12.00 USD cumulative cap.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from google import genai
from google.genai import types

VAULT_DIR = Path(__file__).resolve().parent
if str(VAULT_DIR) not in sys.path:
    sys.path.insert(0, str(VAULT_DIR))

from common_vault103 import (
    CACHE_S1_ADV_PEN_DIR,
    CACHE_S1_ENDINGS_DIR,
    CACHE_S1_NEON_FULL_DIR,
    FROZEN_S1_STAGE3_URG_THR,
    FX4_HELDOUT_LOCAL_DIR,
    GCS_FX4_RAW_HELDOUT,
    HARD_MAX_BUDGET_USD,
    REPO_ROOT,
    UnifiedCycleBudgetGuard,
    assert_masked_vault_uri,
    call_with_rate_limit_backoff,
    get_model_rates,
    harvest_heldout103_base_caches,
    load_heldout103_context,
)

assert VAULT_DIR.is_dir()

from common import extract_http_range_clip_frames, extract_http_range_frame
from common_heldout_step7 import load_fx4_heldout_bundle
from rollmetrics.config import get_settings
from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import extract_interaction_text
from rollmetrics.video.cv_neon_hybrid import (
    _atomic_write_json,
    _call_with_retries,
    _upload_wait_active,
)
from run_stage2_score_409 import GCSHttpHelper
from stage2a_endings_d2 import (
    ENDING_OFFSETS_SEC,
    _encode_jpg_b64,
    build_ending_decision_payload,
    compose_ending_sheets,
)
from stage2b_adv_pen_d2 import (
    _build_strip_from_crops_npz_adv_pen,
    _build_strip_from_http_range,
    build_adv_pen_decision_payload,
    select_uncovered_adv_pen_candidates,
)
from stage3_full_signal_neon_var import (
    FULL_SIGNAL_RESPONSE_SCHEMA,
    _poll_interaction,
    build_full_signal_clips,
    build_full_signal_prompt,
    render_full_signal_reel,
)
from step3_adaptive_zoom_v3 import NeonServiceTierTracker
from step6_micro_var_v4 import GcsTokenCache
from step7_blowout_runner import extract_detailed_usage
from strip_utils import encode_strip_jpeg, load_gemini_api_key

D2_MODEL = "gemini-decision-2"
NEON_MODEL = "gemini-4-neon"
_RENDER_SEM = threading.Semaphore(4)


# ---------------------------------------------------------------------------
# Stage 1A: Masked Endings (103/103, gemini-decision-2)
# ---------------------------------------------------------------------------


def _process_one_ending_ho(
    mid: str,
    rec: dict[str, Any],
    sig: dict[str, Any],
    *,
    ho_set: set[str],
    non_ho_set: set[str],
    quarantined_set: set[str],
    token_cache: GcsTokenCache,
    guard: UnifiedCycleBudgetGuard,
    get_client: Any,
    resolution: str = "high",
) -> dict[str, Any]:
    safe_uri = assert_masked_vault_uri(
        str(rec.get("gcs_masked_uri") or ""), mid, ho_set, non_ho_set, quarantined_set
    )
    out_path = CACHE_S1_ENDINGS_DIR / f"{mid}.json"
    if out_path.is_file():
        return json.loads(out_path.read_text(encoding="utf-8"))

    bundle = load_fx4_heldout_bundle(mid, rec)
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

    # Identical to Sprint 1 Stage 2A: applies uniform mask_post_match_banner on all 8 frames
    full_grid, zoom_grid = compose_ending_sheets(frames, target_ts, dur_sec, bundle["fx"])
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
                    model=D2_MODEL, input=inputs, questions=questions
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
                "split_v2": "heldout_103",
                "model": D2_MODEL,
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
            raise RuntimeError(f"Decision-2 ending call failed: {type(last_exc).__name__}")

        in_tok = int(getattr(resp.usage, "total_input_tokens", 0) or 0)
        out_tok = int(getattr(resp.usage, "total_output_tokens", 0) or 0)
        cost_usd = guard.record_call(
            model=D2_MODEL,
            input_tokens=in_tok,
            output_tokens=out_tok,
            service_tier="standard",
            stage="stage1a_endings",
            tag="vault_s1a_endings_d2",
            split_v2="heldout_103",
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
        "split_v2": "heldout_103",
        "model": D2_MODEL,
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


def run_stage1a(
    ho_ctx: dict[str, Any],
    base_caches: dict[str, Any],
    guard: UnifiedCycleBudgetGuard,
    *,
    workers: int = 8,
) -> dict[str, dict[str, Any]]:
    CACHE_S1_ENDINGS_DIR.mkdir(parents=True, exist_ok=True)
    ho_ids: list[str] = list(ho_ctx["heldout_ids"])
    pending = [m for m in ho_ids if not (CACHE_S1_ENDINGS_DIR / f"{m}.json").is_file()]
    print(
        f"[Stage 1A Endings] total=103 | cached={103 - len(pending)} | pending={len(pending)} "
        f"| spent=${guard.spent_pricing_table_usd:.4f} / ${guard.max_budget_usd:.2f}",
        flush=True,
    )
    if pending:
        api_key = load_gemini_api_key(REPO_ROOT)
        token_cache = GcsTokenCache()
        tl = threading.local()

        def _get_client() -> genai.Client:
            c = getattr(tl, "client", None)
            if c is None:
                c = genai.Client(
                    api_key=api_key, http_options={"api_version": "v1beta", "timeout": 120_000}
                )
                tl.client = c
            return c

        lock = threading.Lock()
        done = 0
        t0 = time.perf_counter()

        def _run_one(mid: str) -> None:
            nonlocal done
            _process_one_ending_ho(
                mid,
                ho_ctx["gold_by_id"][mid],
                base_caches["signals"][mid],
                ho_set=ho_ctx["heldout_set"],
                non_ho_set=ho_ctx["non_heldout_set"],
                quarantined_set=ho_ctx["quarantined_set"],
                token_cache=token_cache,
                guard=guard,
                get_client=_get_client,
                resolution="high",
            )
            with lock:
                done += 1
                if done % 20 == 0 or done == len(pending):
                    snap = guard.snapshot()
                    print(
                        f"  [Stage 1A] done={done}/{len(pending)} | spent=${snap['spent_pricing_table_usd']:.4f} "
                        f"| elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_one, mid) for mid in pending]
            for f in concurrent.futures.as_completed(futs):
                f.result()

    out = {m: json.loads((CACHE_S1_ENDINGS_DIR / f"{m}.json").read_text(encoding="utf-8")) for m in ho_ids}
    n_ok = sum(1 for d in out.values() if d.get("status") == "ok")
    cost_1a = sum(float(d.get("cost_usd", 0.0) or 0.0) for d in out.values())
    print(
        f"[Stage 1A COMPLETE] cached={len(out)}/103 (ok={n_ok}) | stage1a_cost=${cost_1a:.4f} "
        f"| cum_spend=${guard.spent_pricing_table_usd:.4f}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Stage 1B: Uncovered Advantage & Penalty Referee Strips (103/103, Decision 2)
# ---------------------------------------------------------------------------


def _process_one_adv_pen_ho(
    mid: str,
    rec: dict[str, Any],
    sig: dict[str, Any],
    *,
    ho_set: set[str],
    non_ho_set: set[str],
    quarantined_set: set[str],
    gcs: GCSHttpHelper,
    token_cache: GcsTokenCache,
    guard: UnifiedCycleBudgetGuard,
    get_client: Any,
    max_strips: int = 8,
    resolution: str = "high",
) -> dict[str, Any]:
    safe_uri = assert_masked_vault_uri(
        str(rec.get("gcs_masked_uri") or ""), mid, ho_set, non_ho_set, quarantined_set
    )
    out_path = CACHE_S1_ADV_PEN_DIR / f"{mid}.json"
    if out_path.is_file():
        return json.loads(out_path.read_text(encoding="utf-8"))

    cands = select_uncovered_adv_pen_candidates(sig, max_strips=max_strips)
    if not cands:
        doc = {
            "match_id": mid,
            "split_v2": "heldout_103",
            "model": D2_MODEL,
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
    crop_bytes = gcs.download_bytes(f"{GCS_FX4_RAW_HELDOUT}/{mid}/crops.npz")
    feat_path = FX4_HELDOUT_LOCAL_DIR / mid / "features.npz"
    with np.load(feat_path, allow_pickle=False) as fz:
        farrs = {k: fz[k] for k in ("r_ps", "dr_ps") if k in fz.files}

    bundle: dict[str, Any] | None = None
    kept_strips: list[dict[str, Any]] = []
    with np.load(io.BytesIO(crop_bytes), allow_pickle=False) as cz:
        for cand in cands:
            s_idx = len(kept_strips)
            strip_img, info = _build_strip_from_crops_npz_adv_pen(
                cz, farrs, strip_idx=s_idx, cand=cand
            )
            if strip_img is None:
                if bundle is None:
                    bundle = load_fx4_heldout_bundle(mid, rec)
                strip_img, info = _build_strip_from_http_range(
                    safe_uri, bundle, token_cache, strip_idx=s_idx, cand=cand
                )
            if strip_img is None:
                continue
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
            "split_v2": "heldout_103",
            "model": D2_MODEL,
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
                    model=D2_MODEL, input=inputs, questions=questions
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
                raise RuntimeError(f"Decision-2 adv/pen call failed: {type(last_exc).__name__}")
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
                            model=D2_MODEL, input=one_in, questions=one_q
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
            model=D2_MODEL,
            input_tokens=in_tok,
            output_tokens=out_tok,
            service_tier="standard",
            stage="stage1b_adv_pen",
            tag="vault_s1b_adv_pen_d2",
            split_v2="heldout_103",
            reserved_usd=reserved,
        )
    except Exception:
        guard.release(reserved)
        raise

    doc = {
        "match_id": mid,
        "split_v2": "heldout_103",
        "model": D2_MODEL,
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


def run_stage1b(
    ho_ctx: dict[str, Any],
    base_caches: dict[str, Any],
    guard: UnifiedCycleBudgetGuard,
    *,
    workers: int = 8,
) -> dict[str, dict[str, Any]]:
    CACHE_S1_ADV_PEN_DIR.mkdir(parents=True, exist_ok=True)
    ho_ids: list[str] = list(ho_ctx["heldout_ids"])
    pending = [m for m in ho_ids if not (CACHE_S1_ADV_PEN_DIR / f"{m}.json").is_file()]
    print(
        f"[Stage 1B Adv/Pen] total=103 | cached={103 - len(pending)} | pending={len(pending)} "
        f"| spent=${guard.spent_pricing_table_usd:.4f} / ${guard.max_budget_usd:.2f}",
        flush=True,
    )
    if pending:
        api_key = load_gemini_api_key(REPO_ROOT)
        gcs = GCSHttpHelper()
        token_cache = GcsTokenCache()
        tl = threading.local()

        def _get_client() -> genai.Client:
            c = getattr(tl, "client", None)
            if c is None:
                c = genai.Client(
                    api_key=api_key, http_options={"api_version": "v1beta", "timeout": 120_000}
                )
                tl.client = c
            return c

        lock = threading.Lock()
        done = 0
        t0 = time.perf_counter()

        def _run_one(mid: str) -> None:
            nonlocal done
            _process_one_adv_pen_ho(
                mid,
                ho_ctx["gold_by_id"][mid],
                base_caches["signals"][mid],
                ho_set=ho_ctx["heldout_set"],
                non_ho_set=ho_ctx["non_heldout_set"],
                quarantined_set=ho_ctx["quarantined_set"],
                gcs=gcs,
                token_cache=token_cache,
                guard=guard,
                get_client=_get_client,
                max_strips=8,
                resolution="high",
            )
            with lock:
                done += 1
                if done % 20 == 0 or done == len(pending):
                    snap = guard.snapshot()
                    print(
                        f"  [Stage 1B] done={done}/{len(pending)} | spent=${snap['spent_pricing_table_usd']:.4f} "
                        f"| elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_one, mid) for mid in pending]
                for f in concurrent.futures.as_completed(futs):
                    f.result()
        finally:
            gcs.close()

    out = {m: json.loads((CACHE_S1_ADV_PEN_DIR / f"{m}.json").read_text(encoding="utf-8")) for m in ho_ids}
    n_strips = sum(int(d.get("n_strips", 0) or 0) for d in out.values())
    cost_1b = sum(float(d.get("cost_usd", 0.0) or 0.0) for d in out.values())
    print(
        f"[Stage 1B COMPLETE] cached={len(out)}/103 | total_strips={n_strips} "
        f"| stage1b_cost=${cost_1b:.4f} | cum_spend=${guard.spent_pricing_table_usd:.4f}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Stage 1C: Targeted Full-Signal 8 fps gemini-4-neon Micro-VAR (Frozen Trigger)
# ---------------------------------------------------------------------------


def select_stage1c_frozen_targets_ho(
    ho_ids: list[str],
    signals: dict[str, dict[str, Any]],
    endings_by_mid: dict[str, dict[str, Any]],
    adv_pen_by_mid: dict[str, dict[str, Any]],
    *,
    urg_thr: float = FROZEN_S1_STAGE3_URG_THR,
) -> tuple[list[str], dict[str, int]]:
    """Exact frozen Sprint 1 Stage 3 zero-GT causal trigger applied cold to Heldout-103."""
    c_pen = c_sub = c_tie_adv = c_raw = 0
    selected: list[tuple[float, str]] = []

    for mid in ho_ids:
        sig = signals[mid]
        ed = endings_by_mid.get(mid) or {}
        ap = adv_pen_by_mid.get(mid) or {}

        ap_eps = list(ap.get("episodes") or [])
        max_pen_s2 = max((float(e.get("is_penalty_noul", 0.0) or 0.0) for e in ap_eps), default=0.0)
        max_pen_s6b = max(
            (float(e.get("p_pen", 0.0) or 0.0) for e in (sig.get("d2_pen_eps") or [])), default=0.0
        )
        max_pen_fx4 = max(
            (
                float(cl.get("p_top3", 0.0) or 0.0)
                for cl in (sig.get("fx4_pen_clusters") or [])
                if int(cl.get("n_samples", 1)) >= 2
            ),
            default=0.0,
        )
        trig_pen = (max_pen_fx4 >= 0.80) or (max_pen_s2 >= 0.65) or (max_pen_s6b >= 0.60)

        p_sub = float(ed.get("is_submission_noul", 0.5) or 0.5)
        p_win_seen = 1.0 - float(
            (ed.get("winner_hand_raised_probs") or {}).get("no_winner_raise_visible", 1.0) or 1.0
        )
        dur_r = float(sig.get("dur_over_nominal", 1.0) or 1.0)
        trig_sub_unc = (
            (0.25 <= p_sub <= 0.72)
            or (p_win_seen >= 0.55 and dur_r >= 0.88)
            or (p_win_seen < 0.35 and dur_r <= 0.65)
        )

        pts = sig["pts_s7_champ"]
        pts_tied = int(pts[0]) == int(pts[1])
        n_unc_adv = sum(
            1 for e in ap_eps if 0.30 <= float(e.get("is_advantage_noul", 0.0) or 0.0) <= 0.85
        )
        max_adv_fx4 = max(
            (
                float(cl.get("p_top3", 0.0) or 0.0)
                for cl in (sig.get("fx4_adv_clusters") or [])
                if int(cl.get("n_samples", 1)) >= 2
            ),
            default=0.0,
        )
        trig_tie_adv = pts_tied and ((n_unc_adv >= 1) or (max_adv_fx4 >= 0.80))

        if trig_pen:
            c_pen += 1
        if trig_sub_unc:
            c_sub += 1
        if trig_tie_adv:
            c_tie_adv += 1

        if trig_pen or trig_sub_unc or trig_tie_adv:
            c_raw += 1
            urgency = (
                (2.8 if trig_pen else 0.0)
                + (2.2 if trig_tie_adv else 0.0)
                + (1.4 if trig_sub_unc else 0.0)
                + 0.6 * max(max_pen_fx4, max_pen_s2, max_pen_s6b)
                + 0.3 * (1.0 - abs(p_sub - 0.5) * 2.0)
            )
            if urgency >= urg_thr - 1e-9:
                selected.append((urgency, mid))

    selected.sort(key=lambda x: (-x[0], x[1]))
    sel_ids = [m for _, m in selected]
    counts = {
        "n_split": len(ho_ids),
        "raw_triggered": c_raw,
        "trig_pen": c_pen,
        "trig_sub_unc": c_sub,
        "trig_tie_adv": c_tie_adv,
        "selected_at_frozen_urg": len(sel_ids),
    }
    return sel_ids, counts


def _run_one_full_signal_neon_ho(
    mid: str,
    rec: dict[str, Any],
    sig: dict[str, Any],
    d2_ap_doc: dict[str, Any] | None,
    zoom_doc: dict[str, Any] | None,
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
    cache_path = CACHE_S1_NEON_FULL_DIR / f"{mid}.json"
    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        d["from_cache"] = True
        return d

    bundle = load_fx4_heldout_bundle(mid, rec)
    clips = build_full_signal_clips(sig, d2_ap_doc, zoom_doc, bundle, max_total_sec=42.0)

    in_rate, out_rate = get_model_rates(NEON_MODEL)
    est_frames = round(sum(float(c["duration_sec"]) for c in clips) * 8.0) + max(0, len(clips) - 1) * 2
    est_in = est_frames * 285.0 + 3000.0
    reserve_usd = max(0.06, 0.55 * ((est_in / 1e6) * in_rate + (3500.0 / 1e6) * out_rate))
    res_amt = guard.reserve(reserve_usd)
    released = False
    t_m0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="rm_vault_s1c_") as td:
        tmp_dir = Path(td)
        reel_path = tmp_dir / "full_signal_8fps.mp4"
        up_name = ""
        try:
            with _RENDER_SEM:
                vmeta = render_full_signal_reel(
                    safe_uri,
                    reel_path,
                    tmp_dir,
                    bundle,
                    clips,
                    token_cache,
                    smoke_save_dir=None,
                    smoke_prefix="",
                )

            t_up0 = time.perf_counter()
            uploaded = call_with_rate_limit_backoff(
                lambda: _upload_wait_active(raw_client, reel_path), label="stage1c_upload"
            )
            upload_sec = time.perf_counter() - t_up0
            up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
            up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

            prompt = build_full_signal_prompt(sig, rec, clips)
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
                    "max_output_tokens": 8192,
                },
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": FULL_SIGNAL_RESPONSE_SCHEMA,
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
                        label=f"stage1c_{tier_try}",
                    )
                    inter = _poll_interaction(
                        raw_client,
                        inter_obj,
                        tier_try=tier_try,
                        timeout_sec=320.0 if tier_try == "flex" else 420.0,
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
                        neon_tier.report_flex_failure(f"vault_s1c: {type(exc).__name__}", hard_error=hard)
                        continue
                    raise

            if inter is None:
                assert last_exc is not None
                raise last_exc

            api_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
            raw_text = extract_interaction_text(inter)
            parsed = parse_json_lenient(raw_text)
            if not isinstance(parsed, dict):
                parsed = {}
            usage = extract_detailed_usage(inter)
            cost_usd = guard.record_call(
                model=NEON_MODEL,
                input_tokens=int(usage["billable_input_tokens"]),
                output_tokens=int(usage["total_output_tokens"]),
                thought_tokens=int(usage["total_thought_tokens"]),
                service_tier=actual_tier,
                stage="stage1c_neon_full",
                tag="vault_s1c_neon_full",
                split_v2="heldout_103",
                reserved_usd=res_amt,
            )
            released = True

            result = {
                "match_id": mid,
                "split_v2": "heldout_103",
                "model": NEON_MODEL,
                "service_tier": actual_tier,
                "tag": "vault_s1c_neon_full",
                "clips": clips,
                "video_meta": vmeta,
                "upload_sec": round(upload_sec, 2),
                "api_latency_ms": api_ms,
                "wall_ms": round((time.perf_counter() - t_m0) * 1000.0, 1),
                "usage": usage,
                "pricing_table_cost_usd": cost_usd,
                "points_events": list(parsed.get("points_events") or []),
                "advantage_events": list(parsed.get("advantage_events") or []),
                "penalty_events": list(parsed.get("penalty_events") or []),
                "submission_detected": bool(parsed.get("submission_detected", False)),
                "submission_confidence": float(parsed.get("submission_confidence", 0.5) or 0.5),
                "end_method": str(parsed.get("end_method") or "unclear"),
                "winner_side_armband": str(parsed.get("winner_side_armband") or "unclear"),
                "audit_notes": str(parsed.get("audit_notes") or ""),
                "from_cache": False,
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(cache_path, result)
            return result
        finally:
            if not released:
                guard.release(res_amt)
            if up_name:
                with contextlib.suppress(Exception):
                    raw_client.files.delete(name=up_name)
            with contextlib.suppress(OSError):
                reel_path.unlink(missing_ok=True)


def run_stage1c(
    ho_ctx: dict[str, Any],
    base_caches: dict[str, Any],
    endings_by_mid: dict[str, dict[str, Any]],
    adv_pen_by_mid: dict[str, dict[str, Any]],
    guard: UnifiedCycleBudgetGuard,
    *,
    workers: int = 6,
) -> dict[str, int]:
    CACHE_S1_NEON_FULL_DIR.mkdir(parents=True, exist_ok=True)
    ho_ids: list[str] = list(ho_ctx["heldout_ids"])
    selected_ids, counts = select_stage1c_frozen_targets_ho(
        ho_ids,
        base_caches["signals"],
        endings_by_mid,
        adv_pen_by_mid,
        urg_thr=FROZEN_S1_STAGE3_URG_THR,
    )
    pending = [m for m in selected_ids if not (CACHE_S1_NEON_FULL_DIR / f"{m}.json").is_file()]
    print(
        f"[Stage 1C Neon Full-Signal] frozen_urg>={FROZEN_S1_STAGE3_URG_THR:.4f} | "
        f"counts={counts} | cached={len(selected_ids) - len(pending)} | pending={len(pending)} "
        f"| spent=${guard.spent_pricing_table_usd:.4f} / ${guard.max_budget_usd:.2f}",
        flush=True,
    )
    if pending:
        settings = get_settings()
        raw_client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(api_version="v1beta", timeout=300_000),
        )
        token_cache = GcsTokenCache()
        neon_tier = NeonServiceTierTracker(raw_client, initial_tier="flex")
        lock = threading.Lock()
        done = 0
        t0 = time.perf_counter()

        def _run_one(mid: str) -> None:
            nonlocal done
            _run_one_full_signal_neon_ho(
                mid,
                ho_ctx["gold_by_id"][mid],
                base_caches["signals"][mid],
                adv_pen_by_mid.get(mid),
                base_caches["zoom_docs"].get(mid),
                ho_set=ho_ctx["heldout_set"],
                non_ho_set=ho_ctx["non_heldout_set"],
                quarantined_set=ho_ctx["quarantined_set"],
                raw_client=raw_client,
                token_cache=token_cache,
                neon_tier=neon_tier,
                guard=guard,
            )
            with lock:
                done += 1
                if done % 5 == 0 or done == len(pending):
                    snap = guard.snapshot()
                    print(
                        f"  [Stage 1C] done={done}/{len(pending)} | spent=${snap['spent_pricing_table_usd']:.4f} "
                        f"| remaining=${snap['remaining_usd']:.4f} | elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_one, mid) for mid in pending]
            for f in concurrent.futures.as_completed(futs):
                f.result()

    n_cached = sum(1 for m in selected_ids if (CACHE_S1_NEON_FULL_DIR / f"{m}.json").is_file())
    print(
        f"[Stage 1C COMPLETE] cached={n_cached}/{len(selected_ids)} | budget={guard.snapshot()}",
        flush=True,
    )
    return counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("1a", "1b", "1c", "all"), default="all")
    ap.add_argument("--d2-workers", type=int, default=8)
    ap.add_argument("--neon-workers", type=int, default=6)
    ap.add_argument("--budget-cap", type=float, default=HARD_MAX_BUDGET_USD)
    args = ap.parse_args()

    ho_ctx = load_heldout103_context(verify_hero_baseline=True)
    base_caches = harvest_heldout103_base_caches(ho_ctx)
    guard = UnifiedCycleBudgetGuard(max_budget_usd=args.budget_cap)

    endings: dict[str, dict[str, Any]] = {}
    adv_pen: dict[str, dict[str, Any]] = {}

    if args.stage in ("1a", "all"):
        endings = run_stage1a(ho_ctx, base_caches, guard, workers=args.d2_workers)
    elif CACHE_S1_ENDINGS_DIR.is_dir():
        endings = {
            m: json.loads((CACHE_S1_ENDINGS_DIR / f"{m}.json").read_text(encoding="utf-8"))
            for m in ho_ctx["heldout_ids"]
            if (CACHE_S1_ENDINGS_DIR / f"{m}.json").is_file()
        }

    if args.stage in ("1b", "all"):
        adv_pen = run_stage1b(ho_ctx, base_caches, guard, workers=args.d2_workers)
    elif CACHE_S1_ADV_PEN_DIR.is_dir():
        adv_pen = {
            m: json.loads((CACHE_S1_ADV_PEN_DIR / f"{m}.json").read_text(encoding="utf-8"))
            for m in ho_ctx["heldout_ids"]
            if (CACHE_S1_ADV_PEN_DIR / f"{m}.json").is_file()
        }

    if args.stage in ("1c", "all"):
        assert len(endings) == 103, f"Expected 103 Stage 1A endings, got {len(endings)}"
        assert len(adv_pen) == 103, f"Expected 103 Stage 1B adv/pen, got {len(adv_pen)}"
        run_stage1c(ho_ctx, base_caches, endings, adv_pen, guard, workers=args.neon_workers)

    print(f"[Stage 1 ALL DONE] Final budget snapshot: {guard.snapshot()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
