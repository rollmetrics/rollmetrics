#!/usr/bin/env python3
"""Stage 3 (~$2-$3 API): Frozen Step 6A (V4-A + V4-B Direct HTTP-Range 8 fps Blind Micro-VAR) on Heldout-103.

Computes the exact frozen Step 6A trigger set (select_step6_v4_targets with max_combined=103 so
zero targets are truncated) on Heldout-103 and runs direct HTTP-Range 8 fps Blind Micro-VAR
(gemini-4-neon, high res, low thinking, max_total_sec=38.0, flex with standard fallback).

Hard Integrity & Safety Invariants:
  - 100% masked GCS URIs ("masked" in uri and "raw.mp4" not in uri), audio stripped (-an).
  - Deletes ALL local temp MP4s and ALL uploaded Gemini Files inside finally: blocks.
  - Tracks EVERY Gemini call (including failed retries) in UnifiedCycleBudgetGuard (<= $18.50).
  - Prints ONLY split-blind counters (ZERO Heldout-103 match IDs, predictions, or errors printed!).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

HO7_DIR = Path(__file__).resolve().parent
UNIFORM_DIR = HO7_DIR.parent
REPO_ROOT = HO7_DIR.parents[4]

for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    UNIFORM_DIR,
    UNIFORM_DIR / "heldout103_oneshot",
    UNIFORM_DIR / "step3_adaptive_zoom_v3",
    UNIFORM_DIR / "step4_micro_var",
    UNIFORM_DIR / "step6_v4_vlm",
    UNIFORM_DIR / "step7_agentic_blowout",
    HO7_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common_heldout_step7 import (
    CACHE_STEP4_MICRO_VAR_DIR,
    CACHE_STEP6A_DIR,
    HARD_MAX_BUDGET_USD,
    UnifiedCycleBudgetGuard,
    assert_masked_heldout_record,
    get_model_rates,
    load_cached_json_map,
    load_fx4_heldout_bundle,
    load_heldout103_context,
)
from rollmetrics.config import get_settings
from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import extract_interaction_text
from rollmetrics.video.cv_neon_hybrid import (
    _TERMINAL_POLL_STATUSES,
    _atomic_write_json,
    _call_with_retries,
    _interaction_field,
    _upload_wait_active,
    sum_event_points,
)
from run_stage3b_micro_var_heldout103 import (
    load_heldout_episode_signals,
    load_heldout_zoom_v3_docs,
    select_heldout_micro_var_targets,
)
from step3_adaptive_zoom_v3 import NeonServiceTierTracker, _enforce_ibjjf_no_one
from step4_micro_var import (
    MICRO_VAR_RESPONSE_SCHEMA,
    build_micro_var_prompt,
    normalize_micro_var_events,
)
from step6_micro_var_v4 import (
    GcsTokenCache,
    build_v4_evidence_windows,
    render_v4_micro_var_reel,
    select_step6_v4_targets,
)
from step7_blowout_runner import extract_detailed_usage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("google_genai").setLevel(logging.WARNING)
logger = logging.getLogger("stage3_step6a_ho")

_RENDER_SEM = threading.Semaphore(4)
V4_HO_PREDS_JSON = HO7_DIR / "heldout_103_cold_predictions_v4.json"


def _poll_neon_interaction(
    raw_client: Any,
    inter_obj: Any,
    *,
    tier_try: str,
    model: str,
    stage: str,
    tag: str,
    guard: UnifiedCycleBudgetGuard,
    timeout_sec: float = 360.0,
) -> Any:
    st_cur = str(_interaction_field(inter_obj, "status") or "").strip().lower()
    cid = str(_interaction_field(inter_obj, "id") or "").strip()
    dl_cur = time.monotonic() + float(timeout_sec)
    poll_dt = 5.0 if tier_try == "flex" else 3.0
    while st_cur and st_cur != "completed" and cid:
        if st_cur in _TERMINAL_POLL_STATUSES or st_cur == "incomplete":
            u_fail = extract_detailed_usage(inter_obj)
            if u_fail["billable_input_tokens"] > 0 or u_fail["billable_output_tokens"] > 0:
                guard.record_call(
                    model=model,
                    usage_info=u_fail,
                    service_tier=tier_try,
                    stage=stage,
                    tag=f"{tag}_failed_{st_cur}",
                    reserved_usd=0.0,
                    status=st_cur,
                )
            err_info = _interaction_field(inter_obj, "error")
            raise RuntimeError(f"interaction {cid} status={st_cur} err={err_info}")
        if time.monotonic() >= dl_cur:
            with contextlib.suppress(Exception):
                raw_client.interactions.cancel(id=cid)
            raise TimeoutError(f"interaction {cid} ({tier_try}) timed out after {timeout_sec:.0f}s")
        time.sleep(poll_dt)
        inter_obj = _call_with_retries(lambda _id=cid: raw_client.interactions.get(id=_id))
        st_cur = str(_interaction_field(inter_obj, "status") or "").strip().lower()
    return inter_obj


def invoke_neon_reel_call(
    raw_client: Any,
    *,
    up_uri: str,
    prompt: str,
    guard: UnifiedCycleBudgetGuard,
    model: str,
    resolution: str,
    thinking_level: str,
    stage: str,
    tag: str,
    neon_tier: NeonServiceTierTracker,
    reserved_usd: float,
) -> dict[str, Any]:
    video_input: dict[str, Any] = {
        "type": "video",
        "uri": up_uri,
        "mime_type": "video/mp4",
        "processing": {"fps": 4.0, "content_layers": ["frames"]},
        "resolution": resolution,
    }
    base_kwargs: dict[str, Any] = {
        "model": model,
        "input": [video_input, {"type": "text", "text": prompt}],
        "generation_config": {
            "temperature": 0.1,
            "thinking_level": thinking_level,
            "max_output_tokens": 16384,
        },
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": MICRO_VAR_RESPONSE_SCHEMA,
        },
        "background": True,
    }

    cur_t = neon_tier.current_tier()
    tiers_plan: tuple[str, ...] = ("flex", "standard") if cur_t == "flex" else ("standard",)

    inter = None
    actual_tier = "standard"
    t_api0 = time.perf_counter()
    last_exc: Exception | None = None

    for tier_try in tiers_plan:
        call_kw = dict(base_kwargs)
        if tier_try == "flex":
            call_kw["service_tier"] = "flex"
        try:
            inter_obj = None
            for act_try in range(4):
                try:
                    inter_obj = _call_with_retries(
                        lambda _kw=call_kw: raw_client.interactions.create(**_kw)
                    )
                    break
                except Exception as exc_act:
                    if "not in an active state" in str(exc_act).lower() and act_try < 3:
                        time.sleep(3.0 * (act_try + 1))
                        continue
                    raise
            assert inter_obj is not None
            inter = _poll_neon_interaction(
                raw_client,
                inter_obj,
                tier_try=tier_try,
                model=model,
                stage=stage,
                tag=tag,
                guard=guard,
                timeout_sec=360.0 if tier_try == "flex" else 480.0,
            )
            actual_tier = tier_try
            if tier_try == "flex":
                neon_tier.report_flex_success()
            break
        except Exception as exc:
            last_exc = exc
            if tier_try == "flex":
                msg_l = str(exc).lower()
                hard_err = (
                    ("503" in msg_l)
                    or ("unavailable" in msg_l)
                    or ("exhausted" in msg_l)
                    or ("400" in msg_l)
                )
                neon_tier.report_flex_failure(f"{stage}: {type(exc).__name__}", hard_error=hard_err)
                continue
            raise

    if inter is None:
        assert last_exc is not None
        raise last_exc

    api_lat_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
    raw_text = extract_interaction_text(inter)
    parsed = parse_json_lenient(raw_text)
    usage_info = extract_detailed_usage(inter)
    cost_usd = guard.record_call(
        model=model,
        usage_info=usage_info,
        service_tier=actual_tier,
        stage=stage,
        tag=tag,
        reserved_usd=reserved_usd,
        status="completed",
    )
    return {
        "model": model,
        "resolution": resolution,
        "thinking_level": thinking_level,
        "service_tier": actual_tier,
        "api_latency_ms": api_lat_ms,
        "usage": usage_info,
        "pricing_table_cost_usd": cost_usd,
        "parsed": parsed,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model", type=str, default="gemini-4-neon")
    ap.add_argument("--resolution", type=str, default="high")
    ap.add_argument("--thinking-level", type=str, default="low")
    ap.add_argument("--max-total-sec", type=float, default=38.0)
    ap.add_argument("--max-budget-usd", type=float, default=HARD_MAX_BUDGET_USD)
    args = ap.parse_args()

    CACHE_STEP6A_DIR.mkdir(parents=True, exist_ok=True)
    ho_ctx = load_heldout103_context(verify_hero_baseline=True)
    ho_ids: list[str] = list(ho_ctx["heldout_ids"])
    ho_set: set[str] = set(ho_ids)
    gold = ho_ctx["gold_by_id"]
    hero_map = ho_ctx["hero_map"]

    zoom_docs = load_heldout_zoom_v3_docs(ho_ids)
    eps_by_mid, _vlm_mode = load_heldout_episode_signals(ho_ids, allow_s3_fallback=False)
    s4_targets, _ = select_heldout_micro_var_targets(
        ho_ids, zoom_docs, hero_map, eps_by_mid, th_b=0.65, th_c=0.25, gap_sec=6.0
    )
    s4_docs = load_cached_json_map(CACHE_STEP4_MICRO_VAR_DIR, ho_set, require_points=True)
    v4_preds = json.loads(V4_HO_PREDS_JSON.read_text(encoding="utf-8"))["fast_cv_v4_pure_cv"]
    assert len(v4_preds) == 103

    # Exact frozen Step 6A trigger selector with max_combined=103 so 0 Heldout targets are truncated
    targets6, trig6_sum = select_step6_v4_targets(
        ho_ids, [], zoom_docs, hero_map, s4_docs, s4_targets, v4_preds, max_combined=103
    )
    assert not trig6_sum["pruned_for_cap"]
    target_ids = [m for m in ho_ids if m in targets6]
    pending = [m for m in target_ids if not (CACHE_STEP6A_DIR / f"{m}.json").is_file()]

    guard = UnifiedCycleBudgetGuard(max_budget_usd=args.max_budget_usd)
    print(
        f"[stage3_step6a_ho] triggers={len(target_ids)} "
        f"(V4-A={trig6_sum['combined_v4a']}, V4-B={trig6_sum['combined_v4b']}) | "
        f"cached={len(target_ids) - len(pending)} | pending={len(pending)} | "
        f"cum_spend=${guard.spent_pricing_table_usd:.4f} | cap=${guard.max_budget_usd:.2f}",
        flush=True,
    )
    if not pending:
        print("[stage3_step6a_ho] All triggered Heldout-103 Step 6A matches already cached!", flush=True)
        return 0

    api_key = os.environ.get("GEMINI_API_KEY") or get_settings().gemini_api_key
    assert api_key, "GEMINI_API_KEY required"

    token_cache = GcsTokenCache(ttl_sec=2400.0)
    probe_client = genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1beta"))
    neon_tier = NeonServiceTierTracker(probe_client, initial_tier="flex")
    tl = threading.local()

    def _get_client() -> genai.Client:
        c = getattr(tl, "client", None)
        if c is None:
            c = genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1beta"))
            tl.client = c
        return c

    in_rate, out_rate = get_model_rates(args.model)
    lock = threading.Lock()
    done_cnt = 0
    t_wall0 = time.perf_counter()

    def _run_one(mid: str) -> None:
        nonlocal done_cnt
        rec = gold[mid]
        safe_uri = assert_masked_heldout_record(
            rec, ho_ctx["heldout_set"], ho_ctx["non_heldout_set"], ho_ctx["quarantined_set"]
        )
        cache_path = CACHE_STEP6A_DIR / f"{mid}.json"
        if cache_path.is_file():
            with lock:
                done_cnt += 1
            return

        bundle = load_fx4_heldout_bundle(mid, rec)
        clips = build_v4_evidence_windows(
            zoom_docs[mid], v4_preds[mid], bundle, max_total_sec=float(args.max_total_sec)
        )
        est_frames = round(sum(float(c["duration_sec"]) for c in clips) * 8.0) + max(0, len(clips) - 1) * 2
        est_in = est_frames * (285.0 if args.resolution == "high" else 90.0) + 2500.0
        reserve_usd = max(0.06, (est_in / 1e6) * in_rate + (4500.0 / 1e6) * out_rate)
        res_amt = guard.reserve(reserve_usd)
        released = False
        t_m0 = time.perf_counter()
        raw_client = _get_client()

        with tempfile.TemporaryDirectory(prefix="rm_ho_s6a_") as td:
            tmp_dir = Path(td)
            reel_path = tmp_dir / "micro_var_v4_8fps_reel.mp4"
            up_name = ""
            try:
                with _RENDER_SEM:
                    vmeta = render_v4_micro_var_reel(
                        safe_uri,
                        reel_path,
                        tmp_dir,
                        bundle,
                        clips,
                        token_cache,
                        decode_fps=8,
                        container_fps=4,
                        divider_frames=2,
                    )

                t_up0 = time.perf_counter()
                uploaded = _upload_wait_active(raw_client, reel_path)
                upload_sec = time.perf_counter() - t_up0
                up_name = (
                    uploaded.get("name")
                    if isinstance(uploaded, dict)
                    else getattr(uploaded, "name", "")
                )
                up_uri = (
                    uploaded.get("uri")
                    if isinstance(uploaded, dict)
                    else getattr(uploaded, "uri", "")
                )

                prompt = build_micro_var_prompt(bundle, zoom_docs[mid], clips)
                call_out = invoke_neon_reel_call(
                    raw_client,
                    up_uri=up_uri,
                    prompt=prompt,
                    guard=guard,
                    model=args.model,
                    resolution=args.resolution,
                    thinking_level=args.thinking_level,
                    stage="stage3_step6a",
                    tag="step6a_micro_var_8fps",
                    neon_tier=neon_tier,
                    reserved_usd=res_amt,
                )
                released = True

                parsed = call_out["parsed"]
                events = normalize_micro_var_events(
                    parsed, float(bundle["duration_sec"]), clips, dedup_window_sec=2.5
                )
                pa, pb = _enforce_ibjjf_no_one(*sum_event_points(events))
                ti = targets6[mid]
                result = {
                    "match_id": mid,
                    "split_v2": "heldout_103",
                    "wave": "step6_v4_micro_var_8fps",
                    "mode": f"uniform_step6_v4_8fps_{args.resolution}_{args.thinking_level}",
                    "gcs_masked_uri": safe_uri,
                    "model": call_out["model"],
                    "resolution": call_out["resolution"],
                    "thinking_level": call_out["thinking_level"],
                    "trigger_info": {
                        "trig_v4a": bool(ti["trig_v4a"]),
                        "trig_v4b": bool(ti["trig_v4b"]),
                        "trigger_kind": str(ti["trigger_kind"]),
                        "l1_dist_v4": float(ti["l1_dist_v4"]),
                        "n_v4_events": int(ti["n_v4_events"]),
                    },
                    "clips": clips,
                    "video_meta": vmeta,
                    "upload_sec": round(upload_sec, 3),
                    "service_tier": call_out["service_tier"],
                    "max_output_tokens": 16384,
                    "latency_ms": round((time.perf_counter() - t_m0) * 1000.0, 2),
                    "api_latency_ms": call_out["api_latency_ms"],
                    "usage": call_out["usage"],
                    "pricing_table_cost_usd": call_out["pricing_table_cost_usd"],
                    "points_a": int(pa),
                    "points_b": int(pb),
                    "events": events,
                    "clip_verdicts": parsed.get("clip_verdicts") if isinstance(parsed, dict) else [],
                    "raw_parsed": parsed,
                    "from_cache": False,
                    "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                _atomic_write_json(cache_path, result)
            finally:
                if not released:
                    guard.release(res_amt)
                if up_name:
                    with contextlib.suppress(Exception):
                        raw_client.files.delete(name=up_name)
                with contextlib.suppress(OSError):
                    reel_path.unlink(missing_ok=True)

        with lock:
            done_cnt += 1
            if done_cnt % 5 == 0 or done_cnt == len(pending):
                print(
                    f"  [stage3_step6a_ho] done={done_cnt}/{len(pending)} "
                    f"| tier={neon_tier.current_tier()} "
                    f"| cum_spend=${guard.spent_pricing_table_usd:.4f} "
                    f"| elapsed={time.perf_counter() - t_wall0:.1f}s",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, mid) for mid in pending]
        for f in as_completed(futs):
            f.result()

    cached_now = sum(1 for m in target_ids if (CACHE_STEP6A_DIR / f"{m}.json").is_file())
    assert cached_now == len(target_ids), f"Incomplete Step 6A cache: {cached_now}/{len(target_ids)}"
    print(
        f"[stage3_step6a_ho] COMPLETE: {cached_now}/{len(target_ids)} cached "
        f"| cum_cycle_spend=${guard.spent_pricing_table_usd:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
