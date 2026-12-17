#!/usr/bin/env python3
"""Stage 4 (~$3-$4.50 API): Frozen Step 7 Arm A (uncapped_var_8fps, <=96s / 14 alarms, broad) on Heldout-103.

Computes the exact frozen Step 7 broad trigger set (max_tot >= 6 OR prev_var_trunc via
select_step7_targets(..., trigger_mode="broad")) on Heldout-103 and runs Arm A uncapped 8 fps
Micro-VAR (gemini-4-neon, high res, low thinking, max_total_sec=96.0, max_uncovered_alarms=14,
unified Zoom v3 + v4 + Decision 2 + fx4 candidate pool, 100% direct HTTP-Range).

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
    CACHE_DECISION2_DIR,
    CACHE_STEP4_MICRO_VAR_DIR,
    CACHE_STEP6A_DIR,
    CACHE_STEP7_DIR,
    HARD_MAX_BUDGET_USD,
    UnifiedCycleBudgetGuard,
    assert_masked_heldout_record,
    get_model_rates,
    load_cached_json_map,
    load_fx4_heldout_bundle,
    load_heldout103_context,
)
from rollmetrics.config import get_settings
from rollmetrics.video.cv_neon_hybrid import (
    _atomic_write_json,
    _upload_wait_active,
    sum_event_points,
)
from run_stage3_step6a_heldout103 import invoke_neon_reel_call
from run_stage3b_micro_var_heldout103 import load_heldout_zoom_v3_docs
from step3_adaptive_zoom_v3 import NeonServiceTierTracker, _enforce_ibjjf_no_one
from step4_micro_var import normalize_micro_var_events
from step6_micro_var_v4 import GcsTokenCache, render_v4_micro_var_reel
from step7_blowout_runner import (
    build_arm_a_prompt,
    build_step7_uncapped_windows,
    select_step7_targets,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("google_genai").setLevel(logging.WARNING)
logger = logging.getLogger("stage4_step7_ho")

_RENDER_SEM = threading.Semaphore(4)
V4_HO_PREDS_JSON = HO7_DIR / "heldout_103_cold_predictions_v4.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model", type=str, default="gemini-4-neon")
    ap.add_argument("--resolution", type=str, default="high")
    ap.add_argument("--thinking-level", type=str, default="low")
    ap.add_argument("--max-total-sec", type=float, default=96.0)
    ap.add_argument("--max-uncovered-alarms", type=int, default=14)
    ap.add_argument("--max-budget-usd", type=float, default=HARD_MAX_BUDGET_USD)
    args = ap.parse_args()

    CACHE_STEP7_DIR.mkdir(parents=True, exist_ok=True)
    ho_ctx = load_heldout103_context(verify_hero_baseline=True)
    ho_ids: list[str] = list(ho_ctx["heldout_ids"])
    ho_set: set[str] = set(ho_ids)
    gold = ho_ctx["gold_by_id"]
    hero_map = ho_ctx["hero_map"]

    zoom_docs = load_heldout_zoom_v3_docs(ho_ids)
    v4_preds = json.loads(V4_HO_PREDS_JSON.read_text(encoding="utf-8"))["fast_cv_v4_pure_cv"]
    assert len(v4_preds) == 103
    s4_docs = load_cached_json_map(CACHE_STEP4_MICRO_VAR_DIR, ho_set, require_points=True)
    s6_docs = load_cached_json_map(CACHE_STEP6A_DIR, ho_set, require_points=True)
    d2_docs = load_cached_json_map(CACHE_DECISION2_DIR, ho_set, require_points=False)
    assert len(d2_docs) == 103, f"Expected 103 Decision 2 caches, got {len(d2_docs)}"

    targets7, trig7_sum = select_step7_targets(
        ho_ids, [], zoom_docs, hero_map, v4_preds, s4_docs, s6_docs, trigger_mode="broad"
    )
    target_ids = [m for m in ho_ids if m in targets7]
    pending = [m for m in target_ids if not (CACHE_STEP7_DIR / f"{m}.json").is_file()]

    guard = UnifiedCycleBudgetGuard(max_budget_usd=args.max_budget_usd)
    c_tr = trig7_sum["train_322"]
    print(
        f"[stage4_step7_ho] broad triggers={len(target_ids)} "
        f"(prev_var_trunc={c_tr['prev_var_trunc']}, no_prev_var={c_tr['no_prev_var']}) | "
        f"cached={len(target_ids) - len(pending)} | pending={len(pending)} | "
        f"cum_spend=${guard.spent_pricing_table_usd:.4f} | cap=${guard.max_budget_usd:.2f}",
        flush=True,
    )
    if not pending:
        print("[stage4_step7_ho] All triggered Heldout-103 Step 7 matches already cached!", flush=True)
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
        cache_path = CACHE_STEP7_DIR / f"{mid}.json"
        if cache_path.is_file():
            with lock:
                done_cnt += 1
            return

        bundle = load_fx4_heldout_bundle(mid, rec)
        clips = build_step7_uncapped_windows(
            zoom_docs[mid],
            v4_preds[mid],
            d2_docs.get(mid),
            bundle,
            max_total_sec=float(args.max_total_sec),
            max_uncovered_alarms=int(args.max_uncovered_alarms),
        )
        est_frames = round(sum(float(c["duration_sec"]) for c in clips) * 8.0) + max(0, len(clips) - 1) * 2
        est_in = est_frames * (285.0 if args.resolution == "high" else 90.0) + 3000.0
        reserve_usd = max(0.08, (est_in / 1e6) * in_rate + (4500.0 / 1e6) * out_rate)
        res_amt = guard.reserve(reserve_usd)
        released = False
        t_m0 = time.perf_counter()
        raw_client = _get_client()

        with tempfile.TemporaryDirectory(prefix="rm_ho_s7_") as td:
            tmp_dir = Path(td)
            reel_path = tmp_dir / "uncapped_var_8fps.mp4"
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
                uploaded = _upload_wait_active(raw_client, reel_path, timeout_sec=300.0)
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

                prompt = build_arm_a_prompt(bundle, zoom_docs[mid], clips)
                call_out = invoke_neon_reel_call(
                    raw_client,
                    up_uri=up_uri,
                    prompt=prompt,
                    guard=guard,
                    model=args.model,
                    resolution=args.resolution,
                    thinking_level=args.thinking_level,
                    stage="stage4_step7",
                    tag="step7_uncapped_var_8fps",
                    neon_tier=neon_tier,
                    reserved_usd=res_amt,
                )
                released = True

                parsed = call_out["parsed"]
                events = normalize_micro_var_events(
                    parsed, float(bundle["duration_sec"]), clips, dedup_window_sec=2.5
                )
                pa, pb = _enforce_ibjjf_no_one(*sum_event_points(events))
                result = {
                    "match_id": mid,
                    "split_v2": "heldout_103",
                    "arm": "uncapped_var_8fps",
                    "tag": "step7_uncapped_var_8fps",
                    "gcs_masked_uri": safe_uri,
                    "model": call_out["model"],
                    "resolution": call_out["resolution"],
                    "thinking_level": call_out["thinking_level"],
                    "service_tier": call_out["service_tier"],
                    "clips": clips,
                    "video_meta": vmeta,
                    "upload_sec": round(upload_sec, 3),
                    "api_latency_ms": call_out["api_latency_ms"],
                    "latency_ms": round((time.perf_counter() - t_m0) * 1000.0, 2),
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
                    f"  [stage4_step7_ho] done={done_cnt}/{len(pending)} "
                    f"| tier={neon_tier.current_tier()} "
                    f"| cum_spend=${guard.spent_pricing_table_usd:.4f} "
                    f"| elapsed={time.perf_counter() - t_wall0:.1f}s",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, mid) for mid in pending]
        for f in as_completed(futs):
            f.result()

    cached_now = sum(1 for m in target_ids if (CACHE_STEP7_DIR / f"{m}.json").is_file())
    assert cached_now == len(target_ids), f"Incomplete Step 7 cache: {cached_now}/{len(target_ids)}"
    print(
        f"[stage4_step7_ho] COMPLETE: {cached_now}/{len(target_ids)} cached "
        f"| cum_cycle_spend=${guard.spent_pricing_table_usd:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
