#!/usr/bin/env python3
"""Stage 2 (~$0.21 API): Frozen Step 6B (gemini-decision-2) on 103/103 Heldout-103 matches.

Reuses select_candidate_episodes, build_match_decision_payload, and decode_fast_cv_v4_plus_d2
byte-for-byte with the frozen Train-322 standalone winner config from step6b_results.json
(d2_3w_median_veto_boost_w70: w_med=0.70, veto_thr=0.25, veto_mult=0.35, boost_w=0.40).

Hard Invariants:
  - Streams ONLY masked glare-recovered dual crops from GCS fx4_raw_heldout103/<mid>/crops.npz.
  - Tracks EVERY call (including per-strip safety fallbacks) in UnifiedCycleBudgetGuard (<= $18.50).
  - Writes atomic per-match cache JSONs into cache_decision2/{mid}.json with exact Step 7 schema.
  - Produces GT-free heldout_103_decision2_standalone_predictions.json (ZERO Heldout errors printed!).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import pickle
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from google import genai

HO7_DIR = Path(__file__).resolve().parent
UNIFORM_DIR = HO7_DIR.parent
REPO_ROOT = HO7_DIR.parents[4]
STEP6B_DIR = UNIFORM_DIR / "step6b_decision2"

for _p in (REPO_ROOT / "backend", UNIFORM_DIR, STEP6B_DIR, HO7_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common_heldout_step7 import (
    CACHE_DECISION2_DIR,
    FX4_HELDOUT_LOCAL_DIR,
    GCS_FX4_RAW_HELDOUT,
    HARD_MAX_BUDGET_USD,
    UnifiedCycleBudgetGuard,
    load_heldout103_context,
)
from eval_step6b_decision2 import decode_fast_cv_v4_plus_d2
from rollmetrics.video.cv_neon_hybrid import _atomic_write_json
from run_stage2_score_409 import (
    MODEL_NAME,
    PRICE_PER_1M_INPUT_USD,
    GCSHttpHelper,
    build_match_decision_payload,
    select_candidate_episodes,
)
from strip_utils import (
    build_episode_strip_from_crops_npz,
    encode_strip_jpeg,
    load_gemini_api_key,
)

HO_PREP_PKL = HO7_DIR / "v4_bouts_heldout103_prep.pkl"
HO_POSTERIORS_PKL = HO7_DIR / "frozen_train322_v4_heldout103_posteriors.pkl"
OUT_D2_PREDS_JSON = HO7_DIR / "heldout_103_decision2_standalone_predictions.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resolution", type=str, default="high")
    ap.add_argument("--p-thr", type=float, default=0.05)
    ap.add_argument("--max-strips", type=int, default=16)
    ap.add_argument("--max-budget-usd", type=float, default=HARD_MAX_BUDGET_USD)
    args = ap.parse_args()

    CACHE_DECISION2_DIR.mkdir(parents=True, exist_ok=True)
    ho_ctx = load_heldout103_context(verify_hero_baseline=True)
    ho_ids: list[str] = list(ho_ctx["heldout_ids"])
    ho_set: set[str] = set(ho_ids)
    assert len(ho_ids) == 103

    bouts_list = pickle.loads(HO_PREP_PKL.read_bytes())
    bouts_by_mid = {str(b["match_id"]): b for b in bouts_list}
    assert set(bouts_by_mid.keys()) == ho_set

    guard = UnifiedCycleBudgetGuard(max_budget_usd=args.max_budget_usd)
    pending = [mid for mid in ho_ids if not (CACHE_DECISION2_DIR / f"{mid}.json").is_file()]
    print(
        f"[stage2_d2_ho] total=103 | cached={103 - len(pending)} | pending={len(pending)} "
        f"| cum_spend=${guard.spent_pricing_table_usd:.4f} | cap=${guard.max_budget_usd:.2f}",
        flush=True,
    )

    if pending:
        api_key = load_gemini_api_key(REPO_ROOT)
        gcs = GCSHttpHelper()
        tl = threading.local()

        def _get_client() -> genai.Client:
            c = getattr(tl, "client", None)
            if c is None:
                c = genai.Client(
                    api_key=api_key,
                    http_options={"api_version": "v1beta", "timeout": 120_000},
                )
                tl.client = c
            return c

        lock = threading.Lock()
        done_cnt = 0
        latencies: list[float] = []
        strip_counts: list[int] = []
        t_wall0 = time.perf_counter()

        def _score_one_match(mid: str) -> None:
            nonlocal done_cnt
            assert mid in ho_set
            b = bouts_by_mid[mid]
            cands = select_candidate_episodes(
                b["episodes"], p_thr=args.p_thr, max_strips=args.max_strips
            )
            out_path = CACHE_DECISION2_DIR / f"{mid}.json"
            if out_path.is_file():
                with lock:
                    done_cnt += 1
                return

            if not cands:
                doc = {
                    "match_id": mid,
                    "split": "heldout",
                    "model": MODEL_NAME,
                    "resolution": args.resolution,
                    "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "n_total_episodes": len(b["episodes"]),
                    "n_strips": 0,
                    "n_scored_strips": 0,
                    "prohibited_fallback": False,
                    "prohibited_skipped_strips": 0,
                    "n_questions": 0,
                    "gcs_fetch_ms": 0.0,
                    "strip_build_ms": 0.0,
                    "api_latency_ms": 0.0,
                    "total_input_tokens": 0,
                    "total_output_tokens": 0,
                    "cost_usd": 0.0,
                    "episodes": [],
                }
                _atomic_write_json(out_path, doc)
                with lock:
                    done_cnt += 1
                    strip_counts.append(0)
                return

            t_gcs0 = time.perf_counter()
            crop_bytes = gcs.download_bytes(f"{GCS_FX4_RAW_HELDOUT}/{mid}/crops.npz")
            gcs_ms = (time.perf_counter() - t_gcs0) * 1000.0

            t_bld0 = time.perf_counter()
            feat_path = FX4_HELDOUT_LOCAL_DIR / mid / "features.npz"
            with np.load(feat_path, allow_pickle=False) as fz:
                farrs = {
                    k: fz[k]
                    for k in ("r_ps", "r_attn_logit", "dr_ps", "dr_attn_logit")
                    if k in fz.files
                }

            kept_strips: list[dict[str, Any]] = []
            with np.load(io.BytesIO(crop_bytes), allow_pickle=False) as cz:
                for ei, ep in cands:
                    s_idx = len(kept_strips)
                    strip_img, info = build_episode_strip_from_crops_npz(
                        cz, farrs, strip_idx=s_idx, t0=float(ep.t0), t1=float(ep.t1), arm=str(ep.arm)
                    )
                    if strip_img is None:
                        continue
                    _, b64 = encode_strip_jpeg(strip_img, quality=86)
                    kept_strips.append(
                        {
                            "strip_idx": s_idx,
                            "ep_idx": int(ei),
                            "t0": round(float(ep.t0), 3),
                            "t1": round(float(ep.t1), 3),
                            "t_award": round(float(ep.t_award or ep.t0), 3),
                            "arm": str(ep.arm),
                            "v4_p_pts_top3": round(float(ep.p_pts_top3), 4),
                            "v4_p_pts_mean": round(float(ep.p_pts_mean), 4),
                            "strip_info": info,
                            "b64": b64,
                        }
                    )
            bld_ms = (time.perf_counter() - t_bld0) * 1000.0

            if not kept_strips:
                doc = {
                    "match_id": mid,
                    "split": "heldout",
                    "model": MODEL_NAME,
                    "resolution": args.resolution,
                    "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "n_total_episodes": len(b["episodes"]),
                    "n_strips": 0,
                    "n_scored_strips": 0,
                    "prohibited_fallback": False,
                    "prohibited_skipped_strips": 0,
                    "n_questions": 0,
                    "gcs_fetch_ms": round(gcs_ms, 1),
                    "strip_build_ms": round(bld_ms, 1),
                    "api_latency_ms": 0.0,
                    "total_input_tokens": 0,
                    "total_output_tokens": 0,
                    "cost_usd": 0.0,
                    "episodes": [],
                }
                _atomic_write_json(out_path, doc)
                with lock:
                    done_cnt += 1
                    strip_counts.append(0)
                return

            inputs, questions = build_match_decision_payload(
                kept_strips, resolution=args.resolution
            )
            res_amt = guard.reserve(0.01)
            released = False
            try:
                last_exc: Exception | None = None
                resp = None
                api_ms = 0.0
                prohibited_batch = False
                for attempt in range(4):
                    try:
                        t_api0 = time.perf_counter()
                        resp = _get_client().decisions.create(
                            model=MODEL_NAME,
                            input=inputs,
                            questions=questions,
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
                        time.sleep(2.0 * (attempt + 1))

                in_tok = 0
                out_tok = 0
                ep_results: list[dict[str, Any]] = []
                prohibited_skipped = 0

                if not prohibited_batch:
                    if resp is None:
                        raise RuntimeError(f"Decision-2 call failed after retries: {last_exc}")
                    in_tok = int(getattr(resp.usage, "total_input_tokens", 0) or 0)
                    out_tok = int(getattr(resp.usage, "total_output_tokens", 0) or 0)
                    for k, item in enumerate(kept_strips):
                        a_cls = resp.answers[f"ep_{k}_class"]
                        a_pts = resp.answers[f"ep_{k}_is_points"]
                        a_hnd = resp.answers[f"ep_{k}_hand"]
                        dup_noul = 0.0
                        dup_conf = 1.0
                        if k > 0:
                            a_dup = resp.answers[f"ep_{k}_dup_of_prev"]
                            dup_noul = float(a_dup.noul)
                            dup_conf = float(a_dup.confidence)
                        ep_results.append(
                            {
                                "strip_idx": item["strip_idx"],
                                "ep_idx": item["ep_idx"],
                                "t0": item["t0"],
                                "t1": item["t1"],
                                "t_award": item["t_award"],
                                "arm": item["arm"],
                                "v4_p_pts_top3": item["v4_p_pts_top3"],
                                "v4_p_pts_mean": item["v4_p_pts_mean"],
                                "strip_info": item["strip_info"],
                                "class_choice": str(a_cls.choice),
                                "class_confidence": round(float(a_cls.confidence), 5),
                                "class_probs": {
                                    ck: round(float(cv), 6)
                                    for ck, cv in (a_cls.probabilities or {}).items()
                                },
                                "is_points_noul": round(float(a_pts.noul), 6),
                                "is_points_confidence": round(float(a_pts.confidence), 5),
                                "hand_choice": str(a_hnd.choice),
                                "hand_confidence": round(float(a_hnd.confidence), 5),
                                "hand_probs": {
                                    hk: round(float(hv), 6)
                                    for hk, hv in (a_hnd.probabilities or {}).items()
                                },
                                "dup_of_prev_noul": round(dup_noul, 6),
                                "dup_of_prev_confidence": round(dup_conf, 5),
                            }
                        )
                else:
                    t_fb0 = time.perf_counter()
                    for item in kept_strips:
                        one_in, one_q = build_match_decision_payload(
                            [item], resolution=args.resolution
                        )
                        one_resp = None
                        for attempt in range(3):
                            try:
                                one_resp = _get_client().decisions.create(
                                    model=MODEL_NAME,
                                    input=one_in,
                                    questions=one_q,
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
                        a_pts = one_resp.answers["ep_0_is_points"]
                        a_hnd = one_resp.answers["ep_0_hand"]
                        ep_results.append(
                            {
                                "strip_idx": item["strip_idx"],
                                "ep_idx": item["ep_idx"],
                                "t0": item["t0"],
                                "t1": item["t1"],
                                "t_award": item["t_award"],
                                "arm": item["arm"],
                                "v4_p_pts_top3": item["v4_p_pts_top3"],
                                "v4_p_pts_mean": item["v4_p_pts_mean"],
                                "strip_info": item["strip_info"],
                                "class_choice": str(a_cls.choice),
                                "class_confidence": round(float(a_cls.confidence), 5),
                                "class_probs": {
                                    ck: round(float(cv), 6)
                                    for ck, cv in (a_cls.probabilities or {}).items()
                                },
                                "is_points_noul": round(float(a_pts.noul), 6),
                                "is_points_confidence": round(float(a_pts.confidence), 5),
                                "hand_choice": str(a_hnd.choice),
                                "hand_confidence": round(float(a_hnd.confidence), 5),
                                "hand_probs": {
                                    hk: round(float(hv), 6)
                                    for hk, hv in (a_hnd.probabilities or {}).items()
                                },
                                "dup_of_prev_noul": 0.0,
                                "dup_of_prev_confidence": 0.0,
                            }
                        )
                    api_ms = (time.perf_counter() - t_fb0) * 1000.0

                cost_usd = guard.record_call(
                    model=MODEL_NAME,
                    usage_info={
                        "billable_input_tokens": in_tok,
                        "billable_output_tokens": 0,
                        "total_input_tokens": in_tok,
                        "total_output_tokens": out_tok,
                    },
                    service_tier="standard",
                    stage="stage2_decision2",
                    tag="d2_fallback" if prohibited_batch else "d2_match",
                    reserved_usd=res_amt,
                )
                released = True

                doc = {
                    "match_id": mid,
                    "split": "heldout",
                    "model": MODEL_NAME,
                    "resolution": args.resolution,
                    "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "n_total_episodes": len(b["episodes"]),
                    "n_strips": len(kept_strips),
                    "n_scored_strips": len(ep_results),
                    "prohibited_fallback": prohibited_batch,
                    "prohibited_skipped_strips": prohibited_skipped,
                    "n_questions": len(questions),
                    "gcs_fetch_ms": round(gcs_ms, 1),
                    "strip_build_ms": round(bld_ms, 1),
                    "api_latency_ms": round(api_ms, 1),
                    "total_input_tokens": in_tok,
                    "total_output_tokens": out_tok,
                    "cost_usd": round(in_tok * PRICE_PER_1M_INPUT_USD / 1_000_000.0, 7),
                    "pricing_table_cost_usd": cost_usd,
                    "episodes": ep_results,
                }
                _atomic_write_json(out_path, doc)

                with lock:
                    done_cnt += 1
                    latencies.append(api_ms)
                    strip_counts.append(len(kept_strips))
                    if done_cnt % 20 == 0 or done_cnt == len(pending):
                        mean_lat = float(np.mean(latencies)) if latencies else 0.0
                        mean_k = float(np.mean(strip_counts)) if strip_counts else 0.0
                        print(
                            f"  [stage2_d2_ho] done={done_cnt}/{len(pending)} | mean_K={mean_k:.1f} "
                            f"| mean_api={mean_lat:.0f}ms | spend=${guard.spent_pricing_table_usd:.4f} "
                            f"| elapsed={time.perf_counter() - t_wall0:.1f}s",
                            flush=True,
                        )
            finally:
                if not released:
                    guard.release(res_amt)

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_score_one_match, mid) for mid in pending]
                for f in concurrent.futures.as_completed(futs):
                    f.result()
        finally:
            gcs.close()

    # Decode frozen Fast-CV v4 + Decision 2 standalone (ZERO retuning, ZERO Heldout GT/errors!)
    s6b = json.loads((STEP6B_DIR / "step6b_results.json").read_text(encoding="utf-8"))
    frozen_stand_cfg = dict(s6b["frozen_train322_configs"]["standalone_winner"]["config"])
    assert frozen_stand_cfg["name"] == "d2_3w_median_veto_boost_w70"

    post = pickle.loads(HO_POSTERIORS_PKL.read_bytes())
    final_gru_ho = post["final_gru_ho"]
    final_gru_meta = post["final_gru_meta"]
    final_tcn_ho_v = post["final_tcn_ho_v"]
    final_tcn_ho_o = post["final_tcn_ho_o"]
    gru_thr = float(final_gru_meta["event_thr"])

    d2_preds_sanitized: dict[str, dict[str, Any]] = {}
    tot_toks = 0
    tot_cost = 0.0
    api_lats: list[float] = []
    strip_blds: list[float] = []
    k_strips: list[int] = []
    n_fallback = 0

    for mid in ho_ids:
        fp = CACHE_DECISION2_DIR / f"{mid}.json"
        assert fp.is_file(), "Missing Decision 2 Heldout-103 cache file"
        doc = json.loads(fp.read_text(encoding="utf-8"))
        emap = {int(e["ep_idx"]): e for e in (doc.get("episodes") or [])}
        tot_toks += int(doc.get("total_input_tokens", 0))
        tot_cost += float(doc.get("cost_usd", 0.0))
        k_s = int(doc.get("n_strips", 0))
        k_strips.append(k_s)
        if k_s > 0:
            api_lats.append(float(doc.get("api_latency_ms", 0.0)))
        strip_blds.append(float(doc.get("strip_build_ms", 0.0)))
        if doc.get("prohibited_fallback"):
            n_fallback += 1

        pred = decode_fast_cv_v4_plus_d2(
            bouts_by_mid[mid],
            final_gru_ho[mid],
            final_tcn_ho_v[mid],
            final_tcn_ho_o[mid],
            gru_thr,
            emap,
            frozen_stand_cfg,
        )
        d2_preds_sanitized[mid] = {
            "match_id": mid,
            "pred_pts": [int(pred["pred_pts"][0]), int(pred["pred_pts"][1])],
            "mu_r": float(pred["mu_r"]),
            "mu_l": float(pred["mu_l"]),
            "pz_r": float(pred["pz_r"]),
            "pz_l": float(pred["pz_l"]),
            "events": list(pred["events"]),
        }

    stats = {
        "n_matches": len(d2_preds_sanitized),
        "total_input_tokens": tot_toks,
        "stage2_cost_usd": round(tot_cost, 6),
        "mean_cost_per_match_usd": round(tot_cost / max(1, len(d2_preds_sanitized)), 6),
        "mean_strips_per_match": round(float(np.mean(k_strips)), 2),
        "api_latency_ms_mean": round(float(np.mean(api_lats)), 1) if api_lats else 0.0,
        "api_latency_ms_p50": round(float(np.median(api_lats)), 1) if api_lats else 0.0,
        "api_latency_ms_p90": round(float(np.percentile(api_lats, 90)), 1) if api_lats else 0.0,
        "strip_build_ms_mean": round(float(np.mean(strip_blds)), 1) if strip_blds else 0.0,
        "prohibited_fallback_matches": n_fallback,
    }
    _atomic_write_json(
        OUT_D2_PREDS_JSON,
        {
            "version": "fast_cv_v4_plus_decision2_heldout103_predictions",
            "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "frozen_train322_config": frozen_stand_cfg,
            "stage2_perf_and_cost": stats,
            "invariants": {
                "zero_retuning": True,
                "zero_heldout_gt_saved": True,
                "n_heldout_predicted": len(d2_preds_sanitized),
            },
            "fast_cv_v4_plus_decision2_standalone": d2_preds_sanitized,
        },
    )

    print(
        f"[stage2_d2_ho] COMPLETE: 103/103 cached | cost=${tot_cost:.4f} "
        f"(${stats['mean_cost_per_match_usd']:.5f}/match) | mean_K={stats['mean_strips_per_match']:.2f} "
        f"| api_ms mean={stats['api_latency_ms_mean']:.0f} p50={stats['api_latency_ms_p50']:.0f} "
        f"| cum_cycle_spend=${guard.spent_pricing_table_usd:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
