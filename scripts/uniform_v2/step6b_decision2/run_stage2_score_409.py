#!/usr/bin/env python3
"""Stage 2: Score ALL 409 Intact Matches (Train-322 + Cold Dev-Val-87) with Fast-CV v4 + gemini-decision-2.

For every intact match in Train-322 (322) and Dev-Val-87 (87):
  1. Selects candidate raised-arm episodes from v4_bouts_409_prep.pkl
     (has_tile and p_pts_top3 >= 0.05 or p_pts_mean >= 0.05, fallback top-4 if none,
     capped at top 16 ranked by (p_pts_top3 >= 0.08, p_pts_top3, strength), sorted chronologically).
  2. Streams 100% masked glare-recovered dual crops directly from GCS
     `gs://rollmetrics-model-vault/models/fast_cv_v4_train322/fx4_raw_409/<mid>/crops.npz`
     (zero video decoding, zero raw HUD pixels ever).
  3. Builds 3-frame [START | PEAK | END] dual-crop strips (336px hand + 224px torso/armband).
  4. Sends ALL K strips for the match in ONE single `gemini-decision-2` v1beta call,
     evaluating ep_{k}_class, ep_{k}_is_points, ep_{k}_hand, and ep_{k}_dup_of_prev in parallel.
  5. Caches atomically per match in `step6b_decision2/cache_409/{mid}.json`.

Hard Invariants:
  - Asserts 0 Heldout-103 matches ever touched.
  - NEVER prints Dev-Val-87 match IDs, predictions, or errors (aggregate progress only).
  - Enforces hard cumulative API spend cap <= $3.50 (stops safely at $3.20).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import pickle
import subprocess
import sys
import threading
import time
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from google import genai

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP5_DIR = UNIFORM_DIR / "step5_fast_cv_v4"
STEP6B_DIR = UNIFORM_DIR / "step6b_decision2"
FX4_LOCAL_DIR = REPO_ROOT / "data/runtime/feature_cache/fx4_fast_cv_train322_dev87"
CACHE_DIR = STEP6B_DIR / "cache_409"

GCS_RAW_FX4_PREFIX = "gs://rollmetrics-model-vault/models/fast_cv_v4_train322/fx4_raw_409"
MODEL_NAME = "gemini-decision-2"
PRICE_PER_1M_INPUT_USD = 0.10
HARD_CUMULATIVE_CAP_USD = 3.20

for _p in (REPO_ROOT / "backend", UNIFORM_DIR, STEP5_DIR, STEP6B_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rollmetrics.video.cv_neon_hybrid import _atomic_write_json
from strip_utils import (
    build_episode_strip_from_crops_npz,
    encode_strip_jpeg,
    load_gemini_api_key,
)


class GCSHttpHelper:
    """Thread-safe GCS downloader using gcloud bearer token."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tok = ""
        self._ts = 0.0
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=15.0, read=120.0, write=60.0, pool=60.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=20),
        )

    def _token(self, *, force: bool = False) -> str:
        with self._lock:
            now = time.monotonic()
            if not force and self._tok and (now - self._ts) < 1800.0:
                return self._tok
            self._tok = subprocess.check_output(
                ["gcloud", "auth", "print-access-token"], text=True
            ).strip()
            self._ts = now
            return self._tok

    @staticmethod
    def _split(uri: str) -> tuple[str, str]:
        assert uri.startswith("gs://")
        bkt, _, obj = uri[5:].partition("/")
        return bkt, obj

    def download_bytes(self, uri: str) -> bytes:
        bkt, obj = self._split(uri)
        url = f"https://storage.googleapis.com/storage/v1/b/{bkt}/o/{urllib.parse.quote(obj, safe='')}?alt=media"
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                tok = self._token(force=(attempt > 0))
                resp = self._client.get(url, headers={"Authorization": f"Bearer {tok}"})
                if resp.status_code == 401 and attempt < 3:
                    continue
                resp.raise_for_status()
                return resp.content
            except (httpx.HTTPError, OSError) as exc:
                last_exc = exc
                time.sleep(1.2 * (attempt + 1))
        raise RuntimeError(f"GCS download failed for {uri}: {last_exc}")

    def close(self) -> None:
        self._client.close()


def select_candidate_episodes(
    episodes: list[Any],
    *,
    p_thr: float = 0.05,
    max_strips: int = 16,
) -> list[tuple[int, Any]]:
    """Selects candidate episodes uniformly without GT, capped at max_strips, sorted chronologically."""
    with_tile = [(ei, ep) for ei, ep in enumerate(episodes) if bool(ep.has_tile)]
    if not with_tile:
        return []
    cands = [
        (ei, ep)
        for ei, ep in with_tile
        if float(ep.p_pts_top3) >= p_thr or float(ep.p_pts_mean) >= p_thr
    ]
    if not cands:
        # Quiet match fallback: inspect up to top 4 strongest raised-arm bursts
        cands = sorted(with_tile, key=lambda x: (-float(x[1].p_pts_top3), -float(x[1].strength)))[:4]
    if len(cands) > max_strips:
        cands = sorted(
            cands,
            key=lambda x: (
                -(1 if float(x[1].p_pts_top3) >= 0.08 else 0),
                -float(x[1].p_pts_top3),
                -float(x[1].strength),
            ),
        )[:max_strips]
    cands.sort(key=lambda x: (float(x[1].t0), str(x[1].arm)))
    return cands


def build_match_decision_payload(
    kept_strips: list[dict[str, Any]],
    *,
    resolution: str = "high",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Builds the shared multimodal input + parallel per-episode questions for one whole match."""
    inputs: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "You are evaluating ALL candidate raised-arm strips from ONE single IBJJF BJJ match in "
                "chronological order. Each strip shows 3 frames [START | PEAK | END]: top row is the "
                "glare-recovered 336px raised hand crop, bottom row is the 224px referee torso/wristband crop. "
                "Use whole-match context to keep wristband polarity consistent across strips and identify "
                "continuation/re-show duplicate strips of the same scoring action."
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
            {
                "type": "image",
                "mime_type": "image/jpeg",
                "data": item["b64"],
                "resolution": resolution,
            }
        )
        questions[f"ep_{k}_class"] = {
            "type": "choice",
            "instructions": (
                f"For STRIP #{k} (t={t0:.1f}s-{t1:.1f}s, {arm_u} arm) ONLY: "
                "which IBJJF referee signal is shown?"
            ),
            "criteria": {
                "points_2": "Referee holds up 2 fingers (index and middle) to award 2 IBJJF points.",
                "points_3": "Referee holds up 3 fingers to award 3 IBJJF points.",
                "points_4": "Referee holds up 4 fingers (four upright fingers, thumb tucked) to award 4 IBJJF points.",
                "advantage_flat_palm": (
                    "Referee extends an open flat hand/palm out to the side at waist/chest/shoulder "
                    "level for an advantage."
                ),
                "penalty": "Referee raises a closed fist, points sharply with 1 finger, or signals a stalling/rule penalty.",
                "non_scoring_reset": (
                    "Procedural gesture, combate/parou/stop chop, waving off/canceling a score, "
                    "raising match winner arm, or casual non-signal arm movement."
                ),
                "other_mat_or_unusable": (
                    "Wrong referee from an adjacent mat, athlete/bystander, or hand cut off/occluded/"
                    "blurred beyond recognition."
                ),
            },
        }
        questions[f"ep_{k}_is_points"] = {
            "type": "noul",
            "instructions": (
                f"For STRIP #{k} (t={t0:.1f}s-{t1:.1f}s) ONLY: "
                "is the center referee awarding 2, 3, or 4 IBJJF points with raised fingers?"
            ),
            "criteria": {
                "true_description": "Center referee clearly holds up 2, 3, or 4 fingers to award IBJJF points.",
                "false_description": (
                    "Advantage flat palm, penalty fist, procedural/stop/winner raise, "
                    "non-signal motion, or unusable/other-mat referee."
                ),
            },
        }
        questions[f"ep_{k}_hand"] = {
            "type": "choice",
            "instructions": (
                f"For STRIP #{k} ({arm_u} arm) ONLY: "
                "does the raised wrist wear a colored IBJJF scoring wristband/armband?"
            ),
            "criteria": {
                "armband": (
                    "A colored IBJJF scoring wristband/armband is visible on the raised wrist/forearm "
                    "(consistent with this referee across the match)."
                ),
                "no_armband": "The raised wrist/forearm is visible and has NO colored scoring wristband/armband.",
                "unclear": "Wrist is cut off, occluded, or too blurry to tell.",
            },
        }
        if k > 0:
            prev = kept_strips[k - 1]
            gap = max(0.0, t0 - float(prev["t1"]))
            prev_arm_u = str(prev["arm"]).upper()
            questions[f"ep_{k}_dup_of_prev"] = {
                "type": "noul",
                "instructions": (
                    f"Is STRIP #{k} (t={t0:.1f}s-{t1:.1f}s, {arm_u} arm, gap={gap:.1f}s after "
                    f"STRIP #{k - 1} {prev_arm_u} arm) merely a continuation, overlapping pose-duplicate, "
                    f"or re-show of the SAME scoring award already shown in STRIP #{k - 1} "
                    f"(or an immediately preceding strip within 8 seconds)?"
                ),
                "criteria": {
                    "true_description": (
                        f"Same referee signal held continuously, simultaneous duplicate arm crop, or brief "
                        f"re-show for the exact same scoring action already shown in STRIP #{k - 1} (or within 8s)."
                    ),
                    "false_description": (
                        "A new, distinct scoring award after continued grappling, or a non-scoring gesture."
                    ),
                },
            }

    return inputs, questions


def _sum_existing_spend() -> float:
    tot = 0.0
    s1_p = STEP6B_DIR / "stage1_burst_cache.json"
    if s1_p.is_file():
        with contextlib.suppress(OSError, ValueError):
            c1 = json.loads(s1_p.read_text(encoding="utf-8"))
            tot += sum(float(v.get("cost_usd", 0.0)) for v in c1.values())
    # Include the $0.0185 Train-322 prompt A/B test + ~$0.004 smoke checks
    tot += 0.025
    if CACHE_DIR.is_dir():
        for fp in CACHE_DIR.glob("*.json"):
            if fp.name.startswith("_"):
                continue
            with contextlib.suppress(OSError, ValueError):
                d = json.loads(fp.read_text(encoding="utf-8"))
                tot += float(d.get("cost_usd", 0.0))
    return tot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--resolution", type=str, default="high")
    ap.add_argument("--p-thr", type=float, default=0.05)
    ap.add_argument("--max-strips", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sp = json.loads((UNIFORM_DIR / "split_manifest_v2.json").read_text(encoding="utf-8"))
    train_ids = set(sp["train_match_ids"])
    dev_ids = set(sp["dev_val_match_ids"])
    heldout_ids = set(sp["heldout_locked_match_ids"])
    allowed_ids = sorted(train_ids | dev_ids)
    assert len(train_ids) == 322 and len(dev_ids) == 87 and len(heldout_ids) == 103
    assert len(allowed_ids) == 409 and not (set(allowed_ids) & heldout_ids)

    bouts_list = pickle.loads((STEP5_DIR / "v4_bouts_409_prep.pkl").read_bytes())
    bouts_by_mid = {str(b["match_id"]): b for b in bouts_list}
    assert set(bouts_by_mid.keys()) == set(allowed_ids)

    pending = [mid for mid in allowed_ids if not (CACHE_DIR / f"{mid}.json").is_file()]
    if args.limit > 0:
        pending = pending[: args.limit]

    cum_spend = _sum_existing_spend()
    print(
        f"[stage2] Total intact matches=409 | cached={409 - len(pending)} | pending={len(pending)} "
        f"| prior_spend=${cum_spend:.4f} | cap=${HARD_CUMULATIVE_CAP_USD:.2f} | workers={args.workers}",
        flush=True,
    )
    if not pending:
        print("[stage2] All 409 matches already cached!", flush=True)
        return 0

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
        nonlocal cum_spend, done_cnt
        assert mid not in heldout_ids, f"HELDOUT-103 BLOCKED: {mid}"
        split_label = "train" if mid in train_ids else "dev_val"

        with lock:
            if cum_spend >= HARD_CUMULATIVE_CAP_USD:
                raise RuntimeError(f"Cumulative budget cap ${HARD_CUMULATIVE_CAP_USD:.2f} reached!")

        b = bouts_by_mid[mid]
        cands = select_candidate_episodes(
            b["episodes"], p_thr=args.p_thr, max_strips=args.max_strips
        )
        out_path = CACHE_DIR / f"{mid}.json"

        if not cands:
            doc = {
                "match_id": mid,
                "split": split_label,
                "model": MODEL_NAME,
                "resolution": args.resolution,
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "n_total_episodes": len(b["episodes"]),
                "n_strips": 0,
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

        # 1. Fetch masked crops.npz from GCS + read local fx4 features.npz
        t_gcs0 = time.perf_counter()
        crop_bytes = gcs.download_bytes(f"{GCS_RAW_FX4_PREFIX}/{mid}/crops.npz")
        gcs_ms = (time.perf_counter() - t_gcs0) * 1000.0

        t_bld0 = time.perf_counter()
        feat_path = FX4_LOCAL_DIR / mid / "features.npz"
        with np.load(feat_path, allow_pickle=False) as fz:
            farrs = {
                k: fz[k]
                for k in ("r_ps", "r_attn_logit", "dr_ps", "dr_attn_logit")
                if k in fz.files
            }
        import io as _io

        kept_strips: list[dict[str, Any]] = []
        with np.load(_io.BytesIO(crop_bytes), allow_pickle=False) as cz:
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
                "split": split_label,
                "model": MODEL_NAME,
                "resolution": args.resolution,
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "n_total_episodes": len(b["episodes"]),
                "n_strips": 0,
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

        # 2. Single-pass whole-match gemini-decision-2 call (with per-strip fallback if a single crop triggers safety filter)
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
                            ck: round(float(cv), 6) for ck, cv in (a_cls.probabilities or {}).items()
                        },
                        "is_points_noul": round(float(a_pts.noul), 6),
                        "is_points_confidence": round(float(a_pts.confidence), 5),
                        "hand_choice": str(a_hnd.choice),
                        "hand_confidence": round(float(a_hnd.confidence), 5),
                        "hand_probs": {
                            hk: round(float(hv), 6) for hk, hv in (a_hnd.probabilities or {}).items()
                        },
                        "dup_of_prev_noul": round(dup_noul, 6),
                        "dup_of_prev_confidence": round(dup_conf, 5),
                    }
                )
        else:
            # Uniform per-strip fallback: isolate any single crop flagged by safety filter
            t_fb0 = time.perf_counter()
            for item in kept_strips:
                one_in, one_q = build_match_decision_payload([item], resolution=args.resolution)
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
                            ck: round(float(cv), 6) for ck, cv in (a_cls.probabilities or {}).items()
                        },
                        "is_points_noul": round(float(a_pts.noul), 6),
                        "is_points_confidence": round(float(a_pts.confidence), 5),
                        "hand_choice": str(a_hnd.choice),
                        "hand_confidence": round(float(a_hnd.confidence), 5),
                        "hand_probs": {
                            hk: round(float(hv), 6) for hk, hv in (a_hnd.probabilities or {}).items()
                        },
                        "dup_of_prev_noul": 0.0,
                        "dup_of_prev_confidence": 0.0,
                    }
                )
            api_ms = (time.perf_counter() - t_fb0) * 1000.0

        cost_usd = in_tok * PRICE_PER_1M_INPUT_USD / 1_000_000.0

        doc = {
            "match_id": mid,
            "split": split_label,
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
            "cost_usd": round(cost_usd, 7),
            "episodes": ep_results,
        }
        _atomic_write_json(out_path, doc)

        with lock:
            cum_spend += cost_usd
            done_cnt += 1
            latencies.append(api_ms)
            strip_counts.append(len(kept_strips))
            if done_cnt % 25 == 0 or done_cnt == len(pending):
                mean_lat = float(np.mean(latencies)) if latencies else 0.0
                mean_k = float(np.mean(strip_counts)) if strip_counts else 0.0
                print(
                    f"  [stage2] {done_cnt}/{len(pending)} done | mean_K={mean_k:.1f} strips/match "
                    f"| mean_api={mean_lat:.0f}ms | cum_spend=${cum_spend:.4f} "
                    f"| elapsed={time.perf_counter() - t_wall0:.1f}s",
                    flush=True,
                )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_score_one_match, mid) for mid in pending]
            for f in concurrent.futures.as_completed(futs):
                f.result()
    finally:
        gcs.close()

    # Aggregate summary across all 409 cached JSONs (ZERO Dev-Val per-match inspection!)
    all_toks = 0
    all_cost = 0.0
    all_lat: list[float] = []
    all_gcs: list[float] = []
    all_bld: list[float] = []
    all_k: list[int] = []
    n_cached = 0
    for mid in allowed_ids:
        fp = CACHE_DIR / f"{mid}.json"
        if not fp.is_file():
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        assert d["match_id"] not in heldout_ids
        n_cached += 1
        all_toks += int(d.get("total_input_tokens", 0))
        all_cost += float(d.get("cost_usd", 0.0))
        if d.get("n_strips", 0) > 0:
            all_lat.append(float(d.get("api_latency_ms", 0.0)))
        all_gcs.append(float(d.get("gcs_fetch_ms", 0.0)))
        all_bld.append(float(d.get("strip_build_ms", 0.0)))
        all_k.append(int(d.get("n_strips", 0)))

    print(
        f"\n[stage2] COMPLETE: {n_cached}/409 cached | total_in_tokens={all_toks:,} | "
        f"stage2_cost=${all_cost:.4f} (${all_cost / max(1, n_cached):.5f}/match) | "
        f"mean_K={np.mean(all_k):.2f} | api_ms mean={np.mean(all_lat):.0f} p50={np.median(all_lat):.0f} "
        f"p90={np.percentile(all_lat, 90):.0f} | strip_build_ms={np.mean(all_bld):.1f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
