#!/usr/bin/env python3
"""Step 6: Fast-CV v4-Driven Direct HTTP-Range 8 fps Blind Micro-VAR Verifier.

Runs strictly inside data/runtime/score_cycles/uniform_v2/step6_v4_vlm/.

Hard Invariants:
  1. Strict 3-way split from split_manifest_v2.json (Train-322 = 39 streams,
     Dev-Val-87 = 11 unseen streams, Heldout-103 LOCKED). Asserts 0 Heldout-103
     and 0 quarantined match access.
  2. Zero Dev-Val-87 peeking: never logs, prints, or saves per-match predictions,
     IDs, errors, or smoke frames for any Dev-Val-87 match. All smoke checks and
     speed benchmarks run strictly on Train-322.
  3. 100% masked GCS MP4s only ("masked" in uri and "raw.mp4" not in uri), audio
     stripped (-an), and all temporary MP4s and uploaded Gemini Files deleted in finally:.
  4. Hard budget cap <= $16.00 USD total Gemini API spend guarded via
     UnifiedCycleBudgetGuard + pricing_table_cost_usd.
  5. 100% uniform production-parity signals only (Fast-CV v4, Adaptive Zoom v3,
     Hero T5, Step 4 Champion). Zero legacy Cal-216 caches or narrow overrides.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from google import genai
from google.genai import types

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP3_DIR = UNIFORM_DIR / "step3_adaptive_zoom_v3"
STEP4_DIR = UNIFORM_DIR / "step4_micro_var"
STEP5_DIR = UNIFORM_DIR / "step5_fast_cv_v4"
STEP6_DIR = UNIFORM_DIR / "step6_v4_vlm"
CACHE_DIR = STEP6_DIR / "cache"
SMOKE_DIR = STEP6_DIR / "smoke_frames"
EXTRA_SPEND_JSON = CACHE_DIR / "_extra_spend_ledger.json"
SMOKE_BENCH_JSON = STEP6_DIR / "smoke_speed_benchmark.json"

FX4_LOCAL_DIR = REPO_ROOT / "data/runtime/feature_cache/fx4_fast_cv_train322_dev87"
V4_TRAIN_PREDS_JSON = STEP5_DIR / "train322_oof_predictions_v4.json"
V4_DEV_PREDS_JSON = STEP6_DIR / "dev_val_87_cold_predictions_v4.json"

for _p in (REPO_ROOT / "backend", REPO_ROOT / "scripts", UNIFORM_DIR, STEP3_DIR, STEP4_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_step1_baselines import err_best
from eval_step3_combined import _l1_pair_dist, load_episode_signals, load_zoom_v3_docs
from eval_step4_micro_var import predict_policy as predict_step4_policy
from rollmetrics.config import get_settings
from rollmetrics.evals.pricing import get_model_pricing
from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import (
    estimate_gemini_cost_usd,
    extract_interaction_text,
    extract_interaction_usage,
)
from rollmetrics.video.cv_neon_hybrid import (
    _TERMINAL_POLL_STATUSES,
    BudgetExceededError,
    _atomic_write_json,
    _call_with_retries,
    _interaction_field,
    _upload_wait_active,
    compute_smooth_referee_crop_box,
    download_masked_gcs_video,
    sum_event_points,
)
from rollmetrics.video.feature_cache import BoutFeatures
from step3_adaptive_zoom_v3 import (
    NeonServiceTierTracker,
    _enforce_ibjjf_no_one,
    _fallback_upright_det_crop,
    apply_selective_glare_recovery,
    assert_masked_allowed_record,
    compute_fg_p85_ath_h,
    compute_fg_p85_ref_h,
    compute_perspective_aware_hijack_arrays,
    detect_athlete_scramble_burst_times,
    load_strict_split_manifest,
    precompute_smooth_fg_pair_track,
)
from step4_micro_var import (
    MICRO_VAR_RESPONSE_SCHEMA,
    _make_divider_frame,
    _zoom_point_events,
    build_micro_var_prompt,
    load_hero_t5_map,
    normalize_micro_var_events,
    select_micro_var_targets,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("google_genai").setLevel(logging.WARNING)
logger = logging.getLogger("step6_micro_var_v4")

HARD_MAX_BUDGET_USD = 16.00
STEP4_FROZEN_CHAMPION_POLICY = "3witness_median_A_only"
_RENDER_SEM = threading.Semaphore(4)
_EXTRA_SPEND_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Budget Guard & Spend Ledger (Hard Cap <= $16.00 USD)
# ---------------------------------------------------------------------------


def _append_step6_extra_spend(tbl_usd: float, cons_usd: float, tag: str = "") -> None:
    with _EXTRA_SPEND_LOCK:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cur: dict[str, Any] = {"tbl_usd": 0.0, "cons_usd": 0.0, "calls": 0, "tags": {}}
        if EXTRA_SPEND_JSON.is_file():
            with contextlib.suppress(OSError, ValueError):
                cur.update(json.loads(EXTRA_SPEND_JSON.read_text(encoding="utf-8")))
        cur["tbl_usd"] = round(float(cur.get("tbl_usd", 0.0)) + float(tbl_usd), 6)
        cur["cons_usd"] = round(float(cur.get("cons_usd", 0.0)) + float(cons_usd), 6)
        cur["calls"] = int(cur.get("calls", 0)) + 1
        if tag:
            tags = dict(cur.get("tags") or {})
            tags[tag] = round(float(tags.get(tag, 0.0)) + float(tbl_usd), 6)
            cur["tags"] = tags
        _atomic_write_json(EXTRA_SPEND_JSON, cur)


def sum_step6_spend_usd() -> tuple[float, float, int]:
    """Computes exact cumulative pricing_table and conservative USD spent inside step6_v4_vlm."""
    tbl = 0.0
    cons = 0.0
    calls = 0
    if EXTRA_SPEND_JSON.is_file():
        with contextlib.suppress(OSError, ValueError, TypeError):
            led = json.loads(EXTRA_SPEND_JSON.read_text(encoding="utf-8"))
            tbl += float(led.get("tbl_usd", 0.0) or 0.0)
            cons += float(led.get("cons_usd", 0.0) or 0.0)
            calls += int(led.get("calls", 0) or 0)
    if CACHE_DIR.is_dir():
        for p in sorted(CACHE_DIR.glob("*.json")):
            if p.name.startswith("_"):
                continue
            with contextlib.suppress(OSError, ValueError, TypeError):
                d = json.loads(p.read_text(encoding="utf-8"))
                pt = float(d.get("pricing_table_cost_usd", 0.0) or 0.0)
                ec = float(d.get("estimated_cost_usd", pt) or 0.0)
                if pt > 0.0 or ec > 0.0:
                    tbl += pt
                    cons += ec
                    calls += 1
    return round(tbl, 6), round(cons, 6), calls


class UnifiedCycleBudgetGuard:
    """Thread-safe pricing-table budget guard strictly enforcing <= $16.00 USD cap."""

    def __init__(
        self,
        max_budget_usd: float,
        initial_spent_tbl: float = 0.0,
        initial_spent_cons: float = 0.0,
        initial_calls: int = 0,
    ) -> None:
        if float(max_budget_usd) > HARD_MAX_BUDGET_USD + 1e-9:
            raise ValueError(
                f"Budget cap ${max_budget_usd:.2f} exceeds hard invariant ${HARD_MAX_BUDGET_USD:.2f}"
            )
        self.max_budget_usd = max(0.0, float(max_budget_usd))
        self._lock = threading.Lock()
        self.spent_pricing_table_usd = round(float(initial_spent_tbl), 6)
        self.spent_conservative_usd = round(float(initial_spent_cons), 6)
        self.in_flight_reserved_usd = 0.0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_thought_tokens = 0
        self.call_count = int(initial_calls)

    def reserve(self, amount_usd: float) -> float:
        amt = max(0.0, float(amount_usd))
        with self._lock:
            projected = self.spent_pricing_table_usd + self.in_flight_reserved_usd + amt
            if projected > self.max_budget_usd + 1e-9:
                raise BudgetExceededError(
                    f"Pricing-table cap reached: spent=${self.spent_pricing_table_usd:.4f} "
                    f"+ in_flight=${self.in_flight_reserved_usd:.4f} + reserve=${amt:.4f} "
                    f"> cap=${self.max_budget_usd:.2f}"
                )
            self.in_flight_reserved_usd = round(self.in_flight_reserved_usd + amt, 6)
            return amt

    def release(self, reserved_usd: float) -> None:
        with self._lock:
            self.in_flight_reserved_usd = max(
                0.0, round(self.in_flight_reserved_usd - float(reserved_usd), 6)
            )

    def record_model(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        thought_tokens: int = 0,
        service_tier: str = "standard",
        reserved_usd: float = 0.0,
    ) -> dict[str, float]:
        pr = get_model_pricing(model)
        tier_mult = 0.5 if service_tier.strip().lower() in ("flex", "deferred") else 1.0
        tbl_usd = round(
            tier_mult
            * (
                (max(0, int(input_tokens)) / 1_000_000.0) * pr.input_usd_per_1m_tokens
                + (max(0, int(output_tokens)) / 1_000_000.0) * pr.output_usd_per_1m_tokens
            ),
            6,
        )
        cons_usd = estimate_gemini_cost_usd(
            model, input_tokens, output_tokens, service_tier=service_tier
        )
        with self._lock:
            self.in_flight_reserved_usd = max(
                0.0, round(self.in_flight_reserved_usd - float(reserved_usd), 6)
            )
            self.spent_pricing_table_usd = round(self.spent_pricing_table_usd + tbl_usd, 6)
            self.spent_conservative_usd = round(self.spent_conservative_usd + cons_usd, 6)
            self.total_input_tokens += max(0, int(input_tokens))
            self.total_output_tokens += max(0, int(output_tokens))
            self.total_thought_tokens += max(0, int(thought_tokens))
            self.call_count += 1
        return {
            "pricing_table_cost_usd": tbl_usd,
            "estimated_cost_usd": cons_usd,
        }

    def record_extra_usage(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        thought_tokens: int = 0,
        service_tier: str = "standard",
        reserved_usd: float = 0.0,
        tag: str = "extra",
    ) -> dict[str, float]:
        costs = self.record_model(
            model,
            input_tokens,
            output_tokens,
            thought_tokens,
            service_tier=service_tier,
            reserved_usd=reserved_usd,
        )
        _append_step6_extra_spend(
            costs["pricing_table_cost_usd"], costs["estimated_cost_usd"], tag=tag
        )
        return costs

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_budget_usd": self.max_budget_usd,
                "spent_pricing_table_usd": round(self.spent_pricing_table_usd, 6),
                "spent_conservative_usd": round(self.spent_conservative_usd, 6),
                "in_flight_reserved_usd": round(self.in_flight_reserved_usd, 6),
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "total_thought_tokens": self.total_thought_tokens,
                "call_count": self.call_count,
            }


# ---------------------------------------------------------------------------
# GCS OAuth Token Manager & Direct HTTP-Range URL Helper (from Step 5D)
# ---------------------------------------------------------------------------


class GcsTokenCache:
    """Thread-safe GCS OAuth2 bearer token cache with automatic refresh."""

    def __init__(self, ttl_sec: float = 2400.0) -> None:
        self._ttl = float(ttl_sec)
        self._lock = threading.Lock()
        self._token: str = ""
        self._fetched_at: float = 0.0

    def get(self, *, force_refresh: bool = False) -> str:
        with self._lock:
            now = time.monotonic()
            if force_refresh or not self._token or (now - self._fetched_at) >= self._ttl:
                self._token = subprocess.check_output(
                    ["gcloud", "auth", "print-access-token"], text=True
                ).strip()
                self._fetched_at = now
            return self._token


def gcs_https_url(uri: str) -> str:
    if not uri.startswith("gs://") or "masked" not in uri or "raw.mp4" in uri:
        raise AssertionError(f"NON-MASKED OR INVALID GCS URI BLOCKED: {uri}")
    bkt, _, obj = uri[5:].partition("/")
    return (
        f"https://storage.googleapis.com/storage/v1/b/{bkt}/o/"
        f"{urllib.parse.quote(obj, safe='')}?alt=media"
    )


# ---------------------------------------------------------------------------
# Data Loaders (Fast-CV v4 Predictions, Step 4 Caches, fx4 Feature Bundles)
# ---------------------------------------------------------------------------


def load_v4_predictions(
    train_ids: list[str],
    dev_ids: list[str],
    heldout_ids: set[str],
) -> dict[str, dict[str, Any]]:
    """Loads Train-322 OOF and Cold Dev-Val-87 Fast-CV v4 predictions (zero Heldout access)."""
    tr_raw = json.loads(V4_TRAIN_PREDS_JSON.read_text(encoding="utf-8"))["fast_cv_v4_pure_cv"]
    if not V4_DEV_PREDS_JSON.is_file():
        raise FileNotFoundError(
            f"Missing Cold Dev-Val-87 v4 predictions at {V4_DEV_PREDS_JSON}; "
            "run export_v4_dev_predictions.py first."
        )
    dv_raw = json.loads(V4_DEV_PREDS_JSON.read_text(encoding="utf-8"))["fast_cv_v4_pure_cv"]

    out: dict[str, dict[str, Any]] = {}
    for mid in train_ids:
        assert mid not in heldout_ids
        out[mid] = tr_raw[mid]
    for mid in dev_ids:
        assert mid not in heldout_ids
        out[mid] = dv_raw[mid]
    assert len(out) == len(train_ids) + len(dev_ids)
    return out


def load_step4_docs(allowed_ids: set[str], heldout_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Loads Step 4 Micro-VAR cache documents read-only (zero Heldout access)."""
    docs: dict[str, dict[str, Any]] = {}
    s4_cache = STEP4_DIR / "cache"
    if not s4_cache.is_dir():
        return docs
    for fp in sorted(s4_cache.glob("*.json")):
        if fp.name.startswith("_"):
            continue
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            d = json.loads(fp.read_text(encoding="utf-8"))
            mid = str(d.get("match_id") or fp.stem)
            assert mid not in heldout_ids, f"HELDOUT-103 LEAKAGE BLOCKED: {mid}"
            if mid not in allowed_ids:
                continue
            if d.get("points_a") is None or d.get("points_b") is None:
                continue
            docs[mid] = d
    return docs


def load_fx4_bout_bundle(mid: str, rec: dict[str, Any]) -> dict[str, Any]:
    """Loads Fast-CV v4 2-class YOLO11s-pose + Hand Student v4 feature bundle from fx4 cache."""
    npz_path = FX4_LOCAL_DIR / mid / "features.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing fx4 feature cache: {npz_path}")
    bf = BoutFeatures.load(npz_path)
    fx = bf.arrays
    fh, fw = int(bf.frame_hw[0]), int(bf.frame_hw[1])
    t_arr = fx["t"].astype(np.float64) if "t" in fx else np.zeros(0, dtype=np.float64)
    dur = float(t_arr[-1]) if len(t_arr) > 0 else float(rec.get("duration_sec") or 300.0)
    fg_p85_ath_h = compute_fg_p85_ath_h(fx)
    fg_p85_ref_h = compute_fg_p85_ref_h(fx, fh)
    sm_pair_cx, sm_pair_y1 = precompute_smooth_fg_pair_track(fw, fh, fx)
    h_info = compute_perspective_aware_hijack_arrays(
        fx, fw, fh, fg_p85_ath_h, fg_p85_ref_h, sm_pair_cx, sm_pair_y1
    )
    return {
        "match_id": mid,
        "uniform": str(rec.get("uniform") or "gi"),
        "duration_sec": dur,
        "fw": fw,
        "fh": fh,
        "fx": fx,
        "fg_p85_ath_h": fg_p85_ath_h,
        "fg_p85_ref_h": fg_p85_ref_h,
        "sm_pair_cx": sm_pair_cx,
        "sm_pair_y1": sm_pair_y1,
        "hijack": h_info["hijack"],
    }


def extract_fx4_hand_student_v4_bursts(
    bundle: dict[str, Any],
    *,
    p_thr: float = 0.45,
    cluster_gap_sec: float = 2.0,
) -> list[dict[str, Any]]:
    """Extracts temporal Hand Student v4 (dual-crop 336/224) bursts directly from fx4 cache."""
    fx = bundle["fx"]
    t_6 = fx["t"].astype(np.float64)
    hij = bundle["hijack"]
    n_f = len(t_6)

    pts_samples: list[tuple[float, float]] = []

    if "r_frame" in fx and "r_ps" in fx and "r_tile_ok" in fx:
        r_ok = fx["r_tile_ok"].astype(bool)
        r_fr = fx["r_frame"].astype(np.int64)
        r_ps = fx["r_ps"].astype(np.float32)
        for ri in np.where(r_ok & (r_ps[:, 0] >= p_thr))[0]:
            fk = int(r_fr[ri])
            if 0 <= fk < n_f and float(hij[fk]) < 0.5:
                pts_samples.append((float(t_6[fk]), float(r_ps[ri, 0])))

    if "dr_t" in fx and "dr_ps" in fx and "dr_tile_ok" in fx:
        dr_ok = fx["dr_tile_ok"].astype(bool)
        dr_t = fx["dr_t"].astype(np.float64)
        dr_ps = fx["dr_ps"].astype(np.float32)
        for di in np.where(dr_ok & (dr_ps[:, 0] >= p_thr))[0]:
            ts = float(dr_t[di])
            if n_f > 0:
                fk = int(np.clip(np.searchsorted(t_6, ts), 0, n_f - 1))
                if float(hij[fk]) >= 0.5:
                    continue
            pts_samples.append((ts, float(dr_ps[di, 0])))

    if not pts_samples:
        return []

    pts_samples.sort(key=lambda x: x[0])
    clusters: list[list[tuple[float, float]]] = [[pts_samples[0]]]
    for ts, p in pts_samples[1:]:
        if ts - clusters[-1][-1][0] <= cluster_gap_sec:
            clusters[-1].append((ts, p))
        else:
            clusters.append([(ts, p)])

    bursts: list[dict[str, Any]] = []
    for cl in clusters:
        ts_arr = np.asarray([x[0] for x in cl], dtype=np.float64)
        p_arr = np.asarray([x[1] for x in cl], dtype=np.float32)
        top_k = np.sort(p_arr)[-min(3, len(p_arr)) :]
        score = float(np.mean(top_k))
        peak_i = int(np.argmax(p_arr))
        bursts.append(
            {
                "t0": round(float(ts_arr[0]), 2),
                "t1": round(float(ts_arr[-1]), 2),
                "t_peak": round(float(ts_arr[peak_i]), 2),
                "p_pts": round(score, 4),
                "n_samples": len(cl),
            }
        )
    bursts.sort(key=lambda b: (-float(b["p_pts"]), float(b["t_peak"])))
    return bursts


# ---------------------------------------------------------------------------
# Part 2: Uniform Fast-CV v4 Trigger Selector (Zero GT, Identical Both Splits)
# ---------------------------------------------------------------------------


def select_step6_v4_targets(
    train_ids: list[str],
    dev_ids: list[str],
    zoom_docs: dict[str, dict[str, Any]],
    hero_map: dict[str, tuple[int, int]],
    s4_docs: dict[str, dict[str, Any]],
    s4_targets: dict[str, dict[str, Any]],
    v4_preds: dict[str, dict[str, Any]],
    *,
    max_combined: int = 145,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Selects Step 6 V4-A and V4-B targets strictly from uniform zero-GT signals."""
    raw_targets: dict[str, dict[str, Any]] = {}
    counts: dict[str, dict[str, int]] = {}

    for split_name, mids in (("train_322", train_ids), ("dev_val_87", dev_ids)):
        n_a = n_b = 0
        for mid in mids:
            h_pair = hero_map[mid]
            z_pair = (int(zoom_docs[mid]["points_a"]), int(zoom_docs[mid]["points_b"]))
            v4_doc = v4_preds[mid]
            v4_pair = (int(v4_doc["pred_pts"][0]), int(v4_doc["pred_pts"][1]))
            s4_champ = predict_step4_policy(
                STEP4_FROZEN_CHAMPION_POLICY,
                z_pair,
                h_pair,
                s4_docs.get(mid),
                s4_targets.get(mid),
            )
            d_hz = _l1_pair_dist(h_pair[0], h_pair[1], z_pair[0], z_pair[1])
            d_zv4 = _l1_pair_dist(z_pair[0], z_pair[1], v4_pair[0], v4_pair[1])
            d_s4v4 = _l1_pair_dist(s4_champ[0], s4_champ[1], v4_pair[0], v4_pair[1])

            trig_v4a = (d_hz == 0.0) and (d_zv4 >= 1.0)
            trig_v4b = (d_hz > 0.0) and (d_s4v4 >= 1.0)
            if trig_v4a or trig_v4b:
                if trig_v4a:
                    n_a += 1
                if trig_v4b:
                    n_b += 1
                v4_evs = list(v4_doc.get("events") or [])
                max_v4_conf = max((float(e.get("confidence", 0.0)) for e in v4_evs), default=0.0)
                raw_targets[mid] = {
                    "match_id": mid,
                    "split_v2": split_name,
                    "trig_v4a": trig_v4a,
                    "trig_v4b": trig_v4b,
                    "trigger_kind": "V4-A" if trig_v4a else "V4-B",
                    "l1_dist_v4": round(d_zv4 if trig_v4a else d_s4v4, 2),
                    "total_diff_abs": abs((v4_pair[0] + v4_pair[1]) - (z_pair[0] + z_pair[1])),
                    "max_v4_conf": round(max_v4_conf, 4),
                    "n_v4_events": len(v4_evs),
                }
        counts[split_name] = {
            "n_split": len(mids),
            "trig_v4a": n_a,
            "trig_v4b": n_b,
            "triggered_total": n_a + n_b,
        }

    # Deterministic uniform budget cap ONLY if combined exceeds max_combined
    pruned = False
    prune_rule = "none"
    targets = dict(raw_targets)
    if len(targets) > max_combined:
        pruned = True
        prune_rule = "all_V4B_plus_V4A_total_diff_ge_2"
        targets = {
            m: t
            for m, t in raw_targets.items()
            if t["trig_v4b"] or int(t["total_diff_abs"]) >= 2
        }
        counts = {}
        for split_name, mids in (("train_322", train_ids), ("dev_val_87", dev_ids)):
            n_a = sum(1 for m in mids if m in targets and targets[m]["trig_v4a"])
            n_b = sum(1 for m in mids if m in targets and targets[m]["trig_v4b"])
            counts[split_name] = {
                "n_split": len(mids),
                "trig_v4a": n_a,
                "trig_v4b": n_b,
                "triggered_total": n_a + n_b,
            }

    summary = {
        "train_322": counts["train_322"],
        "dev_val_87": counts["dev_val_87"],
        "combined_v4a": counts["train_322"]["trig_v4a"] + counts["dev_val_87"]["trig_v4a"],
        "combined_v4b": counts["train_322"]["trig_v4b"] + counts["dev_val_87"]["trig_v4b"],
        "combined_triggered_total": len(targets),
        "pruned_for_cap": pruned,
        "prune_rule": prune_rule,
        "step4_champion_policy": STEP4_FROZEN_CHAMPION_POLICY,
    }
    return targets, summary


# ---------------------------------------------------------------------------
# Part 1.3: Fast-CV v4 Evidence Window Builder (<= 38.0s Active Footage)
# ---------------------------------------------------------------------------


def build_v4_evidence_windows(
    zoom_doc: dict[str, Any],
    v4_doc: dict[str, Any],
    bundle: dict[str, Any],
    *,
    v4_conf_thr: float = 0.45,
    fx4_p_thr: float = 0.45,
    max_uncovered_alarms: int = 5,
    max_total_sec: float = 38.0,
    max_clip_sec: float = 9.0,
    merge_gap_sec: float = 1.2,
) -> list[dict[str, Any]]:
    """Combines Zoom v3 AUDIT_WINDOWs + uncovered Fast-CV v4 events & fx4 Hand Student v4 bursts."""
    dur = max(4.0, float(bundle["duration_sec"]))
    z_evs = _zoom_point_events(zoom_doc)
    z_times = [float(e.get("timestamp_sec", e.get("t_sec", 0.0)) or 0.0) for e in z_evs]

    raw_wins: list[dict[str, Any]] = []

    # 1. Every Adaptive Zoom v3 point event window [t_ev - 2.0s, t_ev + 3.2s] (AUDIT_WINDOW)
    pad_pre = 2.0 if len(z_evs) <= 7 else 1.4
    pad_post = 3.2 if len(z_evs) <= 7 else 2.2
    for e in z_evs:
        t_ev = float(e.get("timestamp_sec", e.get("t_sec", 0.0)) or 0.0)
        w0 = max(0.0, t_ev - pad_pre)
        w1 = min(dur, t_ev + pad_post)
        if w1 - w0 < 1.0:
            w1 = min(dur, w0 + 2.0)
        raw_wins.append(
            {
                "w0": round(w0, 2),
                "w1": round(w1, 2),
                "anchor_t": round(t_ev, 2),
                "priority": 3.0,
                "kind": "ZOOM_EVENT",
                "tag": "AUDIT_WINDOW",
            }
        )

    # 2. Uncovered Fast-CV v4 decoded events (confidence >= 0.45) + fx4 Hand Student v4 bursts (p_pts >= 0.45)
    #    - If a Fast-CV v4 decoded event sits right outside an AUDIT_WINDOW (within 5.0s, e.g. a chained
    #      +2 -> +3 or +3 -> +4 transition), extend coverage so the merge step captures the full chain!
    #    - Uncovered alarms > 5.0s from any AUDIT_WINDOW are ranked by confidence / p_pts (up to 5 clips).
    alarm_cands: list[tuple[float, float, float, float, str]] = []
    for ev in v4_doc.get("events") or []:
        conf = float(ev.get("confidence", 0.0) or 0.0)
        ts = float(ev.get("t_sec", -999.0) or -999.0)
        if conf < v4_conf_thr or ts < 0.0:
            continue
        well_covered = any(
            (float(w["w0"]) + 0.5 <= ts <= float(w["w1"]) - 1.0) for w in raw_wins
        )
        if well_covered:
            continue
        w0 = max(0.0, ts - 2.0)
        w1 = min(dur, ts + 3.0)
        if any(abs(ts - zt) <= 5.0 for zt in z_times):
            # Adjacent chained raise right next to an AUDIT_WINDOW -> merge cleanly without taking an alarm slot
            raw_wins.append(
                {
                    "w0": round(w0, 2),
                    "w1": round(w1, 2),
                    "anchor_t": round(ts, 2),
                    "priority": 2.95,
                    "kind": "ZOOM_EVENT",
                    "tag": "AUDIT_WINDOW",
                }
            )
            continue
        # Slight bonus (+0.15) to BiGRU-TCN verified events over raw frame bursts at identical score
        alarm_cands.append((conf + 0.15, w0, w1, ts, "v4_event"))

    fx4_bursts = extract_fx4_hand_student_v4_bursts(bundle, p_thr=fx4_p_thr)
    for b in fx4_bursts:
        tp = float(b["t_peak"])
        if any(abs(tp - zt) <= 5.0 for zt in z_times):
            continue
        w0 = max(0.0, float(b["t0"]) - 1.5)
        w1 = min(dur, float(b["t1"]) + 2.2)
        if w1 - w0 > 5.5:
            w0 = max(0.0, tp - 2.5)
            w1 = min(dur, w0 + 5.5)
        alarm_cands.append((float(b["p_pts"]), w0, w1, tp, "fx4_burst"))

    alarm_cands.sort(key=lambda x: (-x[0], x[3]))
    added_alarm_ts: list[float] = []
    for rank_sc, w0, w1, anchor_t, src_kind in alarm_cands:
        if len(added_alarm_ts) >= max_uncovered_alarms:
            break
        if any(abs(anchor_t - prev_t) <= 4.0 for prev_t in added_alarm_ts):
            continue
        raw_wins.append(
            {
                "w0": round(w0, 2),
                "w1": round(w1, 2),
                "anchor_t": round(anchor_t, 2),
                "priority": 1.8 + min(1.15, rank_sc),
                "kind": "LOCAL_ALARM",
                "tag": "LOCAL_ALARM",
                "alarm_src": src_kind,
            }
        )
        added_alarm_ts.append(anchor_t)

    # 3. Safe fallback when 0 Zoom events and 0 uncovered alarms >= 0.45
    if not raw_wins:
        low_bursts = extract_fx4_hand_student_v4_bursts(bundle, p_thr=0.25)[:4]
        for b in low_bursts:
            tp = float(b["t_peak"])
            w0 = max(0.0, float(b["t0"]) - 1.5)
            w1 = min(dur, float(b["t1"]) + 2.2)
            if w1 - w0 > 5.5:
                w0 = max(0.0, tp - 2.5)
                w1 = min(dur, w0 + 5.5)
            raw_wins.append(
                {
                    "w0": round(w0, 2),
                    "w1": round(w1, 2),
                    "anchor_t": round(tp, 2),
                    "priority": 0.6 + float(b["p_pts"]),
                    "kind": "LOCAL_ALARM",
                    "tag": "LOCAL_ALARM",
                }
            )
    if not raw_wins:
        scrambles = detect_athlete_scramble_burst_times(bundle["fx"], 0.0, dur, max_spikes=4)
        for ts_sc, _pr in scrambles:
            raw_wins.append(
                {
                    "w0": round(max(0.0, ts_sc - 0.5), 2),
                    "w1": round(min(dur, ts_sc + 5.0), 2),
                    "anchor_t": round(ts_sc, 2),
                    "priority": 0.4,
                    "kind": "LOCAL_ALARM",
                    "tag": "LOCAL_ALARM",
                }
            )
    if not raw_wins:
        mid_t = 0.5 * dur
        raw_wins.append(
            {
                "w0": round(max(0.0, mid_t - 4.0), 2),
                "w1": round(min(dur, mid_t + 4.0), 2),
                "anchor_t": round(mid_t, 2),
                "priority": 0.3,
                "kind": "LOCAL_ALARM",
                "tag": "LOCAL_ALARM",
            }
        )

    # Cap by descending priority first, then merge chronologically (gap <= 1.2s, max_clip <= 9.0s)
    ranked = sorted(raw_wins, key=lambda w: (-float(w["priority"]), float(w["w0"])))
    kept: list[dict[str, Any]] = []
    acc_sec = 0.0
    for w in ranked:
        d_s = max(0.0, float(w["w1"]) - float(w["w0"]))
        if acc_sec + d_s > max_total_sec and kept:
            continue
        kept.append(w)
        acc_sec += d_s

    kept.sort(key=lambda w: (float(w["w0"]), -float(w["priority"])))

    merged: list[dict[str, Any]] = []
    for w in kept:
        w0, w1 = float(w["w0"]), float(w["w1"])
        if w1 - w0 > max_clip_sec:
            at = float(w["anchor_t"])
            w0 = max(0.0, at - 0.45 * max_clip_sec)
            w1 = min(dur, w0 + max_clip_sec)
        if merged:
            prev = merged[-1]
            cand_end = max(float(prev["w1"]), w1)
            if (
                w0 <= float(prev["w1"]) + merge_gap_sec
                and (cand_end - float(prev["w0"])) <= max_clip_sec
            ):
                prev["w1"] = round(cand_end, 2)
                prev["priority"] = max(float(prev["priority"]), float(w["priority"]))
                prev["kinds"].add(str(w["kind"]))
                continue
            if w0 < float(prev["w1"]):
                w0 = round(float(prev["w1"]), 2)
                if w1 - w0 < 1.0:
                    w1 = round(min(dur, w0 + 2.0), 2)
        merged.append(
            {
                "w0": round(w0, 2),
                "w1": round(w1, 2),
                "priority": float(w["priority"]),
                "kinds": {str(w["kind"])},
            }
        )

    # Final hard clamp on total active footage <= max_total_sec
    clips: list[dict[str, Any]] = []
    tot = 0.0
    for c in merged:
        d_s = float(c["w1"]) - float(c["w0"])
        if tot + d_s > max_total_sec + 0.25 and clips:
            rem = max_total_sec - tot
            if rem < 2.0:
                continue
            c["w1"] = round(float(c["w0"]) + rem, 2)
            d_s = float(c["w1"]) - float(c["w0"])
        tot += d_s
        banner_tag = "AUDIT_WINDOW" if "ZOOM_EVENT" in c["kinds"] else "LOCAL_ALARM"
        clips.append(
            {
                "clip_id": len(clips) + 1,
                "w0": float(c["w0"]),
                "w1": float(c["w1"]),
                "duration_sec": round(d_s, 2),
                "tag": banner_tag,
                "has_zoom_event": "ZOOM_EVENT" in c["kinds"],
                "has_local_alarm": "LOCAL_ALARM" in c["kinds"],
            }
        )
    return clips


# ---------------------------------------------------------------------------
# Part 1.2: Fast-CV v4 2-Class YOLO11s-pose Referee Cropper
# ---------------------------------------------------------------------------


def compute_v4_micro_var_crop_target(
    fw: int,
    fh: int,
    fx: dict[str, np.ndarray],
    j: int,
    fg_p85_ath_h: float,
    fg_p85_ref_h: float,
    sm_pair_cx: np.ndarray | None,
    sm_pair_y1: np.ndarray | None,
) -> tuple[tuple[float, float, float] | None, str, bool]:
    """Tight upper-body & raised-hand cropper backed by Fast-CV v4 2-class YOLO11s-pose."""
    if j < 0 or j >= len(fx["t"]):
        return None, "none", False

    pair_cx: float | None = None
    if sm_pair_cx is not None and j < len(sm_pair_cx) and np.isfinite(sm_pair_cx[j]):
        pair_cx = float(sm_pair_cx[j])

    fg_ay1_list: list[float] = []
    valid_acx: list[float] = []
    valid_acy: list[float] = []
    valid_ay1: list[float] = []
    valid_ay2: list[float] = []
    if "ath_box" in fx and len(fx["ath_box"]) > j:
        for bi in (0, 1):
            b = fx["ath_box"][j, bi]
            if len(b) >= 4 and np.all(np.isfinite(b[:4])):
                ax1, ay1, ax2, ay2 = [float(v) for v in b[:4]]
                aw, ah = ax2 - ax1, ay2 - ay1
                acx = 0.5 * (ax1 + ax2)
                acy = 0.5 * (ay1 + ay2)
                is_margin = (
                    (acx < 0.14 * fw or acx > 0.86 * fw)
                    and (ah / max(1.0, aw) >= 1.65)
                    and (ay2 < 0.78 * fh)
                )
                if aw > 18.0 and ah > 18.0 and (not is_margin) and ay2 >= 0.38 * fh:
                    valid_acx.append(acx)
                    valid_acy.append(acy)
                    valid_ay1.append(ay1)
                    valid_ay2.append(ay2)
                    if ay2 >= 0.70 * fh:
                        fg_ay1_list.append(ay1)
    if sm_pair_y1 is not None and j < len(sm_pair_y1) and np.isfinite(sm_pair_y1[j]):
        fg_ay1_list.append(float(sm_pair_y1[j]))

    rb_all = fx.get("ref_box")
    rb_valid: tuple[float, float, float, float] | None = None
    mode_tag = "v4_ref_pose"
    if rb_all is not None and len(rb_all) > j:
        cand = rb_all[j]
        if len(cand) >= 4 and np.all(np.isfinite(cand[:4])):
            x1, y1, x2, y2 = [float(v) for v in cand[:4]]
            bw, bh = x2 - x1, y2 - y1
            rcx = 0.5 * (x1 + x2)
            is_near_ath = False
            is_detached = False
            if valid_acx:
                ax_m = float(np.mean(valid_acx))
                ay_m = float(np.mean(valid_acy))
                ay2_m = float(np.max(valid_ay2))
                d_h = math.hypot(rcx - ax_m, y2 - ay_m) / max(1.0, bh)
                yd_h = abs(ay2_m - y2) / max(1.0, bh)
                dx_fw = abs(rcx - ax_m) / float(fw)
                if d_h <= 1.80 and yd_h <= 0.85:
                    is_near_ath = True
                if dx_fw >= 0.24 and d_h >= 2.25:
                    is_detached = True

            raw_tiny = (fg_p85_ath_h >= 155.0) and (bh < 0.52 * fg_p85_ath_h) and (y2 < 0.48 * fh)
            raw_sm_bg = (fg_p85_ref_h >= 0.30 * fh) and (bh < 0.68 * fg_p85_ref_h) and (y2 < 0.74 * fh)
            is_tiny = raw_tiny and (not is_near_ath)
            is_sm_bg = raw_sm_bg and (not is_near_ath)
            is_beh = bool(fg_ay1_list) and (y2 < min(fg_ay1_list) - 0.05 * fh) and (not is_near_ath)
            is_full_fg = (
                (fg_p85_ref_h >= 0.26 * fh and bh >= 0.76 * fg_p85_ref_h and y2 >= 0.66 * fh)
                or ((0.28 * fw <= rcx <= 0.72 * fw) and (y2 >= 0.66 * fh) and (bh >= 0.36 * fh))
            ) and (not is_beh) and (not is_sm_bg)
            is_adj = (
                (not is_full_fg)
                and (not is_near_ath)
                and (
                    is_detached
                    or (
                        pair_cx is not None
                        and abs(rcx - pair_cx) > 0.28 * fw
                        and ((not valid_acx) or min(abs(rcx - ax) for ax in valid_acx) > 0.26 * fw)
                    )
                )
            )
            if (
                bw > 14.0
                and bh > 14.0
                and (not is_tiny)
                and (not is_sm_bg)
                and (not is_beh)
                and (not is_adj)
            ):
                rb_valid = (x1, y1, x2, y2)
                if is_near_ath and (raw_tiny or raw_sm_bg):
                    mode_tag = "far_corner_fg_ref"
            elif (
                (not valid_acx)
                and bw > 14.0
                and bh >= 0.16 * fh
                and y2 >= 0.35 * fh
                and (not is_beh)
            ):
                # Prefer trained 2-class fx4 center_referee box over crowd/spectator fallback
                # when athletes are momentarily off-camera edge.
                rb_valid = (x1, y1, x2, y2)
                mode_tag = "v4_ref_pose"

    if rb_valid is not None:
        x1, y1, x2, y2 = rb_valid
        bw, bh = x2 - x1, y2 - y1
        cx = 0.5 * (x1 + x2)
        if mode_tag == "far_corner_fg_ref" and valid_acx:
            cx = 0.65 * cx + 0.35 * float(np.mean(valid_acx))

        top_target = max(0.0, y1 - 0.40 * bh)
        sz = max(bh * 1.42, bw * 2.15, fh * 0.36)
        kp_guided = False

        # Keypoint-guided raised-wrist headroom & centering from YOLO11s-pose 17 keypoints
        if (
            "ref_has_kp" in fx
            and "ref_kp" in fx
            and "ref_sc" in fx
            and bool(fx["ref_has_kp"][j])
        ):
            kp = fx["ref_kp"][j, :17]
            sc = fx["ref_sc"][j, :17]
            raised_wrists: list[tuple[float, float]] = []
            for sh_i, wr_i in ((5, 9), (6, 10)):
                if float(sc[wr_i]) >= 0.35 and float(sc[sh_i]) >= 0.30:
                    wx, wy = float(kp[wr_i, 0]), float(kp[wr_i, 1])
                    sy = float(kp[sh_i, 1])
                    in_bounds = (0.0 <= wx <= fw) and (0.0 <= wy <= fh)
                    near_box = (x1 - 0.65 * bh <= wx <= x2 + 0.65 * bh) and (
                        y1 - 0.75 * bh <= wy <= y2 + 0.20 * bh
                    )
                    if in_bounds and near_box and (wy < sy + 0.12 * bh):
                        raised_wrists.append((wx, wy))
            if raised_wrists:
                kp_guided = True
                top_w = min(wy for _, wy in raised_wrists)
                mean_wx = float(np.mean([wx for wx, _ in raised_wrists]))
                top_target = max(0.0, min(top_target, top_w - 0.28 * bh))
                cx = 0.76 * cx + 0.24 * mean_wx
                # Guarantee horizontal span covers both shoulders and raised wrist(s)
                span_x = max(abs(wx - cx) for wx, _ in raised_wrists)
                sz = max(sz, 2.35 * span_x)

        sz = min(sz, float(min(fw, fh)) * 0.84)
        cy = top_target + 0.5 * sz
        return (cx, cy, sz), mode_tag, kp_guided

    if valid_acx:
        ax_c = float(np.mean(valid_acx))
        ay1_min = float(np.min(valid_ay1))
        ay2_max = float(np.max(valid_ay2))
        loc_h = max(ay2_max - ay1_min, 0.16 * fh)
        sz = min(max(loc_h * 2.25, fh * 0.42), float(min(fw, fh)) * 0.84)
        top_target = max(0.0, ay1_min - 0.48 * sz)
        return (ax_c, top_target + 0.5 * sz, sz), "ath_2p5x_fallback", False

    if pair_cx is not None:
        py1_est = min(fg_ay1_list) if fg_ay1_list else (0.46 * fh)
        sz = min(max(fh * 0.56, fg_p85_ath_h * 2.15), float(min(fw, fh)) * 0.84)
        top_target = max(0.0, py1_est - 0.42 * sz)
        return (pair_cx, top_target + 0.5 * sz, sz), "ath_2p5x_fallback", False

    fb_box, fb_tag = _fallback_upright_det_crop(fw, fh, fx, j)
    return fb_box, fb_tag, False


# ---------------------------------------------------------------------------
# Part 1.1: Direct HTTP-Range 8 fps Single-Pass Reel Renderer (Zero Full DL!)
# ---------------------------------------------------------------------------


def _decode_clip_frames_pipe(
    src_spec: str,
    w0: float,
    clip_dur: float,
    fw: int,
    fh: int,
    *,
    decode_fps: int = 8,
    bearer_token: str | None = None,
) -> list[np.ndarray]:
    """Decodes one clip directly to raw BGR24 frames in memory via ffmpeg (-an)."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if bearer_token is not None:
        cmd.extend(
            [
                "-headers",
                f"Authorization: Bearer {bearer_token}\r\n",
                "-reconnect",
                "1",
                "-reconnect_streamed",
                "1",
                "-reconnect_delay_max",
                "2",
                "-rw_timeout",
                "30000000",
            ]
        )
    cmd.extend(
        [
            "-ss",
            f"{w0:.3f}",
            "-i",
            src_spec,
            "-t",
            f"{clip_dur:.3f}",
            "-an",
            "-vf",
            f"fps={int(decode_fps)},scale={fw}:{fh}:flags=fast_bilinear",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ]
    )
    frame_bytes = fw * fh * 3
    dec = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=max(frame_bytes * 2, 1 << 22),
    )
    assert dec.stdout is not None and dec.stderr is not None
    frames: list[np.ndarray] = []
    try:
        while True:
            raw = dec.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frames.append(np.frombuffer(raw, dtype=np.uint8).reshape((fh, fw, 3)).copy())
    finally:
        dec.stdout.close()
        err_txt = dec.stderr.read().decode("utf-8", "ignore").strip()
        dec.stderr.close()
        rc = dec.wait()
    if rc != 0 or not frames:
        raise RuntimeError(f"ffmpeg clip decode rc={rc} frames={len(frames)} err={err_txt[:180]}")
    return frames


def render_v4_micro_var_reel(
    safe_uri: str,
    dest_mp4: Path,
    tmp_dir: Path,
    bundle: dict[str, Any],
    clips: list[dict[str, Any]],
    token_cache: GcsTokenCache,
    *,
    decode_fps: int = 8,
    container_fps: int = 4,
    left_size: int = 512,
    right_width: int = 768,
    divider_frames: int = 2,
    smoke_save_dir: Path | None = None,
    smoke_prefix: str = "",
) -> dict[str, Any]:
    """Renders 1280x512 8fps (0.5x container_fps=4) reel directly via GCS HTTP-Range seeking."""
    t_render0 = time.perf_counter()
    out_w = int(left_size) + int(right_width)
    out_h = int(left_size)
    fx = bundle["fx"]
    fx_t = fx["t"].astype(np.float64) if (fx is not None and "t" in fx) else None
    fw, fh = int(bundle["fw"]), int(bundle["fh"])
    fg_p85_ath_h = float(bundle["fg_p85_ath_h"])
    fg_p85_ref_h = float(bundle["fg_p85_ref_h"])
    sm_pair_cx = bundle["sm_pair_cx"]
    sm_pair_y1 = bundle["sm_pair_y1"]

    https_url = gcs_https_url(safe_uri)
    fallback_dl_path: Path | None = None
    io_mode = "http_range"
    n_http_range_clips = 0
    n_fallback_clips = 0
    io_decode_sec = 0.0

    proc = subprocess.Popen(
        [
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
            str(int(container_fps)),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-maxrate",
            "950k",
            "-bufsize",
            "1900k",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None

    written = 0
    n_divider_frames = 0
    n_refbox = 0
    n_kp_guided = 0
    n_far_fg = 0
    n_fallback = 0
    n_glare = 0
    glare_sum = 0.0
    saved_divider = False
    saved_glare = False
    saved_clip_samples = 0

    try:
        for ci, clip in enumerate(clips):
            cid = int(clip["clip_id"])
            w0 = float(clip["w0"])
            w1 = float(clip["w1"])
            tag = str(clip["tag"])
            clip_dur = max(0.5, w1 - w0)

            if ci > 0 and divider_frames > 0:
                div_img = _make_divider_frame(out_w, out_h, cid, w0, w1, tag)
                for _ in range(divider_frames):
                    proc.stdin.write(div_img.tobytes())
                    written += 1
                    n_divider_frames += 1
                if smoke_save_dir is not None and not saved_divider:
                    smoke_save_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(
                        str(smoke_save_dir / f"{smoke_prefix}_divider_clip{cid}.jpg"), div_img
                    )
                    saved_divider = True

            # Direct HTTP-Range clip fetch & 8fps decode (with clean token-refresh & local fallback)
            t_io0 = time.perf_counter()
            frames: list[np.ndarray] | None = None
            if fallback_dl_path is None:
                try:
                    tok = token_cache.get()
                    frames = _decode_clip_frames_pipe(
                        https_url, w0, clip_dur, fw, fh, decode_fps=decode_fps, bearer_token=tok
                    )
                    n_http_range_clips += 1
                except (RuntimeError, OSError, subprocess.SubprocessError):
                    try:
                        tok = token_cache.get(force_refresh=True)
                        frames = _decode_clip_frames_pipe(
                            https_url, w0, clip_dur, fw, fh, decode_fps=decode_fps, bearer_token=tok
                        )
                        n_http_range_clips += 1
                    except (RuntimeError, OSError, subprocess.SubprocessError) as exc_rng:
                        logger.warning(
                            "HTTP-Range clip seek failed (%s); falling back to GCS download once.",
                            str(exc_rng)[:120],
                        )
                        fallback_dl_path = tmp_dir / "masked_src_fallback.mp4"
                        download_masked_gcs_video(safe_uri, fallback_dl_path)
                        io_mode = "gcs_download_fallback"

            if frames is None:
                assert fallback_dl_path is not None and fallback_dl_path.is_file()
                frames = _decode_clip_frames_pipe(
                    str(fallback_dl_path), w0, clip_dur, fw, fh, decode_fps=decode_fps
                )
                n_fallback_clips += 1
            io_decode_sec += time.perf_counter() - t_io0

            ema_state: tuple[float, float, float] | None = None
            last_mode = "v4_ref_pose"
            mid_f_idx = max(4, min(len(frames) - 1, round(0.5 * len(frames))))
            for f_idx, frm in enumerate(frames):
                cur_t = w0 + (f_idx / float(decode_fps))
                tgt_box: tuple[float, float, float] | None = None
                kp_g = False
                if fx_t is not None and len(fx_t) > 0:
                    j = int(np.argmin(np.abs(fx_t - cur_t)))
                    if abs(float(fx_t[j]) - cur_t) <= 1.0:
                        tgt_box, last_mode, kp_g = compute_v4_micro_var_crop_target(
                            fw,
                            fh,
                            fx,
                            j,
                            fg_p85_ath_h,
                            fg_p85_ref_h,
                            sm_pair_cx,
                            sm_pair_y1,
                        )
                if tgt_box is not None:
                    tcx, tcy, tsz = tgt_box
                    if ema_state is None:
                        ema_state = (tcx, tcy, tsz)
                    else:
                        alpha = (
                            0.34 if last_mode in ("v4_ref_pose", "far_corner_fg_ref") else 0.26
                        )
                        ema_state = (
                            alpha * tcx + (1.0 - alpha) * ema_state[0],
                            alpha * tcy + (1.0 - alpha) * ema_state[1],
                            alpha * tsz + (1.0 - alpha) * ema_state[2],
                        )
                elif ema_state is None:
                    ema_state = (fw * 0.5, fh * 0.40, min(fw, fh) * 0.58)

                (x0, y0, x1, y1), ema_state = compute_smooth_referee_crop_box(
                    fw, fh, None, ema_state, alpha=0.0
                )
                if kp_g:
                    n_kp_guided += 1
                if last_mode == "ath_2p5x_fallback":
                    n_fallback += 1
                    mode_short = "PAIR+REF ZOOM"
                elif last_mode == "far_corner_fg_ref":
                    n_far_fg += 1
                    mode_short = "FAR-CORNER ZOOM"
                else:
                    n_refbox += 1
                    mode_short = "V4-POSE HAND ZOOM"

                crop = frm[y0:y1, x0:x1]
                left_raw = cv2.resize(crop, (left_size, out_h), interpolation=cv2.INTER_CUBIC)
                left, g_strength = apply_selective_glare_recovery(left_raw)
                if g_strength > 0.0:
                    n_glare += 1
                    glare_sum += g_strength

                right = cv2.resize(frm, (right_width, out_h), interpolation=cv2.INTER_AREA)
                comp = np.hstack([left, right])

                cv2.rectangle(comp, (0, out_h - 32), (out_w - 1, out_h - 1), (12, 16, 22), -1)
                cv2.line(comp, (left_size, 0), (left_size, out_h - 1), (45, 55, 70), 2)
                cv2.putText(
                    comp,
                    f"8fps 0.5x | {mode_short}",
                    (10, out_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (140, 240, 255),
                    2,
                    cv2.LINE_AA,
                )
                banner_r = f"CLIP #{cid} | t={cur_t:.2f}s | {tag}"
                cv2.putText(
                    comp,
                    banner_r,
                    (left_size + 12, out_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                proc.stdin.write(comp.tobytes())
                written += 1

                if smoke_save_dir is not None:
                    if saved_clip_samples < 2 and f_idx == mid_f_idx:
                        smoke_save_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(
                            str(smoke_save_dir / f"{smoke_prefix}_clip{cid}_frame.jpg"), comp
                        )
                        saved_clip_samples += 1
                    if (not saved_glare) and g_strength >= 0.18 and f_idx >= 6:
                        smoke_save_dir.mkdir(parents=True, exist_ok=True)
                        cmp_img = np.hstack([left_raw, left])
                        cv2.putText(
                            cmp_img,
                            f"RAW t={cur_t:.2f}s",
                            (12, 28),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 255),
                            2,
                        )
                        cv2.putText(
                            cmp_img,
                            f"GLARE-RECOVERED (s={g_strength:.2f})",
                            (left_size + 12, 28),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 128),
                            2,
                        )
                        cv2.imwrite(
                            str(smoke_save_dir / f"{smoke_prefix}_glare_cmp.jpg"), cmp_img
                        )
                        saved_glare = True
    finally:
        proc.stdin.close()
        rc = proc.wait()
        if fallback_dl_path is not None:
            with contextlib.suppress(OSError):
                fallback_dl_path.unlink(missing_ok=True)
        if rc != 0:
            raise RuntimeError(f"ffmpeg step6 micro-VAR reel encode failed (rc={rc})")

    render_encode_sec = time.perf_counter() - t_render0
    active_frames = written - n_divider_frames
    return {
        "decode_fps": int(decode_fps),
        "container_fps": int(container_fps),
        "width": out_w,
        "height": out_h,
        "io_mode": io_mode,
        "io_decode_sec": round(io_decode_sec, 3),
        "render_encode_sec": round(render_encode_sec, 3),
        "n_http_range_clips": n_http_range_clips,
        "n_fallback_clips": n_fallback_clips,
        "n_clips": len(clips),
        "active_footage_sec": round(sum(float(c["duration_sec"]) for c in clips), 2),
        "n_frames": written,
        "n_active_frames": active_frames,
        "n_divider_frames": n_divider_frames,
        "n_refbox_frames": n_refbox,
        "n_kp_hand_guided_frames": n_kp_guided,
        "n_far_corner_fg_frames": n_far_fg,
        "n_fallback_frames": n_fallback,
        "fallback_frame_pct": round(100.0 * n_fallback / max(1, active_frames), 1),
        "n_glare_recovered_frames": n_glare,
        "mean_glare_strength": round(glare_sum / max(1, n_glare), 3) if n_glare else 0.0,
        "container_duration_sec": round(written / float(container_fps), 2),
        "video_bytes": int(dest_mp4.stat().st_size) if dest_mp4.is_file() else 0,
    }


# ---------------------------------------------------------------------------
# Gemini Interaction Invocation Helper (Supports Neon low/medium & Hydrogen)
# ---------------------------------------------------------------------------


def invoke_micro_var_interaction(
    raw_client: Any,
    up_uri: str,
    prompt: str,
    guard: UnifiedCycleBudgetGuard,
    *,
    model: str = "gemini-4-neon",
    resolution: str = "high",
    thinking_level: str = "medium",
    neon_tier: NeonServiceTierTracker | None = None,
    force_standard_tier: bool = False,
    record_as_extra_tag: str = "",
    reserved_usd: float = 0.0,
) -> dict[str, Any]:
    """Runs one Interactions API Micro-VAR call and returns parsed JSON + usage + exact cost."""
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

    if force_standard_tier or neon_tier is None or model != "gemini-4-neon":
        tiers_plan: tuple[str, ...] = ("standard",)
    else:
        cur_t = neon_tier.current_tier()
        tiers_plan = ("flex", "standard") if cur_t == "flex" else ("standard",)

    inter = None
    actual_tier = "standard"
    t_api0 = time.perf_counter()
    last_exc: Exception | None = None

    for tier_try in tiers_plan:
        call_kw = dict(base_kwargs)
        if tier_try == "flex":
            call_kw["service_tier"] = "flex"
        try:
            inter_obj = _call_with_retries(
                lambda _kw=call_kw: raw_client.interactions.create(**_kw)
            )
            st_cur = str(_interaction_field(inter_obj, "status") or "").strip().lower()
            cid = str(_interaction_field(inter_obj, "id") or "").strip()
            dl_cur = time.monotonic() + (300.0 if tier_try == "flex" else 420.0)
            poll_dt = 5.0 if tier_try == "flex" else 2.5
            while st_cur and st_cur != "completed" and cid:
                if st_cur in _TERMINAL_POLL_STATUSES or st_cur == "incomplete":
                    in_f, out_f, th_f = extract_interaction_usage(inter_obj)
                    if in_f > 0 or out_f > 0:
                        guard.record_extra_usage(
                            model, in_f, out_f, th_f, service_tier=tier_try, tag="failed_poll"
                        )
                    err_info = _interaction_field(inter_obj, "error")
                    raise RuntimeError(f"step6 interaction {cid} status={st_cur} err={err_info}")
                if time.monotonic() >= dl_cur:
                    with contextlib.suppress(Exception):
                        raw_client.interactions.cancel(id=cid)
                    raise TimeoutError(f"step6 interaction {cid} ({tier_try}) timed out")
                time.sleep(poll_dt)
                inter_obj = _call_with_retries(
                    lambda _id=cid: raw_client.interactions.get(id=_id)
                )
                st_cur = str(_interaction_field(inter_obj, "status") or "").strip().lower()
            inter = inter_obj
            actual_tier = tier_try
            if tier_try == "flex" and neon_tier is not None:
                neon_tier.report_flex_success()
            break
        except Exception as exc:
            last_exc = exc
            if tier_try == "flex" and neon_tier is not None:
                msg_l = str(exc).lower()
                hard_err = (
                    ("503" in msg_l) or ("unavailable" in msg_l) or ("exhausted" in msg_l)
                )
                neon_tier.report_flex_failure(
                    f"step6: {type(exc).__name__}", hard_error=hard_err
                )
                continue
            raise

    if inter is None:
        assert last_exc is not None
        raise last_exc

    api_lat_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
    raw_text = extract_interaction_text(inter)
    parsed = parse_json_lenient(raw_text)
    in_tok, out_tok, th_tok = extract_interaction_usage(inter)

    if record_as_extra_tag:
        costs = guard.record_extra_usage(
            model,
            in_tok,
            out_tok,
            th_tok,
            service_tier=actual_tier,
            reserved_usd=reserved_usd,
            tag=record_as_extra_tag,
        )
    else:
        costs = guard.record_model(
            model,
            in_tok,
            out_tok,
            th_tok,
            service_tier=actual_tier,
            reserved_usd=reserved_usd,
        )

    return {
        "model": model,
        "resolution": resolution,
        "thinking_level": thinking_level,
        "service_tier": actual_tier,
        "api_latency_ms": api_lat_ms,
        "input_tokens": int(in_tok),
        "output_tokens": int(out_tok),
        "thought_tokens": int(th_tok),
        "pricing_table_cost_usd": float(costs["pricing_table_cost_usd"]),
        "estimated_cost_usd": float(costs["estimated_cost_usd"]),
        "parsed": parsed,
    }


def _pack_cache_result(
    mid: str,
    is_train: bool,
    safe_uri: str,
    trig_info: dict[str, Any],
    clips: list[dict[str, Any]],
    vmeta: dict[str, Any],
    call_out: dict[str, Any],
    duration_sec: float,
    total_latency_ms: float,
    upload_sec: float,
) -> dict[str, Any]:
    parsed = call_out["parsed"]
    events = normalize_micro_var_events(parsed, duration_sec, clips, dedup_window_sec=2.5)
    pa, pb = _enforce_ibjjf_no_one(*sum_event_points(events))
    return {
        "match_id": mid,
        "split_v2": "train_322" if is_train else "dev_val_87",
        "wave": "step6_v4_micro_var_8fps",
        "mode": f"uniform_step6_v4_8fps_{call_out['resolution']}_{call_out['thinking_level']}",
        "gcs_masked_uri": safe_uri,
        "model": call_out["model"],
        "resolution": call_out["resolution"],
        "thinking_level": call_out["thinking_level"],
        "trigger_info": {
            "trig_v4a": bool(trig_info["trig_v4a"]),
            "trig_v4b": bool(trig_info["trig_v4b"]),
            "trigger_kind": str(trig_info["trigger_kind"]),
            "l1_dist_v4": float(trig_info["l1_dist_v4"]),
            "n_v4_events": int(trig_info["n_v4_events"]),
        },
        "clips": clips,
        "video_meta": vmeta,
        "upload_sec": round(upload_sec, 3),
        "service_tier": call_out["service_tier"],
        "max_output_tokens": 16384,
        "latency_ms": round(total_latency_ms, 2),
        "api_latency_ms": call_out["api_latency_ms"],
        "input_tokens": call_out["input_tokens"],
        "output_tokens": call_out["output_tokens"],
        "thought_tokens": call_out["thought_tokens"],
        "pricing_table_cost_usd": call_out["pricing_table_cost_usd"],
        "estimated_cost_usd": call_out["estimated_cost_usd"],
        "points_a": int(pa),
        "points_b": int(pb),
        "events": events,
        "clip_verdicts": parsed.get("clip_verdicts") if isinstance(parsed, dict) else [],
        "raw_parsed": parsed,
        "from_cache": False,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def run_one_step6_match(
    rec: dict[str, Any],
    zoom_doc: dict[str, Any],
    v4_doc: dict[str, Any],
    trig_info: dict[str, Any],
    split_ctx: dict[str, Any],
    raw_client: Any,
    token_cache: GcsTokenCache,
    neon_tier: NeonServiceTierTracker,
    guard: UnifiedCycleBudgetGuard,
    *,
    model: str = "gemini-4-neon",
    resolution: str = "high",
    thinking_level: str = "medium",
    max_total_sec: float = 38.0,
) -> dict[str, Any]:
    """Runs Step 6 Direct HTTP-Range 8 fps Blind Micro-VAR for one match and writes atomic cache."""
    mid = str(rec["match_id"])
    safe_uri = assert_masked_allowed_record(
        rec, split_ctx["allowed_ids"], split_ctx["heldout_ids"], split_ctx["quarantined_ids"]
    )
    is_train = mid in split_ctx["train_set"]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{mid}.json"
    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        d["from_cache"] = True
        return d

    bundle = load_fx4_bout_bundle(mid, rec)
    clips = build_v4_evidence_windows(
        zoom_doc, v4_doc, bundle, max_total_sec=float(max_total_sec)
    )

    pr = get_model_pricing(model)
    est_frames = (
        round(sum(float(c["duration_sec"]) for c in clips) * 8.0) + max(0, len(clips) - 1) * 2
    )
    tok_per_fr = 285.0 if resolution == "high" else 90.0
    est_in_tok = int(est_frames * tok_per_fr + 2500)
    reserve_usd = max(0.06, (est_in_tok / 1_000_000.0) * pr.input_usd_per_1m_tokens + 0.045)
    res_amt = guard.reserve(reserve_usd)
    released = False
    t_m0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"rm_step6_{mid[:12]}_") as td:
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

            if cache_path.is_file():
                guard.release(res_amt)
                released = True
                d = json.loads(cache_path.read_text(encoding="utf-8"))
                d["from_cache"] = True
                return d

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

            prompt = build_micro_var_prompt(bundle, zoom_doc, clips)
            call_out = invoke_micro_var_interaction(
                raw_client,
                up_uri,
                prompt,
                guard,
                model=model,
                resolution=resolution,
                thinking_level=thinking_level,
                neon_tier=neon_tier,
                reserved_usd=res_amt,
            )
            released = True

            result = _pack_cache_result(
                mid,
                is_train,
                safe_uri,
                trig_info,
                clips,
                vmeta,
                call_out,
                float(bundle["duration_sec"]),
                (time.perf_counter() - t_m0) * 1000.0,
                upload_sec,
            )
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


# ---------------------------------------------------------------------------
# Part 3: Train-322-Only 3-Match Visual Smoke + Thinking / Hydrogen Benchmark
# ---------------------------------------------------------------------------


def run_train322_smoke_and_speed_bench(
    split_ctx: dict[str, Any],
    zoom_docs: dict[str, dict[str, Any]],
    hero_map: dict[str, tuple[int, int]],
    s4_docs: dict[str, dict[str, Any]],
    s4_targets: dict[str, dict[str, Any]],
    v4_preds: dict[str, dict[str, Any]],
    targets: dict[str, dict[str, Any]],
    raw_client: Any,
    token_cache: GcsTokenCache,
    guard: UnifiedCycleBudgetGuard,
    *,
    max_total_sec: float = 38.0,
) -> dict[str, Any]:
    """Runs 3-match Train-322 visual smoke + Neon(low vs medium) + Hydrogen(low) benchmark."""
    train_ids: list[str] = split_ctx["train_ids"]
    train_set: set[str] = split_ctx["train_set"]
    gold = split_ctx["gold_by_id"]

    # Deterministic Train-322 smoke selection:
    # 1) V4-A missed-raise match (Hero == Zoom, v4 > Zoom)
    # 2) Two V4-B disputed/hijacked matches (one undercount/missed, one false-positive/high-hijack)
    preferred = [
        "fac_cbjj_hud_KferX2roQCo_10174",
        "fac_smoothcomp_pbjjf_mZVCSUssuOI_31298",
        "fac_ibjjf_hud_dBZYK-YuMuU_16504",
    ]
    smoke_mids: list[str] = [m for m in preferred if m in train_set and m in targets]
    if len(smoke_mids) < 3:
        for m in train_ids:
            if m in targets and m not in smoke_mids:
                smoke_mids.append(m)
            if len(smoke_mids) >= 3:
                break
    assert len(smoke_mids) == 3
    for mid in smoke_mids:
        assert mid in train_set, f"NO-PEEKING GUARD: non-Train smoke match blocked: {mid}"

    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    configs = (
        ("neon_high_medium", "gemini-4-neon", "high", "medium"),
        ("neon_high_low", "gemini-4-neon", "high", "low"),
        ("hydrogen_high_low", "gemini-4-hydrogen", "high", "low"),
    )

    per_match_records: list[dict[str, Any]] = []
    cached_by_cfg: dict[str, dict[str, dict[str, Any]]] = {c[0]: {} for c in configs}

    for mid in smoke_mids:
        rec = gold[mid]
        safe_uri = assert_masked_allowed_record(
            rec, split_ctx["allowed_ids"], split_ctx["heldout_ids"], split_ctx["quarantined_ids"]
        )
        bundle = load_fx4_bout_bundle(mid, rec)
        clips = build_v4_evidence_windows(
            zoom_docs[mid], v4_preds[mid], bundle, max_total_sec=float(max_total_sec)
        )
        prompt = build_micro_var_prompt(bundle, zoom_docs[mid], clips)

        with tempfile.TemporaryDirectory(prefix=f"rm_step6_smoke_{mid[:12]}_") as td:
            tmp_dir = Path(td)
            reel_path = tmp_dir / "smoke_v4_8fps.mp4"
            up_name = ""
            try:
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
                    smoke_save_dir=SMOKE_DIR,
                    smoke_prefix=mid,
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

                g = gold[mid]
                ga, gb = int(g["final_points_a"]), int(g["final_points_b"])
                za, zb = int(zoom_docs[mid]["points_a"]), int(zoom_docs[mid]["points_b"])
                ha, hb = hero_map[mid]
                v4a, v4b = int(v4_preds[mid]["pred_pts"][0]), int(v4_preds[mid]["pred_pts"][1])
                s4a, s4b = predict_step4_policy(
                    STEP4_FROZEN_CHAMPION_POLICY,
                    (za, zb),
                    (ha, hb),
                    s4_docs.get(mid),
                    s4_targets.get(mid),
                )

                cfg_results: dict[str, Any] = {}
                for cfg_key, mdl, res_lvl, th_lvl in configs:
                    pr = get_model_pricing(mdl)
                    est_res = max(0.02, (int(vmeta["n_frames"]) * 285.0 / 1e6) * pr.input_usd_per_1m_tokens + 0.03)
                    r_amt = guard.reserve(est_res)
                    rel_done = False
                    try:
                        # Record as extra spend initially; winning Neon config will stay in extra ledger
                        # AND its cache file will have pricing_table_cost_usd=0.0? NO, cleaner:
                        # record ALL 3 benchmark calls in extra ledger, and when writing winning cache,
                        # mark "cost_already_in_extra_ledger": True so sum_step6_spend_usd never double counts!
                        # Even simpler: keep winning Neon call out of extra ledger and write it to cache,
                        # after choosing winner! Let's record in memory first, then commit once winner is known.
                        call_out = invoke_micro_var_interaction(
                            raw_client,
                            up_uri,
                            prompt,
                            guard,
                            model=mdl,
                            resolution=res_lvl,
                            thinking_level=th_lvl,
                            force_standard_tier=True,
                            record_as_extra_tag="",
                            reserved_usd=r_amt,
                        )
                        rel_done = True
                    finally:
                        if not rel_done:
                            guard.release(r_amt)

                    packed = _pack_cache_result(
                        mid,
                        True,
                        safe_uri,
                        targets[mid],
                        clips,
                        vmeta,
                        call_out,
                        float(bundle["duration_sec"]),
                        (float(vmeta["render_encode_sec"]) + upload_sec) * 1000.0
                        + float(call_out["api_latency_ms"]),
                        upload_sec,
                    )
                    cached_by_cfg[cfg_key][mid] = packed
                    pa, pb = int(packed["points_a"]), int(packed["points_b"])
                    eb = err_best(pa, pb, ga, gb)
                    cfg_results[cfg_key] = {
                        "model": mdl,
                        "thinking_level": th_lvl,
                        "service_tier": packed["service_tier"],
                        "pred_pts": [pa, pb],
                        "err_best": eb,
                        "exact": eb == 0.0,
                        "api_latency_sec": round(float(packed["api_latency_ms"]) / 1000.0, 2),
                        "e2e_wall_sec": round(float(packed["latency_ms"]) / 1000.0, 2),
                        "input_tokens": int(packed["input_tokens"]),
                        "output_tokens": int(packed["output_tokens"]),
                        "thought_tokens": int(packed["thought_tokens"]),
                        "pricing_table_cost_usd": float(packed["pricing_table_cost_usd"]),
                        "n_events": len(packed["events"]),
                    }

                per_match_records.append(
                    {
                        "match_id": mid,
                        "trigger_kind": targets[mid]["trigger_kind"],
                        "train322_gt": [ga, gb],
                        "hero_t5": [ha, hb],
                        "zoom_v3": [za, zb],
                        "step4_champ": [s4a, s4b],
                        "fast_cv_v4": [v4a, v4b],
                        "video_meta": vmeta,
                        "upload_sec": round(upload_sec, 2),
                        "configs": cfg_results,
                    }
                )
            finally:
                if up_name:
                    with contextlib.suppress(Exception):
                        raw_client.files.delete(name=up_name)
                with contextlib.suppress(OSError):
                    reel_path.unlink(missing_ok=True)

    # Aggregate comparison across the 3 Train-322 smoke matches
    summary_by_cfg: dict[str, Any] = {}
    for cfg_key, mdl, _res, th_lvl in configs:
        rows_c = [r["configs"][cfg_key] for r in per_match_records]
        summary_by_cfg[cfg_key] = {
            "model": mdl,
            "thinking_level": th_lvl,
            "n_matches": len(rows_c),
            "mean_mae": round(float(np.mean([x["err_best"] for x in rows_c])), 4),
            "exact_count": sum(1 for x in rows_c if x["exact"]),
            "mean_api_latency_sec": round(
                float(np.mean([x["api_latency_sec"] for x in rows_c])), 2
            ),
            "mean_e2e_wall_sec": round(float(np.mean([x["e2e_wall_sec"] for x in rows_c])), 2),
            "mean_cost_usd": round(
                float(np.mean([x["pricing_table_cost_usd"] for x in rows_c])), 5
            ),
            "total_cost_usd": round(sum(float(x["pricing_table_cost_usd"]) for x in rows_c), 5),
            "mean_thought_tokens": round(
                float(np.mean([x["thought_tokens"] for x in rows_c])), 1
            ),
        }

    # Exact decision rule: use gemini-4-neon resolution="high" and whichever thinking level
    # ("low" vs "medium") gives equal/better accuracy on the 3 Train-322 smoke matches
    # (prefer "medium" if "low" makes ANY extra error!).
    med_s = summary_by_cfg["neon_high_medium"]
    low_s = summary_by_cfg["neon_high_low"]
    if (low_s["mean_mae"] <= med_s["mean_mae"] + 1e-9) and (
        low_s["exact_count"] >= med_s["exact_count"]
    ):
        chosen_cfg_key = "neon_high_low"
        chosen_thinking = "low"
        decision_reason = (
            f"neon_high_low matched/beat neon_high_medium accuracy on Train-322 smoke "
            f"(MAE {low_s['mean_mae']:.4f} vs {med_s['mean_mae']:.4f}, "
            f"exact {low_s['exact_count']}/3 vs {med_s['exact_count']}/3) "
            f"at {low_s['mean_api_latency_sec']:.1f}s vs {med_s['mean_api_latency_sec']:.1f}s API latency."
        )
    else:
        chosen_cfg_key = "neon_high_medium"
        chosen_thinking = "medium"
        decision_reason = (
            f"neon_high_medium outperformed neon_high_low on Train-322 smoke "
            f"(MAE {med_s['mean_mae']:.4f} vs {low_s['mean_mae']:.4f}, "
            f"exact {med_s['exact_count']}/3 vs {low_s['exact_count']}/3); "
            "keeping medium thinking to preserve accuracy."
        )

    # Commit the chosen Neon config's 3 smoke predictions straight to CACHE_DIR (avoid paying twice!)
    # and log ONLY the 2 non-chosen benchmark configs into _extra_spend_ledger.json so spend is exact.
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for cfg_key, by_mid in cached_by_cfg.items():
        for mid, doc in by_mid.items():
            if cfg_key == chosen_cfg_key:
                _atomic_write_json(CACHE_DIR / f"{mid}.json", doc)
            else:
                _append_step6_extra_spend(
                    float(doc["pricing_table_cost_usd"]),
                    float(doc["estimated_cost_usd"]),
                    tag=f"smoke_bench_{cfg_key}",
                )

    saved_jpgs = sorted(str(p) for p in SMOKE_DIR.glob("*.jpg"))
    out = {
        "version": "step6_train322_smoke_and_speed_benchmark",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "invariants": {
            "train_322_only": True,
            "zero_dev_val_or_heldout": True,
            "masked_videos_only": True,
        },
        "chosen_batch_model": "gemini-4-neon",
        "chosen_batch_resolution": "high",
        "chosen_batch_thinking_level": chosen_thinking,
        "decision_reason": decision_reason,
        "summary_by_config": summary_by_cfg,
        "local_io_summary": {
            "mean_io_decode_sec": round(
                float(np.mean([r["video_meta"]["io_decode_sec"] for r in per_match_records])), 2
            ),
            "mean_render_encode_sec": round(
                float(np.mean([r["video_meta"]["render_encode_sec"] for r in per_match_records])),
                2,
            ),
            "http_range_matches": sum(
                1 for r in per_match_records if r["video_meta"]["io_mode"] == "http_range"
            ),
            "fallback_matches": sum(
                1 for r in per_match_records if r["video_meta"]["io_mode"] != "http_range"
            ),
        },
        "per_match_train322_only": per_match_records,
        "saved_smoke_jpgs": saved_jpgs,
        "budget_after_smoke": guard.snapshot(),
    }
    _atomic_write_json(SMOKE_BENCH_JSON, out)
    return out


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Step 6: Fast-CV v4-Driven Direct HTTP-Range 8fps Blind Micro-VAR."
    )
    ap.add_argument("--dry-plan", action="store_true", help="Print aggregate trigger counts & cost estimate ($0).")
    ap.add_argument("--smoke-bench", action="store_true", help="Run 3-match Train-322 visual smoke + Neon low/medium + Hydrogen benchmark.")
    ap.add_argument("--run-all", action="store_true", help="Run full V4-A + V4-B batch across Train-322 and Dev-Val-87.")
    ap.add_argument("--thinking-level", choices=("auto", "low", "medium"), default="auto")
    ap.add_argument("--resolution", choices=("high", "medium"), default="high")
    ap.add_argument("--max-total-sec", type=float, default=38.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-budget-usd", type=float, default=15.85)
    args = ap.parse_args()

    if args.max_budget_usd > HARD_MAX_BUDGET_USD + 1e-9:
        raise ValueError(f"Hard invariant: budget cap must never exceed ${HARD_MAX_BUDGET_USD:.2f}")

    split_ctx = load_strict_split_manifest()
    train_ids: list[str] = split_ctx["train_ids"]
    dev_ids: list[str] = split_ctx["dev_ids"]
    heldout_ids: set[str] = split_ctx["heldout_ids"]
    allowed_ids: set[str] = split_ctx["allowed_ids"]
    gold = split_ctx["gold_by_id"]

    hero_map = load_hero_t5_map()
    zoom_docs = load_zoom_v3_docs(train_ids, dev_ids)
    eps_by_mid = load_episode_signals(train_ids, dev_ids)
    s4_targets, _ = select_micro_var_targets(train_ids, dev_ids, zoom_docs, hero_map, eps_by_mid)
    s4_docs = load_step4_docs(allowed_ids, heldout_ids)
    v4_preds = load_v4_predictions(train_ids, dev_ids, heldout_ids)

    targets, trig_summary = select_step6_v4_targets(
        train_ids, dev_ids, zoom_docs, hero_map, s4_docs, s4_targets, v4_preds, max_combined=145
    )

    # Window length stats strictly on Train-322 (zero Dev-Val peeking!)
    tr_clip_counts: list[int] = []
    tr_active_secs: list[float] = []
    for mid in train_ids:
        if mid not in targets:
            continue
        bundle = load_fx4_bout_bundle(mid, gold[mid])
        clips = build_v4_evidence_windows(
            zoom_docs[mid], v4_preds[mid], bundle, max_total_sec=float(args.max_total_sec)
        )
        tr_clip_counts.append(len(clips))
        tr_active_secs.append(sum(float(c["duration_sec"]) for c in clips))

    mean_sec = float(np.mean(tr_active_secs)) if tr_active_secs else 22.0
    mean_clips = float(np.mean(tr_clip_counts)) if tr_clip_counts else 4.0
    est_frames = mean_sec * 8.0 + max(0.0, mean_clips - 1.0) * 2.0
    tok_per_fr = 285.0 if args.resolution == "high" else 90.0
    pr = get_model_pricing("gemini-4-neon")
    est_in_tok = est_frames * tok_per_fr + 2500.0
    est_out_tok = 3500.0
    est_std = (est_in_tok / 1e6) * pr.input_usd_per_1m_tokens + (
        est_out_tok / 1e6
    ) * pr.output_usd_per_1m_tokens
    est_flex = 0.5 * est_std
    est_blend = 0.50 * est_flex + 0.50 * est_std
    n_tot = int(trig_summary["combined_triggered_total"])

    plan_doc = {
        "trigger_summary": trig_summary,
        "train322_window_stats": {
            "n_triggered": len(tr_active_secs),
            "mean_clips": round(mean_clips, 2),
            "mean_active_sec": round(mean_sec, 2),
            "p90_active_sec": round(float(np.percentile(tr_active_secs, 90)), 2)
            if tr_active_secs
            else 0.0,
            "max_active_sec": round(float(np.max(tr_active_secs)), 2) if tr_active_secs else 0.0,
        },
        "cost_estimate_usd": {
            "resolution": args.resolution,
            "est_frames_per_match": round(est_frames, 1),
            "est_flex_per_match": round(est_flex, 4),
            "est_std_per_match": round(est_std, 4),
            "est_50flex_50std_total": round(n_tot * est_blend, 2),
            "est_100std_worst_case_total": round(n_tot * est_std, 2),
            "hard_budget_cap_usd": HARD_MAX_BUDGET_USD,
        },
    }

    if args.dry_plan:
        print(json.dumps(plan_doc, indent=2))
        return 0

    settings = get_settings()
    api_key = (settings.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY")
    model = settings.adjudicator_model or "gemini-4-neon"

    init_tbl, init_cons, init_calls = sum_step6_spend_usd()
    guard = UnifiedCycleBudgetGuard(
        max_budget_usd=float(args.max_budget_usd),
        initial_spent_tbl=init_tbl,
        initial_spent_cons=init_cons,
        initial_calls=init_calls,
    )
    raw_client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=600000))
    token_cache = GcsTokenCache()
    neon_tier = NeonServiceTierTracker(raw_client, initial_tier="flex", probe_interval_sec=240.0)
    logger.info(
        "Initialized Step 6 UnifiedCycleBudgetGuard: prior=$%.4f / cap=$%.2f (calls=%d, model=%s)",
        init_tbl,
        args.max_budget_usd,
        init_calls,
        model,
    )

    if args.smoke_bench:
        bench = run_train322_smoke_and_speed_bench(
            split_ctx,
            zoom_docs,
            hero_map,
            s4_docs,
            s4_targets,
            v4_preds,
            targets,
            raw_client,
            token_cache,
            guard,
            max_total_sec=float(args.max_total_sec),
        )
        print(json.dumps(bench, indent=2))
        return 0

    if not args.run_all:
        print(json.dumps(plan_doc, indent=2))
        return 0

    thinking_level = args.thinking_level
    if thinking_level == "auto":
        if SMOKE_BENCH_JSON.is_file():
            sb = json.loads(SMOKE_BENCH_JSON.read_text(encoding="utf-8"))
            thinking_level = str(sb.get("chosen_batch_thinking_level") or "medium")
        else:
            thinking_level = "medium"

    # Deterministic causal execution order: Dev-Val V4-B & V4-A, then Train-322 V4-B & V4-A
    # (prioritize V4-B 68.8% error bucket first across both splits, then V4-A 30.2% bucket)
    dev_b = [m for m in dev_ids if m in targets and targets[m]["trig_v4b"]]
    tr_b = [m for m in train_ids if m in targets and targets[m]["trig_v4b"]]
    dev_a = [m for m in dev_ids if m in targets and targets[m]["trig_v4a"]]
    tr_a = [m for m in train_ids if m in targets and targets[m]["trig_v4a"]]
    ordered_mids = dev_b + tr_b + dev_a + tr_a
    todo_mids = [m for m in ordered_mids if not (CACHE_DIR / f"{m}.json").is_file()]
    logger.info(
        "Step 6 batch: triggered=%d cached=%d todo=%d model=%s res=%s thinking=%s cap=$%.2f spent=$%.4f",
        len(ordered_mids),
        len(ordered_mids) - len(todo_mids),
        len(todo_mids),
        model,
        args.resolution,
        thinking_level,
        args.max_budget_usd,
        guard.spent_pricing_table_usd,
    )
    if not todo_mids:
        logger.info("All %d triggered Step 6 matches already cached.", len(ordered_mids))
        return 0

    stop_ev = threading.Event()
    serial_lock = threading.Lock()
    log_lock = threading.Lock()
    tls = threading.local()
    stats = Counter()

    def _thread_client() -> Any:
        c = getattr(tls, "client", None)
        if c is None:
            c = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=600000))
            tls.client = c
        return c

    def _worker(idx_in_todo: int, mid: str) -> None:
        is_train = mid in split_ctx["train_set"]
        split_tag = "train_322" if is_train else "dev_val_87"
        # Strict zero-peeking: anonymize Dev-Val identifier in progress logs
        log_id = mid if is_train else f"dev_val_item_{idx_in_todo:03d}"
        if stop_ev.is_set():
            with log_lock:
                stats["skipped_budget"] += 1
            return
        rem = guard.max_budget_usd - guard.spent_pricing_table_usd
        ctx_mgr = serial_lock if rem <= 0.80 else contextlib.nullcontext()
        with ctx_mgr:
            if stop_ev.is_set():
                with log_lock:
                    stats["skipped_budget"] += 1
                return
            try:
                res = run_one_step6_match(
                    gold[mid],
                    zoom_docs[mid],
                    v4_preds[mid],
                    targets[mid],
                    split_ctx,
                    _thread_client(),
                    token_cache,
                    neon_tier,
                    guard,
                    model=model,
                    resolution=str(args.resolution),
                    thinking_level=thinking_level,
                    max_total_sec=float(args.max_total_sec),
                )
                vm = res.get("video_meta") or {}
                with log_lock:
                    stats["completed"] += 1
                    stats[f"tier_{res.get('service_tier', 'unknown')}"] += 1
                    stats[f"io_{vm.get('io_mode', 'unknown')}"] += 1
                    logger.info(
                        "[step6 %d/%d %s %s %s] %s io=%.1fs(%s) clips=%d sec=%.1f fr=%d "
                        "api=%.1fs in=%d out=%d $%.4f tot=$%.4f",
                        stats["completed"],
                        len(todo_mids),
                        split_tag,
                        targets[mid]["trigger_kind"],
                        res.get("service_tier"),
                        log_id,
                        float(vm.get("io_decode_sec", 0.0)),
                        vm.get("io_mode"),
                        int(vm.get("n_clips", 0)),
                        float(vm.get("active_footage_sec", 0.0)),
                        int(vm.get("n_frames", 0)),
                        float(res.get("api_latency_ms", 0.0)) / 1000.0,
                        int(res.get("input_tokens", 0)),
                        int(res.get("output_tokens", 0)),
                        float(res.get("pricing_table_cost_usd", 0.0)),
                        guard.spent_pricing_table_usd,
                    )
            except BudgetExceededError as exc:
                with log_lock:
                    stats["skipped_budget"] += 1
                logger.info("[step6] budget cap reached before %s: %s", log_id, exc)
                stop_ev.set()
            except Exception as exc:  # noqa: BLE001
                with log_lock:
                    stats["failed"] += 1
                logger.warning("[step6] failed on %s: %s", log_id, exc)

    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        futs = [pool.submit(_worker, i, m) for i, m in enumerate(todo_mids, start=1)]
        for fut in as_completed(futs):
            fut.result()

    tot_tbl, tot_cons, tot_calls = sum_step6_spend_usd()
    logger.info(
        "Step 6 batch finished: stats=%s | ledger_tbl=$%.4f ledger_cons=$%.4f calls=%d",
        dict(stats),
        tot_tbl,
        tot_cons,
        tot_calls,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
