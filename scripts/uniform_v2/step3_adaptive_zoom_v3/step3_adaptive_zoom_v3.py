#!/usr/bin/env python3
"""Step 3A: Uniform Adaptive Zoom v3 (Hand Student v3-Driven Scheduler + 100% Uniform Parity).

Self-contained whole-match adaptive zoom pipeline with zero legacy Cal-216 voter dependencies.

Hard Invariants:
  1. Strict 3-way split from split_manifest_v2.json (Train-322 = 39 streams, Dev-Val-87 = 11 streams,
     Heldout-103 LOCKED). Asserts zero Heldout-103 and zero quarantined match access.
  2. Zero Dev-Val-87 per-match inspection: never logs or prints per-match predictions, ground truth,
     or errors for any Dev-Val-87 match. Only aggregate metrics are computed and saved for Dev-Val-87.
  3. 100% masked GCS MP4s only ("masked" in uri and "raw.mp4" not in uri), audio stripped (-an),
     and every temporary MP4 and uploaded Gemini File deleted inside finally blocks.
  4. Hard API budget cap <= $15.50 USD (tracked via UnifiedCycleBudgetGuard + pricing_table_cost_usd).
  5. Writes all artifacts strictly under data/runtime/score_cycles/uniform_v2/step3_adaptive_zoom_v3/.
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
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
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
CACHE_DIR = STEP3_DIR / "cache"
SMOKE_DIR = STEP3_DIR / "smoke_frames"
EXTRA_SPEND_JSON = CACHE_DIR / "_extra_spend_ledger.json"

SPLIT_MANIFEST = UNIFORM_DIR / "split_manifest_v2.json"
GOLD_PIN_JSONL = REPO_ROOT / "knowledge_base/evals/pins/Dec10_Data_Pin/matches_gold.jsonl"
V3_OVERLAY_DIR = REPO_ROOT / "data/runtime/feature_cache/fx2_student_v3_train322"
COMPLETE_410_READOUT = (
    REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v7_traincal410_complete/complete_410_readout.json"
)
BASELINES_JSON = UNIFORM_DIR / "baselines.json"

# Read-only legacy adaptive zoom directories (used only for parity slot discovery and A/B eval, never mutated)
LEGACY_V9C_DIR = REPO_ROOT / "data/runtime/score_cycles/runs/v9/cache/v9c_wholematch_refzoom"
LEGACY_V10A_DIR = REPO_ROOT / "data/runtime/score_cycles/runs/v10/cache/v10a_zero_vlm_refzoom"
LEGACY_V10A_U60_DIR = REPO_ROOT / "data/runtime/score_cycles/runs/v10/cache/u60_wmrz2"
LEGACY_V12A_DIR = REPO_ROOT / "data/runtime/score_cycles/runs/v12/cache/v12a_unbroken_hijack_glare_zoom"
LEGACY_WMRZ2_OV_DIR = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_sub030_goal/cache/wholematch_refzoom_2fps"
)

for _p in (REPO_ROOT / "backend", REPO_ROOT / "scripts", UNIFORM_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_step1_baselines import bootstrap_summary, err_best, paired_bootstrap_delta
from build_v8_15fps_cache import build_source_npz_index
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
    VALID_POINT_VALUES,
    BudgetExceededError,
    _atomic_write_json,
    _call_with_retries,
    _interaction_field,
    _upload_wait_active,
    assert_masked_uri,
    assert_not_dec10_heldout,
    compute_smooth_referee_crop_box,
    download_masked_gcs_video,
    format_mmss,
    sum_event_points,
)
from rollmetrics.video.feature_cache import BoutFeatures

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("google_genai").setLevel(logging.WARNING)
logger = logging.getLogger("step3_adaptive_zoom_v3")

HARD_MAX_BUDGET_USD = 15.50

WHOLEMATCH_VAR_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp_sec": {"type": "number"},
                    "athlete": {"type": "string", "enum": ["A", "B"]},
                    "ref_arm": {"type": "string", "enum": ["right", "left", "unclear"]},
                    "event_type": {
                        "type": "string",
                        "enum": [
                            "takedown",
                            "sweep",
                            "knee_on_belly",
                            "guard_pass",
                            "mount",
                            "back_control",
                            "back_mount",
                        ],
                    },
                    "points": {"type": "integer", "enum": [2, 3, 4]},
                    "position_transition": {"type": "string"},
                    "fingers_seen": {"type": "string"},
                    "referee_confirmed": {"type": "boolean"},
                    "is_resignal_reminder": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "timestamp_sec",
                    "athlete",
                    "ref_arm",
                    "event_type",
                    "points",
                    "position_transition",
                    "fingers_seen",
                    "referee_confirmed",
                    "is_resignal_reminder",
                    "confidence",
                    "evidence",
                ],
            },
        },
        "points_a": {"type": "integer"},
        "points_b": {"type": "integer"},
        "audit_notes": {"type": "string"},
    },
    "required": ["events", "points_a", "points_b", "audit_notes"],
}

_CLAHE_LOCAL = threading.local()
_RENDER_SEM = threading.Semaphore(4)


def _get_clahe() -> Any:
    c = getattr(_CLAHE_LOCAL, "clahe", None)
    if c is None:
        c = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(10, 10))
        _CLAHE_LOCAL.clahe = c
    return c


# ---------------------------------------------------------------------------
# Strict Guards, Budget Guard & Service Tier Tracker
# ---------------------------------------------------------------------------


class UnifiedCycleBudgetGuard:
    """Thread-safe pricing-table budget guard with in-flight reserve accounting."""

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

    def record_usage(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        thought_tokens: int = 0,
        service_tier: str = "standard",
    ) -> dict[str, float]:
        costs = self.record_model(
            model,
            input_tokens,
            output_tokens,
            thought_tokens,
            service_tier=service_tier,
            reserved_usd=0.0,
        )
        _append_extra_spend(costs["pricing_table_cost_usd"], costs["estimated_cost_usd"])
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


_EXTRA_SPEND_LOCK = threading.Lock()


def _append_extra_spend(tbl_usd: float, cons_usd: float) -> None:
    with _EXTRA_SPEND_LOCK:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cur = {"tbl_usd": 0.0, "cons_usd": 0.0, "calls": 0}
        if EXTRA_SPEND_JSON.is_file():
            with contextlib.suppress(OSError, ValueError):
                cur.update(json.loads(EXTRA_SPEND_JSON.read_text(encoding="utf-8")))
        cur["tbl_usd"] = round(float(cur["tbl_usd"]) + float(tbl_usd), 6)
        cur["cons_usd"] = round(float(cur["cons_usd"]) + float(cons_usd), 6)
        cur["calls"] = int(cur["calls"]) + 1
        _atomic_write_json(EXTRA_SPEND_JSON, cur)


def sum_step3_spend_usd() -> tuple[float, float, int]:
    """Computes exact cumulative pricing_table and conservative USD spent inside step3_adaptive_zoom_v3."""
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


class NeonServiceTierTracker:
    """Tracks gemini-4-neon flex availability with periodic auto-probes."""

    def __init__(
        self,
        raw_client: Any,
        *,
        initial_tier: str = "flex",
        probe_interval_sec: float = 240.0,
    ) -> None:
        self._client = raw_client
        self._lock = threading.Lock()
        self._tier = initial_tier
        self._last_probe = time.monotonic()
        self._probe_interval = float(probe_interval_sec)
        self._consec_failures = 0

    def current_tier(self) -> str:
        need_probe = False
        with self._lock:
            if self._tier == "standard" and (time.monotonic() - self._last_probe) >= self._probe_interval:
                self._last_probe = time.monotonic()
                need_probe = True
            cur = self._tier
        if need_probe:
            if self._probe_flex_once():
                with self._lock:
                    self._tier = "flex"
                    self._consec_failures = 0
                logger.info("Auto-probe: gemini-4-neon flex recovered; switching back to flex.")
                return "flex"
            logger.info("Auto-probe: gemini-4-neon flex still unavailable; staying on standard.")
        return cur

    def report_flex_success(self) -> None:
        with self._lock:
            self._consec_failures = 0

    def report_flex_failure(self, context: str, *, hard_error: bool = False) -> None:
        with self._lock:
            self._consec_failures += 1
            if self._tier == "flex" and hard_error:
                self._tier = "standard"
                self._last_probe = time.monotonic()
                logger.warning(
                    "Neon flex hard error (%s, consec=%d); falling back to standard for next %.0fs.",
                    context,
                    self._consec_failures,
                    self._probe_interval,
                )
            else:
                logger.warning(
                    "Neon flex single-call fallback (%s, consec=%d); keeping flex active for other workers.",
                    context,
                    self._consec_failures,
                )

    def _probe_flex_once(self) -> bool:
        try:
            inter = self._client.interactions.create(
                model="gemini-4-neon",
                input="Reply OK",
                generation_config={"temperature": 0.0, "thinking_level": "low", "max_output_tokens": 256},
                service_tier="flex",
                background=True,
            )
            st = str(getattr(inter, "status", "") or "").strip().lower()
            iid = str(getattr(inter, "id", "") or "").strip()
            deadline = time.monotonic() + 30.0
            while st and st != "completed" and iid:
                if st in ("failed", "cancelled", "expired", "incomplete"):
                    return False
                if time.monotonic() >= deadline:
                    with contextlib.suppress(Exception):
                        self._client.interactions.cancel(id=iid)
                    return False
                time.sleep(2.0)
                inter = self._client.interactions.get(id=iid)
                st = str(getattr(inter, "status", "") or "").strip().lower()
            return st == "completed"
        except Exception:  # noqa: BLE001
            return False


def assert_masked_allowed_record(
    rec: dict[str, Any],
    allowed_ids: set[str],
    heldout_ids: set[str],
    quarantined_ids: set[str],
) -> str:
    """Enforces 3-way split guard, zero Heldout-103 access, and 100% masked GCS video URI."""
    mid = str(rec.get("match_id") or "")
    assert mid not in heldout_ids, f"HELDOUT-103 ACCESS BLOCKED: {mid}"
    assert mid not in quarantined_ids, f"QUARANTINED MATCH BLOCKED: {mid}"
    assert mid in allowed_ids, f"MATCH OUTSIDE TRAIN-322/DEV-VAL-87 BLOCKED: {mid}"
    if str(rec.get("split") or "") != "train_cal":
        raise ValueError(f"Expected split='train_cal', got {rec.get('split')!r} for {mid}")
    if rec.get("included_in_gold_pin") is not True:
        raise ValueError(f"Record not included_in_gold_pin: {mid}")
    if rec.get("leakage_check_passed") is not True:
        raise ValueError(f"Zero-leakage violation: leakage_check_passed != True for {mid}")
    assert_not_dec10_heldout(rec)
    uri = assert_masked_uri(str(rec.get("gcs_masked_uri") or ""))
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// masked URI, got {uri!r}")
    return uri


def load_strict_split_manifest() -> dict[str, Any]:
    sp = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    train_ids = list(sp["train_match_ids"])
    dev_ids = list(sp["dev_val_match_ids"])
    heldout_ids = set(sp["heldout_locked_match_ids"])
    quarantined_ids = set(sp.get("quarantined_corrupt_ids") or [])
    dev_streams = set(sp["dev_val_streams"])

    train_set = set(train_ids)
    dev_set = set(dev_ids)
    assert len(train_set) == 322 and len(dev_set) == 87 and len(heldout_ids) == 103
    assert not (train_set & dev_set)
    assert not (train_set & heldout_ids)
    assert not (dev_set & heldout_ids)
    assert not ((train_set | dev_set) & quarantined_ids)

    gold_by_id: dict[str, dict[str, Any]] = {}
    for ln in GOLD_PIN_JSONL.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        mid = str(r["match_id"])
        if mid in (train_set | dev_set):
            assert mid not in heldout_ids
            assert_masked_allowed_record(r, train_set | dev_set, heldout_ids, quarantined_ids)
            r["hud_template"] = str(r.get("hud_template") or r.get("hud_family") or "unknown")
            gold_by_id[mid] = r

    assert len(gold_by_id) == 409
    tr_streams = {str(gold_by_id[m].get("video_id") or "") for m in train_ids}
    dv_streams_obs = {str(gold_by_id[m].get("video_id") or "") for m in dev_ids}
    assert dv_streams_obs == dev_streams
    assert not (tr_streams & dev_streams)

    return {
        "train_ids": train_ids,
        "dev_ids": dev_ids,
        "train_set": train_set,
        "dev_set": dev_set,
        "allowed_ids": train_set | dev_set,
        "heldout_ids": heldout_ids,
        "quarantined_ids": quarantined_ids,
        "dev_streams": dev_streams,
        "gold_by_id": gold_by_id,
    }


# ---------------------------------------------------------------------------
# Upgrade 2: Selective CIE L*a*b* Glare Recovery (v12a) + Perspective-Aware Cropper (v17a)
# ---------------------------------------------------------------------------


def apply_selective_glare_recovery(bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Selective CIE L*a*b* L-channel highlight shoulder + local CLAHE + finger-edge crisping on backlit crops."""
    h, _w = bgr.shape[:2]
    up_h = int(0.62 * h)
    up_bgr = bgr[:up_h, :]
    non_mask = np.max(up_bgr, axis=2) > 8
    if int(np.sum(non_mask)) < 250:
        return bgr, 0.0

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    L_up_nm = L[:up_h, :][non_mask]
    p80 = float(np.percentile(L_up_nm, 80))
    p92 = float(np.percentile(L_up_nm, 92))
    med_up = float(np.median(L_up_nm))

    # Leave normal indoor arenas 100% untouched; activate smoothly on backlit windows / ceiling fixture grids
    if med_up < 126.0 and p80 < 172.0:
        return bgr, 0.0
    s1 = float(np.clip((p80 - 166.0) / 34.0, 0.0, 1.0))
    s2 = float(np.clip((p92 - 208.0) / 32.0, 0.0, 1.0)) if med_up >= 128.0 else 0.0
    s3 = float(np.clip((med_up - 138.0) / 38.0, 0.0, 1.0))
    strength = max(s1, s2, s3)
    if strength <= 0.04:
        return bgr, 0.0

    norm_hi = np.clip((L - 120.0) / 135.0, 0.0, 1.0)
    L_sh = L - (strength * 38.0) * (norm_hi**1.20)
    L_sh_u8 = np.clip(np.round(L_sh), 0, 255).astype(np.uint8)

    L_clahe = _get_clahe().apply(L_sh_u8).astype(np.float32)
    blur = cv2.GaussianBlur(L_clahe, (0, 0), sigmaX=1.1)
    L_crisp = L_clahe + (0.50 * strength) * (L_clahe - blur)

    vy = np.ones((h, 1), dtype=np.float32)
    taper_start = int(0.58 * h)
    if h > taper_start:
        vy[taper_start:, 0] = np.linspace(1.0, 0.10, h - taper_start, dtype=np.float32)
    luma_gate = np.clip((L - 75.0) / 80.0, 0.20, 1.0)
    full_non_mask = (np.max(bgr, axis=2) > 8).astype(np.float32)
    w_map = (strength * 0.88) * vy * luma_gate * full_non_mask

    L_out = np.clip(np.round((1.0 - w_map) * L + w_map * L_crisp), 0, 255).astype(np.uint8)
    lab_out = lab.copy()
    lab_out[:, :, 0] = L_out
    return cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR), round(strength, 3)


def compute_fg_p85_ath_h(fx: dict[str, np.ndarray] | None) -> float:
    if fx is not None and "ath_box" in fx:
        ab = np.nan_to_num(fx["ath_box"].astype(np.float32), nan=0.0)
        mh = np.maximum(ab[:, 0, 3] - ab[:, 0, 1], ab[:, 1, 3] - ab[:, 1, 1])
        vh = mh[mh > 25.0]
        if len(vh) >= 20:
            return float(np.percentile(vh, 85))
    return 0.0


def compute_fg_p85_ref_h(fx: dict[str, np.ndarray] | None, fh: int) -> float:
    if fx is None or "ref_box" not in fx or len(fx["ref_box"]) == 0:
        return 0.0
    rb = np.nan_to_num(fx["ref_box"].astype(np.float32), nan=0.0)
    bh = rb[:, 3] - rb[:, 1]
    bw = rb[:, 2] - rb[:, 0]
    y2 = rb[:, 3]
    valid = (bw > 16.0) & (bh > 0.22 * fh) & (y2 >= 0.52 * fh)
    vh = bh[valid]
    if len(vh) >= 15:
        return float(np.percentile(vh, 85))
    vh_any = bh[bh > 30.0]
    return float(np.percentile(vh_any, 85)) if len(vh_any) >= 10 else 0.0


def precompute_smooth_fg_pair_track(
    fw: int,
    fh: int,
    fx: dict[str, np.ndarray] | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Computes 3.0s median-smoothed foreground grappling-pair (pair_cx, pair_y1) ignoring margin bleacher locks."""
    if fx is None or "ath_box" not in fx or "t" not in fx or len(fx["t"]) == 0:
        return None, None
    ab = fx["ath_box"].astype(np.float32)
    n = len(ab)
    raw_cx = np.full(n, np.nan, dtype=np.float32)
    raw_y1 = np.full(n, np.nan, dtype=np.float32)
    for j in range(n):
        cands: list[tuple[float, float, float, float]] = []
        for bi in (0, 1):
            b = ab[j, bi]
            if len(b) >= 4 and np.all(np.isfinite(b[:4])):
                ax1, ay1, ax2, ay2 = [float(v) for v in b[:4]]
                aw, ah = ax2 - ax1, ay2 - ay1
                acx = 0.5 * (ax1 + ax2)
                if aw <= 18.0 or ah <= 18.0:
                    continue
                is_margin_spectator = (
                    (acx < 0.14 * fw or acx > 0.86 * fw)
                    and (ah / max(1.0, aw) >= 1.65)
                    and (ay2 < 0.78 * fh)
                )
                if is_margin_spectator or ay2 < 0.44 * fh:
                    continue
                cands.append((ax1, ay1, ax2, ay2))
        if len(cands) == 2:
            c0 = 0.5 * (cands[0][0] + cands[0][2])
            c1 = 0.5 * (cands[1][0] + cands[1][2])
            if abs(c0 - c1) <= 0.38 * fw:
                raw_cx[j] = 0.5 * (c0 + c1)
                raw_y1[j] = min(cands[0][1], cands[1][1])
            else:
                a0 = (cands[0][2] - cands[0][0]) * (cands[0][3] - cands[0][1])
                a1 = (cands[1][2] - cands[1][0]) * (cands[1][3] - cands[1][1])
                pick = cands[0] if a0 >= a1 else cands[1]
                raw_cx[j] = 0.5 * (pick[0] + pick[2])
                raw_y1[j] = pick[1]
        elif len(cands) == 1:
            raw_cx[j] = 0.5 * (cands[0][0] + cands[0][2])
            raw_y1[j] = cands[0][1]

    sm_cx = np.full(n, np.nan, dtype=np.float32)
    sm_y1 = np.full(n, np.nan, dtype=np.float32)
    half_w = 9
    for j in range(n):
        s0, s1 = max(0, j - half_w), min(n, j + half_w + 1)
        vc = raw_cx[s0:s1]
        vc_fin = vc[np.isfinite(vc)]
        if len(vc_fin) >= 3:
            sm_cx[j] = float(np.median(vc_fin))
            vy = raw_y1[s0:s1]
            vy_fin = vy[np.isfinite(vy)]
            if len(vy_fin) >= 3:
                sm_y1[j] = float(np.median(vy_fin))
    return sm_cx, sm_y1


def compute_perspective_aware_hijack_arrays(
    fx: dict[str, np.ndarray],
    fw: int,
    fh: int,
    fg_p85_ath_h: float,
    fg_p85_ref_h: float,
    sm_pair_cx: np.ndarray | None,
    sm_pair_y1: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """Perspective-aware foreground referee hijack diagnostics across 6fps frames (zero GT)."""
    n = len(fx["t"])
    hijack = np.zeros(n, dtype=np.float32)
    far_corner_fg = np.zeros(n, dtype=np.float32)
    detached = np.zeros(n, dtype=np.float32)
    rb_all = fx.get("ref_box")
    ab_all = fx.get("ath_box")
    if rb_all is None or len(rb_all) == 0:
        return {"hijack": hijack, "far_corner_fg": far_corner_fg, "detached": detached}

    for j in range(n):
        cand = rb_all[j]
        if len(cand) < 4 or not np.all(np.isfinite(cand[:4])):
            continue
        x1, y1, x2, y2 = [float(v) for v in cand[:4]]
        bw, bh = x2 - x1, y2 - y1
        if bw <= 14.0 or bh <= 14.0:
            hijack[j] = 1.0
            continue
        rcx = 0.5 * (x1 + x2)

        pair_cx: float | None = None
        if sm_pair_cx is not None and j < len(sm_pair_cx) and np.isfinite(sm_pair_cx[j]):
            pair_cx = float(sm_pair_cx[j])

        fg_ay1_list: list[float] = []
        valid_acx: list[float] = []
        valid_acy: list[float] = []
        valid_ay2: list[float] = []
        if ab_all is not None and j < len(ab_all):
            for bi in (0, 1):
                b = ab_all[j, bi]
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
                        valid_ay2.append(ay2)
                        if ay2 >= 0.70 * fh:
                            fg_ay1_list.append(ay1)
        if sm_pair_y1 is not None and j < len(sm_pair_y1) and np.isfinite(sm_pair_y1[j]):
            fg_ay1_list.append(float(sm_pair_y1[j]))

        is_near_ath = False
        is_det = False
        if valid_acx:
            ax_m = float(np.mean(valid_acx))
            ay_m = float(np.mean(valid_acy))
            ay2_m = float(np.max(valid_ay2))
            d_h = math.hypot(rcx - ax_m, y2 - ay_m) / max(1.0, bh)
            yd_h = abs(ay2_m - y2) / max(1.0, bh)
            dx_fw = abs(rcx - ax_m) / float(fw)
            if d_h <= 1.80 and yd_h <= 0.85:
                is_near_ath = True
            if dx_fw >= 0.16 and d_h >= 1.90:
                is_det = True
                detached[j] = 1.0

        raw_tiny = (fg_p85_ath_h >= 155.0) and (bh < 0.52 * fg_p85_ath_h) and (y2 < 0.48 * fh)
        raw_sm_bg = (fg_p85_ref_h >= 0.30 * fh) and (bh < 0.68 * fg_p85_ref_h) and (y2 < 0.74 * fh)
        if (raw_tiny or raw_sm_bg) and is_near_ath:
            far_corner_fg[j] = 1.0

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
                is_det
                or (
                    pair_cx is not None
                    and abs(rcx - pair_cx) > 0.28 * fw
                    and ((not valid_acx) or min(abs(rcx - ax) for ax in valid_acx) > 0.26 * fw)
                )
            )
        )
        if is_tiny or is_sm_bg or is_beh or is_adj:
            hijack[j] = 1.0

    return {"hijack": hijack, "far_corner_fg": far_corner_fg, "detached": detached}


def _fallback_upright_det_crop(
    fw: int,
    fh: int,
    fx: dict[str, np.ndarray],
    j: int,
) -> tuple[tuple[float, float, float] | None, str]:
    """Secondary fallback when both valid_acx and sm_pair_cx are missing (checks det_xyxy upright people)."""
    if "det_off" in fx and "det_xyxy" in fx and len(fx["det_off"]) > j + 1:
        s_i, e_i = int(fx["det_off"][j]), int(fx["det_off"][j + 1])
        boxes_j = fx["det_xyxy"][s_i:e_i]
        confs_j = (
            fx["det_conf"][s_i:e_i] if "det_conf" in fx else np.ones(len(boxes_j), dtype=np.float32)
        )
        best_sc = -1.0
        best_box: tuple[float, float, float, float] | None = None
        for db, cf in zip(boxes_j, confs_j):
            if float(cf) < 0.45 or not np.all(np.isfinite(db[:4])):
                continue
            dx1, dy1, dx2, dy2 = [float(v) for v in db[:4]]
            dw, dh = dx2 - dx1, dy2 - dy1
            if dh < 0.26 * fh or dy2 < 0.45 * fh or dw <= 12.0:
                continue
            dcx = 0.5 * (dx1 + dx2)
            if dcx < 0.14 * fw or dcx > 0.86 * fw:
                continue
            sc = float(cf) * (dh / float(fh))
            if sc > best_sc:
                best_sc = sc
                best_box = (dx1, dy1, dx2, dy2)
        if best_box is not None:
            ux1, uy1, ux2, uy2 = best_box
            uw, uh = ux2 - ux1, uy2 - uy1
            sz = min(max(uh * 1.60, uw * 2.40, fh * 0.54), float(min(fw, fh)) * 0.88)
            top_target = max(0.0, uy1 - 0.34 * uh)
            return (0.5 * (ux1 + ux2), top_target + 0.5 * sz, sz), "ath_2p5x_fallback"
    return None, "ath_2p5x_fallback"


def compute_v3_perspective_aware_crop_target(
    fw: int,
    fh: int,
    fx: dict[str, np.ndarray] | None,
    j: int,
    fg_p85_ath_h: float,
    fg_p85_ref_h: float,
    sm_pair_cx: np.ndarray | None,
    sm_pair_y1: np.ndarray | None,
) -> tuple[tuple[float, float, float] | None, str]:
    """Combines v12a hijack-purged cropping with v17a perspective-aware far-corner athlete-proximity rescue."""
    if fx is None or j < 0 or j >= len(fx["t"]):
        return None, "none"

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
    mode_tag = "ref_box"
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
                if dx_fw >= 0.16 and d_h >= 1.90:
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
            if bw > 14.0 and bh > 14.0 and (not is_tiny) and (not is_sm_bg) and (not is_beh) and (not is_adj):
                rb_valid = (x1, y1, x2, y2)
                if is_near_ath and (raw_tiny or raw_sm_bg):
                    mode_tag = "far_corner_fg_ref"

    if rb_valid is not None:
        x1, y1, x2, y2 = rb_valid
        bw, bh = x2 - x1, y2 - y1
        cx = 0.5 * (x1 + x2)
        if mode_tag == "far_corner_fg_ref" and valid_acx:
            cx = 0.65 * cx + 0.35 * float(np.mean(valid_acx))
        top_target = max(0.0, y1 - 0.38 * bh)
        sz = max(bh * 1.60, bw * 2.40, fh * 0.40)
        sz = min(sz, float(min(fw, fh)) * 0.88)
        cy = top_target + 0.5 * sz
        return (cx, cy, sz), mode_tag

    if valid_acx:
        ax_c = float(np.mean(valid_acx))
        ay1_min = float(np.min(valid_ay1))
        ay2_max = float(np.max(valid_ay2))
        loc_h = max(ay2_max - ay1_min, 0.16 * fh)
        sz = min(max(loc_h * 2.35, fh * 0.44), float(min(fw, fh)) * 0.85)
        top_target = max(0.0, ay1_min - 0.48 * sz)
        return (ax_c, top_target + 0.5 * sz, sz), "ath_2p5x_fallback"

    if pair_cx is not None:
        py1_est = min(fg_ay1_list) if fg_ay1_list else (0.46 * fh)
        sz = min(max(fh * 0.60, fg_p85_ath_h * 2.25), float(min(fw, fh)) * 0.86)
        top_target = max(0.0, py1_est - 0.42 * sz)
        return (pair_cx, top_target + 0.5 * sz, sz), "ath_2p5x_fallback"

    return _fallback_upright_det_crop(fw, fh, fx, j)


# ---------------------------------------------------------------------------
# Upgrade 1: 100% Uniform Hand Student v3 Feature Loader & Burst Scheduler
# ---------------------------------------------------------------------------


@dataclass
class V3CandidateRaise:
    t_start: float
    t_end: float
    arm: str
    athlete: str
    n_frames: int
    strict_frames: int
    p_points_mean: float
    p_points_max: float
    p_adv_mean: float
    p_pen_mean: float
    p_2: float
    p_3: float
    p_4: float
    p_armband: float
    is_hijacked: bool


def load_v3_bout_bundle(
    mid: str,
    rec: dict[str, Any],
    src_npz_path: Path,
) -> dict[str, Any]:
    """Loads raw fx2 tracking + Hand Student v3 15fps overlay with zero legacy voter dependencies."""
    ov_path = V3_OVERLAY_DIR / f"{mid}.npz"
    if not ov_path.is_file():
        raise FileNotFoundError(f"Missing Hand Student v3 overlay: {ov_path}")

    bf = BoutFeatures.load(src_npz_path)
    fx = bf.arrays
    fh, fw = bf.frame_hw
    t_6 = fx["t"].astype(np.float64)
    duration_sec = float(rec.get("duration_sec") or (float(t_6[-1]) if len(t_6) else 0.0))

    with np.load(ov_path, allow_pickle=False) as ov:
        r_pv = np.nan_to_num(ov["r_pv"].astype(np.float32), nan=0.0)
        r_ps = np.nan_to_num(ov["r_ps"].astype(np.float32), nan=0.0)
        r_phand = np.nan_to_num(ov["r_phand"].astype(np.float32), nan=0.0)
        r_times = ov["r_times"].astype(np.float64)
        dr_pv = np.nan_to_num(ov["dr_pv"].astype(np.float32), nan=0.0)
        dr_ps = np.nan_to_num(ov["dr_ps"].astype(np.float32), nan=0.0)
        dr_phand = np.nan_to_num(ov["dr_phand"].astype(np.float32), nan=0.0)
        dr_t = ov["dr_t"].astype(np.float64)

    fg_p85_ath_h = compute_fg_p85_ath_h(fx)
    fg_p85_ref_h = compute_fg_p85_ref_h(fx, fh)
    sm_pair_cx, sm_pair_y1 = precompute_smooth_fg_pair_track(fw, fh, fx)
    h_info = compute_perspective_aware_hijack_arrays(
        fx, fw, fh, fg_p85_ath_h, fg_p85_ref_h, sm_pair_cx, sm_pair_y1
    )
    hij_arr = h_info["hijack"] >= 0.5
    hij_frac = float(np.mean(hij_arr)) if len(hij_arr) else 0.0
    far_fg_frac = float(np.mean(h_info["far_corner_fg"] >= 0.5)) if len(hij_arr) else 0.0

    # Glare diagnostic from low-res thumbnail (zero GT, same formula as v12a)
    p85_glare = 0.0
    if "thumb" in fx and len(fx["thumb"]) > 0:
        th = fx["thumb"][::10, 1:7, 10:28, :].astype(np.float32)
        luma = 0.299 * th[..., 2] + 0.587 * th[..., 1] + 0.114 * th[..., 0]
        nm = luma[luma > 8.0]
        if len(nm):
            p85_glare = float(np.percentile(nm, 85))

    ref_has_kp = fx.get("ref_has_kp")
    ref_visible_pct = (
        round(100.0 * float(np.mean(ref_has_kp.astype(bool))), 2)
        if (ref_has_kp is not None and len(ref_has_kp) > 0)
        else 0.0
    )

    def _window_hijacked(ts: float, te: float) -> bool:
        if len(t_6) == 0:
            return False
        m = (t_6 >= ts - 0.5) & (t_6 <= te + 0.5)
        return bool(np.any(m) and float(np.mean(hij_arr[m])) >= 0.70)

    # Cluster 6fps fx2 candidate raises using Hand Student v3 probabilities
    candidate_raises: list[V3CandidateRaise] = []
    r_frame = fx.get("r_frame")
    r_arm = fx.get("r_arm")
    r_strict = fx.get("r_strict")
    if (
        r_frame is not None
        and r_arm is not None
        and len(r_frame) > 0
        and len(r_frame) == len(r_ps)
    ):
        for arm_code, arm_name, ath in ((1, "right", "A"), (0, "left", "B")):
            idxs = np.where(r_arm == arm_code)[0]
            if len(idxs) == 0:
                continue
            times_arm = r_times[idxs] if len(r_times) == len(r_frame) else t_6[r_frame[idxs]]
            order = idxs[np.argsort(times_arm)]
            groups: list[list[int]] = []
            cur: list[int] = [int(order[0])]
            for idx in order[1:]:
                t_prev = float(r_times[cur[-1]] if len(r_times) == len(r_frame) else t_6[r_frame[cur[-1]]])
                t_cur = float(r_times[int(idx)] if len(r_times) == len(r_frame) else t_6[r_frame[int(idx)]])
                if t_cur - t_prev <= 1.8:
                    cur.append(int(idx))
                else:
                    groups.append(cur)
                    cur = [int(idx)]
            groups.append(cur)

            for grp in groups:
                g_arr = np.asarray(grp, dtype=np.int32)
                ts_g = r_times[g_arr] if len(r_times) == len(r_frame) else t_6[r_frame[g_arr]]
                t_s = round(float(ts_g.min()), 2)
                t_e = round(float(ts_g.max()), 2)
                ps = r_ps[g_arr]
                pv = r_pv[g_arr]
                ph = r_phand[g_arr]
                strict_n = int(r_strict[g_arr].sum()) if r_strict is not None else 0

                p_pts_col = ps[:, 0]
                p_pts_mean = float(np.mean(p_pts_col))
                p_pts_max = float(np.max(p_pts_col))
                p_adv_mean = float(np.mean(ps[:, 1]))
                p_pen_mean = float(np.mean(ps[:, 2]))

                weights = np.clip(p_pts_col, 0.05, 1.0)
                w_pv = np.average(pv, axis=0, weights=weights)
                w_sum = float(np.sum(w_pv))
                if w_sum > 1e-6:
                    w_pv = w_pv / w_sum
                w_ph = np.average(ph, axis=0, weights=weights)
                p_armband = float(w_ph[0]) if len(w_ph) > 0 else 0.5

                candidate_raises.append(
                    V3CandidateRaise(
                        t_start=t_s,
                        t_end=t_e,
                        arm=arm_name,
                        athlete=ath,
                        n_frames=len(grp),
                        strict_frames=strict_n,
                        p_points_mean=round(p_pts_mean, 3),
                        p_points_max=round(p_pts_max, 3),
                        p_adv_mean=round(p_adv_mean, 3),
                        p_pen_mean=round(p_pen_mean, 3),
                        p_2=round(float(w_pv[0]), 3),
                        p_3=round(float(w_pv[1]), 3),
                        p_4=round(float(w_pv[2]), 3),
                        p_armband=round(p_armband, 3),
                        is_hijacked=_window_hijacked(t_s, t_e),
                    )
                )
    candidate_raises.sort(key=lambda c: (c.t_start, c.arm))

    return {
        "match_id": mid,
        "uniform": str(rec.get("uniform") or "gi"),
        "duration_sec": duration_sec,
        "fw": fw,
        "fh": fh,
        "fx": fx,
        "v3": {
            "r_pv": r_pv,
            "r_ps": r_ps,
            "r_phand": r_phand,
            "r_times": r_times,
            "dr_pv": dr_pv,
            "dr_ps": dr_ps,
            "dr_phand": dr_phand,
            "dr_t": dr_t,
        },
        "hijack": hij_arr,
        "detached": h_info["detached"] >= 0.5,
        "far_corner_fg": h_info["far_corner_fg"] >= 0.5,
        "hijack_frac": round(hij_frac, 4),
        "far_corner_fg_frac": round(far_fg_frac, 4),
        "p85_glare": round(p85_glare, 2),
        "ref_visible_pct": ref_visible_pct,
        "candidate_raises": candidate_raises,
        "fg_p85_ath_h": fg_p85_ath_h,
        "fg_p85_ref_h": fg_p85_ref_h,
        "sm_pair_cx": sm_pair_cx,
        "sm_pair_y1": sm_pair_y1,
    }


def detect_v3_dead_time_bounds(bundle: dict[str, Any]) -> tuple[float, float]:
    """Detects safe [t_trim_start, t_trim_end] purely from fx2 + Hand Student v3 raises (zero legacy voters)."""
    dur = float(bundle["duration_sec"])
    fx = bundle["fx"]
    if dur < 45.0 or fx is None or "t" not in fx or "ath_has_pose" not in fx:
        return 0.0, dur

    t_arr = fx["t"].astype(np.float64)
    ahp = fx["ath_has_pose"].astype(int)
    two_ath = ahp.sum(axis=1) >= 2
    if not np.any(two_ath):
        return 0.0, dur

    win = max(3, round(3.0 * len(t_arr) / max(1.0, dur)))
    ker = np.ones(win, dtype=np.float64) / float(win)
    active_frac = np.convolve(two_ath.astype(np.float64), ker, mode="same")
    act_idx = np.where(active_frac >= 0.45)[0]
    if len(act_idx) == 0:
        return 0.0, dur

    t_pose_start = float(t_arr[int(act_idx[0])])
    t_pose_end = float(t_arr[int(act_idx[-1])])

    all_sig: list[float] = []
    for rc in bundle["candidate_raises"]:
        if (not rc.is_hijacked) and float(rc.p_points_max) >= 0.20:
            all_sig.append(float(rc.t_start))
            all_sig.append(float(rc.t_end))

    v3 = bundle["v3"]
    hij_arr = bundle["hijack"]
    if len(v3["dr_t"]) > 0:
        hi_dr = np.where(v3["dr_ps"][:, 0] >= 0.25)[0]
        for di in hi_dr:
            tv = float(v3["dr_t"][di])
            m = (t_arr >= tv - 0.5) & (t_arr <= tv + 0.5)
            if np.any(m) and float(np.mean(hij_arr[m])) >= 0.70:
                continue
            all_sig.append(tv)

    min_sig = min(all_sig) if all_sig else t_pose_start
    max_sig = max(all_sig) if all_sig else t_pose_end

    cand_s = max(0.0, min(t_pose_start, min_sig) - 5.5)
    cand_e = min(dur, max(t_pose_end, max_sig) + 6.0)

    t0 = cand_s if cand_s >= 14.0 else 0.0
    t1 = cand_e if (dur - cand_e) >= 14.0 else dur
    if t1 - t0 < 24.0:
        return 0.0, dur
    return round(t0, 2), round(t1, 2)


def detect_athlete_scramble_burst_times(
    fx: dict[str, np.ndarray] | None,
    t0: float,
    t1: float,
    *,
    max_spikes: int = 13,
) -> list[tuple[float, float]]:
    """Finds foreground athlete-pose/box velocity scramble spikes so 6fps bursts fire even at ref_vis == 0."""
    if fx is None or "t" not in fx:
        return []
    t_arr = fx["t"].astype(np.float64)
    if len(t_arr) < 20:
        return []

    score_curve = np.zeros(len(t_arr), dtype=np.float64)
    if "ath_kp" in fx:
        ath_kp = fx["ath_kp"].astype(np.float32)
        sub_kp = ath_kp[:, :, [5, 6, 11, 12], :]
        valid = np.isfinite(sub_kp) & (sub_kp > 1.0)
        denom = np.maximum(1, valid.sum(axis=2))
        centers = np.where(valid, sub_kp, 0.0).sum(axis=2) / denom
        diffs = np.linalg.norm(np.diff(centers, axis=0), axis=-1)
        vel = np.nanmax(np.nan_to_num(diffs, nan=0.0), axis=1)
        score_curve[1:] += np.clip(vel, 0.0, 140.0)

    if "ath_box" in fx:
        ab = np.nan_to_num(fx["ath_box"].astype(np.float32), nan=0.0)
        c0 = 0.5 * (ab[:, 0, :2] + ab[:, 0, 2:4])
        c1 = 0.5 * (ab[:, 1, :2] + ab[:, 1, 2:4])
        bvel = np.maximum(
            np.linalg.norm(np.diff(c0, axis=0), axis=-1),
            np.linalg.norm(np.diff(c1, axis=0), axis=-1),
        )
        score_curve[1:] += 0.5 * np.clip(bvel, 0.0, 120.0)

    win = max(3, round(1.2 * len(t_arr) / max(1.0, float(t_arr[-1] - t_arr[0]))))
    ker = np.ones(win, dtype=np.float64) / float(win)
    sm = np.convolve(score_curve, ker, mode="same")

    in_bounds = (t_arr >= t0 + 2.0) & (t_arr <= t1 - 2.0)
    vals = sm[in_bounds]
    if len(vals) < 10:
        return []
    q78 = float(np.quantile(vals, 0.78))
    if q78 <= 1e-3:
        return []

    cand_idxs = np.where(in_bounds & (sm >= max(10.0, q78 * 1.15)))[0]
    ranked_idxs = sorted(cand_idxs, key=lambda idx: -float(sm[idx]))

    chosen: list[tuple[float, float]] = []
    for idx in ranked_idxs:
        ts = float(t_arr[int(idx)])
        if any(abs(ts - prev_t) < 8.5 for prev_t, _ in chosen):
            continue
        prio = min(0.66, 0.34 + 0.32 * float(sm[idx]) / max(1.0, q78 * 2.0))
        chosen.append((round(ts, 2), round(prio, 3)))
        if len(chosen) >= max_spikes:
            break
    chosen.sort()
    return chosen


def build_v3_adaptive_schedule(
    t0: float,
    t1: float,
    bundle: dict[str, Any],
    *,
    idle_fps: float = 1.5,
    burst_fps: float = 6.0,
    max_burst_total_sec: float = 86.0,
) -> tuple[list[tuple[float, bool]], dict[str, Any]]:
    """Builds 100% uniform 1.5fps idle / 6.0fps burst schedule driven strictly by Hand Student v3 + scrambles."""
    raw_spans: list[tuple[float, float, float]] = []
    fx = bundle["fx"]
    v3 = bundle["v3"]
    t_6 = fx["t"].astype(np.float64)
    hij_arr = bundle["hijack"]

    def _is_hijacked_win(a: float, b: float) -> bool:
        if len(t_6) == 0:
            return False
        m = (t_6 >= a - 0.5) & (t_6 <= b + 0.5)
        return bool(np.any(m) and float(np.mean(hij_arr[m])) >= 0.70)

    n_purged_hijack = 0
    n_v3_dr_bursts = 0
    n_v3_rc_bursts = 0

    # 1. Hand Student v3 15fps deep-raise points bursts (dr_ps[:, 0] >= 0.25, non-hijacked)
    dr_t = v3["dr_t"]
    dr_p_pts = v3["dr_ps"][:, 0] if len(v3["dr_ps"]) else np.zeros(0, dtype=np.float32)
    if len(dr_t) > 0:
        hi_idx = np.where((dr_t >= t0) & (dr_t <= t1) & (dr_p_pts >= 0.25))[0]
        if len(hi_idx) > 0:
            order = hi_idx[np.argsort(dr_t[hi_idx])]
            ep_s = float(dr_t[order[0]])
            ep_e = ep_s
            ep_pmax = float(dr_p_pts[order[0]])
            dr_groups: list[tuple[float, float, float]] = []
            for idx in order[1:]:
                tv = float(dr_t[idx])
                pv = float(dr_p_pts[idx])
                if tv - ep_e <= 1.8:
                    ep_e = tv
                    ep_pmax = max(ep_pmax, pv)
                else:
                    dr_groups.append((ep_s, ep_e, ep_pmax))
                    ep_s = ep_e = tv
                    ep_pmax = pv
            dr_groups.append((ep_s, ep_e, ep_pmax))

            for gs, ge, gp in dr_groups:
                if _is_hijacked_win(gs, ge):
                    n_purged_hijack += 1
                    continue
                s0 = max(t0, gs - 1.2)
                s1 = min(t1, ge + 2.8)
                if s1 > s0:
                    raw_spans.append((0.72 + 0.28 * gp, s0, s1))
                    n_v3_dr_bursts += 1

    # 2. Hand Student v3 6fps candidate raises (non-hijacked; p_pts >= 0.20 high priority, >= 0.14 floor)
    for rc in bundle["candidate_raises"]:
        pmax = float(rc.p_points_max)
        if pmax < 0.14:
            continue
        if pmax < 0.20 and int(rc.n_frames) < 2:
            continue
        if rc.is_hijacked:
            n_purged_hijack += 1
            continue
        s0 = max(t0, float(rc.t_start) - 1.2)
        s1 = min(t1, float(rc.t_end) + 2.8)
        if s1 > s0:
            if pmax >= 0.20:
                prio = 0.70 + 0.26 * pmax
                n_v3_rc_bursts += 1
            else:
                prio = 0.28 + pmax
            raw_spans.append((prio, s0, s1))

    # 3. Hand Student v3 secondary 15fps dr_t activity (subtle raises p_pts >= 0.12, non-hijacked)
    if len(dr_t) > 0:
        med_idx = np.where((dr_t >= t0) & (dr_t <= t1) & (dr_p_pts >= 0.12) & (dr_p_pts < 0.25))[0]
        if len(med_idx) > 0:
            order = med_idx[np.argsort(dr_t[med_idx])]
            last_t = -20.0
            for idx in order:
                tv = float(dr_t[idx])
                if tv - last_t < 4.0:
                    continue
                if _is_hijacked_win(tv, tv + 1.0):
                    continue
                s0 = max(t0, tv - 1.2)
                s1 = min(t1, tv + 2.8)
                if s1 > s0:
                    raw_spans.append((0.46 + 0.50 * float(dr_p_pts[idx]), s0, s1))
                last_t = tv

    # 4. Foreground athlete-pose/box scramble transitions covering 3.0s stabilization + follow-up chain
    scrambles = detect_athlete_scramble_burst_times(fx, t0, t1, max_spikes=13)
    for ts_sc, prio_sc in scrambles:
        s0 = max(t0, ts_sc - 0.5)
        s1 = min(t1, ts_sc + 7.0)
        if s1 > s0:
            raw_spans.append((prio_sc, s0, s1))

    # 5. Detached-referee low-priority coverage when budget remains (bridges neighbor-mat detach gaps)
    det_arr = bundle["detached"]
    if len(t_6) == len(det_arr) and np.any(det_arr):
        j = 0
        n_f = len(det_arr)
        while j < n_f:
            if not det_arr[j]:
                j += 1
                continue
            k = j
            while k < n_f and det_arr[k]:
                k += 1
            d0, d1 = max(t0, float(t_6[j])), min(t1, float(t_6[k - 1]))
            if d1 - d0 >= 4.0:
                # Cap each detached burst chunk to 8s so it never starves other windows
                raw_spans.append((0.42, d0, min(d1, d0 + 8.0)))
            j = k

    raw_spans.sort(key=lambda x: -x[0])
    chosen: list[tuple[float, float]] = []
    acc_sec = 0.0
    for _p, s0, s1 in raw_spans:
        dur_s = s1 - s0
        if acc_sec + dur_s > max_burst_total_sec and chosen:
            continue
        chosen.append((s0, s1))
        acc_sec += dur_s

    chosen.sort()
    merged: list[tuple[float, float]] = []
    for s0, s1 in chosen:
        if merged and s0 <= merged[-1][1] + 0.5:
            merged[-1] = (merged[-1][0], max(merged[-1][1], s1))
        else:
            merged.append((s0, s1))

    def _in_burst(t_val: float) -> bool:
        return any(a <= t_val <= b for a, b in merged)

    schedule: list[tuple[float, bool]] = []
    cur = float(t0)
    dt_idle = 1.0 / float(idle_fps)
    dt_burst = 1.0 / float(burst_fps)
    n_burst_frames = 0
    n_idle_frames = 0
    while cur <= t1 + 1e-6:
        ib = _in_burst(cur)
        schedule.append((round(cur, 3), ib))
        if ib:
            n_burst_frames += 1
            cur += dt_burst
        else:
            n_idle_frames += 1
            cur += dt_idle

    burst_sec = round(sum(b - a for a, b in merged), 2)
    return schedule, {
        "idle_fps": idle_fps,
        "burst_fps": burst_fps,
        "n_v3_dr_bursts": n_v3_dr_bursts,
        "n_v3_rc_bursts": n_v3_rc_bursts,
        "n_scramble_spikes": len(scrambles),
        "n_purged_hijack_raises": n_purged_hijack,
        "n_burst_intervals": len(merged),
        "burst_total_sec": burst_sec,
        "n_burst_frames": n_burst_frames,
        "n_idle_frames": n_idle_frames,
        "n_total_frames": len(schedule),
    }


# ---------------------------------------------------------------------------
# Whole-Match Composite Video Renderer & Uniform VAR Prompt
# ---------------------------------------------------------------------------


def render_v3_unbroken_composite_video(
    src_mp4: Path,
    dest_mp4: Path,
    bundle: dict[str, Any],
    schedule: list[tuple[float, bool]],
    t_trim_start: float,
    t_trim_end: float,
    *,
    container_fps: int = 3,
    decode_fps: int = 6,
    left_size: int = 512,
    right_width: int = 768,
    save_sample_jpg: Path | None = None,
    save_glare_compare_jpg: Path | None = None,
) -> dict[str, Any]:
    """Renders ONE unbroken 1280x512 perspective-aware + glare-recovered composite zoom MP4 (-an)."""
    out_w = int(left_size) + int(right_width)
    out_h = int(left_size)
    fx = bundle["fx"]
    fx_t = fx["t"].astype(np.float64) if (fx is not None and "t" in fx) else None
    fg_p85_ath_h = float(bundle["fg_p85_ath_h"])

    resampled_path = dest_mp4.parent / "_resampled_6fps.mp4"
    trim_t0 = max(0.0, float(t_trim_start))
    trim_dur = max(2.0, float(t_trim_end) - trim_t0)

    try:
        ff_cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{trim_t0:.2f}",
            "-i",
            str(src_mp4),
            "-t",
            f"{trim_dur:.2f}",
            "-an",
            "-vf",
            f"fps={int(decode_fps)}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            str(resampled_path),
        ]
        res = subprocess.run(ff_cmd, check=False, capture_output=True, text=True)
        if res.returncode != 0 or not resampled_path.is_file():
            raise RuntimeError(f"ffmpeg 6fps resample failed: {res.stderr.strip()[:250]}")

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
                "27",
                "-maxrate",
                "460k",
                "-bufsize",
                "920k",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(dest_mp4),
            ],
            stdin=subprocess.PIPE,
        )
        assert proc.stdin is not None

        cap = cv2.VideoCapture(str(resampled_path))
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fg_p85_ref_h = compute_fg_p85_ref_h(fx, fh)
        sm_pair_cx, sm_pair_y1 = precompute_smooth_fg_pair_track(fw, fh, fx)

        ema_state: tuple[float, float, float] | None = None
        last_mode = "ref_box"
        n_refbox_frames = 0
        n_far_fg_frames = 0
        n_fallback_frames = 0
        n_glare_frames = 0
        glare_sum = 0.0

        target_indices: list[tuple[int, float, bool]] = [
            (max(0, round((ts - trim_t0) * float(decode_fps))), ts, is_b) for ts, is_b in schedule
        ]

        written = 0
        raw_idx = -1
        cur_frame: np.ndarray | None = None
        saved_sample = False
        saved_glare = False
        comp: np.ndarray | None = None

        try:
            for tgt_idx, cur_t, is_burst in target_indices:
                while raw_idx < tgt_idx:
                    ok, frm = cap.read()
                    if not ok:
                        break
                    cur_frame = frm
                    raw_idx += 1
                    t_step = trim_t0 + raw_idx / float(decode_fps)
                    tgt_box: tuple[float, float, float] | None = None
                    if fx_t is not None and len(fx_t) > 0:
                        j = int(np.argmin(np.abs(fx_t - t_step)))
                        if abs(float(fx_t[j]) - t_step) <= 1.0:
                            tgt_box, last_mode = compute_v3_perspective_aware_crop_target(
                                fw, fh, fx, j, fg_p85_ath_h, fg_p85_ref_h, sm_pair_cx, sm_pair_y1
                            )
                    if tgt_box is not None:
                        tcx, tcy, tsz = tgt_box
                        if ema_state is None:
                            ema_state = (tcx, tcy, tsz)
                        else:
                            alpha = 0.30 if last_mode in ("ref_box", "far_corner_fg_ref") else 0.26
                            ema_state = (
                                alpha * tcx + (1.0 - alpha) * ema_state[0],
                                alpha * tcy + (1.0 - alpha) * ema_state[1],
                                alpha * tsz + (1.0 - alpha) * ema_state[2],
                            )
                    elif ema_state is None:
                        ema_state = (fw * 0.5, fh * 0.40, min(fw, fh) * 0.60)

                if cur_frame is None:
                    break

                (x0, y0, x1, y1), ema_state = compute_smooth_referee_crop_box(
                    fw, fh, None, ema_state, alpha=0.0
                )
                if last_mode == "ath_2p5x_fallback":
                    n_fallback_frames += 1
                elif last_mode == "far_corner_fg_ref":
                    n_far_fg_frames += 1
                else:
                    n_refbox_frames += 1

                crop = cur_frame[y0:y1, x0:x1]
                left_raw = cv2.resize(crop, (left_size, out_h), interpolation=cv2.INTER_CUBIC)
                left, g_strength = apply_selective_glare_recovery(left_raw)
                if g_strength > 0.0:
                    n_glare_frames += 1
                    glare_sum += g_strength

                right = cv2.resize(cur_frame, (right_width, out_h), interpolation=cv2.INTER_AREA)
                comp = np.hstack([left, right])

                if is_burst:
                    if last_mode == "ath_2p5x_fallback":
                        rate_tag = "6fps FALLBACK ZOOM"
                    elif last_mode == "far_corner_fg_ref":
                        rate_tag = "6fps FAR-CORNER"
                    else:
                        rate_tag = "6fps RAISE ZOOM"
                else:
                    rate_tag = "1.5fps PAIR+REF" if last_mode == "ath_2p5x_fallback" else "1.5fps TRACK"

                # Bottom-mounted yellow global clock banner so overhead fingers and HUD mask edge never clip
                cv2.rectangle(comp, (0, out_h - 30), (left_size - 1, out_h - 1), (12, 16, 22), -1)
                cv2.putText(
                    comp,
                    f"t={cur_t:.1f}s ({format_mmss(cur_t)}) | {rate_tag}",
                    (10, out_h - 9),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    (0, 255, 255),
                    2,
                )
                cv2.rectangle(comp, (left_size, out_h - 30), (left_size + 305, out_h - 1), (12, 16, 22), -1)
                cv2.putText(
                    comp,
                    "FULL MASKED MAT",
                    (left_size + 12, out_h - 9),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (0, 255, 255),
                    2,
                )
                proc.stdin.write(comp.tobytes())
                written += 1

                if save_sample_jpg is not None and (not saved_sample) and is_burst and written >= 18:
                    save_sample_jpg.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(save_sample_jpg), comp)
                    saved_sample = True
                if (
                    save_glare_compare_jpg is not None
                    and (not saved_glare)
                    and is_burst
                    and g_strength >= 0.20
                    and written >= 12
                ):
                    save_glare_compare_jpg.parent.mkdir(parents=True, exist_ok=True)
                    cmp_img = np.hstack([left_raw, left])
                    cv2.putText(
                        cmp_img,
                        f"RAW t={cur_t:.1f}s",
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
                    cv2.imwrite(str(save_glare_compare_jpg), cmp_img)
                    saved_glare = True
        finally:
            cap.release()
            proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg v3 unbroken composite encode failed (rc={rc})")

        if save_sample_jpg is not None and (not saved_sample) and comp is not None:
            save_sample_jpg.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_sample_jpg), comp)

        return {
            "container_fps": int(container_fps),
            "width": out_w,
            "height": out_h,
            "n_frames": written,
            "n_refbox_frames": n_refbox_frames,
            "n_far_corner_fg_frames": n_far_fg_frames,
            "n_fallback_frames": n_fallback_frames,
            "fallback_frame_pct": round(100.0 * n_fallback_frames / max(1, written), 1),
            "n_glare_recovered_frames": n_glare_frames,
            "mean_glare_strength": round(glare_sum / max(1, n_glare_frames), 3) if n_glare_frames else 0.0,
            "container_duration_sec": round(written / float(container_fps), 2),
            "video_bytes": int(dest_mp4.stat().st_size) if dest_mp4.is_file() else 0,
        }
    finally:
        with contextlib.suppress(OSError):
            resampled_path.unlink(missing_ok=True)


def format_v3_advisory_prompt_block(bundle: dict[str, Any], max_candidates: int = 32) -> str:
    """Formats pure Hand Student v3 candidate raises as advisory hints (zero legacy voter anchors)."""
    lines: list[str] = [
        (
            f"FAST CV HAND-STUDENT V3 SUMMARY (advisory hints ONLY, duration={bundle['duration_sec']:.1f}s, "
            f"uniform={bundle['uniform']}, ref_visible={bundle['ref_visible_pct']:.0f}%):"
        ),
    ]
    clean_cands = [
        c
        for c in bundle["candidate_raises"]
        if (not c.is_hijacked) and (c.p_points_max >= 0.18 or c.p_adv_mean >= 0.45)
    ]
    clean_cands.sort(key=lambda c: (-c.p_points_max, c.t_start))
    top = sorted(clean_cands[:max_candidates], key=lambda c: c.t_start)
    if top:
        lines.append("- Hand Student v3 candidate foreground referee arm raises (verify each one visually):")
        for c in top:
            lines.append(
                f"  * t={c.t_start:.1f}-{c.t_end:.1f}s ({format_mmss(c.t_start)}): "
                f"ref {c.arm} arm (Ath {c.athlete}) | p_pts={c.p_points_max:.2f} "
                f"(mean={c.p_points_mean:.2f}), p_adv={c.p_adv_mean:.2f}, p_pen={c.p_pen_mean:.2f} | "
                f"val_probs[+2={c.p_2:.2f}, +3={c.p_3:.2f}, +4={c.p_4:.2f}], "
                f"p_armband={c.p_armband:.2f} (strict_f={c.strict_frames})"
            )
    else:
        lines.append(
            "- Hand Student v3 candidate raises: NONE (inspect every scramble visually; CV can miss dark-polo or far-mat referees)."
        )
    return "\n".join(lines)


def build_v3_wholematch_prompt(
    bundle: dict[str, Any],
    t_trim_start: float,
    t_trim_end: float,
) -> str:
    """Self-contained unbroken whole-match VAR prompt (100% uniform, zero legacy mode_b identity header)."""
    cv_block = format_v3_advisory_prompt_block(bundle, max_candidates=32)
    return (
        f"You are the Chief IBJJF Black-Belt Video Assistant Referee (VAR) auditing ONE continuous "
        f"WHOLE-MATCH split-screen video of a masked {bundle['uniform']} match covering GLOBAL match time "
        f"t={t_trim_start:.1f}s ({format_mmss(t_trim_start)}) to t={t_trim_end:.1f}s ({format_mmss(t_trim_end)}) "
        f"(full clip duration {bundle['duration_sec']:.1f}s).\n\n"
        "ADAPTIVE SLOW-MOTION PLAYBACK & TIMESTAMP RULE (CRITICAL):\n"
        "- Pre/post-match empty-mat dead time is trimmed. Playback runs at 1.5 real-time fps during idle "
        "grappling and automatically slows down to 6.0 real-time fps (`6fps RAISE ZOOM` / `6fps FAR-CORNER` / "
        "`6fps FALLBACK ZOOM`) during athlete scrambles and candidate referee hand-raises so you can count exact "
        "separated fingers.\n"
        "- ALWAYS read and report `timestamp_sec` directly from the bottom-left yellow `t=XXX.Xs` GLOBAL "
        "match clock banner (NEVER use video player elapsed seconds!).\n\n"
        "SPLIT-SCREEN LAYOUT (EVERY FRAME):\n"
        "- LEFT PANEL (512x512): 2.5x zoomed view tracking the foreground referee's upper body and raised hands "
        "(preserving foreshortened far-corner foreground referees standing beside the athletes, and falling back "
        "to an athlete-pair + 2.5x surrounding-mat zoom whenever the referee wears a dark navy polo or stands wide). "
        "Read exact finger counts (2, 3, or 4) and wristband arm directly from this zoomed panel, cross-checking "
        "the right panel whenever the referee steps wide.\n"
        "- RIGHT PANEL (768x512): Full masked mat showing both athletes, the standing foreground referee, "
        "positional transitions, and 3.0-second stabilizations (ignore photographers or spectators standing "
        "behind the mat barrier!).\n\n"
        "LOCKED ATHLETE IDENTITY (INVARIANT FOR ENTIRE MATCH):\n"
        "- First identify the two foreground athletes' gi/rashguard colors at the opening handshake/engagement "
        "and keep their A/B assignment 100% consistent across the entire match:\n"
        "- Athlete A: Athlete A (referee anatomical RIGHT arm / wristband arm)\n"
        "- Athlete B: Athlete B (referee anatomical LEFT arm / bare wrist)\n"
        "- Referee arm mapping: Athlete A = foreground referee's ANATOMICAL RIGHT ARM (wristband arm: right); "
        "Athlete B = foreground referee's ANATOMICAL LEFT ARM (bare wrist).\n"
        "- Perspective check: when the referee faces the camera, their anatomical RIGHT arm is on the "
        "viewer's LEFT; when their back faces the camera, their anatomical RIGHT arm is on the viewer's RIGHT. "
        "Always verify that the arm raised matches the athlete who scored the top/back position!\n\n"
        "IBJJF POINT SCORING & REFEREE-FIRST RULES:\n"
        "- +2 points (2 fingers raised vertically): takedown, sweep, knee_on_belly, or 3rd opponent penalty.\n"
        "- +3 points (3 fingers raised vertically): guard_pass.\n"
        "- +4 points (4 fingers raised vertically): mount, back_control (both hooks or body triangle), back_mount.\n"
        "- ZERO POINTS (NEVER emit as scoring events): horizontal/sideways open-palm advantages, "
        "1st/2nd penalties (closed fist or pointing), Parou/Combate/reset gestures, adjacent background-mat "
        "referees, and the post-match winner hand-raise.\n"
        "- REFEREE-FIRST DISCIPLINE: Only emit an event if:\n"
        "  (a) the foreground referee clearly raises their arm above shoulder height with 2, 3, or 4 vertical "
        "fingers (`referee_confirmed=true`), OR\n"
        "  (b) the foreground referee is completely off-screen/occluded during an unmistakable, fully stabilized "
        "3.0s IBJJF scoring transition on the right panel (`referee_confirmed=false`).\n"
        "- NOTE ON ZERO-CV MATCHES: Automated CV pose tracking sometimes misses referees wearing dark navy polos "
        "or standing on far mats. Do NOT assume a match is 0-0 just because CV candidate anchors are empty; "
        "inspect every scramble and referee hand raise visually from start to finish. Conversely, many matches "
        "truly end 0-0 (or by submission/advantages with zero points): if the foreground referee never signals "
        "2, 3, or 4 vertical fingers, return `events: []`, `points_a: 0`, `points_b: 0`.\n\n"
        "ANTI-OVERCOUNT & RAPID-CHAIN CHECKLIST:\n"
        "1. Note that `6fps` bursts slow down time by 4x! A 3-second referee signal spans ~18 frames in slow "
        "motion while `t=XXX.Xs` advances by only 3.0 seconds. Emit that signal ONCE (never multiple times!).\n"
        "2. RAPID SCORING CHAINS ARE REAL SEPARATE EVENTS: When an athlete passes guard (+3 fingers) and "
        "immediately transitions within 2-6 seconds to mount, knee-on-belly (+2), or back control (+4 fingers), "
        "where the referee lowers their arm and raises a DIFFERENT finger count (e.g. 3 fingers -> 4 fingers, or "
        "2 fingers -> 4 fingers) alongside the new positional stabilization, emit BOTH scoring events (+3 AND "
        "+4), with `is_resignal_reminder=false`!\n"
        "3. Only mark `is_resignal_reminder=true` when the referee repeats the EXACT SAME finger count for the "
        "SAME unchanged position without a new grappling transition.\n\n"
        f"{cv_block}\n\n"
        "Return strict JSON matching the schema with chronological `events` using exact `t=XXX.Xs` banner "
        "timestamps, and exact summed totals `points_a` and `points_b` (excluding `is_resignal_reminder=true`)."
    )


def normalize_wholematch_events(
    raw_parsed: dict[str, Any],
    duration_sec: float,
    *,
    t_trim_start: float = 0.0,
    t_trim_end: float | None = None,
    dedup_window_sec: float = 2.5,
) -> list[dict[str, Any]]:
    """Normalizes single-pass whole-match events into exact original-clip global timestamps."""
    t0 = max(0.0, float(t_trim_start))
    t1 = float(t_trim_end) if t_trim_end is not None else float(duration_sec)
    trim_dur = max(1.0, t1 - t0)
    raw_evs = raw_parsed.get("events") if isinstance(raw_parsed, dict) else []
    out: list[dict[str, Any]] = []
    for raw in raw_evs or []:
        if not isinstance(raw, dict):
            continue
        if bool(raw.get("is_resignal_reminder", False)):
            continue
        pts = int(raw.get("points", 0) or 0)
        if pts not in VALID_POINT_VALUES:
            continue
        ath = str(raw.get("athlete") or "").strip().upper()
        if ath not in ("A", "B"):
            continue
        raw_ts = float(raw.get("timestamp_sec", -1.0) or -1.0)
        if t0 > 3.0 and 0.0 <= raw_ts < (t0 - 2.0) and raw_ts <= (trim_dur + 2.0):
            ts = t0 + raw_ts
        else:
            ts = raw_ts
        if ts < -2.0 or ts > duration_sec + 5.0:
            ts = max(0.0, min(duration_sec, max(ts, 0.0)))
        ts = round(max(0.0, min(duration_sec + 2.0, ts)), 2)
        out.append(
            {
                "timestamp_sec": ts,
                "athlete": ath,
                "ref_arm": str(raw.get("ref_arm") or ("right" if ath == "A" else "left")).lower(),
                "event_type": str(raw.get("event_type") or "sweep").lower(),
                "points": pts,
                "position_transition": str(raw.get("position_transition") or "")[:140],
                "fingers_seen": str(raw.get("fingers_seen") or "")[:80],
                "referee_confirmed": bool(raw.get("referee_confirmed", True)),
                "confidence": round(float(np.clip(float(raw.get("confidence", 0.85)), 0.0, 1.0)), 3),
                "evidence": str(raw.get("evidence") or "")[:240],
            }
        )
    out.sort(key=lambda e: (float(e["timestamp_sec"]), -int(e["points"])))
    deduped: list[dict[str, Any]] = []
    for ev in out:
        dup = False
        for prev in reversed(deduped):
            if abs(float(ev["timestamp_sec"]) - float(prev["timestamp_sec"])) > dedup_window_sec:
                break
            if prev["athlete"] == ev["athlete"] and int(prev["points"]) == int(ev["points"]):
                if float(ev["confidence"]) > float(prev["confidence"]):
                    prev.update(ev)
                dup = True
                break
        if not dup:
            deduped.append(ev)
    return deduped


def _enforce_ibjjf_no_one(pa: int, pb: int) -> tuple[int, int]:
    return (0 if pa == 1 else int(pa), 0 if pb == 1 else int(pb))


# ---------------------------------------------------------------------------
# Single-Match Adaptive Zoom v3 Runner
# ---------------------------------------------------------------------------


def run_one_v3_match(
    rec: dict[str, Any],
    src_npz_path: Path,
    split_ctx: dict[str, Any],
    raw_client: Any,
    neon_tier: NeonServiceTierTracker,
    guard: UnifiedCycleBudgetGuard,
    *,
    model: str = "gemini-4-neon",
    save_sample_jpg: Path | None = None,
    save_glare_compare_jpg: Path | None = None,
) -> dict[str, Any]:
    mid = str(rec["match_id"])
    safe_uri = assert_masked_allowed_record(
        rec, split_ctx["allowed_ids"], split_ctx["heldout_ids"], split_ctx["quarantined_ids"]
    )
    is_train = mid in split_ctx["train_set"]
    if save_sample_jpg is not None or save_glare_compare_jpg is not None:
        assert is_train, f"NO-PEEKING GUARD: refusing to save smoke frames for non-Train match {mid}"

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{mid}.json"
    if cache_path.is_file() and save_sample_jpg is None and save_glare_compare_jpg is None:
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        d["from_cache"] = True
        return d

    bundle = load_v3_bout_bundle(mid, rec, src_npz_path)
    t_trim_start, t_trim_end = detect_v3_dead_time_bounds(bundle)
    schedule, sched_meta = build_v3_adaptive_schedule(t_trim_start, t_trim_end, bundle)

    pr = get_model_pricing(model)
    est_in_tok = int(len(schedule) * 95)
    reserve_usd = max(0.08, (est_in_tok / 1_000_000.0) * pr.input_usd_per_1m_tokens + 0.05)
    res_amt = guard.reserve(reserve_usd)
    released = False
    t_m0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"rm_step3a_{mid[:12]}_") as td:
        tmp_dir = Path(td)
        raw_dl_path = tmp_dir / "masked_src.mp4"
        comp_path = tmp_dir / "unbroken_v3_adaptive_zoom.mp4"
        up_name = ""
        try:
            with _RENDER_SEM:
                download_masked_gcs_video(safe_uri, raw_dl_path)
                vmeta = render_v3_unbroken_composite_video(
                    raw_dl_path,
                    comp_path,
                    bundle,
                    schedule,
                    t_trim_start,
                    t_trim_end,
                    container_fps=3,
                    decode_fps=6,
                    save_sample_jpg=save_sample_jpg,
                    save_glare_compare_jpg=save_glare_compare_jpg,
                )
                with contextlib.suppress(OSError):
                    raw_dl_path.unlink(missing_ok=True)

            if cache_path.is_file():
                guard.release(res_amt)
                released = True
                d = json.loads(cache_path.read_text(encoding="utf-8"))
                d["from_cache"] = True
                return d

            uploaded = _upload_wait_active(raw_client, comp_path)
            up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
            up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

            prompt = build_v3_wholematch_prompt(bundle, t_trim_start, t_trim_end)
            video_input: dict[str, Any] = {
                "type": "video",
                "uri": up_uri,
                "mime_type": "video/mp4",
                "processing": {"fps": 3.0, "content_layers": ["frames"]},
                "resolution": "medium",
            }
            base_kwargs: dict[str, Any] = {
                "model": model,
                "input": [video_input, {"type": "text", "text": prompt}],
                "generation_config": {
                    "temperature": 0.1,
                    "thinking_level": "medium",
                    "max_output_tokens": 16384,
                },
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": WHOLEMATCH_VAR_RESPONSE_SCHEMA,
                },
                "background": True,
            }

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
                    inter_obj = _call_with_retries(lambda _kw=call_kw: raw_client.interactions.create(**_kw))
                    st_cur = str(_interaction_field(inter_obj, "status") or "").strip().lower()
                    cid = str(_interaction_field(inter_obj, "id") or "").strip()
                    dl_cur = time.monotonic() + (600.0 if tier_try == "flex" else 480.0)
                    poll_dt = 5.0 if tier_try == "flex" else 3.0
                    while st_cur and st_cur != "completed" and cid:
                        if st_cur in _TERMINAL_POLL_STATUSES or st_cur == "incomplete":
                            in_f, out_f, th_f = extract_interaction_usage(inter_obj)
                            if in_f > 0 or out_f > 0:
                                guard.record_usage(model, in_f, out_f, th_f, service_tier=tier_try)
                            err_info = _interaction_field(inter_obj, "error")
                            raise RuntimeError(f"step3a interaction {cid} status={st_cur} err={err_info}")
                        if time.monotonic() >= dl_cur:
                            with contextlib.suppress(Exception):
                                raw_client.interactions.cancel(id=cid)
                            raise TimeoutError(f"step3a interaction {cid} ({tier_try}) timed out")
                        time.sleep(poll_dt)
                        inter_obj = _call_with_retries(lambda _id=cid: raw_client.interactions.get(id=_id))
                        st_cur = str(_interaction_field(inter_obj, "status") or "").strip().lower()
                    inter = inter_obj
                    actual_tier = tier_try
                    if tier_try == "flex":
                        neon_tier.report_flex_success()
                    break
                except Exception as exc:
                    last_exc = exc
                    if tier_try == "flex":
                        msg_l = str(exc).lower()
                        hard_err = ("503" in msg_l) or ("unavailable" in msg_l) or ("exhausted" in msg_l)
                        neon_tier.report_flex_failure(f"step3a {mid}: {type(exc).__name__}", hard_error=hard_err)
                        continue
                    raise

            if inter is None:
                assert last_exc is not None
                raise last_exc

            api_lat_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
            raw_text = extract_interaction_text(inter)
            parsed = parse_json_lenient(raw_text)
            in_tok, out_tok, th_tok = extract_interaction_usage(inter)

            costs = guard.record_model(
                model, in_tok, out_tok, th_tok, service_tier=actual_tier, reserved_usd=res_amt
            )
            released = True

            events = normalize_wholematch_events(
                parsed,
                float(bundle["duration_sec"]),
                t_trim_start=t_trim_start,
                t_trim_end=t_trim_end,
                dedup_window_sec=2.5,
            )
            pa, pb = _enforce_ibjjf_no_one(*sum_event_points(events))

            result = {
                "match_id": mid,
                "split_v2": "train_322" if is_train else "dev_val_87",
                "wave": "step3a_adaptive_zoom_v3",
                "mode": "uniform_v3_student_burst_persp_unhijack_glare_1p5_6fps",
                "gcs_masked_uri": safe_uri,
                "model": model,
                "ref_visible_pct": bundle["ref_visible_pct"],
                "hijack_frac": bundle["hijack_frac"],
                "far_corner_fg_frac": bundle["far_corner_fg_frac"],
                "p85_glare": bundle["p85_glare"],
                "t_trim_start": t_trim_start,
                "t_trim_end": t_trim_end,
                "trimmed_duration_sec": round(t_trim_end - t_trim_start, 2),
                "original_duration_sec": round(float(bundle["duration_sec"]), 2),
                "schedule_meta": sched_meta,
                "video_meta": vmeta,
                "service_tier": actual_tier,
                "thinking_level": "medium",
                "max_output_tokens": 16384,
                "latency_ms": round((time.perf_counter() - t_m0) * 1000.0, 2),
                "api_latency_ms": api_lat_ms,
                "input_tokens": int(in_tok),
                "output_tokens": int(out_tok),
                "thought_tokens": int(th_tok),
                "pricing_table_cost_usd": float(costs["pricing_table_cost_usd"]),
                "estimated_cost_usd": float(costs["estimated_cost_usd"]),
                "points_a": int(pa),
                "points_b": int(pb),
                "events": events,
                "raw_parsed": parsed,
                "from_cache": False,
            }
            _atomic_write_json(cache_path, result)
            return result
        finally:
            if not released:
                guard.release(res_amt)
            if up_name:
                with contextlib.suppress(Exception):
                    raw_client.files.delete(name=up_name)
            for p in (raw_dl_path, comp_path):
                with contextlib.suppress(OSError):
                    p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Strictly Causal Priority Queues (Zero GT Used)
# ---------------------------------------------------------------------------


def _load_legacy_id_sets() -> dict[str, set[str]]:
    def _stems(d: Path) -> set[str]:
        return {p.stem for p in d.glob("*.json")} if d.is_dir() else set()

    return {
        "v9c": _stems(LEGACY_V9C_DIR),
        "v10a": _stems(LEGACY_V10A_DIR),
        "v10a_u60": _stems(LEGACY_V10A_U60_DIR),
        "v12a": _stems(LEGACY_V12A_DIR),
        "wmrz2_ov": _stems(LEGACY_WMRZ2_OV_DIR),
    }


def build_priority_queues(
    split_ctx: dict[str, Any],
    src_idx: dict[str, Path],
) -> dict[str, list[dict[str, Any]]]:
    """Builds zero-GT Priority 1 (Train-86 missing), Priority 2 (Dev-Val-87), Priority 3 (Train v9c/v10a A/B)."""
    leg = _load_legacy_id_sets()
    have_adapt_3 = leg["v9c"] | leg["v10a"] | leg["v12a"]
    gold = split_ctx["gold_by_id"]

    # Priority 1: 86 Train-322 matches currently missing v9c/v10a/v12a adaptive zoom
    p1_ids = sorted(split_ctx["train_set"] - have_adapt_3)
    assert len(p1_ids) == 86, f"Expected 86 missing Train-322 matches, got {len(p1_ids)}"
    p1_items = [{"match_id": m, "priority": "P1_train_missing86", "record": gold[m]} for m in p1_ids]

    # Priority 2: ALL 87 Dev-Val-87 matches (100% pure single-model grading)
    p2_ids = sorted(split_ctx["dev_set"])
    assert len(p2_ids) == 87, f"Expected 87 Dev-Val matches, got {len(p2_ids)}"
    p2_items = [{"match_id": m, "priority": "P2_dev_val_pure87", "record": gold[m]} for m in p2_ids]

    # Priority 3: Stratified sample of Train-322 matches that only had v9c or v10a (prioritizing hijack/glare, zero GT!)
    p3_pool_ids = sorted((split_ctx["train_set"] & (leg["v9c"] | leg["v10a"])) - leg["v12a"])
    p3_scored: list[dict[str, Any]] = []
    for mid in p3_pool_ids:
        rec = gold[mid]
        b = load_v3_bout_bundle(mid, rec, src_idx[mid])
        fh = int(b["fh"])
        hf = float(b["hijack_frac"])
        ffg = float(b["far_corner_fg_frac"])
        gl = float(b["p85_glare"])
        is_glare = (gl >= 180.0) or (fh <= 720 and gl >= 163.0)
        is_hij = hf >= 0.12
        prior_src = "v10a" if mid in leg["v10a"] else "v9c"
        glare_excess = max(0.0, (gl - (158.0 if fh <= 720 else 174.0)) / 25.0)
        score = (
            (10.0 if is_hij else 0.0)
            + (6.0 if is_glare else 0.0)
            + 12.0 * hf
            + 5.0 * ffg
            + 4.0 * glare_excess
        )
        p3_scored.append(
            {
                "match_id": mid,
                "priority": "P3_train_ab_v9c_v10a",
                "record": rec,
                "prior_src": prior_src,
                "hud_template": str(rec["hud_template"]),
                "hijack_frac": hf,
                "far_corner_fg_frac": ffg,
                "p85_glare": gl,
                "is_glare": is_glare,
                "is_hij": is_hij,
                "causal_score": round(score, 4),
            }
        )

    # First prioritize all hijack_frac >= 0.12 or glare matches, then round-robin stratify remaining by (hud_template, prior_src)
    high_prio = [x for x in p3_scored if x["is_hij"] or x["is_glare"] or x["far_corner_fg_frac"] >= 0.03]
    high_prio.sort(key=lambda x: (-float(x["causal_score"]), str(x["match_id"])))
    high_ids = {x["match_id"] for x in high_prio}

    rest_buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for x in p3_scored:
        if x["match_id"] not in high_ids:
            rest_buckets[(x["hud_template"], x["prior_src"])].append(x)
    for bucket in rest_buckets.values():
        bucket.sort(key=lambda x: (-float(x["causal_score"]), str(x["match_id"])))

    strat_rest: list[dict[str, Any]] = []
    keys_sorted = sorted(rest_buckets.keys())
    while any(rest_buckets[k] for k in keys_sorted):
        for k in keys_sorted:
            if rest_buckets[k]:
                strat_rest.append(rest_buckets[k].pop(0))

    p3_items = high_prio + strat_rest
    return {"p1": p1_items, "p2": p2_items, "p3": p3_items}


# ---------------------------------------------------------------------------
# Evaluation & Train-322-Only Error Breakdown (Zero Dev-Val Peeking!)
# ---------------------------------------------------------------------------


def _load_pred_dir(d: Path, allowed: set[str]) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    if not d.is_dir():
        return out
    for fp in sorted(d.glob("*.json")):
        if fp.name.startswith("_"):
            continue
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            obj = json.loads(fp.read_text(encoding="utf-8"))
            mid = str(obj.get("match_id") or fp.stem)
            if mid not in allowed:
                continue
            if obj.get("points_a") is None or obj.get("points_b") is None:
                continue
            out[mid] = (int(obj["points_a"]), int(obj["points_b"]))
    return out


def _train322_error_breakdown(
    train_ids: list[str],
    gold_by_id: dict[str, dict[str, Any]],
    preds: dict[str, tuple[int, int]],
    source_by_id: dict[str, str],
) -> dict[str, Any]:
    """Computes strict Train-322-ONLY error breakdown (never touches Dev-Val-87)."""
    l1_buckets = Counter()
    err_best_buckets = Counter()
    mechanisms = Counter()
    by_source_errs: dict[str, list[float]] = defaultdict(list)

    for mid in train_ids:
        g = gold_by_id[mid]
        ga, gb = int(g["final_points_a"]), int(g["final_points_b"])
        pa, pb = preds[mid]

        d_same = abs(pa - ga) + abs(pb - gb)
        d_swap = abs(pa - gb) + abs(pb - ga)
        l1_best = min(d_same, d_swap)
        eb = 0.5 * float(l1_best)
        by_source_errs[source_by_id[mid]].append(eb)

        # Best-aligned side predictions
        pa_al, pb_al = (pa, pb) if d_same <= d_swap else (pb, pa)
        swapped = d_swap < d_same

        if l1_best == 0:
            l1_buckets["exact_0"] += 1
        elif l1_best == 1:
            l1_buckets["off_by_1"] += 1
        elif l1_best == 2:
            l1_buckets["off_by_2"] += 1
        elif l1_best == 3:
            l1_buckets["off_by_3"] += 1
        else:
            l1_buckets["off_by_4_plus"] += 1

        if eb == 0.0:
            err_best_buckets["exact_0.0"] += 1
        elif eb <= 1.0:
            err_best_buckets["err_0.5_to_1.0"] += 1
        elif eb <= 1.5:
            err_best_buckets["err_1.5"] += 1
        elif eb <= 2.0:
            err_best_buckets["err_2.0"] += 1
        else:
            err_best_buckets["err_gt_2.0"] += 1

        if l1_best == 0:
            if swapped:
                mechanisms["exact_polarity_swap_only"] += 1
            else:
                mechanisms["exact_aligned"] += 1
        else:
            if swapped:
                mechanisms["nonexact_with_polarity_swap"] += 1
            if pa_al <= ga and pb_al <= gb and (pa_al + pb_al) < (ga + gb):
                mechanisms["missed_raise_undercount"] += 1
            elif pa_al >= ga and pb_al >= gb and (pa_al + pb_al) > (ga + gb):
                mechanisms["false_positive_overcount"] += 1
            elif (pa_al + pb_al) == (ga + gb):
                mechanisms["side_attribution_or_value_shift_same_total"] += 1
            else:
                mechanisms["mixed_value_or_both_directions"] += 1

    by_source = {
        src: bootstrap_summary(errs, n_draws=20000, seed=2026)
        for src, errs in sorted(by_source_errs.items())
    }
    return {
        "n_train": len(train_ids),
        "l1_total_point_error_counts": dict(l1_buckets),
        "err_best_half_l1_counts": dict(err_best_buckets),
        "mechanism_counts": dict(mechanisms),
        "by_source_train322": by_source,
    }


def evaluate_and_save_results(split_ctx: dict[str, Any]) -> dict[str, Any]:
    """Computes 20,000-draw bootstrap metrics and paired deltas, saving step3a_results.json."""
    train_ids: list[str] = split_ctx["train_ids"]
    dev_ids: list[str] = split_ctx["dev_ids"]
    allowed: set[str] = split_ctx["allowed_ids"]
    gold = split_ctx["gold_by_id"]

    # Load Step 1 baseline error vectors
    comp = json.loads(COMPLETE_410_READOUT.read_text(encoding="utf-8"))
    cv7_map = {str(r["match_id"]): r for r in comp["pure_cv_v7"]["per_match"]}
    hero7_map = {str(r["match_id"]): r for r in comp["v7_hybrid_tier5_dual_var"]["per_match"]}

    # Reconstruct Step 1 cached 1-model adaptive zoom (exact match to build_step1_baselines.py)
    step1_zoom_sources = (
        ("wmrz2_ov", LEGACY_WMRZ2_OV_DIR),
        ("v9c", LEGACY_V9C_DIR),
        ("v10a_u60", LEGACY_V10A_U60_DIR),
        ("v10a", LEGACY_V10A_DIR),
        ("v12a", LEGACY_V12A_DIR),
    )
    step1_cached: dict[str, tuple[str, int, int]] = {}
    legacy_by_src: dict[str, dict[str, tuple[int, int]]] = {}
    for sname, sdir in step1_zoom_sources:
        mp = _load_pred_dir(sdir, allowed)
        legacy_by_src[sname] = mp
        for mid, (pa, pb) in mp.items():
            step1_cached[mid] = (sname, pa, pb)

    # Load our newly generated Step 3A Adaptive Zoom v3 cache
    v3_preds = _load_pred_dir(CACHE_DIR, allowed)

    def _err_of_pred(mid: str, pa: int, pb: int) -> float:
        g = gold[mid]
        return err_best(pa, pb, int(g["final_points_a"]), int(g["final_points_b"]))

    def _step1_err(mid: str) -> float:
        if mid in step1_cached:
            _, pa, pb = step1_cached[mid]
            return _err_of_pred(mid, pa, pb)
        return float(cv7_map[mid]["err_best"])

    hero7_tr = [float(hero7_map[m]["err_best"]) for m in train_ids]
    hero7_dv = [float(hero7_map[m]["err_best"]) for m in dev_ids]
    step1_tr = [_step1_err(m) for m in train_ids]
    step1_dv = [_step1_err(m) for m in dev_ids]

    # 1. Pure Uniform Adaptive Zoom v3 on Cold Dev-Val-87 (87/87 single model, zero legacy cache mix!)
    dv_v3_cov = [m for m in dev_ids if m in v3_preds]
    dv_v3_errs_full: list[float] = []
    for m in dev_ids:
        if m in v3_preds:
            dv_v3_errs_full.append(_err_of_pred(m, *v3_preds[m]))
        else:
            dv_v3_errs_full.append(float(cv7_map[m]["err_best"]))

    # 2. Full Parity (Train-322: v3 > v12a > v10a > v9c; Dev-Val-87: 100% pure v3!)
    parity_tr_preds: dict[str, tuple[int, int]] = {}
    parity_tr_src: dict[str, str] = {}
    for m in train_ids:
        if m in v3_preds:
            parity_tr_preds[m] = v3_preds[m]
            parity_tr_src[m] = "v3"
        elif m in legacy_by_src["v12a"]:
            parity_tr_preds[m] = legacy_by_src["v12a"][m]
            parity_tr_src[m] = "v12a"
        elif m in legacy_by_src["v10a"]:
            parity_tr_preds[m] = legacy_by_src["v10a"][m]
            parity_tr_src[m] = "v10a"
        elif m in legacy_by_src["v9c"]:
            parity_tr_preds[m] = legacy_by_src["v9c"][m]
            parity_tr_src[m] = "v9c"
        else:
            # Should be 0 once Priority 1 finishes
            pa_cv = int(cv7_map[m].get("pred_a", 0))
            pb_cv = int(cv7_map[m].get("pred_b", 0))
            parity_tr_preds[m] = (pa_cv, pb_cv)
            parity_tr_src[m] = "cv7_fallback"

    parity_tr_errs = [_err_of_pred(m, *parity_tr_preds[m]) for m in train_ids]

    # 3. Train-322 pure-v3 covered slices & paired A/B comparisons (Train-322 ONLY)
    tr_v3_ids = [m for m in train_ids if m in v3_preds]
    tr_v3_errs = [_err_of_pred(m, *v3_preds[m]) for m in tr_v3_ids]
    tr_v3_vs_step1_errs = [_step1_err(m) for m in tr_v3_ids]

    # Paired A/B specifically on Train-322 matches that previously had v9c or v10a (Priority 3!)
    ab_v9c_v10a_ids = [
        m
        for m in tr_v3_ids
        if (m in legacy_by_src["v9c"] or m in legacy_by_src["v10a"]) and (m not in legacy_by_src["v12a"])
    ]
    ab_v3_errs = [_err_of_pred(m, *v3_preds[m]) for m in ab_v9c_v10a_ids]
    ab_leg_errs: list[float] = []
    for m in ab_v9c_v10a_ids:
        lp = legacy_by_src["v10a"].get(m) or legacy_by_src["v9c"][m]
        ab_leg_errs.append(_err_of_pred(m, *lp))

    # Paired A/B on Priority 1 missing-86 vs Step 1 (which used wmrz2_ov / u60 / Pure-CV v7)
    have_adapt_3 = set(legacy_by_src["v9c"]) | set(legacy_by_src["v10a"]) | set(legacy_by_src["v12a"])
    p1_cov_ids = [m for m in tr_v3_ids if m not in have_adapt_3]
    p1_v3_errs = [_err_of_pred(m, *v3_preds[m]) for m in p1_cov_ids]
    p1_step1_errs = [_step1_err(m) for m in p1_cov_ids]
    p1_hero7_errs = [float(hero7_map[m]["err_best"]) for m in p1_cov_ids]

    # Aggregate runtime & cost stats from Step 3A cache (zero per-match Dev-Val details!)
    tot_tbl, tot_cons, tot_calls = sum_step3_spend_usd()
    tier_counts = Counter()
    split_counts = Counter()
    frames_list: list[int] = []
    glare_frames_nonzero = 0
    far_fg_matches = 0
    for fp in sorted(CACHE_DIR.glob("*.json")):
        if fp.name.startswith("_"):
            continue
        with contextlib.suppress(OSError, ValueError):
            d = json.loads(fp.read_text(encoding="utf-8"))
            tier_counts[str(d.get("service_tier") or "unknown")] += 1
            split_counts[str(d.get("split_v2") or "unknown")] += 1
            vm = d.get("video_meta") or {}
            if vm.get("n_frames"):
                frames_list.append(int(vm["n_frames"]))
            if int(vm.get("n_glare_recovered_frames", 0)) > 0:
                glare_frames_nonzero += 1
            if int(vm.get("n_far_corner_fg_frames", 0)) > 0:
                far_fg_matches += 1

    results: dict[str, Any] = {
        "version": "uniform_v2_step3a_adaptive_zoom_v3",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "invariants": {
            "strict_3way_split_verified": True,
            "heldout_103_touched": 0,
            "zero_dev_val_per_match_inspection": True,
            "zero_legacy_voters_in_v3_scheduler": True,
            "masked_video_only_audio_stripped": True,
            "hard_budget_cap_usd": HARD_MAX_BUDGET_USD,
            "budget_within_cap": tot_tbl <= HARD_MAX_BUDGET_USD,
        },
        "spend_and_coverage": {
            "total_v3_cached_matches": len(v3_preds),
            "train_322_v3_cached": len(tr_v3_ids),
            "train_322_p1_missing86_completed": f"{len(p1_cov_ids)}/86",
            "train_322_p3_ab_completed": len(ab_v9c_v10a_ids),
            "dev_val_87_pure_v3_completed": f"{len(dv_v3_cov)}/87",
            "pricing_table_cost_usd": tot_tbl,
            "conservative_cost_usd": tot_cons,
            "api_calls": tot_calls,
            "service_tier_counts": dict(tier_counts),
            "mean_frames_per_match": round(float(np.mean(frames_list)), 1) if frames_list else 0.0,
            "matches_with_glare_recovery": glare_frames_nonzero,
            "matches_with_far_corner_fg_rescue": far_fg_matches,
        },
        "baselines_reference": {
            "uniform_baseline_v7_hero_t5": {
                "train_322": bootstrap_summary(hero7_tr),
                "dev_val_87": bootstrap_summary(hero7_dv),
            },
            "step1_cached_1model_adaptive_zoom": {
                "train_322": bootstrap_summary(step1_tr),
                "dev_val_87": bootstrap_summary(step1_dv),
            },
        },
        "models": {
            "uniform_adaptive_zoom_v3_pure_dev_val_87": {
                "description": "100% single-model Uniform Adaptive Zoom v3 on Cold Dev-Val-87 (zero legacy cache mix)",
                "coverage": f"{len(dv_v3_cov)}/87",
                "dev_val_87": bootstrap_summary(dv_v3_errs_full),
                "paired_vs_hero_t5_dev_val_87": paired_bootstrap_delta(dv_v3_errs_full, hero7_dv),
                "paired_vs_step1_cached_zoom_dev_val_87": paired_bootstrap_delta(dv_v3_errs_full, step1_dv),
            },
            "uniform_adaptive_zoom_v3_full_parity": {
                "description": "Full Parity: Train-322 (322/322, v3 > v12a > v10a > v9c) & Cold Dev-Val-87 (87/87 Pure v3)",
                "train_322_sources": dict(Counter(parity_tr_src.values())),
                "train_322": bootstrap_summary(parity_tr_errs),
                "dev_val_87": bootstrap_summary(dv_v3_errs_full),
                "generalization_gap": round(
                    float(np.mean(dv_v3_errs_full) - np.mean(parity_tr_errs)), 4
                ),
                "paired_vs_hero_t5_train_322": paired_bootstrap_delta(parity_tr_errs, hero7_tr),
                "paired_vs_step1_cached_zoom_train_322": paired_bootstrap_delta(parity_tr_errs, step1_tr),
                "paired_vs_hero_t5_dev_val_87": paired_bootstrap_delta(dv_v3_errs_full, hero7_dv),
                "paired_vs_step1_cached_zoom_dev_val_87": paired_bootstrap_delta(dv_v3_errs_full, step1_dv),
            },
        },
        "train322_only_ab_slices": {
            "all_v3_covered_train322": {
                "n": len(tr_v3_ids),
                "v3": bootstrap_summary(tr_v3_errs),
                "step1_cached_on_same": bootstrap_summary(tr_v3_vs_step1_errs),
                "paired_v3_vs_step1": paired_bootstrap_delta(tr_v3_errs, tr_v3_vs_step1_errs)
                if tr_v3_ids
                else None,
            },
            "p1_missing86_train322": {
                "n": len(p1_cov_ids),
                "v3": bootstrap_summary(p1_v3_errs),
                "step1_cached_on_same": bootstrap_summary(p1_step1_errs),
                "hero_t5_on_same": bootstrap_summary(p1_hero7_errs),
                "paired_v3_vs_step1": paired_bootstrap_delta(p1_v3_errs, p1_step1_errs)
                if p1_cov_ids
                else None,
                "paired_v3_vs_hero_t5": paired_bootstrap_delta(p1_v3_errs, p1_hero7_errs)
                if p1_cov_ids
                else None,
            },
            "p3_ab_v3_vs_legacy_v9c_v10a_train322": {
                "n": len(ab_v9c_v10a_ids),
                "v3": bootstrap_summary(ab_v3_errs),
                "legacy_v9c_v10a": bootstrap_summary(ab_leg_errs),
                "paired_v3_vs_legacy_v9c_v10a": paired_bootstrap_delta(ab_v3_errs, ab_leg_errs)
                if ab_v9c_v10a_ids
                else None,
            },
        },
        "train322_only_error_breakdown": _train322_error_breakdown(
            train_ids, gold, parity_tr_preds, parity_tr_src
        ),
    }

    out_path = STEP3_DIR / "step3a_results.json"
    _atomic_write_json(out_path, results)
    return results


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="Step 3A: Uniform Adaptive Zoom v3 runner & evaluator.")
    ap.add_argument("--dry-plan", action="store_true", help="Inspect queues and Train-322 schedule stats ($0).")
    ap.add_argument("--smoke-only", action="store_true", help="Run 2-match Train-322 visual + API smoke test.")
    ap.add_argument("--run-p1-p2", action="store_true", help="Run Priority 1 (Train-86) + Priority 2 (Dev-Val-87).")
    ap.add_argument("--run-p3", action="store_true", help="Run Priority 3 stratified Train-322 A/B slice.")
    ap.add_argument("--run-all", action="store_true", help="Run P1 -> P2 -> P3 sequentially under budget cap.")
    ap.add_argument("--eval-only", action="store_true", help="Evaluate cached results and write step3a_results.json.")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--max-budget-usd", type=float, default=15.30)
    ap.add_argument("--p3-budget-usd", type=float, default=15.00)
    args = ap.parse_args()

    if args.max_budget_usd > HARD_MAX_BUDGET_USD or args.p3_budget_usd > HARD_MAX_BUDGET_USD:
        raise ValueError(f"Hard invariant: budget cap must never exceed ${HARD_MAX_BUDGET_USD:.2f}")

    split_ctx = load_strict_split_manifest()
    src_idx = build_source_npz_index(list(split_ctx["gold_by_id"].values()))
    assert len(src_idx) == 409, f"Expected 409 local source npz files, found {len(src_idx)}"

    queues = build_priority_queues(split_ctx, src_idx)

    if args.dry_plan:
        p1, p2, p3 = queues["p1"], queues["p2"], queues["p3"]
        # Compute schedule frame distribution strictly on Train-322 (zero Dev-Val peeking)
        tr_frames = []
        tr_burst_s = []
        tr_v3_dr = []
        for mid in split_ctx["train_ids"]:
            b = load_v3_bout_bundle(mid, split_ctx["gold_by_id"][mid], src_idx[mid])
            t0, t1 = detect_v3_dead_time_bounds(b)
            sched, sm = build_v3_adaptive_schedule(t0, t1, b)
            tr_frames.append(len(sched))
            tr_burst_s.append(sm["burst_total_sec"])
            tr_v3_dr.append(sm["n_v3_dr_bursts"])
        p3_hij = sum(1 for x in p3 if x["is_hij"])
        p3_gl = sum(1 for x in p3 if x["is_glare"])
        print(
            json.dumps(
                {
                    "p1_train_missing86": len(p1),
                    "p2_dev_val_pure87": len(p2),
                    "p3_train_ab_pool": len(p3),
                    "p3_high_hijack": p3_hij,
                    "p3_glare": p3_gl,
                    "train322_schedule_stats": {
                        "mean_frames": round(float(np.mean(tr_frames)), 1),
                        "median_frames": round(float(np.median(tr_frames)), 1),
                        "max_frames": int(np.max(tr_frames)),
                        "mean_burst_sec": round(float(np.mean(tr_burst_s)), 1),
                        "mean_v3_dr_bursts": round(float(np.mean(tr_v3_dr)), 2),
                    },
                    "p3_top5_train_only": [
                        {
                            "match_id": x["match_id"],
                            "prior_src": x["prior_src"],
                            "hijack_frac": x["hijack_frac"],
                            "far_fg": x["far_corner_fg_frac"],
                            "p85_glare": x["p85_glare"],
                        }
                        for x in p3[:5]
                    ],
                },
                indent=2,
            )
        )
        return 0

    if args.eval_only:
        res = evaluate_and_save_results(split_ctx)
        print(json.dumps(res, indent=2))
        return 0

    settings = get_settings()
    api_key = (settings.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY")
    model = settings.adjudicator_model or "gemini-4-neon"

    init_tbl, init_cons, init_calls = sum_step3_spend_usd()
    guard = UnifiedCycleBudgetGuard(
        max_budget_usd=float(args.max_budget_usd),
        initial_spent_tbl=init_tbl,
        initial_spent_cons=init_cons,
        initial_calls=init_calls,
    )
    raw_client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=600000))
    neon_tier = NeonServiceTierTracker(raw_client, initial_tier="flex", probe_interval_sec=240.0)
    logger.info(
        "Initialized Step 3A BudgetGuard: prior=$%.4f / cap=$%.2f (calls=%d, model=%s)",
        init_tbl,
        args.max_budget_usd,
        init_calls,
        model,
    )

    if args.smoke_only:
        # Select 2 Train-322 matches strictly causally (zero GT, zero Dev-Val):
        # 1) First Priority-1 missing-adaptive match with >= 2 v3 deep-raise bursts
        # 2) Top high-glare / hijack Priority-3 Train-322 match
        smoke_p1 = queues["p1"][0]
        for item in queues["p1"]:
            b = load_v3_bout_bundle(item["match_id"], item["record"], src_idx[item["match_id"]])
            t0, t1 = detect_v3_dead_time_bounds(b)
            _, sm = build_v3_adaptive_schedule(t0, t1, b)
            if sm["n_v3_dr_bursts"] >= 2 and b["duration_sec"] >= 90.0:
                smoke_p1 = item
                break

        smoke_p3 = next((x for x in queues["p3"] if x["is_glare"] or x["is_hij"]), queues["p3"][0])
        smoke_pair = [smoke_p1, smoke_p3]
        SMOKE_DIR.mkdir(parents=True, exist_ok=True)
        smoke_summary = []
        for item in smoke_pair:
            mid = str(item["match_id"])
            assert mid in split_ctx["train_set"], f"Smoke test must be Train-322 ONLY: {mid}"
            res = run_one_v3_match(
                item["record"],
                src_idx[mid],
                split_ctx,
                raw_client,
                neon_tier,
                guard,
                model=model,
                save_sample_jpg=SMOKE_DIR / f"{mid}_composite.jpg",
                save_glare_compare_jpg=SMOKE_DIR / f"{mid}_glare_cmp.jpg",
            )
            g = item["record"]
            ga, gb = int(g["final_points_a"]), int(g["final_points_b"])
            eb = err_best(res["points_a"], res["points_b"], ga, gb)
            smoke_summary.append(
                {
                    "match_id": mid,
                    "priority": item["priority"],
                    "train322_gt": [ga, gb],
                    "v3_pred": [res["points_a"], res["points_b"]],
                    "err_best": eb,
                    "n_events": len(res["events"]),
                    "schedule_meta": res["schedule_meta"],
                    "video_meta": res["video_meta"],
                    "service_tier": res["service_tier"],
                    "pricing_table_cost_usd": res["pricing_table_cost_usd"],
                    "composite_jpg": str(SMOKE_DIR / f"{mid}_composite.jpg"),
                    "glare_cmp_jpg": str(SMOKE_DIR / f"{mid}_glare_cmp.jpg")
                    if (SMOKE_DIR / f"{mid}_glare_cmp.jpg").is_file()
                    else None,
                }
            )
        print(json.dumps({"smoke_train322_only": smoke_summary, "budget": guard.snapshot()}, indent=2))
        return 0

    def _run_batch(items: list[dict[str, Any]], label: str, batch_cap_usd: float) -> dict[str, int]:
        todo = [it for it in items if not (CACHE_DIR / f"{it['match_id']}.json").is_file()]
        logger.info(
            "[%s] total=%d already_cached=%d todo=%d cap=$%.2f spent=$%.4f",
            label,
            len(items),
            len(items) - len(todo),
            len(todo),
            batch_cap_usd,
            guard.spent_pricing_table_usd,
        )
        if not todo:
            return {"completed": 0, "failed": 0, "skipped_budget": 0}

        # Temporarily tighten guard ceiling to batch_cap_usd
        old_cap = guard.max_budget_usd
        guard.max_budget_usd = min(old_cap, float(batch_cap_usd), HARD_MAX_BUDGET_USD)

        stop_ev = threading.Event()
        serial_lock = threading.Lock()
        log_lock = threading.Lock()
        tls = threading.local()
        stats = {"completed": 0, "failed": 0, "skipped_budget": 0}

        def _thread_client() -> Any:
            c = getattr(tls, "client", None)
            if c is None:
                c = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=600000))
                tls.client = c
            return c

        def _worker(it: dict[str, Any]) -> None:
            mid = str(it["match_id"])
            rec = it["record"]
            split_tag = "train_322" if mid in split_ctx["train_set"] else "dev_val_87"
            if stop_ev.is_set():
                with log_lock:
                    stats["skipped_budget"] += 1
                return
            rem = guard.max_budget_usd - guard.spent_pricing_table_usd
            ctx_mgr = serial_lock if rem <= 0.65 else contextlib.nullcontext()
            with ctx_mgr:
                if stop_ev.is_set():
                    with log_lock:
                        stats["skipped_budget"] += 1
                    return
                try:
                    res = run_one_v3_match(
                        rec,
                        src_idx[mid],
                        split_ctx,
                        _thread_client(),
                        neon_tier,
                        guard,
                        model=model,
                    )
                    vm = res.get("video_meta") or {}
                    sm = res.get("schedule_meta") or {}
                    with log_lock:
                        stats["completed"] += 1
                        # NO PEEKING: NEVER log predictions, GT, or errors during execution!
                        logger.info(
                            "[%s %d/%d %s %s] %s frames=%d(b=%d) far_fg=%d fb=%.0f%% gl=%d $%.4f tot=$%.4f",
                            label,
                            stats["completed"],
                            len(todo),
                            split_tag,
                            res.get("service_tier"),
                            mid,
                            int(vm.get("n_frames", 0)),
                            int(sm.get("n_burst_frames", 0)),
                            int(vm.get("n_far_corner_fg_frames", 0)),
                            float(vm.get("fallback_frame_pct", 0.0)),
                            int(vm.get("n_glare_recovered_frames", 0)),
                            float(res.get("pricing_table_cost_usd", 0.0)),
                            guard.spent_pricing_table_usd,
                        )
                except BudgetExceededError as exc:
                    with log_lock:
                        stats["skipped_budget"] += 1
                    logger.info("[%s] budget cap reached before %s: %s", label, mid, exc)
                    stop_ev.set()
                except Exception as exc:  # noqa: BLE001
                    with log_lock:
                        stats["failed"] += 1
                    logger.warning("[%s] failed on %s: %s", label, mid, exc)

        try:
            with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
                futs = [pool.submit(_worker, it) for it in todo]
                for fut in as_completed(futs):
                    fut.result()
        finally:
            guard.max_budget_usd = old_cap

        return stats

    if args.run_p1_p2 or args.run_all:
        s1 = _run_batch(queues["p1"], "P1_train86", float(args.max_budget_usd))
        logger.info("Finished P1_train86: %s | budget=%s", s1, guard.snapshot())
        s2 = _run_batch(queues["p2"], "P2_dev87", float(args.max_budget_usd))
        logger.info("Finished P2_dev87: %s | budget=%s", s2, guard.snapshot())

    if args.run_p3 or args.run_all:
        s3 = _run_batch(queues["p3"], "P3_trainAB", float(args.p3_budget_usd))
        logger.info("Finished P3_trainAB: %s | budget=%s", s3, guard.snapshot())

    res = evaluate_and_save_results(split_ctx)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
