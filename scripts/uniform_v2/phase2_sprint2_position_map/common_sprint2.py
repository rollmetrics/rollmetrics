#!/usr/bin/env python3
"""Shared constants, strict 3-way split guards, GCS helper, and budget guard for Phase 2 Sprint 2.

Hard Invariants:
  - Strict 3-way split from split_manifest_v2.json:
      Train-322 (322 matches, 39 streams)
      Dev-Val-87 (87 matches, 11 unseen streams)
      Heldout-103 (103 matches, 6 streams) -> 100% LOCKED AND BLOCKED
  - Masked GCS MP4s only ("masked" in uri and "raw.mp4" not in uri).
  - Thread-safe UnifiedCycleBudgetGuard enforcing <= $10.00 USD hard cumulative cap.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
SPRINT2_DIR = UNIFORM_DIR / "phase2_sprint2_position_map"
FX4_LOCAL_DIR = REPO_ROOT / "data/runtime/feature_cache/fx4_fast_cv_train322_dev87"
SPLIT_MANIFEST_PATH = UNIFORM_DIR / "split_manifest_v2.json"
GOLD_PIN_JSONL = REPO_ROOT / "knowledge_base/evals/pins/Dec10_Data_Pin/matches_gold.jsonl"
SPEND_LEDGER_PATH = SPRINT2_DIR / "spend_ledger.json"
CACHE_409_DIR = SPRINT2_DIR / "cache_409"
TIMELINES_409_DIR = SPRINT2_DIR / "timelines_409"
SMOKE_DIR = SPRINT2_DIR / "smoke_5"
ARTIFACT_DIR = Path(
    "artifacts_dir"
)

if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

HARD_MAX_BUDGET_USD = 10.00
SMOKE_MAX_BUDGET_USD = 0.40
STAGE2_MAX_BUDGET_USD = 8.50

PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-decision-2": (0.10, 0.00),
    "gemini-4-neon": (1.50, 10.00),
}

# Canonical 11 BJJ positions aligned 1:1 with backend/rollmetrics/rules/transitions.py
CANONICAL_POSITIONS: tuple[str, ...] = (
    "standing",
    "closed_guard",
    "open_guard",
    "half_guard",
    "side_control",
    "knee_on_belly",
    "mount",
    "back_control",
    "turtle",
    "submission_attempt",
    "scramble_or_reset",
)

POSITION_TO_IDX: dict[str, int] = {p: i for i, p in enumerate(CANONICAL_POSITIONS)}

GUARD_POSITIONS: frozenset[str] = frozenset({"closed_guard", "open_guard", "half_guard"})
TOP_PIN_POSITIONS: frozenset[str] = frozenset(
    {"side_control", "knee_on_belly", "mount", "back_control"}
)

DOMINANT_SIDES: tuple[str, ...] = (
    "darker_gi_or_left",
    "lighter_gi_or_right",
    "neutral_equal",
)

DOMINANT_TO_IDX: dict[str, int] = {d: i for i, d in enumerate(DOMINANT_SIDES)}

# 5 diverse Train-322 smoke matches (3 streams, Gi + NoGi, blowout + back/sub + sweeps + 0-0)
SMOKE_TRAIN322_MATCH_IDS: tuple[str, ...] = (
    "fac_ibjjf_hud_1TXZKaNWtHE_05088",  # Gi blowout: 15-2 (+3, +2, +2, +3, +3, +4)
    "fac_cbjj_hud_KferX2roQCo_21408",  # Gi back/mount + submission: 0-9 (+2, +3, +4, sub)
    "fac_ibjjf_hud_1TXZKaNWtHE_02952",  # Gi sweep/takedown + mount: 8-2 (+2, +2, +2, +4)
    "fac_cbjj_hud_XYDpt34co0U_03454",  # Gi 0-0 tactical guard battle (advantages)
    "fac_cbjj_hud_KferX2roQCo_00548",  # NoGi scoring + submission: 0-9 (+2, +3, +4, sub)
)

_LEDGER_LOCK = threading.Lock()


class BudgetExceededError(RuntimeError):
    """Raised when cumulative Gemini API spend would exceed the configured cap."""


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_gemini_api_key(repo_root: Path = REPO_ROOT) -> str:
    """Loads GEMINI_API_KEY from environment or repo .env without logging it."""
    for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ROLLMETRICS_GEMINI_API_KEY"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    for env_path in (repo_root / ".env", repo_root / "backend" / ".env"):
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ROLLMETRICS_GEMINI_API_KEY"):
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    raise RuntimeError("GEMINI_API_KEY not found in environment or .env")


def assert_masked_uri(uri: str) -> None:
    if not uri or "masked" not in uri or "raw.mp4" in uri:
        raise AssertionError(f"NON-MASKED VIDEO BLOCKED: {uri}")


def load_strict_split() -> dict[str, Any]:
    sp = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    train_ids = list(sp["train_match_ids"])
    dev_ids = list(sp["dev_val_match_ids"])
    heldout_ids = set(sp["heldout_locked_match_ids"])
    quarantined_ids = set(sp.get("quarantined_corrupt_ids") or [])
    train_set = set(train_ids)
    dev_set = set(dev_ids)

    assert len(train_ids) == 322 and len(train_set) == 322
    assert len(dev_ids) == 87 and len(dev_set) == 87
    assert len(heldout_ids) == 103
    assert not (train_set & dev_set), "Train/Dev overlap"
    assert not (train_set & heldout_ids), "Train/Heldout overlap"
    assert not (dev_set & heldout_ids), "Dev/Heldout overlap"
    assert not ((train_set | dev_set) & quarantined_ids), "Quarantined match in active split"

    return {
        "train_ids": train_ids,
        "dev_ids": dev_ids,
        "train_set": train_set,
        "dev_set": dev_set,
        "allowed_ids": sorted(train_set | dev_set),
        "allowed_set": train_set | dev_set,
        "heldout_set": heldout_ids,
        "quarantined_set": quarantined_ids,
        "dev_streams": set(sp.get("dev_val_streams") or []),
    }


def load_allowed_gold_records(split_info: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Loads Train-322 and Dev-Val-87 gold records while strictly excluding Heldout-103 and quarantined."""
    sp = split_info or load_strict_split()
    allowed = sp["allowed_set"]
    heldout = sp["heldout_set"]
    quarantined = sp["quarantined_set"]

    records: dict[str, dict[str, Any]] = {}
    for line in GOLD_PIN_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        mid = str(row["match_id"])
        if mid in heldout or mid in quarantined:
            continue
        if mid not in allowed:
            continue
        assert_masked_uri(str(row.get("gcs_masked_uri") or ""))
        records[mid] = row

    assert len(records) == 409, f"Expected 409 active records, found {len(records)}"
    assert not (set(records.keys()) & heldout), "Heldout-103 leak in gold records"
    assert not (set(records.keys()) & quarantined), "Quarantined leak in gold records"
    return records


def load_spend_ledger() -> dict[str, Any]:
    if not SPEND_LEDGER_PATH.is_file():
        return {"total_pricing_table_usd": 0.0, "total_calls": 0, "by_tag": {}, "calls": []}
    return json.loads(SPEND_LEDGER_PATH.read_text(encoding="utf-8"))


class UnifiedCycleBudgetGuard:
    """Thread-safe budget guard enforcing <= $10.00 USD cumulative Sprint 2 API spend."""

    def __init__(self, max_budget_usd: float = HARD_MAX_BUDGET_USD) -> None:
        if float(max_budget_usd) > HARD_MAX_BUDGET_USD + 1e-9:
            raise ValueError(
                f"Budget cap ${max_budget_usd:.2f} exceeds hard cap ${HARD_MAX_BUDGET_USD:.2f}"
            )
        self.max_budget_usd = max(0.0, float(max_budget_usd))
        self._lock = threading.Lock()
        led = load_spend_ledger()
        calls = list(led.get("calls") or [])
        self.spent_usd = round(
            sum(float(c.get("pricing_table_cost_usd", 0.0) or 0.0) for c in calls), 6
        )
        self.in_flight_reserved_usd = 0.0
        self.call_count = len(calls)

    @staticmethod
    def rates_for(model: str) -> tuple[float, float]:
        if model not in PRICING_USD_PER_1M:
            raise ValueError(f"Unknown model pricing: {model}")
        return PRICING_USD_PER_1M[model]

    def reserve(self, amount_usd: float) -> float:
        amt = max(0.0, float(amount_usd))
        with self._lock:
            projected = self.spent_usd + self.in_flight_reserved_usd + amt
            if projected > self.max_budget_usd + 1e-9:
                raise BudgetExceededError(
                    f"Sprint 2 budget cap reached: spent=${self.spent_usd:.4f} "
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

    def record_call(
        self,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int,
        tag: str,
        split_v2: str,
        reserved_usd: float = 0.0,
        status: str = "completed",
    ) -> float:
        in_rate, out_rate = self.rates_for(model)
        b_in = max(0, int(input_tokens))
        b_out = max(0, int(output_tokens))
        cost_usd = round((b_in / 1_000_000.0) * in_rate + (b_out / 1_000_000.0) * out_rate, 7)

        with self._lock:
            self.in_flight_reserved_usd = max(
                0.0, round(self.in_flight_reserved_usd - float(reserved_usd), 6)
            )
            self.spent_usd = round(self.spent_usd + cost_usd, 6)
            self.call_count += 1

        # NEVER store Dev-Val match IDs in the ledger (only aggregate split_v2 label).
        entry = {
            "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tag": tag,
            "split_v2": split_v2,
            "model": model,
            "status": status,
            "input_tokens": b_in,
            "output_tokens": b_out,
            "pricing_table_cost_usd": cost_usd,
        }
        with _LEDGER_LOCK:
            SPRINT2_DIR.mkdir(parents=True, exist_ok=True)
            led = load_spend_ledger()
            calls = list(led.get("calls") or [])
            calls.append(entry)
            tot = round(
                sum(float(c.get("pricing_table_cost_usd", 0.0) or 0.0) for c in calls), 6
            )
            by_tag: dict[str, float] = {}
            for c in calls:
                tg = str(c.get("tag") or "other")
                by_tag[tg] = round(
                    by_tag.get(tg, 0.0) + float(c.get("pricing_table_cost_usd", 0.0) or 0.0), 6
                )
            atomic_write_json(
                SPEND_LEDGER_PATH,
                {
                    "total_pricing_table_usd": tot,
                    "total_calls": len(calls),
                    "by_tag": by_tag,
                    "calls": calls,
                },
            )
        return cost_usd


class GCSHelper:
    """Thread-safe GCS HTTPS helper using cached gcloud access tokens."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tok = ""
        self._ts = 0.0
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=15.0, read=180.0, write=60.0, pool=60.0),
            limits=httpx.Limits(max_connections=24, max_keepalive_connections=16),
        )

    def token(self, *, force: bool = False) -> str:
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
    def https_url(uri: str) -> str:
        assert_masked_uri(uri)
        assert uri.startswith("gs://"), f"Expected gs:// URI, got {uri}"
        bkt, _, obj = uri[5:].partition("/")
        return (
            f"https://storage.googleapis.com/storage/v1/b/{bkt}/o/"
            f"{urllib.parse.quote(obj, safe='')}?alt=media"
        )

    def download_to_file(self, uri: str, dest: Path) -> int:
        assert_masked_uri(uri)
        url = self.https_url(uri)
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                tok = self.token(force=(attempt > 0))
                nbytes = 0
                with self._client.stream(
                    "GET", url, headers={"Authorization": f"Bearer {tok}"}
                ) as resp:
                    if resp.status_code == 401 and attempt < 3:
                        continue
                    resp.raise_for_status()
                    with dest.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1 << 20):
                            fh.write(chunk)
                            nbytes += len(chunk)
                return nbytes
            except (httpx.HTTPError, OSError) as exc:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"GCS stream download failed for {uri}: {last_exc}")

    def close(self) -> None:
        self._client.close()
