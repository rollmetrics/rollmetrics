#!/usr/bin/env python3
"""Canonical compiler for the Dec10_Data_Pin supervised HUD + OCR HD dataset pin.

Compiles all three legacy supervised pools (`train_v1`, `calibration_v24`, `heldout_v22`) into
a clean two-split (`train_cal` ~80% / `heldout` ~20%) stream-level stratified dataset pin under
`knowledge_base/evals/pins/Dec10_Data_Pin/`:
  - Full audit tables (all supervised rows, gold + excluded with explicit `exclude_reason`):
      `matches.parquet`, `matches.csv`, `matches.jsonl`
  - Gold-only convenience tables (`included_in_gold_pin == True` rows only, including clean HD
    single-camera OCR-verified adult/master and kids matches, tagged by `age_group`):
      `matches_gold.parquet`, `matches_gold.csv`, `matches_gold.jsonl`
  - Linked human hand-burst labels sibling tables:
      `hand_burst_labels.parquet`, `hand_burst_labels.csv`, `hand_burst_labels.jsonl`
  - `SUMMARY.md`: Tufte-style reconciliation, Adult/Master vs Kids gold breakdown, hard-case slice
    telemetry, and 80/20 distribution overlap and balance check across HUD family, scoring-point
    buckets, resolution tier, finish type, and age group.
  - `manifest.json`: schema version, creation timestamp, git commit, split counts, balance metrics,
    invariants, enrichment sources, and SHA256 hashes of every artifact.

Zero-leakage guarantee: every stream (`video_id`) assigned to `split == "heldout"` comes strictly
from `legacy_split == "heldout_v22"` (streams never seen during training, prompt design, or
threshold tuning).

Scope: supervised HUD + OCR matches only. Unlabeled matside bouts remain separate and are
referenced only as an external note in `SUMMARY.md`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KB_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
DEFAULT_FEATURE_CACHE_DIR = REPO_ROOT / "data" / "runtime" / "feature_cache"
DEFAULT_SMOOTHCOMP_URL_MAP = (
    REPO_ROOT / "data" / "runtime" / "smoothcomp_exports" / "dec10_smoothcomp_url_map.json"
)
DEFAULT_SMOOTHCOMP_VALIDATED_CSVS: tuple[Path, ...] = (
    REPO_ROOT / "data" / "runtime" / "smoothcomp_exports" / "dec10_smoothcomp_validated_all312.csv",
    REPO_ROOT / "data" / "runtime" / "smoothcomp_exports" / "dec10_smoothcomp_validated.csv",
)
DEFAULT_STATE_ENRICHMENT = DEFAULT_KB_DIR / "cv_decision1_states.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "knowledge_base" / "evals" / "pins" / "Dec10_Data_Pin"
DEFAULT_GCS_FEATURE_PREFIX = "gs://rollmetrics-ibjjf-vault/feature_cache"

PIN_VERSION = "Dec10_Data_Pin"
SCHEMA_VERSION = "2.2"
FEATURE_PIPELINE_NAME = "a518b42_scaleaug_6fps"
STATE_CHANGES_PLACEHOLDER = "not_labeled_v1"
VALID_STATE_STATUSES: frozenset[str] = frozenset({STATE_CHANGES_PLACEHOLDER, "cv_decision1_v1"})

SPLIT_ORDER: tuple[str, ...] = ("train_cal", "heldout")
LEGACY_SPLIT_ORDER: tuple[str, ...] = ("train_v1", "calibration_v24", "heldout_v22")
TARGET_HELDOUT_SHARE = 0.20
HELDOUT_SHARE_MIN = 0.18
HELDOUT_SHARE_MAX = 0.22

POINT_BUCKETS: tuple[str, ...] = ("0", "2-4", "5-9", "10-14", "15+")
FINISH_BUCKETS: tuple[str, ...] = ("submission", "points_decision")
HD_TIERS: tuple[str, ...] = ("1080p", "720p")
AGE_GROUPS_BALANCE: tuple[str, ...] = ("adult_master", "kids")
STANDARD_CLOCK_DURATIONS: tuple[int, ...] = (180, 240, 300, 360, 420, 480, 600)

PIN_COLUMNS: tuple[str, ...] = (
    # Identity and split
    "pin_version",
    "match_id",
    "split",
    "legacy_split",
    "included_in_gold_pin",
    "exclude_reason",
    # Source, video, reconstitution, and bit integrity
    "tournament_name",
    "venue_city_country",
    "event_id",
    "video_id",
    "video_url",
    "youtube_start_url",
    "stream_publish_date",
    "hud_template",
    "hud_family",
    "resolution_height",
    "resolution_tier",
    "fps",
    "frame_count",
    "masked_video_sha256",
    "single_fixed_camera",
    "camera_angle_bucket",
    "duration_sec",
    "start_sec",
    "end_sec",
    "age_group",
    "belt",
    "uniform",
    # Athlete visual identity (hydrated via --state-enrichment-path)
    "athlete_a_gi_color",
    "athlete_b_gi_color",
    "starting_side_lr",
    # Signals, hygiene, timing telemetry, and human hand-burst linkage
    "has_hud",
    "has_ocr",
    "ocr_audit_status",
    "ocr_audit_bucket",
    "ocr_verified_clean",
    "ocr_flags",
    "has_ref",
    "ref_visible_pct",
    "ref_switches",
    "match_clock_duration_sec",
    "time_of_finish_sec",
    "mean_ref_to_hud_lag_sec",
    "n_human_hand_labels",
    "human_annotators",
    # Hard-case slice tags
    "is_blowout_15plus",
    "has_operator_batch_dump",
    "is_ref_offscreen_heavy",
    "decided_by_adv_pen_tiebreak",
    # Features and GCS assets
    "features_calculated",
    "feature_pipeline",
    "feature_cache_uri",
    "gcs_masked_uri",
    "gcs_raw_uri",
    "gcs_hud_card_uri",
    "mask_version",
    "leakage_check_passed",
    # External URL / Smoothcomp confirmation
    "confirmed_online_source",
    "confirmed_online_winner",
    "confirmed_smoothcomp_score",
    "online_official_winner_side",
    "online_official_method",
    "online_method_agrees",
    "online_bracket_url",
    "online_validation_notes",
    "official_score_text",
    "reference_urls",
    # Final scoreboard ground truth
    "final_points_a",
    "final_points_b",
    "final_adv_a",
    "final_adv_b",
    "final_pen_a",
    "final_pen_b",
    "winner_side",
    "end_method",
    # Match moments (scoring / adv / pen changes)
    "n_scoring_moments_total",
    "n_point_changes",
    "n_adv_changes",
    "n_pen_changes",
    "n_refined_events",
    "scoring_moments",
    # Positional state changes (honest placeholder or cv_decision1_v1 enrichment)
    "state_changes_status",
    "n_state_changes",
    "state_changes",
)

JSON_ENCODED_COLUMNS: frozenset[str] = frozenset(
    {"ocr_flags", "human_annotators", "reference_urls", "scoring_moments", "state_changes"}
)

HAND_LABEL_COLUMNS: tuple[str, ...] = (
    "pin_version",
    "sample_id",
    "burst_id",
    "match_id",
    "split",
    "legacy_split",
    "in_pin_matches",
    "in_gold_pin",
    "venue",
    "arm",
    "win_type",
    "hud_value",
    "rel_t_mean",
    "t0",
    "t1",
    "n_frames",
    "label",
    "hand",
    "decision",
    "comment",
    "annotators",
    "label_source",
    "labeled_at",
    "frames",
)

HAND_LABEL_JSON_COLUMNS: frozenset[str] = frozenset({"annotators", "frames"})

# Exact deterministic geography table covering all 46 corpus events (100% coverage).
EVENT_VENUE_CITY_COUNTRY: dict[str, str] = {
    "atlanta fall io 2026": "Atlanta, USA",
    "balneário camboriú io 2026": "Balneario Camboriu, Brazil",
    "balneario camboriu io 2026": "Balneario Camboriu, Brazil",
    "brasília io 2026": "Brasilia, Brazil",
    "brasilia io 2026": "Brasilia, Brazil",
    "charlotte fall io 2026": "Charlotte, USA",
    "chicago summer io 2026": "Chicago, USA",
    "european kids no-gi 2026": "Europe",
    "lisbon international open 2026": "Lisbon, Portugal",
    "lutando series - vaughan toronto 2026": "Vaughan, Canada",
    "madre de deus io 2026": "Madre de Deus, Brazil",
    "master international europe 2026": "Europe",
    "montreal io 2026": "Montreal, Canada",
    "nashville fall io 2026": "Nashville, USA",
    "new york summer io 2026": "New York, USA",
    "orange county fall io 2026": "Orange County, USA",
    "pbjjf atlanta fall international open 2025": "Atlanta, USA",
    "pbjjf bilbao spring international open": "Bilbao, Spain",
    "pbjjf baltimore winter international open 2026": "Baltimore, USA",
    "pbjjf centro brasileiro jiu-jitsu championship 2025": "Central Brazil, Brazil",
    "pbjjf european jiu-jitsu championship 2025": "Europe",
    "pbjjf grand slam brasília international championship 2026": "Brasilia, Brazil",
    "pbjjf grand slam brasilia international championship 2026": "Brasilia, Brazil",
    "pbjjf orlando fall international open 2025": "Orlando, USA",
    "pbjjf portugal national jiu-jitsu championship 2026": "Portugal",
    "pbjjf pittsburgh fall international open 2025": "Pittsburgh, USA",
    "pbjjf sul americano jiu-jitsu championship 2025": "South America, Brazil",
    "pbjjf uberlandia winter international open": "Uberlandia, Brazil",
    "pbjjf virginia fall international open 2025": "Virginia, USA",
    "pan pacific 2026": "Melbourne, Australia",
    "recife spring io 2026": "Recife, Brazil",
    "rio fall 2026": "Rio de Janeiro, Brazil",
    "submission arts united- sau vaughan": "Vaughan, Canada",
    "submission arts united: canadian eastern championships ottawa 2025": "Ottawa, Canada",
    "submission arts united: canadian eastern championships ottawa 2026": "Ottawa, Canada",
    "submission arts united: championnats d'ete de montreal 2025": "Montreal, Canada",
    "submission arts united: championnats provinciaux du quebec, 4 octobre 2025": "Quebec City, Canada",
    "submission arts united: montreal, championnats d'hiver 2026": "Montreal, Canada",
    "submission arts united: montreal, championnats d'été 2026": "Montreal, Canada",
    "submission arts united: ottawa spring championships 2025": "Ottawa, Canada",
    "submission arts united: ottawa, spring jiu jitsu championship 2026": "Ottawa, Canada",
    "seoul international open 2026": "Seoul, South Korea",
    "submission arts atlantic halifax winter open 2026": "Halifax, Canada",
    "submission arts atlantic: halifax july 5 2025": "Halifax, Canada",
    "submission arts atlantic: maritimes championships halifax: october 11, 2025": "Halifax, Canada",
    "são paulo bjj pro / international kids 2026": "Sao Paulo, Brazil",
    "sao paulo bjj pro / international kids 2026": "Sao Paulo, Brazil",
    "são paulo io 2026": "Sao Paulo, Brazil",
    "sao paulo io 2026": "Sao Paulo, Brazil",
    "toronto io 2026": "Toronto, Canada",
    "virginia io 2026": "Virginia, USA",
}

VENUE_FALLBACK_PATTERNS: tuple[tuple[str, str], ...] = (
    ("atlanta", "Atlanta, USA"),
    ("baltimore", "Baltimore, USA"),
    ("bilbao", "Bilbao, Spain"),
    ("brasília", "Brasilia, Brazil"),
    ("brasilia", "Brasilia, Brazil"),
    ("balneário", "Balneario Camboriu, Brazil"),
    ("camboriu", "Balneario Camboriu, Brazil"),
    ("charlotte", "Charlotte, USA"),
    ("chicago", "Chicago, USA"),
    ("halifax", "Halifax, Canada"),
    ("lisbon", "Lisbon, Portugal"),
    ("madre de deus", "Madre de Deus, Brazil"),
    ("montreal", "Montreal, Canada"),
    ("nashville", "Nashville, USA"),
    ("new york", "New York, USA"),
    ("orange county", "Orange County, USA"),
    ("orlando", "Orlando, USA"),
    ("ottawa", "Ottawa, Canada"),
    ("pan pacific", "Melbourne, Australia"),
    ("pittsburgh", "Pittsburgh, USA"),
    ("quebec", "Quebec City, Canada"),
    ("recife", "Recife, Brazil"),
    ("rio", "Rio de Janeiro, Brazil"),
    ("são paulo", "Sao Paulo, Brazil"),
    ("sao paulo", "Sao Paulo, Brazil"),
    ("seoul", "Seoul, South Korea"),
    ("toronto", "Toronto, Canada"),
    ("uberlandia", "Uberlandia, Brazil"),
    ("vaughan", "Vaughan, Canada"),
    ("virginia", "Virginia, USA"),
    ("portugal", "Portugal"),
    ("europe", "Europe"),
)

# Kids detection patterns (belt colors checked only on belt/division paths, never city names).
KIDS_BELT_TOKENS = re.compile(
    r"\b(gray|grey|yellow|orange|green|cinza|amarela|amarelo|amaerla|laranja|verde|grise|jaune|verte)\b",
    re.IGNORECASE,
)
KIDS_DIVISION_RE = re.compile(
    r"\b(kids?|enfants?|infantil|pr[eé][\s-]*mirim|mirim|infanto[\s-]*juvenil|infanto|"
    r"pee[\s-]*wee|mighty[\s-]*mite|tykes?|youth|children|child|crianca|"
    r"teens?(?:\s*[123])?|junior(?:\s*(?:[123]|i{1,3}|boys|girls))?|\bados?)\b",
    re.IGNORECASE,
)
KIDS_PATH_BELT_RE = re.compile(
    r"/\s*(gray|grey|yellow|orange|green|cinza|amarela|amarelo|amaerla|laranja|verde|grise|jaune|verte)\b",
    re.IGNORECASE,
)
JUVENILE_RE = re.compile(r"\bjuvenil(?:e)?\b", re.IGNORECASE)
INFANTO_JUVENIL_RE = re.compile(r"\binfanto[\s-]*juvenil\b", re.IGNORECASE)
ADULT_MASTER_RE = re.compile(
    r"\b(adult|adulto|adulte|master|masters|juvenil|juvenile|homme|femme|bjj\s*pro|"
    r"roxa|marrom|preta|azul|bleue|violette|noire)\b",
    re.IGNORECASE,
)
ADULT_BELTS: frozenset[str] = frozenset({"blue", "purple", "brown", "black"})

MONTH_NAME_MAP: dict[str, int] = {
    "january": 1,
    "janvier": 1,
    "february": 2,
    "fevrier": 2,
    "février": 2,
    "march": 3,
    "mars": 3,
    "april": 4,
    "avril": 4,
    "may": 5,
    "mai": 5,
    "june": 6,
    "juin": 6,
    "july": 7,
    "juillet": 7,
    "august": 8,
    "aout": 8,
    "août": 8,
    "september": 9,
    "septembre": 9,
    "october": 10,
    "octobre": 10,
    "november": 11,
    "novembre": 11,
    "december": 12,
    "decembre": 12,
    "décembre": 12,
}
DATE_DMY_RE = re.compile(
    r"\b(\d{1,2})\s+(" + "|".join(MONTH_NAME_MAP) + r")\s+(\d{4})\b",
    re.IGNORECASE,
)
DATE_MDY_RE = re.compile(
    r"\b(" + "|".join(MONTH_NAME_MAP) + r")\s+(\d{1,2}),?\s+(\d{4})\b",
    re.IGNORECASE,
)
DATE_ISO_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
CLOCK_MMSS_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


class PinValidationError(ValueError):
    """Raised when a strict Dec10_Data_Pin invariant is violated."""


def _env() -> dict[str, str]:
    env = dict(os.environ)
    extra = [
        "/opt/homebrew/bin",
        "/opt/homebrew/share/google-cloud-sdk/bin",
        str(Path.home() / "google-cloud-sdk" / "bin"),
        "/usr/local/bin",
    ]
    env["PATH"] = ":".join(extra) + ":" + env.get("PATH", "")
    return env


def _display_path(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _git_short_sha() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else "unknown"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.is_file():
            return p
    return None


def _coalesce(*values: Any) -> Any:
    for v in values:
        if v is not None:
            return v
    return None


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    return int(val)


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    return float(val)


def _opt_bool(val: Any) -> bool | None:
    if val is None:
        return None
    return bool(val)


def _load_audit_index(audit_path: Path | None) -> dict[str, dict[str, Any]]:
    if audit_path is None or not audit_path.is_file():
        return {}
    raw = json.loads(audit_path.read_text(encoding="utf-8"))
    bouts = raw.get("bouts") if isinstance(raw, dict) else raw
    if isinstance(bouts, dict):
        return {str(k): v for k, v in bouts.items() if isinstance(v, dict)}
    if isinstance(bouts, list):
        return {str(b["match_id"]): b for b in bouts if isinstance(b, dict) and b.get("match_id")}
    return {}


def _load_event_labels_index(path: Path | None) -> dict[str, list[dict[str, Any]]]:
    if path is None or not path.is_file():
        return {}
    by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in load_jsonl(path):
        mid = row.get("match_id")
        if mid:
            by_mid[str(mid)].append(row)
    return dict(by_mid)


def _load_reference_urls_index(path: Path | None) -> dict[str, list[str]]:
    if path is None or not path.is_file():
        return {}
    out: dict[str, list[str]] = {}
    for row in load_jsonl(path):
        mid = row.get("match_id")
        if not mid:
            continue
        urls: list[str] = []
        for item in row.get("reference_urls") or []:
            if isinstance(item, str) and item.strip():
                urls.append(item.strip())
            elif isinstance(item, dict) and item.get("url"):
                urls.append(str(item["url"]).strip())
        if urls:
            out[str(mid)] = urls
    return out


def _load_hud_family_map(kb_dir: Path) -> dict[str, str]:
    tmpl_path = kb_dir / "factory_staging" / "hud_templates.json"
    if not tmpl_path.is_file():
        return {}
    raw = json.loads(tmpl_path.read_text(encoding="utf-8"))
    return {
        str(k): str(v.get("hud_family") or k)
        for k, v in (raw.get("templates") or {}).items()
        if isinstance(v, dict)
    }


def _load_segmented_bouts_index(kb_dir: Path) -> dict[str, dict[str, Any]]:
    seg_path = kb_dir / "factory_staging" / "segmented_labeled_bouts.jsonl"
    if not seg_path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(seg_path):
        mid = row.get("match_id")
        if mid:
            out[str(mid)] = {
                "division": row.get("division"),
                "age_division": row.get("age_division"),
                "belt": row.get("belt"),
            }
    return out


def _load_stream_manifest_index(kb_dir: Path) -> dict[str, dict[str, Any]]:
    sm_path = kb_dir / "train_v1" / "stream_manifest_train_v1.jsonl"
    if not sm_path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(sm_path):
        vid = row.get("video_id")
        if vid:
            out[str(vid)] = row
    return out


def _load_state_enrichment_index(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(path):
        mid = row.get("match_id")
        if mid:
            out[str(mid)] = row
    return out


def _load_smoothcomp_url_map(
    path: Path | None,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Loads Smoothcomp results_url + matchlist_url lookups keyed by video_id and event_name."""
    if path is None or not path.is_file():
        return {}, {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    by_vid: dict[str, list[str]] = {}
    by_event: dict[str, list[str]] = {}

    def _urls_from(entry: Any) -> list[str]:
        if not isinstance(entry, dict):
            return []
        urls: list[str] = []
        for key in ("results_url", "matchlist_url"):
            val = entry.get(key)
            if isinstance(val, str) and val.strip():
                urls.append(val.strip())
        return urls

    for vid, entry in (raw.get("by_video_id") or {}).items():
        urls = _urls_from(entry)
        if urls:
            by_vid[str(vid)] = urls
    for ev_name, entry in (raw.get("events") or {}).items():
        urls = _urls_from(entry)
        if urls:
            by_event[str(ev_name).strip().lower()] = urls
    return by_vid, by_event


def _load_smoothcomp_validated_csv(path: Path | None) -> dict[str, dict[str, Any]]:
    """Loads match-level Smoothcomp validation records keyed by match_id."""
    if path is None or not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            mid = str(row.get("match_id") or "").strip()
            if mid:
                out[mid] = dict(row)
    return out


def resolve_venue_city_country(event_name: str) -> str | None:
    """Deterministically resolves tournament/event name to 'City, Country' (or region)."""
    cleaned = str(event_name or "").strip().lower()
    if not cleaned:
        return None
    if cleaned in EVENT_VENUE_CITY_COUNTRY:
        return EVENT_VENUE_CITY_COUNTRY[cleaned]
    for token, loc in VENUE_FALLBACK_PATTERNS:
        if token in cleaned:
            return loc
    return None


def extract_stream_publish_date(
    raw: dict[str, Any],
    stream_meta: dict[str, Any] | None = None,
) -> str | None:
    """Extracts ISO YYYY-MM-DD publish/event date when explicitly present."""
    sm = stream_meta or {}
    for cand in (
        raw.get("stream_publish_date"),
        raw.get("upload_date"),
        sm.get("stream_publish_date"),
        sm.get("upload_date"),
        sm.get("publish_date"),
    ):
        if isinstance(cand, str) and cand.strip():
            s = cand.strip()
            if len(s) == 8 and s.isdigit():
                return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
            m_iso = DATE_ISO_RE.search(s)
            if m_iso:
                return m_iso.group(1)

    ev = str(raw.get("event_name") or raw.get("tournament_name") or "")
    m_dmy = DATE_DMY_RE.search(ev)
    if m_dmy:
        day, mon_s, yr = int(m_dmy.group(1)), m_dmy.group(2).lower(), int(m_dmy.group(3))
        mon = MONTH_NAME_MAP.get(mon_s)
        if mon and 1 <= day <= 31:
            return f"{yr:04d}-{mon:02d}-{day:02d}"
    m_mdy = DATE_MDY_RE.search(ev)
    if m_mdy:
        mon_s, day, yr = m_mdy.group(1).lower(), int(m_mdy.group(2)), int(m_mdy.group(3))
        mon = MONTH_NAME_MAP.get(mon_s)
        if mon and 1 <= day <= 31:
            return f"{yr:04d}-{mon:02d}-{day:02d}"
    return None


def _extract_raise_burst_peaks(z: Any) -> list[float]:
    """Extracts sorted referee raise burst peak timestamps (seconds) from a features.npz archive."""
    if "t" not in z or "r_frame" not in z:
        return []
    t_arr = np.asarray(z["t"], dtype=np.float64)
    r_frame = np.asarray(z["r_frame"], dtype=np.int64)
    if t_arr.size == 0 or r_frame.size == 0:
        return []
    valid_mask = (r_frame >= 0) & (r_frame < t_arr.shape[0])
    if not bool(valid_mask.any()):
        return []
    r_times = t_arr[r_frame[valid_mask]]

    scores: np.ndarray
    if "r_ps" in z:
        r_ps = np.asarray(z["r_ps"], dtype=np.float32)
        if r_ps.ndim == 2 and r_ps.shape[0] == r_frame.shape[0] and r_ps.shape[1] >= 2:
            # Probability of non-background scoring/signal class (columns 1..end).
            scores = np.sum(r_ps[valid_mask, 1:], axis=1)
        else:
            scores = np.ones(r_times.shape[0], dtype=np.float32)
    else:
        scores = np.ones(r_times.shape[0], dtype=np.float32)

    order = np.argsort(r_times)
    r_times = r_times[order]
    scores = scores[order]

    # Group consecutive raise frames (gap <= 1.0s) into bursts and take peak timestamp per burst.
    peaks: list[float] = []
    start = 0
    n = int(r_times.shape[0])
    for i in range(1, n + 1):
        if i == n or float(r_times[i] - r_times[i - 1]) > 1.0:
            seg_t = r_times[start:i]
            seg_s = scores[start:i]
            best_idx = int(np.argmax(seg_s))
            peaks.append(round(float(seg_t[best_idx]), 3))
            start = i
    return peaks


def scan_feature_cache_dir(
    cache_dir: Path,
    gcs_cache_prefix: str,
) -> dict[str, dict[str, Any]]:
    """Extracts per-match ref visibility, switches, fps, frame_count, and raise peaks from npz."""
    if not cache_dir.is_dir():
        return {}
    stats: dict[str, dict[str, Any]] = {}
    for npz_path in sorted(cache_dir.rglob("features.npz")):
        rel = npz_path.relative_to(cache_dir)
        mid = npz_path.parent.name
        try:
            with np.load(npz_path, allow_pickle=True) as z:
                rt = np.asarray(z["ref_tid"], dtype=np.int32)
                n_frames = int(rt.shape[0])
                vis = rt >= 0
                vis_frames = int(vis.sum())
                ref_visible_pct = round(100.0 * vis_frames / n_frames, 2) if n_frames > 0 else 0.0
                v_rt = rt[vis]
                ref_switches = int(np.sum(v_rt[1:] != v_rt[:-1])) if v_rt.shape[0] > 1 else 0

                native_fps: float | None = None
                meta_frames: int | None = None
                if "meta_json" in z:
                    try:
                        meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
                        if meta.get("native_fps") is not None:
                            native_fps = round(float(meta["native_fps"]), 3)
                        elif meta.get("fps") is not None:
                            native_fps = round(float(meta["fps"]), 3)
                        if meta.get("n_frames") is not None:
                            meta_frames = int(meta["n_frames"])
                    except Exception as meta_exc:  # noqa: BLE001
                        print(f"  [WARN] failed reading meta_json in {npz_path}: {meta_exc}", file=sys.stderr)

                raise_peaks = _extract_raise_burst_peaks(z)

            stats[mid] = {
                "features_calculated": True,
                "feature_pipeline": FEATURE_PIPELINE_NAME,
                "feature_cache_uri": f"{gcs_cache_prefix.rstrip('/')}/{rel.as_posix()}",
                "has_ref": bool(vis_frames > 0),
                "ref_visible_pct": ref_visible_pct,
                "ref_switches": ref_switches,
                "fps": native_fps,
                "frame_count": meta_frames if meta_frames is not None else n_frames,
                "raise_peaks": raise_peaks,
            }
        except Exception as exc:  # noqa: BLE001
            print(f"  [WARN] failed reading feature npz {npz_path}: {exc}", file=sys.stderr)
    return stats


def attach_ref_to_hud_lags(
    moments: list[dict[str, Any]],
    raise_peaks: list[float] | None,
) -> float | None:
    """Matches each moment's `t_sec` against nearest prior ref raise peak in `[t-15s, t+2s]`."""
    if not raise_peaks:
        for m in moments:
            m["ref_to_hud_lag_sec"] = None
        return None

    lags: list[float] = []
    for m in moments:
        hud_t = float(m["t_sec"])
        prior = [p for p in raise_peaks if (hud_t - 15.0) <= p <= hud_t]
        if prior:
            peak = max(prior)
            lag = round(hud_t - peak, 3)
            m["ref_to_hud_lag_sec"] = lag
            lags.append(lag)
            continue
        after = [p for p in raise_peaks if hud_t < p <= (hud_t + 2.0)]
        if after:
            peak = min(after)
            lag = round(hud_t - peak, 3)
            m["ref_to_hud_lag_sec"] = lag
            lags.append(lag)
            continue
        m["ref_to_hud_lag_sec"] = None

    return round(sum(lags) / len(lags), 3) if lags else None


def estimate_match_clock_duration_sec(
    raw: dict[str, Any],
    *,
    age_group: str,
    is_juvenile: bool,
    segmented_rec: dict[str, Any] | None = None,
) -> float | None:
    """Estimates regulation match clock duration from timeline clocks or IBJJF division standard."""
    gt = raw.get("ground_truth") or {}
    start_sec = float(raw.get("start_sec") or 0.0)
    estimates: list[float] = []
    for ev in gt.get("timeline_events") or []:
        if not isinstance(ev, dict):
            continue
        clk = str(ev.get("match_clock_str") or "").strip()
        m = CLOCK_MMSS_RE.match(clk)
        if not m:
            continue
        rem_sec = int(m.group(1)) * 60 + int(m.group(2))
        if ev.get("match_elapsed_sec") is not None:
            elapsed = float(ev["match_elapsed_sec"])
        elif ev.get("video_sec") is not None:
            elapsed = max(0.0, float(ev["video_sec"]) - start_sec)
        else:
            continue
        tot = rem_sec + elapsed
        if 120.0 <= tot <= 720.0:
            estimates.append(tot)

    if estimates:
        med = float(np.median(estimates))
        nearest = min(STANDARD_CLOCK_DURATIONS, key=lambda d: abs(d - med))
        if abs(nearest - med) <= 30.0:
            return float(nearest)
        return round(med, 1)

    # Fallback to IBJJF standard regulation clock by age_group / division / belt.
    if age_group == "kids":
        return 240.0
    seg = segmented_rec or {}
    div_text = (
        f"{raw.get('age_division') or ''} {raw.get('division') or ''} "
        f"{seg.get('age_division') or ''} {seg.get('division') or ''}"
    ).lower()
    if "master" in div_text or is_juvenile:
        return 300.0
    belt = str(_coalesce(raw.get("belt"), seg.get("belt")) or "").strip().lower()
    belt_clocks = {
        "black": 600.0,
        "brown": 480.0,
        "purple": 420.0,
        "blue": 360.0,
        "white": 300.0,
    }
    return belt_clocks.get(belt, 300.0)


def resolution_tier_for(height: int | None) -> str:
    if height is None:
        return "pending_hd"
    if height >= 1000:
        return "1080p"
    if height >= 720:
        return "720p"
    return "480p_dropped"


def classify_age_group(
    raw: dict[str, Any],
    audit_rec: dict[str, Any] | None = None,
    segmented_rec: dict[str, Any] | None = None,
) -> tuple[str, bool]:
    """Classifies age group (`adult_master`, `kids`, `unknown`) and returns `(age_group, is_juvenile)`.

    IBJJF/CBJJ/Smoothcomp Kids signals include kids belts (gray/grey/yellow/orange/green/cinza/
    amarela/laranja/verde/grise/jaune/verte), kids divisions (`kids`, `enfants`, `infantil`,
    `mirim`, `infanto juvenil`, `pee wee`, `mighty mite`, `tykes`, `teen`, `junior`, `ado`), and
    dedicated kids events. Juvenile (16-17) is kept in `adult_master` and counted separately via
    `is_juvenile`.
    """
    audit = audit_rec or {}
    seg = segmented_rec or {}
    age_div = str(_coalesce(raw.get("age_division"), seg.get("age_division")) or "").strip()
    division = str(_coalesce(raw.get("division"), seg.get("division")) or "").strip()
    belt = str(_coalesce(raw.get("belt"), seg.get("belt")) or "").strip()
    event_name = str(raw.get("event_name") or raw.get("tournament_name") or "").strip()
    url_note = str(_coalesce(raw.get("url_verification_note"), audit.get("url_verification_note")) or "").strip()
    web_cv = raw.get("web_crossval") if isinstance(raw.get("web_crossval"), dict) else {}
    web_summary = str(web_cv.get("source_summary") or "").strip()

    div_blob = f"{age_div} {division}"
    note_blob = f"{url_note} {web_summary}"

    # Check juvenile (explicitly excluding IBJJF "Infanto Juvenil", which is a kids division).
    cleaned_for_juv = INFANTO_JUVENIL_RE.sub("", f"{div_blob} {note_blob}")
    is_juvenile = bool(JUVENILE_RE.search(cleaned_for_juv))

    # 1. Explicit kids belt in belt/division fields (never checked against city/event names).
    if KIDS_BELT_TOKENS.search(belt) or KIDS_BELT_TOKENS.search(div_blob):
        return "kids", False

    # 2. Explicit kids division token in age_division / division.
    if KIDS_DIVISION_RE.search(div_blob):
        return "kids", False

    # 3. Explicit kids division or kids belt path in official URL verification notes or web_crossval.
    if KIDS_DIVISION_RE.search(note_blob) or KIDS_PATH_BELT_RE.search(note_blob):
        return "kids", False

    # 4. Event-level kids title check (handles split events like "BJJ Pro / International Kids"
    #    where individual bouts verified as Adult BJJ Pro stay adult_master).
    if KIDS_DIVISION_RE.search(event_name):
        is_split_event = "/" in event_name or "bjj pro" in event_name.lower()
        adult_confirmed = bool(
            ADULT_MASTER_RE.search(note_blob)
            or ADULT_MASTER_RE.search(div_blob)
            or belt.lower() in ADULT_BELTS
        )
        if not (is_split_event and adult_confirmed):
            return "kids", False

    # 5. Positive adult / master / juvenile confirmation.
    if (
        belt.lower() in ADULT_BELTS
        or ADULT_MASTER_RE.search(div_blob)
        or ADULT_MASTER_RE.search(note_blob)
        or "master" in event_name.lower()
    ):
        return "adult_master", is_juvenile

    return "unknown", is_juvenile


def normalize_ocr_flags(raw_flags: Any) -> list[str]:
    if raw_flags is None:
        return []
    if isinstance(raw_flags, dict):
        return sorted(str(k) for k, v in raw_flags.items() if bool(v))
    if isinstance(raw_flags, (list, tuple, set)):
        return sorted({str(x) for x in raw_flags if x})
    return [str(raw_flags)]


def _normalize_ref_urls(raw_urls: Any, fallback_urls: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    sources = list(raw_urls or []) if isinstance(raw_urls, list) else []
    for item in [*sources, *fallback_urls]:
        url = item.get("url") if isinstance(item, dict) else item
        if isinstance(url, str):
            u = url.strip()
            if u and u not in seen:
                seen.add(u)
                out.append(u)
    return out


def extract_scoring_moments(
    row: dict[str, Any],
    refined_events: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], int, int, int, int]:
    """Builds canonical atomic scoring moments and counts (points, advantage, penalty, refined)."""
    moments: list[dict[str, Any]] = []
    if refined_events:
        ordered = sorted(
            refined_events,
            key=lambda e: (
                float(e["hud_t"]) if e.get("hud_t") is not None else float(e.get("hud_t_coarse") or 0.0),
                str(e.get("kind") or ""),
                str(e.get("side") or ""),
            ),
        )
        for ev in ordered:
            kind = str(ev.get("kind") or "").strip().lower()
            if kind not in {"points", "advantage", "penalty"}:
                continue
            t_coarse = float(ev.get("hud_t_coarse") or 0.0)
            t_val = float(ev["hud_t"]) if ev.get("hud_t") is not None else t_coarse
            moments.append(
                {
                    "t_sec": round(t_val, 3),
                    "t_coarse_sec": round(t_coarse, 3),
                    "side": str(ev.get("side") or ""),
                    "kind": kind,
                    "value": int(ev.get("value") or 0),
                    "refined": bool(ev.get("refined") is True),
                    "merged": bool(ev.get("merged") is True),
                    "split_from": ev.get("split_from"),
                    "ocr_support": ev.get("ocr_support"),
                    "ref_to_hud_lag_sec": None,
                }
            )
    else:
        gt = row.get("ground_truth") or {}
        start_sec = float(row.get("start_sec") or 0.0)
        for ev in gt.get("timeline_events") or []:
            if not isinstance(ev, dict):
                continue
            if ev.get("match_elapsed_sec") is not None:
                t_val = float(ev["match_elapsed_sec"])
            elif ev.get("video_sec") is not None:
                t_val = max(0.0, float(ev["video_sec"]) - start_sec)
            else:
                t_val = 0.0
            side = str(ev.get("side") or ev.get("athlete") or "")
            clock_str = ev.get("match_clock_str")
            pts_raw = ev.get("point_delta") if ev.get("point_delta") is not None else ev.get("pts_delta")
            pts_delta = int(pts_raw or 0)
            adv_delta = int(ev.get("adv_delta") or 0)
            pen_delta = int(ev.get("pen_delta") or 0)
            for kind, delta in (("points", pts_delta), ("advantage", adv_delta), ("penalty", pen_delta)):
                if delta != 0:
                    moments.append(
                        {
                            "t_sec": round(t_val, 3),
                            "t_coarse_sec": round(t_val, 3),
                            "side": side,
                            "kind": kind,
                            "value": delta,
                            "refined": False,
                            "clock_str": clock_str,
                            "ref_to_hud_lag_sec": None,
                        }
                    )
        moments.sort(key=lambda m: (m["t_sec"], m["kind"], m["side"]))

    n_pts = sum(1 for m in moments if m["kind"] == "points")
    n_adv = sum(1 for m in moments if m["kind"] == "advantage")
    n_pen = sum(1 for m in moments if m["kind"] == "penalty")
    n_ref = sum(1 for m in moments if m.get("refined") is True)
    return moments, n_pts, n_adv, n_pen, n_ref


def compute_gold_gate(
    *,
    resolution_height: int | None,
    single_fixed_camera: bool | None,
    ocr_verified_clean: bool | None,
    ocr_audit_bucket: str | None,
    has_hud: bool,
    has_ocr: bool,
    explicit_exclude_reason: str | None,
) -> tuple[bool, str | None]:
    """Determines `included_in_gold_pin` and explicit `exclude_reason`.

    Clean HD single-camera OCR-verified Kids matches are included in gold (tagged via `age_group`).
    """
    reasons: list[str] = []

    if resolution_height is None:
        reasons.append("pending_hd")
    elif resolution_height < 720:
        reasons.append(explicit_exclude_reason or "sub_720p_native")

    if not has_hud:
        reasons.append("missing_hud")
    if not has_ocr:
        reasons.append("missing_ocr")

    if single_fixed_camera is False:
        reasons.append("multi_cam")
    elif single_fixed_camera is None:
        reasons.append("pending_camera_audit")

    if ocr_verified_clean is False:
        if ocr_audit_bucket and ocr_audit_bucket != "CLEAN_ocr_verified":
            reasons.append(f"ocr_defect:{ocr_audit_bucket}")
        else:
            reasons.append("ocr_defect")
    elif ocr_verified_clean is None:
        reasons.append("pending_ocr_audit")

    if not reasons:
        return True, None
    deduped = list(dict.fromkeys(reasons))
    return False, ";".join(deduped)


def compile_match_row(
    raw: dict[str, Any],
    *,
    legacy_split: str,
    split: str = "train_cal",
    audit_rec: dict[str, Any] | None,
    segmented_rec: dict[str, Any] | None = None,
    stream_meta: dict[str, Any] | None = None,
    state_enrichment: dict[str, Any] | None = None,
    refined_events: list[dict[str, Any]] | None,
    feat_rec: dict[str, Any] | None,
    hud_family_map: dict[str, str],
    ref_urls_fallback: list[str],
    smoothcomp_urls: list[str] | None = None,
    smoothcomp_val_rec: dict[str, Any] | None = None,
    n_human_hand_labels: int = 0,
    human_annotators: list[str] | None = None,
) -> dict[str, Any]:
    """Compiles one supervised source record into the canonical Dec10_Data_Pin row."""
    audit = audit_rec or {}
    st_enr = state_enrichment or {}
    sm = stream_meta or {}
    gt = raw.get("ground_truth") or {}
    mid = str(raw["match_id"])
    vid = str(raw["video_id"])
    tournament_name = str(raw.get("event_name") or raw.get("tournament_name") or "")
    hud_template = str(raw.get("hud_template") or "")
    hud_family = str(raw.get("hud_family") or hud_family_map.get(hud_template) or hud_template)

    if raw.get("hd_backfill_pending") is True and raw.get("hd_height") is None:
        res_h = None
    else:
        res_h = _opt_int(_coalesce(raw.get("hd_height"), audit.get("hd_height")))
    res_tier = resolution_tier_for(res_h)

    single_cam = _opt_bool(_coalesce(raw.get("single_fixed_camera"), audit.get("single_fixed_camera")))
    if single_cam is None:
        mc = _opt_bool(_coalesce(raw.get("multi_cam"), audit.get("multi_cam")))
        if mc is not None:
            single_cam = not mc

    age_group, is_juvenile = classify_age_group(raw, audit, segmented_rec)

    has_hud = bool(hud_template) and str(raw.get("footage_type") or "") != "matside_unlabeled"
    has_ocr = bool(gt) and (gt.get("points_a") is not None and gt.get("points_b") is not None)

    ocr_clean = _opt_bool(_coalesce(raw.get("ocr_verified_clean"), audit.get("ocr_verified_clean")))
    ocr_bucket = _coalesce(raw.get("ocr_audit_bucket"), audit.get("ocr_audit_bucket"))
    if ocr_clean is True:
        ocr_status = "verified_clean"
    elif ocr_clean is False:
        ocr_status = "defect"
    else:
        ocr_status = "pending"
    ocr_flags = normalize_ocr_flags(_coalesce(raw.get("ocr_flags"), audit.get("ocr_flags")))

    included_gold, exclude_reason = compute_gold_gate(
        resolution_height=res_h,
        single_fixed_camera=single_cam,
        ocr_verified_clean=ocr_clean,
        ocr_audit_bucket=str(ocr_bucket) if ocr_bucket is not None else None,
        has_hud=has_hud,
        has_ocr=has_ocr,
        explicit_exclude_reason=raw.get("exclude_reason"),
    )

    feat = feat_rec or {}
    features_calculated = bool(feat.get("features_calculated", False))
    feature_pipeline = str(feat["feature_pipeline"]) if features_calculated else None
    feature_cache_uri = str(feat["feature_cache_uri"]) if features_calculated else None
    has_ref = bool(feat.get("has_ref", False))
    ref_visible_pct = float(feat["ref_visible_pct"]) if feat.get("ref_visible_pct") is not None else None
    ref_switches = int(feat["ref_switches"]) if feat.get("ref_switches") is not None else None

    fps = _opt_float(_coalesce(feat.get("fps"), raw.get("clip_fps"), sm.get("native_fps")))
    if fps is not None:
        fps = round(fps, 3)
    frame_count = _opt_int(feat.get("frame_count"))
    masked_video_sha256 = _coalesce(st_enr.get("masked_video_sha256"), raw.get("masked_video_sha256"))
    stream_publish_date = extract_stream_publish_date(raw, sm)

    winner_side = gt.get("winner")
    end_method = _coalesce(gt.get("method"), raw.get("end_reason"))

    url_source = _coalesce(raw.get("url_verification_source"), audit.get("url_verification_source"))
    url_winner_agrees = _opt_bool(_coalesce(raw.get("url_winner_agrees"), audit.get("url_winner_agrees")))
    url_score_agrees = _opt_bool(_coalesce(raw.get("url_score_agrees"), audit.get("url_score_agrees")))
    official_score_text = _coalesce(raw.get("official_score_text"), audit.get("official_score_text"))
    web_cv = raw.get("web_crossval") if isinstance(raw.get("web_crossval"), dict) else None
    sc_val = smoothcomp_val_rec or {}
    sc_val_status = str(sc_val.get("sc_status") or "").strip().lower()

    final_pts_a = _opt_int(_coalesce(raw.get("in_clip_verified_points_a"), gt.get("points_a")))
    final_pts_b = _opt_int(_coalesce(raw.get("in_clip_verified_points_b"), gt.get("points_b")))
    final_adv_a = _opt_int(gt.get("adv_a"))
    final_adv_b = _opt_int(gt.get("adv_b"))
    final_pen_a = _opt_int(gt.get("pen_a"))
    final_pen_b = _opt_int(gt.get("pen_b"))

    confirmed_online_source: str | None = str(url_source) if url_source else None
    if confirmed_online_source is None and web_cv and web_cv.get("found_official_result") is True:
        confirmed_online_source = "web_crossval"

    online_official_winner_side: str | None = None
    online_official_method: str | None = None
    online_method_agrees: bool | None = None
    online_bracket_url: str | None = None
    online_validation_notes: str | None = None

    if url_winner_agrees is True:
        confirmed_online_winner = True
        if winner_side in ("A", "B"):
            online_official_winner_side = str(winner_side)
    elif url_winner_agrees is False:
        confirmed_online_winner = False
    elif web_cv and web_cv.get("found_official_result") is True:
        cv_w = web_cv.get("official_winner_side")
        online_official_winner_side = str(cv_w) if cv_w else None
        online_official_method = str(web_cv.get("official_method") or "") or None
        confirmed_online_winner = bool(
            cv_w and (winner_side in (None, "", "unknown") or str(cv_w) == str(winner_side))
        )
    else:
        confirmed_online_winner = False

    confirmed_smoothcomp_score = bool(
        url_score_agrees is True
        or (
            official_score_text
            and confirmed_online_source
            and "smoothcomp" in confirmed_online_source.lower()
            and url_score_agrees is not False
        )
    )

    extra_sc_urls: list[str] = []
    if sc_val_status == "verified":
        confirmed_online_source = "smoothcomp_matchlist_verified"
        sc_w = str(sc_val.get("sc_winner") or "").strip()
        sc_m = str(sc_val.get("sc_method") or "").strip().lower()
        sc_u = str(sc_val.get("sc_match_url") or "").strip()
        sc_n = str(sc_val.get("sc_notes") or "").strip()
        online_official_winner_side = sc_w or None
        online_official_method = sc_m or None
        online_bracket_url = sc_u or None
        online_validation_notes = sc_n or None
        if sc_u:
            extra_sc_urls.append(sc_u)
        if sc_w in ("A", "B"):
            confirmed_online_winner = bool(
                winner_side in (None, "", "unknown", "draw") or str(winner_side) == sc_w
            )
        if sc_m and end_method:
            em = str(end_method).strip().lower()
            em_norm = "points" if em in ("advantages", "penalties") else em
            online_method_agrees = sc_m == em or sc_m == em_norm
        sc_pa = _opt_int(str(sc_val.get("sc_points_a") or "").strip() or None)
        sc_pb = _opt_int(str(sc_val.get("sc_points_b") or "").strip() or None)
        if sc_pa is not None and sc_pb is not None:
            official_score_text = f"{sc_pa}-{sc_pb}"
            confirmed_smoothcomp_score = bool(
                final_pts_a is not None
                and final_pts_b is not None
                and sc_pa == final_pts_a
                and sc_pb == final_pts_b
            )
    elif sc_val_status:
        online_validation_notes = f"sc_status={sc_val_status}"

    ref_urls = _normalize_ref_urls(
        _coalesce(raw.get("ground_truth_reference_urls"), audit.get("ground_truth_reference_urls")),
        [*extra_sc_urls, *(smoothcomp_urls or []), *ref_urls_fallback],
    )

    moments, n_pts, n_adv, n_pen, n_ref = extract_scoring_moments(raw, refined_events)
    mean_lag_sec = attach_ref_to_hud_lags(moments, feat.get("raise_peaks"))

    start_sec = float(raw.get("start_sec") or 0.0)
    end_sec = float(raw.get("end_sec") or 0.0)
    duration_sec = float(raw.get("duration_sec") or max(0.0, end_sec - start_sec))
    youtube_start_url = f"https://www.youtube.com/watch?v={vid}&t={max(0, round(start_sec))}s"
    match_clock_dur = estimate_match_clock_duration_sec(
        raw, age_group=age_group, is_juvenile=is_juvenile, segmented_rec=segmented_rec
    )
    time_of_finish_sec = round(duration_sec, 3) if duration_sec > 0 else None

    # Hard-case slice tags.
    total_pts = (final_pts_a or 0) + (final_pts_b or 0)
    is_blowout_15plus = bool(total_pts >= 15)
    has_operator_batch_dump = bool(ocr_bucket == "B_operator_batch_dump")
    is_ref_offscreen_heavy = bool(ref_visible_pct < 85.0) if ref_visible_pct is not None else None
    is_sub = "sub" in str(end_method or "").strip().lower()
    decided_by_adv_pen_tiebreak = bool(
        not is_sub
        and final_pts_a is not None
        and final_pts_b is not None
        and final_pts_a == final_pts_b
        and (
            (final_adv_a is not None and final_adv_b is not None and final_adv_a != final_adv_b)
            or (final_pen_a is not None and final_pen_b is not None and final_pen_a != final_pen_b)
        )
    )

    # State enrichment hydration (honest placeholder when not enriched).
    if st_enr and st_enr.get("state_changes") is not None:
        state_changes_list = list(st_enr["state_changes"])
        state_changes_status = str(st_enr.get("state_changes_status") or "cv_decision1_v1")
        n_state_changes: int | None = (
            int(st_enr["n_state_changes"])
            if st_enr.get("n_state_changes") is not None
            else len(state_changes_list)
        )
        state_changes: list[dict[str, Any]] | None = state_changes_list
    else:
        state_changes_status = STATE_CHANGES_PLACEHOLDER
        n_state_changes = None
        state_changes = None

    return {
        "pin_version": PIN_VERSION,
        "match_id": mid,
        "split": split,
        "legacy_split": legacy_split,
        "included_in_gold_pin": included_gold,
        "exclude_reason": exclude_reason,
        "tournament_name": tournament_name,
        "venue_city_country": resolve_venue_city_country(tournament_name),
        "event_id": str(raw.get("event_id") or vid),
        "video_id": vid,
        "video_url": str(raw.get("video_url") or f"https://www.youtube.com/watch?v={vid}"),
        "youtube_start_url": youtube_start_url,
        "stream_publish_date": stream_publish_date,
        "hud_template": hud_template,
        "hud_family": hud_family,
        "resolution_height": res_h,
        "resolution_tier": res_tier,
        "fps": fps,
        "frame_count": frame_count,
        "masked_video_sha256": str(masked_video_sha256) if masked_video_sha256 else None,
        "single_fixed_camera": single_cam,
        "camera_angle_bucket": (
            str(st_enr["camera_angle_bucket"]) if st_enr.get("camera_angle_bucket") else None
        ),
        "duration_sec": round(duration_sec, 3),
        "start_sec": round(start_sec, 3),
        "end_sec": round(end_sec, 3),
        "age_group": age_group,
        "belt": raw.get("belt"),
        "uniform": raw.get("uniform"),
        "athlete_a_gi_color": (
            str(st_enr["athlete_a_gi_color"]) if st_enr.get("athlete_a_gi_color") else None
        ),
        "athlete_b_gi_color": (
            str(st_enr["athlete_b_gi_color"]) if st_enr.get("athlete_b_gi_color") else None
        ),
        "starting_side_lr": (
            str(st_enr["starting_side_lr"]) if st_enr.get("starting_side_lr") else None
        ),
        "has_hud": has_hud,
        "has_ocr": has_ocr,
        "ocr_audit_status": ocr_status,
        "ocr_audit_bucket": str(ocr_bucket) if ocr_bucket is not None else None,
        "ocr_verified_clean": ocr_clean,
        "ocr_flags": ocr_flags,
        "has_ref": has_ref,
        "ref_visible_pct": ref_visible_pct,
        "ref_switches": ref_switches,
        "match_clock_duration_sec": match_clock_dur,
        "time_of_finish_sec": time_of_finish_sec,
        "mean_ref_to_hud_lag_sec": mean_lag_sec,
        "n_human_hand_labels": int(n_human_hand_labels),
        "human_annotators": sorted(set(human_annotators or [])),
        "is_blowout_15plus": is_blowout_15plus,
        "has_operator_batch_dump": has_operator_batch_dump,
        "is_ref_offscreen_heavy": is_ref_offscreen_heavy,
        "decided_by_adv_pen_tiebreak": decided_by_adv_pen_tiebreak,
        "features_calculated": features_calculated,
        "feature_pipeline": feature_pipeline,
        "feature_cache_uri": feature_cache_uri,
        "gcs_masked_uri": raw.get("gcs_masked_uri"),
        "gcs_raw_uri": raw.get("gcs_raw_uri"),
        "gcs_hud_card_uri": raw.get("gcs_hud_card_uri"),
        "mask_version": raw.get("mask_version"),
        "leakage_check_passed": _opt_bool(raw.get("leakage_check_passed")),
        "confirmed_online_source": confirmed_online_source,
        "confirmed_online_winner": confirmed_online_winner,
        "confirmed_smoothcomp_score": confirmed_smoothcomp_score,
        "online_official_winner_side": online_official_winner_side,
        "online_official_method": online_official_method,
        "online_method_agrees": online_method_agrees,
        "online_bracket_url": online_bracket_url,
        "online_validation_notes": online_validation_notes,
        "official_score_text": str(official_score_text) if official_score_text else None,
        "reference_urls": ref_urls,
        "final_points_a": final_pts_a,
        "final_points_b": final_pts_b,
        "final_adv_a": final_adv_a,
        "final_adv_b": final_adv_b,
        "final_pen_a": final_pen_a,
        "final_pen_b": final_pen_b,
        "winner_side": str(winner_side) if winner_side is not None else None,
        "end_method": str(end_method) if end_method is not None else None,
        "n_scoring_moments_total": len(moments),
        "n_point_changes": n_pts,
        "n_adv_changes": n_adv,
        "n_pen_changes": n_pen,
        "n_refined_events": n_ref,
        "scoring_moments": moments,
        "state_changes_status": state_changes_status,
        "n_state_changes": n_state_changes,
        "state_changes": state_changes,
    }


def point_bucket_for(row: dict[str, Any]) -> str:
    total_pts = int(row.get("final_points_a") or 0) + int(row.get("final_points_b") or 0)
    if total_pts <= 0:
        return "0"
    if total_pts <= 4:
        return "2-4"
    if total_pts <= 9:
        return "5-9"
    if total_pts <= 14:
        return "10-14"
    return "15+"


def finish_bucket_for(row: dict[str, Any]) -> str:
    method = str(row.get("end_method") or "").strip().lower()
    return "submission" if "sub" in method else "points_decision"


def _dist_metrics(
    counts_a: Counter[str],
    counts_b: Counter[str],
    categories: list[str],
) -> dict[str, Any]:
    tot_a = sum(counts_a.get(k, 0) for k in categories)
    tot_b = sum(counts_b.get(k, 0) for k in categories)
    if tot_a == 0 or tot_b == 0:
        return {
            "active": False,
            "tvd": None,
            "l1": None,
            "max_abs_delta": None,
            "categories": {},
        }
    l1 = 0.0
    max_delta = 0.0
    cats: dict[str, dict[str, Any]] = {}
    for k in categories:
        pa = counts_a.get(k, 0) / tot_a
        pb = counts_b.get(k, 0) / tot_b
        delta = abs(pa - pb)
        l1 += delta
        max_delta = max(max_delta, delta)
        cats[k] = {
            "train_cal_count": int(counts_a.get(k, 0)),
            "train_cal_pct": round(100.0 * pa, 2),
            "heldout_count": int(counts_b.get(k, 0)),
            "heldout_pct": round(100.0 * pb, 2),
            "abs_delta_pct": round(100.0 * delta, 2),
        }
    return {
        "active": True,
        "tvd": round(0.5 * l1, 4),
        "l1": round(l1, 4),
        "max_abs_delta": round(max_delta, 4),
        "categories": cats,
    }


def compute_balance_report(
    train_cal_rows: list[dict[str, Any]],
    heldout_rows: list[dict[str, Any]],
    *,
    basis: str,
    selected_streams: list[str],
    within_target_band: bool,
) -> dict[str, Any]:
    """Computes distribution overlap and balance metrics across all 5 stratification dimensions."""
    all_fams = sorted({str(r["hud_family"]) for r in [*train_cal_rows, *heldout_rows] if r.get("hud_family")})
    n_tc = len(train_cal_rows)
    n_h = len(heldout_rows)
    n_tot = n_tc + n_h
    heldout_share = (n_h / n_tot) if n_tot else 0.0

    dims: dict[str, dict[str, Any]] = {
        "hud_family": _dist_metrics(
            Counter(str(r["hud_family"]) for r in train_cal_rows),
            Counter(str(r["hud_family"]) for r in heldout_rows),
            all_fams,
        ),
        "scoring_point_bucket": _dist_metrics(
            Counter(point_bucket_for(r) for r in train_cal_rows),
            Counter(point_bucket_for(r) for r in heldout_rows),
            list(POINT_BUCKETS),
        ),
        "resolution_tier": _dist_metrics(
            Counter(str(r["resolution_tier"]) for r in train_cal_rows if r["resolution_tier"] in HD_TIERS),
            Counter(str(r["resolution_tier"]) for r in heldout_rows if r["resolution_tier"] in HD_TIERS),
            list(HD_TIERS),
        ),
        "finish_type": _dist_metrics(
            Counter(finish_bucket_for(r) for r in train_cal_rows),
            Counter(finish_bucket_for(r) for r in heldout_rows),
            list(FINISH_BUCKETS),
        ),
        "age_group": _dist_metrics(
            Counter(str(r["age_group"]) for r in train_cal_rows if r["age_group"] in AGE_GROUPS_BALANCE),
            Counter(str(r["age_group"]) for r in heldout_rows if r["age_group"] in AGE_GROUPS_BALANCE),
            list(AGE_GROUPS_BALANCE),
        ),
    }

    active_l1 = [float(d["l1"]) for d in dims.values() if d["active"] and d["l1"] is not None]
    active_tvd = [float(d["tvd"]) for d in dims.values() if d["active"] and d["tvd"] is not None]
    active_max = [
        float(d["max_abs_delta"]) for d in dims.values() if d["active"] and d["max_abs_delta"] is not None
    ]

    return {
        "basis": basis,
        "target_heldout_share": TARGET_HELDOUT_SHARE,
        "target_band": [HELDOUT_SHARE_MIN, HELDOUT_SHARE_MAX],
        "within_target_band": within_target_band,
        "train_cal_count": n_tc,
        "heldout_count": n_h,
        "total_evaluated": n_tot,
        "train_cal_share_pct": round(100.0 * (1.0 - heldout_share), 2) if n_tot else 0.0,
        "heldout_share_pct": round(100.0 * heldout_share, 2) if n_tot else 0.0,
        "selected_heldout_streams": sorted(selected_streams),
        "heldout_streams_all_legacy_heldout_v22": all(
            r["legacy_split"] == "heldout_v22" for r in heldout_rows
        ),
        "sum_tvd": round(sum(active_tvd), 4),
        "max_dim_l1": round(max(active_l1), 4) if active_l1 else 0.0,
        "max_category_abs_delta_pct": round(100.0 * max(active_max), 2) if active_max else 0.0,
        "dimensions": dims,
    }


def select_stratified_heldout_streams(
    rows: list[dict[str, Any]],
    *,
    target_share: float = TARGET_HELDOUT_SHARE,
    min_share: float = HELDOUT_SHARE_MIN,
    max_share: float = HELDOUT_SHARE_MAX,
) -> tuple[set[str], dict[str, Any]]:
    """Deterministically selects an untouched `heldout_v22` stream subset for the ~20% heldout split.

    Balances 5 dimensions: HUD family, scoring-point buckets, resolution tier, finish type, and
    age_group (`adult_master` vs `kids`). Zero-leakage invariant: candidate streams come strictly
    from `legacy_split == "heldout_v22"`.
    """
    gold_heldout_v22 = [
        r for r in rows if r["legacy_split"] == "heldout_v22" and r["included_in_gold_pin"] is True
    ]
    if gold_heldout_v22:
        basis = "gold_only"
        eval_rows = [r for r in rows if r["included_in_gold_pin"] is True]
    else:
        audited_clean_heldout = [
            r
            for r in rows
            if r["legacy_split"] == "heldout_v22"
            and r["ocr_verified_clean"] is True
            and r["single_fixed_camera"] is True
        ]
        if audited_clean_heldout:
            basis = "provisional_audited_clean_pending_heldout_hd"
            eval_rows = [
                r
                for r in rows
                if r["included_in_gold_pin"] is True
                or (
                    r["legacy_split"] == "heldout_v22"
                    and r["ocr_verified_clean"] is True
                    and r["single_fixed_camera"] is True
                )
            ]
        else:
            basis = "provisional_all_pending_heldout_audit"
            eval_rows = list(rows)

    cand_by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fixed_train_cal: list[dict[str, Any]] = []
    for r in eval_rows:
        if r["legacy_split"] == "heldout_v22":
            cand_by_vid[str(r["video_id"])].append(r)
        else:
            fixed_train_cal.append(r)

    cand_vids = sorted(cand_by_vid.keys())
    if not cand_vids:
        rep = compute_balance_report(
            fixed_train_cal,
            [],
            basis=basis,
            selected_streams=[],
            within_target_band=False,
        )
        return set(), rep

    required_fams = {str(r["hud_family"]) for rs in cand_by_vid.values() for r in rs if r.get("hud_family")}
    total_eval = len(eval_rows)
    all_fams = sorted({str(r["hud_family"]) for r in eval_rows if r.get("hud_family")})

    vid_fams: dict[str, set[str]] = {}
    vid_fam_cnt: dict[str, Counter[str]] = {}
    vid_pts_cnt: dict[str, Counter[str]] = {}
    vid_res_cnt: dict[str, Counter[str]] = {}
    vid_fin_cnt: dict[str, Counter[str]] = {}
    vid_age_cnt: dict[str, Counter[str]] = {}
    vid_n: dict[str, int] = {}

    for vid in cand_vids:
        rs = cand_by_vid[vid]
        vid_n[vid] = len(rs)
        vid_fams[vid] = {str(r["hud_family"]) for r in rs if r.get("hud_family")}
        vid_fam_cnt[vid] = Counter(str(r["hud_family"]) for r in rs)
        vid_pts_cnt[vid] = Counter(point_bucket_for(r) for r in rs)
        vid_res_cnt[vid] = Counter(str(r["resolution_tier"]) for r in rs if r["resolution_tier"] in HD_TIERS)
        vid_fin_cnt[vid] = Counter(finish_bucket_for(r) for r in rs)
        vid_age_cnt[vid] = Counter(
            str(r["age_group"]) for r in rs if r["age_group"] in AGE_GROUPS_BALANCE
        )

    tot_fam_cnt = Counter(str(r["hud_family"]) for r in eval_rows)
    tot_pts_cnt = Counter(point_bucket_for(r) for r in eval_rows)
    tot_res_cnt = Counter(str(r["resolution_tier"]) for r in eval_rows if r["resolution_tier"] in HD_TIERS)
    tot_fin_cnt = Counter(finish_bucket_for(r) for r in eval_rows)
    tot_age_cnt = Counter(
        str(r["age_group"]) for r in eval_rows if r["age_group"] in AGE_GROUPS_BALANCE
    )

    def _tvd(c_h: Counter[str], c_tot: Counter[str], cats: list[str]) -> float | None:
        nh = sum(c_h.get(k, 0) for k in cats)
        nt = sum(c_tot.get(k, 0) for k in cats)
        ntc = nt - nh
        if nh == 0 or ntc == 0:
            return None
        l1 = sum(abs((c_tot.get(k, 0) - c_h.get(k, 0)) / ntc - c_h.get(k, 0) / nh) for k in cats)
        return 0.5 * l1

    best_in_band: tuple[tuple[float, float, tuple[str, ...]], set[str]] | None = None
    best_fallback: tuple[tuple[float, float, tuple[str, ...]], set[str]] | None = None

    for size in range(1, len(cand_vids) + 1):
        for combo in itertools.combinations(cand_vids, size):
            covered: set[str] = set()
            n_h = 0
            for v in combo:
                covered |= vid_fams[v]
                n_h += vid_n[v]
            if not required_fams.issubset(covered):
                continue
            if n_h <= 0 or n_h >= total_eval:
                continue

            share = n_h / total_eval
            share_err = abs(share - target_share)

            c_fam: Counter[str] = Counter()
            c_pts: Counter[str] = Counter()
            c_res: Counter[str] = Counter()
            c_fin: Counter[str] = Counter()
            c_age: Counter[str] = Counter()
            for v in combo:
                c_fam += vid_fam_cnt[v]
                c_pts += vid_pts_cnt[v]
                c_res += vid_res_cnt[v]
                c_fin += vid_fin_cnt[v]
                c_age += vid_age_cnt[v]

            tvds = [
                x
                for x in (
                    _tvd(c_fam, tot_fam_cnt, all_fams),
                    _tvd(c_pts, tot_pts_cnt, list(POINT_BUCKETS)),
                    _tvd(c_res, tot_res_cnt, list(HD_TIERS)),
                    _tvd(c_fin, tot_fin_cnt, list(FINISH_BUCKETS)),
                    _tvd(c_age, tot_age_cnt, list(AGE_GROUPS_BALANCE)),
                )
                if x is not None
            ]
            sum_tvd = sum(tvds)
            obj = sum_tvd + 2.0 * share_err
            key = (round(obj, 8), round(share_err, 8), combo)

            if min_share <= share <= max_share:
                if best_in_band is None or key < best_in_band[0]:
                    best_in_band = (key, set(combo))
            else:
                fb_key = (round(share_err, 8), round(sum_tvd, 8), combo)
                if best_fallback is None or fb_key < best_fallback[0]:
                    best_fallback = (fb_key, set(combo))

    if best_in_band is not None:
        chosen = best_in_band[1]
        within_band = True
    elif best_fallback is not None:
        chosen = best_fallback[1]
        within_band = False
    else:
        chosen = set(cand_vids)
        within_band = False

    tc_eval = [r for r in eval_rows if str(r["video_id"]) not in chosen]
    h_eval = [r for r in eval_rows if str(r["video_id"]) in chosen]
    report = compute_balance_report(
        tc_eval,
        h_eval,
        basis=basis,
        selected_streams=sorted(chosen),
        within_target_band=within_band,
    )
    return chosen, report


def load_and_link_hand_burst_labels(
    *,
    kb_dir: Path,
    cloud_labels_path: Path | None,
    match_lookup: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Loads local + optional cloud hand-burst labels and links them to Dec10_Data_Pin matches."""
    sources: list[tuple[Path, str]] = []
    local_v1 = kb_dir / "hand_burst_labels_v1.jsonl"
    if local_v1.is_file():
        sources.append((local_v1, "hand_burst_labels_v1"))

    if cloud_labels_path is not None:
        if not cloud_labels_path.is_file():
            raise FileNotFoundError(f"Requested --cloud-labels-path not found: {cloud_labels_path}")
        sources.append((cloud_labels_path, "cloud_hand_labels"))
    else:
        auto_cloud = _first_existing(
            [
                kb_dir / "hand_burst_labels_cloud_consensus.jsonl",
                kb_dir / "cloud_hand_burst_labels.jsonl",
                REPO_ROOT / "data" / "runtime" / "hand_labels" / "consensus.jsonl",
            ]
        )
        if auto_cloud is not None:
            sources.append((auto_cloud, "cloud_hand_labels"))

    linked_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    per_match_counts: Counter[str] = Counter()
    per_match_annotators: dict[str, set[str]] = defaultdict(set)

    for src_path, default_source in sources:
        for raw in load_jsonl(src_path):
            burst_id = str(raw.get("burst_id") or "")
            label_source = str(raw.get("consensus_source") or raw.get("label_source") or default_source)
            dedup_key = (burst_id, label_source)
            if burst_id and dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            mid = str(raw.get("match_id") or "")
            m_row = match_lookup.get(mid)
            in_pin = m_row is not None
            in_gold = bool(m_row["included_in_gold_pin"]) if m_row is not None else False
            split = str(m_row["split"]) if m_row is not None else "external_unlinked"
            legacy_split = str(m_row["legacy_split"]) if m_row is not None else None

            raw_ann = raw.get("annotators")
            if isinstance(raw_ann, list) and raw_ann:
                annotators = sorted({str(a) for a in raw_ann if a})
            elif raw.get("annotator"):
                annotators = [str(raw["annotator"])]
            elif default_source == "hand_burst_labels_v1":
                annotators = ["annotator1_local"]
            else:
                annotators = ["cloud_annotator"]

            frames_raw = raw.get("frames")
            frames = [str(f) for f in frames_raw] if isinstance(frames_raw, list) else []

            linked_rows.append(
                {
                    "pin_version": PIN_VERSION,
                    "sample_id": str(raw.get("sample_id") or ""),
                    "burst_id": burst_id,
                    "match_id": mid,
                    "split": split,
                    "legacy_split": legacy_split,
                    "in_pin_matches": in_pin,
                    "in_gold_pin": in_gold,
                    "venue": str(raw.get("venue") or ""),
                    "arm": str(raw.get("arm") or ""),
                    "win_type": str(raw.get("win_type") or ""),
                    "hud_value": _opt_int(raw.get("hud_value")),
                    "rel_t_mean": _opt_float(raw.get("rel_t_mean")),
                    "t0": _opt_float(raw.get("t0")),
                    "t1": _opt_float(raw.get("t1")),
                    "n_frames": _opt_int(raw.get("n_frames")),
                    "label": str(raw.get("label") or ""),
                    "hand": str(raw.get("hand") or "") if raw.get("hand") is not None else None,
                    "decision": str(raw.get("decision") or "") if raw.get("decision") is not None else None,
                    "comment": str(raw.get("comment") or "") if raw.get("comment") is not None else None,
                    "annotators": annotators,
                    "label_source": label_source,
                    "labeled_at": str(raw.get("labeled_at") or "") if raw.get("labeled_at") else None,
                    "frames": frames,
                }
            )
            if in_pin:
                per_match_counts[mid] += 1
                per_match_annotators[mid].update(annotators)

    linked_rows.sort(key=lambda r: (r["split"], r["match_id"], r["burst_id"], r["label_source"]))

    per_match_summary = {
        mid: {
            "n_human_hand_labels": per_match_counts[mid],
            "human_annotators": sorted(per_match_annotators[mid]),
        }
        for mid in per_match_counts
    }
    stats = {
        "sources": [_display_path(p) for p, _ in sources],
        "total_labels": len(linked_rows),
        "linked_to_pin_matches": sum(1 for r in linked_rows if r["in_pin_matches"]),
        "linked_to_gold_pin": sum(1 for r in linked_rows if r["in_gold_pin"]),
        "linked_by_split": dict(sorted(Counter(r["split"] for r in linked_rows).items())),
        "unique_linked_matches": len(per_match_counts),
        "annotator_counts": dict(
            sorted(Counter(a for r in linked_rows for a in r["annotators"]).items())
        ),
        "top_labels": dict(Counter(r["label"] for r in linked_rows).most_common(12)),
    }
    return linked_rows, per_match_summary, stats


def validate_pin_rows(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Enforces all strict Dec10_Data_Pin invariants. Raises PinValidationError on any violation."""
    expected_cols = set(PIN_COLUMNS)
    seen_mids: dict[str, str] = {}
    vids_by_split: dict[str, set[str]] = defaultdict(set)
    vids_by_legacy: dict[str, set[str]] = defaultdict(set)

    for idx, r in enumerate(rows):
        missing = expected_cols - set(r.keys())
        if missing:
            raise PinValidationError(f"Row {idx} ({r.get('match_id')}) missing columns: {sorted(missing)}")
        mid = str(r["match_id"])
        split = str(r["split"])
        legacy_split = str(r["legacy_split"])
        vid = str(r["video_id"])
        if split not in SPLIT_ORDER:
            raise PinValidationError(f"Invalid split '{split}' on {mid}")
        if legacy_split not in LEGACY_SPLIT_ORDER:
            raise PinValidationError(f"Invalid legacy_split '{legacy_split}' on {mid}")
        if split == "heldout" and legacy_split != "heldout_v22":
            raise PinValidationError(
                f"Zero-leakage violation on {mid}: split='heldout' requires legacy_split='heldout_v22', "
                f"got '{legacy_split}'"
            )
        if mid in seen_mids:
            raise PinValidationError(
                f"Duplicate match_id '{mid}' found across splits '{seen_mids[mid]}' and '{split}'"
            )
        seen_mids[mid] = split
        vids_by_split[split].add(vid)
        vids_by_legacy[legacy_split].add(vid)

        if r["included_in_gold_pin"] is True:
            rh = r["resolution_height"]
            if rh is None or rh < 720 or r["resolution_tier"] in {"480p_dropped", "pending_hd"}:
                raise PinValidationError(
                    f"Gold pin violation on {mid}: resolution_height={rh}, tier={r['resolution_tier']}"
                )
            if r["has_hud"] is not True:
                raise PinValidationError(f"Gold pin violation on {mid}: has_hud is not True")
            if r["has_ocr"] is not True:
                raise PinValidationError(f"Gold pin violation on {mid}: has_ocr is not True")
            if r["ocr_verified_clean"] is not True:
                raise PinValidationError(f"Gold pin violation on {mid}: ocr_verified_clean is not True")
            if r["single_fixed_camera"] is not True:
                raise PinValidationError(f"Gold pin violation on {mid}: single_fixed_camera is not True")

        expected_total = int(r["n_point_changes"]) + int(r["n_adv_changes"]) + int(r["n_pen_changes"])
        if int(r["n_scoring_moments_total"]) != expected_total:
            raise PinValidationError(
                f"Moment count mismatch on {mid}: total={r['n_scoring_moments_total']} != {expected_total}"
            )
        if len(r["scoring_moments"]) != expected_total:
            raise PinValidationError(
                f"scoring_moments len mismatch on {mid}: {len(r['scoring_moments'])} != {expected_total}"
            )
        st_status = str(r["state_changes_status"])
        if st_status not in VALID_STATE_STATUSES:
            raise PinValidationError(f"Unexpected state_changes_status on {mid}: {st_status}")
        if st_status == STATE_CHANGES_PLACEHOLDER:
            if r["n_state_changes"] is not None or r["state_changes"] is not None:
                raise PinValidationError(f"state_changes placeholders must be None on {mid}")
        else:
            if not isinstance(r["state_changes"], list) or r["n_state_changes"] != len(r["state_changes"]):
                raise PinValidationError(f"Invalid enriched state_changes on {mid}")

    split_overlap = vids_by_split["train_cal"] & vids_by_split["heldout"]
    if split_overlap:
        raise PinValidationError(
            f"video_id overlap between 'train_cal' and 'heldout': {sorted(split_overlap)}"
        )

    legacy_present = list(vids_by_legacy.keys())
    for i, s_a in enumerate(legacy_present):
        for s_b in legacy_present[i + 1 :]:
            overlap = vids_by_legacy[s_a] & vids_by_legacy[s_b]
            if overlap:
                raise PinValidationError(
                    f"video_id overlap between legacy splits '{s_a}' and '{s_b}': {sorted(overlap)}"
                )

    return {
        "match_id_overlap": 0,
        "video_id_split_overlap": 0,
        "video_id_legacy_overlap": 0,
        "heldout_non_v22_leakage_rows": 0,
        "gold_sub_720p_rows": 0,
        "gold_hygiene_violations": 0,
    }


def _row_for_flat_table(
    row: dict[str, Any],
    columns: tuple[str, ...],
    json_cols: frozenset[str],
) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for col in columns:
        val = row[col]
        if col in json_cols:
            flat[col] = None if val is None else json.dumps(val, ensure_ascii=False, separators=(",", ":"))
        else:
            flat[col] = val
    return flat


def write_jsonl_table(rows: list[dict[str, Any]], columns: tuple[str, ...], path: Path) -> None:
    lines = [json.dumps({c: r[c] for c in columns}, ensure_ascii=False) for r in rows]
    path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def write_csv_table(
    rows: list[dict[str, Any]],
    columns: tuple[str, ...],
    json_cols: frozenset[str],
    path: Path,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns))
        writer.writeheader()
        for r in rows:
            flat = _row_for_flat_table(r, columns, json_cols)
            writer.writerow({k: ("" if v is None else v) for k, v in flat.items()})


def _matches_pyarrow_schema(pa: Any) -> Any:
    return pa.schema(
        [
            ("pin_version", pa.string()),
            ("match_id", pa.string()),
            ("split", pa.string()),
            ("legacy_split", pa.string()),
            ("included_in_gold_pin", pa.bool_()),
            ("exclude_reason", pa.string()),
            ("tournament_name", pa.string()),
            ("venue_city_country", pa.string()),
            ("event_id", pa.string()),
            ("video_id", pa.string()),
            ("video_url", pa.string()),
            ("youtube_start_url", pa.string()),
            ("stream_publish_date", pa.string()),
            ("hud_template", pa.string()),
            ("hud_family", pa.string()),
            ("resolution_height", pa.int64()),
            ("resolution_tier", pa.string()),
            ("fps", pa.float64()),
            ("frame_count", pa.int64()),
            ("masked_video_sha256", pa.string()),
            ("single_fixed_camera", pa.bool_()),
            ("camera_angle_bucket", pa.string()),
            ("duration_sec", pa.float64()),
            ("start_sec", pa.float64()),
            ("end_sec", pa.float64()),
            ("age_group", pa.string()),
            ("belt", pa.string()),
            ("uniform", pa.string()),
            ("athlete_a_gi_color", pa.string()),
            ("athlete_b_gi_color", pa.string()),
            ("starting_side_lr", pa.string()),
            ("has_hud", pa.bool_()),
            ("has_ocr", pa.bool_()),
            ("ocr_audit_status", pa.string()),
            ("ocr_audit_bucket", pa.string()),
            ("ocr_verified_clean", pa.bool_()),
            ("ocr_flags", pa.string()),
            ("has_ref", pa.bool_()),
            ("ref_visible_pct", pa.float64()),
            ("ref_switches", pa.int64()),
            ("match_clock_duration_sec", pa.float64()),
            ("time_of_finish_sec", pa.float64()),
            ("mean_ref_to_hud_lag_sec", pa.float64()),
            ("n_human_hand_labels", pa.int64()),
            ("human_annotators", pa.string()),
            ("is_blowout_15plus", pa.bool_()),
            ("has_operator_batch_dump", pa.bool_()),
            ("is_ref_offscreen_heavy", pa.bool_()),
            ("decided_by_adv_pen_tiebreak", pa.bool_()),
            ("features_calculated", pa.bool_()),
            ("feature_pipeline", pa.string()),
            ("feature_cache_uri", pa.string()),
            ("gcs_masked_uri", pa.string()),
            ("gcs_raw_uri", pa.string()),
            ("gcs_hud_card_uri", pa.string()),
            ("mask_version", pa.string()),
            ("leakage_check_passed", pa.bool_()),
            ("confirmed_online_source", pa.string()),
            ("confirmed_online_winner", pa.bool_()),
            ("confirmed_smoothcomp_score", pa.bool_()),
            ("online_official_winner_side", pa.string()),
            ("online_official_method", pa.string()),
            ("online_method_agrees", pa.bool_()),
            ("online_bracket_url", pa.string()),
            ("online_validation_notes", pa.string()),
            ("official_score_text", pa.string()),
            ("reference_urls", pa.string()),
            ("final_points_a", pa.int64()),
            ("final_points_b", pa.int64()),
            ("final_adv_a", pa.int64()),
            ("final_adv_b", pa.int64()),
            ("final_pen_a", pa.int64()),
            ("final_pen_b", pa.int64()),
            ("winner_side", pa.string()),
            ("end_method", pa.string()),
            ("n_scoring_moments_total", pa.int64()),
            ("n_point_changes", pa.int64()),
            ("n_adv_changes", pa.int64()),
            ("n_pen_changes", pa.int64()),
            ("n_refined_events", pa.int64()),
            ("scoring_moments", pa.string()),
            ("state_changes_status", pa.string()),
            ("n_state_changes", pa.int64()),
            ("state_changes", pa.string()),
        ]
    )


def _hand_labels_pyarrow_schema(pa: Any) -> Any:
    return pa.schema(
        [
            ("pin_version", pa.string()),
            ("sample_id", pa.string()),
            ("burst_id", pa.string()),
            ("match_id", pa.string()),
            ("split", pa.string()),
            ("legacy_split", pa.string()),
            ("in_pin_matches", pa.bool_()),
            ("in_gold_pin", pa.bool_()),
            ("venue", pa.string()),
            ("arm", pa.string()),
            ("win_type", pa.string()),
            ("hud_value", pa.int64()),
            ("rel_t_mean", pa.float64()),
            ("t0", pa.float64()),
            ("t1", pa.float64()),
            ("n_frames", pa.int64()),
            ("label", pa.string()),
            ("hand", pa.string()),
            ("decision", pa.string()),
            ("comment", pa.string()),
            ("annotators", pa.string()),
            ("label_source", pa.string()),
            ("labeled_at", pa.string()),
            ("frames", pa.string()),
        ]
    )


def try_write_parquet_table(
    rows: list[dict[str, Any]],
    columns: tuple[str, ...],
    json_cols: frozenset[str],
    path: Path,
    *,
    schema_kind: str,
) -> str:
    """Writes a Snappy-compressed Parquet table using pyarrow (or pandas) when available."""
    flat_rows = [_row_for_flat_table(r, columns, json_cols) for r in rows]
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        schema = (
            _matches_pyarrow_schema(pa)
            if schema_kind == "matches"
            else _hand_labels_pyarrow_schema(pa)
        )
        table = pa.Table.from_pylist(flat_rows, schema=schema)
        pq.write_table(table, str(path), compression="snappy")
        return "written_pyarrow"
    except ImportError:
        pass

    try:
        import pandas as pd  # type: ignore[import-not-found]

        df = pd.DataFrame(flat_rows, columns=list(columns))
        df.to_parquet(path, index=False)
        return "written_pandas"
    except Exception:  # noqa: BLE001
        return "skipped_pyarrow_not_installed"


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    gold = [r for r in rows if r["included_in_gold_pin"]]
    excl = [r for r in rows if not r["included_in_gold_pin"]]
    tiers = Counter(r["resolution_tier"] for r in rows)
    fams = Counter(r["hud_family"] for r in rows)
    ages = Counter(r["age_group"] for r in rows)
    gold_ages = Counter(r["age_group"] for r in gold)
    excl_reasons = Counter(r["exclude_reason"] for r in excl if r["exclude_reason"])

    feat_rows = [r for r in rows if r["features_calculated"]]
    ref_pcts = [float(r["ref_visible_pct"]) for r in rows if r["ref_visible_pct"] is not None]
    ref_sws = [int(r["ref_switches"]) for r in rows if r["ref_switches"] is not None]
    lags = [float(r["mean_ref_to_hud_lag_sec"]) for r in rows if r["mean_ref_to_hud_lag_sec"] is not None]
    has_ref_n = sum(1 for r in rows if r["has_ref"])
    online_win_n = sum(1 for r in rows if r["confirmed_online_winner"])
    smoothcomp_score_n = sum(1 for r in rows if r["confirmed_smoothcomp_score"])
    hand_labeled_matches = sum(1 for r in rows if int(r["n_human_hand_labels"]) > 0)
    hand_labels_total = sum(int(r["n_human_hand_labels"]) for r in rows)

    tot_mom = sum(int(r["n_scoring_moments_total"]) for r in rows)
    tot_pts = sum(int(r["n_point_changes"]) for r in rows)
    tot_adv = sum(int(r["n_adv_changes"]) for r in rows)
    tot_pen = sum(int(r["n_pen_changes"]) for r in rows)
    tot_ref = sum(int(r["n_refined_events"]) for r in rows)

    return {
        "total_rows": n,
        "gold_rows": len(gold),
        "gold_pct": round(100.0 * len(gold) / n, 1) if n else 0.0,
        "gold_adult_master": gold_ages.get("adult_master", 0),
        "gold_kids": gold_ages.get("kids", 0),
        "excluded_rows": len(excl),
        "exclude_reasons": dict(sorted(excl_reasons.items())),
        "age_groups": {
            "adult_master": ages.get("adult_master", 0),
            "kids": ages.get("kids", 0),
            "unknown": ages.get("unknown", 0),
        },
        "resolution_tiers": {
            "1080p": tiers.get("1080p", 0),
            "720p": tiers.get("720p", 0),
            "480p_dropped": tiers.get("480p_dropped", 0),
            "pending_hd": tiers.get("pending_hd", 0),
        },
        "unique_tournaments": len({r["tournament_name"] for r in rows if r["tournament_name"]}),
        "unique_streams": len({r["video_id"] for r in rows}),
        "venue_city_country_populated": sum(1 for r in rows if r["venue_city_country"]),
        "hud_families": dict(sorted(fams.items())),
        "features_calculated": len(feat_rows),
        "features_calculated_pct": round(100.0 * len(feat_rows) / n, 1) if n else 0.0,
        "has_ref_count": has_ref_n,
        "mean_ref_visible_pct": round(sum(ref_pcts) / len(ref_pcts), 2) if ref_pcts else None,
        "mean_ref_switches": round(sum(ref_sws) / len(ref_sws), 2) if ref_sws else None,
        "matches_with_ref_to_hud_lag": len(lags),
        "mean_ref_to_hud_lag_sec": round(sum(lags) / len(lags), 3) if lags else None,
        "hard_cases": {
            "is_blowout_15plus": sum(1 for r in rows if r["is_blowout_15plus"]),
            "has_operator_batch_dump": sum(1 for r in rows if r["has_operator_batch_dump"]),
            "is_ref_offscreen_heavy": sum(1 for r in rows if r["is_ref_offscreen_heavy"] is True),
            "decided_by_adv_pen_tiebreak": sum(1 for r in rows if r["decided_by_adv_pen_tiebreak"]),
        },
        "state_enriched_matches": sum(
            1 for r in rows if r["state_changes_status"] != STATE_CHANGES_PLACEHOLDER
        ),
        "hand_labeled_matches": hand_labeled_matches,
        "human_hand_labels_total": hand_labels_total,
        "confirmed_online_winner": online_win_n,
        "confirmed_smoothcomp_score": smoothcomp_score_n,
        "moments_total": tot_mom,
        "moments_per_match": round(tot_mom / n, 2) if n else 0.0,
        "point_changes_total": tot_pts,
        "point_changes_per_match": round(tot_pts / n, 2) if n else 0.0,
        "adv_changes_total": tot_adv,
        "adv_changes_per_match": round(tot_adv / n, 2) if n else 0.0,
        "pen_changes_total": tot_pen,
        "pen_changes_per_match": round(tot_pen / n, 2) if n else 0.0,
        "refined_events_total": tot_ref,
    }


def render_summary_md(
    *,
    rows: list[dict[str, Any]],
    split_summaries: dict[str, dict[str, Any]],
    legacy_summaries: dict[str, dict[str, Any]],
    total_summary: dict[str, Any],
    balance_report: dict[str, Any],
    juvenile_counts: dict[str, int],
    hand_label_stats: dict[str, Any],
    input_status: dict[str, dict[str, Any]],
    parquet_status: str,
    matside_count: int | None,
    git_commit: str,
    created_at_utc: str,
) -> str:
    """Renders a clean Tufte-style markdown reconciliation summary for Dec10_Data_Pin."""
    lines: list[str] = [
        f"# {PIN_VERSION} Summary",
        "",
        (
            f"- **Schema version**: `{SCHEMA_VERSION}` (`{len(PIN_COLUMNS)}` match columns, "
            f"`{len(HAND_LABEL_COLUMNS)}` hand-label columns)"
        ),
        f"- **Compiled at (UTC)**: `{created_at_utc}`",
        f"- **Git commit**: `{git_commit}`",
        (
            f"- **Parquet artifacts**: `{parquet_status}` (`matches.parquet`, `matches_gold.parquet`, "
            "`hand_burst_labels.parquet`)"
        ),
        (
            "- **Zero-leakage and hygiene invariants**: `0` match_id overlaps, `0` video_id "
            "overlaps between `train_cal` and `heldout`, `100%` of `heldout` streams come from "
            "untouched `legacy_split == \"heldout_v22\"`, `0` sub-720p rows in gold, and clean HD "
            "Kids matches are included in gold with explicit `age_group` tags."
        ),
        "",
        "## Two-Split Reconciliation (`train_cal` ~80% / `heldout` ~20%)",
        "",
        (
            "| Split | Total | Gold HD (Adult / Kids) | Excluded | 1080p | 720p | 480p Drop | "
            "Pending HD | Streams | Features % | Mean Ref Vis % | Mean Lag (s) | Online Winner |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for label, s in [*[(sp, split_summaries[sp]) for sp in SPLIT_ORDER], ("**TOTAL**", total_summary)]:
        rt = s["resolution_tiers"]
        ref_str = f"{s['mean_ref_visible_pct']:.1f}%" if s["mean_ref_visible_pct"] is not None else "n/a"
        lag_str = (
            f"{s['mean_ref_to_hud_lag_sec']:.2f}"
            if s["mean_ref_to_hud_lag_sec"] is not None
            else "n/a"
        )
        lines.append(
            f"| {label} | {s['total_rows']} | "
            f"{s['gold_rows']} ({s['gold_adult_master']} / {s['gold_kids']}) | "
            f"{s['excluded_rows']} | {rt['1080p']} | {rt['720p']} | {rt['480p_dropped']} | "
            f"{rt['pending_hd']} | {s['unique_streams']} | {s['features_calculated_pct']:.1f}% | "
            f"{ref_str} | {lag_str} | {s['confirmed_online_winner']} |"
        )

    lines.extend(
        [
            "",
            "## Legacy Provenance Pools (`legacy_split`)",
            "",
            (
                "| Legacy Split | Total | Gold HD (Adult / Kids) | Excluded | Adult/Master | Kids | "
                "Unknown | Juvenile (in Adult/Master) | Streams | Features % |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for lsp in LEGACY_SPLIT_ORDER:
        s = legacy_summaries[lsp]
        ag = s["age_groups"]
        lines.append(
            f"| {lsp} | {s['total_rows']} | "
            f"{s['gold_rows']} ({s['gold_adult_master']} / {s['gold_kids']}) | "
            f"{s['excluded_rows']} | {ag['adult_master']} | {ag['kids']} | {ag['unknown']} | "
            f"{juvenile_counts.get(lsp, 0)} | {s['unique_streams']} | {s['features_calculated_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Distribution Overlap & Balance Check (`train_cal` vs `heldout`)",
            "",
            (
                f"- **Optimization basis**: `{balance_report['basis']}` "
                f"(`train_cal`={balance_report['train_cal_count']} "
                f"[{balance_report['train_cal_share_pct']:.2f}%], "
                f"`heldout`={balance_report['heldout_count']} "
                f"[{balance_report['heldout_share_pct']:.2f}%], "
                f"within 18%..22% band: `{balance_report['within_target_band']}`)"
            ),
            (
                "- **Selected untouched `heldout_v22` streams** "
                f"({len(balance_report['selected_heldout_streams'])}): "
                f"`{', '.join(balance_report['selected_heldout_streams']) or 'none'}`"
            ),
            (
                "- **Zero-leakage check**: `heldout_streams_all_legacy_heldout_v22 = "
                f"{balance_report['heldout_streams_all_legacy_heldout_v22']}`"
            ),
            (
                f"- **Divergence summary**: `sum_tvd = {balance_report['sum_tvd']:.4f}`, "
                f"`max_dim_l1 = {balance_report['max_dim_l1']:.4f}`, "
                f"`max_category_abs_delta = {balance_report['max_category_abs_delta_pct']:.2f}%`"
            ),
            "",
            "| Dimension | Category | train_cal | heldout | Abs Delta | Dim L1 | Dim TVD |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for dim_name, dim_data in balance_report["dimensions"].items():
        if not dim_data["active"]:
            lines.append(f"| {dim_name} | (pending HD) | n/a | n/a | n/a | n/a | n/a |")
            continue
        first = True
        for cat, cdata in dim_data["categories"].items():
            l1_s = f"{dim_data['l1']:.4f}" if first else ""
            tvd_s = f"{dim_data['tvd']:.4f}" if first else ""
            lines.append(
                f"| {dim_name if first else ''} | {cat} | "
                f"{cdata['train_cal_count']} ({cdata['train_cal_pct']:.1f}%) | "
                f"{cdata['heldout_count']} ({cdata['heldout_pct']:.1f}%) | "
                f"{cdata['abs_delta_pct']:.1f}% | {l1_s} | {tvd_s} |"
            )
            first = False

    hc = total_summary["hard_cases"]
    lines.extend(
        [
            "",
            "## Metadata Coverage & Hard-Case Slice Tags",
            "",
            (
                f"- **Geography (`venue_city_country`)**: "
                f"`{total_summary['venue_city_country_populated']}/{total_summary['total_rows']}` "
                f"({100.0 * total_summary['venue_city_country_populated'] / max(1, total_summary['total_rows']):.1f}%)"
            ),
            (
                f"- **Referee-to-HUD lag (`mean_ref_to_hud_lag_sec`)**: "
                f"`{total_summary['matches_with_ref_to_hud_lag']}/{total_summary['features_calculated']}` "
                f"featurized matches matched (mean: `{total_summary['mean_ref_to_hud_lag_sec']}`s)"
            ),
            (
                f"- **Hard-case slices**: `is_blowout_15plus`={hc['is_blowout_15plus']}, "
                f"`has_operator_batch_dump`={hc['has_operator_batch_dump']}, "
                f"`is_ref_offscreen_heavy`={hc['is_ref_offscreen_heavy']}, "
                f"`decided_by_adv_pen_tiebreak`={hc['decided_by_adv_pen_tiebreak']}"
            ),
            (
                f"- **State enrichment (`cv_decision1_v1`)**: "
                f"`{total_summary['state_enriched_matches']}/{total_summary['total_rows']}` matches enriched"
            ),
            "",
            "## Scoring Moments by Split",
            "",
            (
                "| Split | Total Moments | Moments / Match | Point Changes | Pts / Match | "
                "Adv Changes | Adv / Match | Pen Changes | Pen / Match | Refined 8fps Events |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, s in [*[(sp, split_summaries[sp]) for sp in SPLIT_ORDER], ("**TOTAL**", total_summary)]:
        lines.append(
            f"| {label} | {s['moments_total']} | {s['moments_per_match']:.2f} | "
            f"{s['point_changes_total']} | {s['point_changes_per_match']:.2f} | "
            f"{s['adv_changes_total']} | {s['adv_changes_per_match']:.2f} | "
            f"{s['pen_changes_total']} | {s['pen_changes_per_match']:.2f} | "
            f"{s['refined_events_total']} |"
        )

    lines.extend(
        [
            "",
            "## Linked Human Hand-Burst Labels (`hand_burst_labels.*`)",
            "",
            (
                f"- **Total human hand-burst labels**: `{hand_label_stats['total_labels']}` "
                f"(linked to pin matches: `{hand_label_stats['linked_to_pin_matches']}` across "
                f"`{hand_label_stats['unique_linked_matches']}` unique matches; "
                f"linked to gold pin: `{hand_label_stats['linked_to_gold_pin']}`)"
            ),
            f"- **By split**: `{json.dumps(hand_label_stats['linked_by_split'])}`",
            f"- **Annotators**: `{json.dumps(hand_label_stats['annotator_counts'])}`",
            f"- **Sources**: `{', '.join(s for s in hand_label_stats['sources'] if s) or 'none'}`",
        ]
    )

    lines.extend(["", "## Exclusion Breakdown", ""])
    for sp in SPLIT_ORDER:
        reasons = split_summaries[sp]["exclude_reasons"]
        if not reasons:
            lines.append(f"- `{sp}`: `0` excluded rows.")
        else:
            parts = ", ".join(f"`{k}`: {v}" for k, v in reasons.items())
            lines.append(f"- `{sp}` ({split_summaries[sp]['excluded_rows']} excluded): {parts}")

    lines.extend(["", "## Input Resolution & Pending Steps", ""])
    for lsp in LEGACY_SPLIT_ORDER:
        st = input_status[lsp]
        lines.append(
            f"- `{lsp}`: manifest=`{st['manifest_path']}` (`{st['manifest_status']}`), "
            f"audit=`{st['audit_path'] or 'pending'}`, "
            f"event_labels=`{st['event_labels_path'] or 'fallback_timeline'}`, "
            f"feature_cache=`{st['feature_cache_status']}`"
        )

    matside_note = (
        f"{matside_count} unlabeled matside bouts in "
        "`knowledge_base/evals/scoreboard_v2/train_v1/dataset_matside_1075.jsonl`"
        if matside_count is not None
        else "the separate unlabeled matside pool (`dataset_matside_1075.jsonl`)"
    )
    lines.extend(
        [
            "",
            "## Explicit Scope & Placeholder Notes",
            "",
            (
                "- **Positional state changes (`state_changes`)**: Rows without "
                "`--state-enrichment-path` hydration carry `state_changes_status = \"not_labeled_v1\"`, "
                "`n_state_changes = null`, and `state_changes = null`."
            ),
            (
                f"- **Unlabeled matside pool**: Excluded by design from `{PIN_VERSION}` "
                f"(supervised HUD + OCR matches only). For reference, {matside_note} are "
                "maintained separately."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _mirror_to_gcs(out_dir: Path, gcs_uri: str, filenames: list[str]) -> list[str]:
    env = _env()
    uploaded: list[str] = []
    base = gcs_uri.rstrip("/")
    for name in filenames:
        src = out_dir / name
        dst = f"{base}/{name}"
        proc = subprocess.run(
            ["gcloud", "storage", "cp", str(src), dst],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to mirror {src} -> {dst}: {(proc.stderr or '').strip()[-300:]}")
        uploaded.append(dst)
    return uploaded


def compile_pin(
    *,
    kb_dir: Path = DEFAULT_KB_DIR,
    feature_cache_dir: Path = DEFAULT_FEATURE_CACHE_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    gcs_feature_prefix: str = DEFAULT_GCS_FEATURE_PREFIX,
    cloud_labels_path: Path | None = None,
    smoothcomp_url_map_path: Path | None = DEFAULT_SMOOTHCOMP_URL_MAP,
    smoothcomp_validated_csv_path: Path | None = None,
    state_enrichment_path: Path | None = None,
    mirror_gcs: str | None = None,
) -> dict[str, Any]:
    """Discovers inputs, rebalances 80/20 streams, validates invariants, writes artifacts, returns manifest."""
    hud_family_map = _load_hud_family_map(kb_dir)
    ref_urls_index = _load_reference_urls_index(kb_dir / "reference_urls.jsonl")
    segmented_index = _load_segmented_bouts_index(kb_dir)
    stream_manifest_index = _load_stream_manifest_index(kb_dir)
    sc_urls_by_vid, sc_urls_by_event = _load_smoothcomp_url_map(smoothcomp_url_map_path)
    resolved_sc_csv = smoothcomp_validated_csv_path
    if resolved_sc_csv is None:
        resolved_sc_csv = _first_existing(list(DEFAULT_SMOOTHCOMP_VALIDATED_CSVS))
    sc_val_index = _load_smoothcomp_validated_csv(resolved_sc_csv)

    resolved_state_path = state_enrichment_path
    if resolved_state_path is None:
        cand = kb_dir / "cv_decision1_states.jsonl"
        if cand.is_file():
            resolved_state_path = cand
    state_enrichment_index = _load_state_enrichment_index(resolved_state_path)

    legacy_configs: dict[str, dict[str, Any]] = {
        "train_v1": {
            "manifest_candidates": [
                (kb_dir / "train_v1" / "dataset_train_v1_verified.jsonl", "verified"),
                (kb_dir / "train_v1" / "dataset_train_v1.jsonl", "unverified_fallback"),
            ],
            "audit_candidates": [
                kb_dir / "train_v1" / "train_v1_ocr_and_url_audit.json",
                kb_dir / "train_v1_ocr_and_url_audit.json",
                kb_dir / "train153_ocr_and_url_audit.json",
            ],
            "event_labels_candidates": [
                kb_dir / "train_v1" / "event_labels_train_v1.jsonl",
            ],
            "cache_name": "fx2-train-v1-a518b42-scaleaug-6fps",
        },
        "calibration_v24": {
            "manifest_candidates": [
                (kb_dir / "snapshots" / "v2.4" / "dataset_hd_cal_verified.jsonl", "verified"),
            ],
            "audit_candidates": [
                kb_dir / "cal254_ocr_and_url_audit.json",
            ],
            "event_labels_candidates": [
                kb_dir / "event_labels_v1.jsonl",
            ],
            "cache_name": "fx2-cal-a518b42-scaleaug-6fps",
        },
        "heldout_v22": {
            "manifest_candidates": [
                (kb_dir / "snapshots" / "v2.4" / "dataset_hd_heldout_verified.jsonl", "verified_hd"),
                (kb_dir / "snapshots" / "v2.4" / "dataset_hd_heldout.jsonl", "hd_unverified"),
                (kb_dir / "snapshots" / "v2.2" / "dataset_heldout.jsonl", "v22_pending_hd_fallback"),
            ],
            "audit_candidates": [
                kb_dir / "heldout252_ocr_and_url_audit.json",
                kb_dir / "snapshots" / "v2.4" / "heldout252_ocr_and_url_audit.json",
                kb_dir / "snapshots" / "v2.2" / "heldout252_ocr_and_url_audit.json",
            ],
            "event_labels_candidates": [
                kb_dir / "event_labels_heldout_v1.jsonl",
                kb_dir / "snapshots" / "v2.4" / "event_labels_heldout.jsonl",
            ],
            "cache_name": "fx2-heldout-a518b42-scaleaug-6fps",
        },
    }

    all_rows: list[dict[str, Any]] = []
    input_status: dict[str, dict[str, Any]] = {}
    juvenile_counts: dict[str, int] = {lsp: 0 for lsp in LEGACY_SPLIT_ORDER}

    for legacy_split in LEGACY_SPLIT_ORDER:
        cfg = legacy_configs[legacy_split]
        manifest_path: Path | None = None
        manifest_status = "missing"
        for cand_path, status_label in cfg["manifest_candidates"]:
            if cand_path.is_file():
                manifest_path = cand_path
                manifest_status = status_label
                break
        if manifest_path is None:
            raise FileNotFoundError(
                f"No manifest found for legacy_split '{legacy_split}'. Checked: "
                f"{[str(p) for p, _ in cfg['manifest_candidates']]}"
            )

        audit_path = _first_existing(cfg["audit_candidates"])
        event_labels_path = _first_existing(cfg["event_labels_candidates"])
        cache_name = cfg["cache_name"]
        cache_dir = feature_cache_dir / cache_name

        audit_index = _load_audit_index(audit_path)
        event_index = _load_event_labels_index(event_labels_path)
        feat_index = scan_feature_cache_dir(
            cache_dir,
            gcs_cache_prefix=f"{gcs_feature_prefix.rstrip('/')}/{cache_name}",
        )

        raw_rows = load_jsonl(manifest_path)
        for raw in raw_rows:
            mid = str(raw["match_id"])
            vid = str(raw["video_id"])
            ev_key = str(raw.get("event_name") or raw.get("tournament_name") or "").strip().lower()
            audit_rec = audit_index.get(mid)
            seg_rec = segmented_index.get(mid)
            sc_urls = sc_urls_by_vid.get(vid) or sc_urls_by_event.get(ev_key) or []
            _, is_juv = classify_age_group(raw, audit_rec, seg_rec)
            if is_juv:
                juvenile_counts[legacy_split] += 1
            all_rows.append(
                compile_match_row(
                    raw,
                    legacy_split=legacy_split,
                    split="train_cal",
                    audit_rec=audit_rec,
                    segmented_rec=seg_rec,
                    stream_meta=stream_manifest_index.get(vid),
                    state_enrichment=state_enrichment_index.get(mid),
                    refined_events=event_index.get(mid),
                    feat_rec=feat_index.get(mid),
                    hud_family_map=hud_family_map,
                    ref_urls_fallback=ref_urls_index.get(mid, []),
                    smoothcomp_urls=sc_urls,
                    smoothcomp_val_rec=sc_val_index.get(mid),
                )
            )

        input_status[legacy_split] = {
            "manifest_path": _display_path(manifest_path),
            "manifest_status": manifest_status,
            "audit_path": _display_path(audit_path),
            "event_labels_path": _display_path(event_labels_path),
            "feature_cache_dir": _display_path(cache_dir) if cache_dir.is_dir() else None,
            "feature_cache_status": (
                f"present ({len(feat_index)}/{len(raw_rows)} npz)"
                if cache_dir.is_dir()
                else "pending"
            ),
        }

    # Deterministic 80/20 stream-level stratified rebalancing (strictly from legacy heldout_v22).
    selected_heldout_vids, balance_report = select_stratified_heldout_streams(all_rows)
    for r in all_rows:
        if r["legacy_split"] == "heldout_v22" and str(r["video_id"]) in selected_heldout_vids:
            r["split"] = "heldout"
        else:
            r["split"] = "train_cal"

    all_rows.sort(key=lambda r: (SPLIT_ORDER.index(r["split"]), r["legacy_split"], r["match_id"]))

    # Link human hand-burst labels and populate per-match annotator columns.
    match_lookup = {str(r["match_id"]): r for r in all_rows}
    hand_label_rows, per_match_hand, hand_label_stats = load_and_link_hand_burst_labels(
        kb_dir=kb_dir,
        cloud_labels_path=cloud_labels_path,
        match_lookup=match_lookup,
    )
    for r in all_rows:
        hm = per_match_hand.get(str(r["match_id"]))
        if hm:
            r["n_human_hand_labels"] = hm["n_human_hand_labels"]
            r["human_annotators"] = hm["human_annotators"]

    invariants = validate_pin_rows(all_rows)
    gold_rows = [r for r in all_rows if r["included_in_gold_pin"] is True]

    out_dir.mkdir(parents=True, exist_ok=True)
    matches_jsonl = out_dir / "matches.jsonl"
    matches_csv = out_dir / "matches.csv"
    matches_parquet = out_dir / "matches.parquet"
    gold_jsonl = out_dir / "matches_gold.jsonl"
    gold_csv = out_dir / "matches_gold.csv"
    gold_parquet = out_dir / "matches_gold.parquet"
    hand_jsonl = out_dir / "hand_burst_labels.jsonl"
    hand_csv = out_dir / "hand_burst_labels.csv"
    hand_parquet = out_dir / "hand_burst_labels.parquet"
    summary_path = out_dir / "SUMMARY.md"
    manifest_path_out = out_dir / "manifest.json"

    write_jsonl_table(all_rows, PIN_COLUMNS, matches_jsonl)
    write_csv_table(all_rows, PIN_COLUMNS, JSON_ENCODED_COLUMNS, matches_csv)
    pq_status_all = try_write_parquet_table(
        all_rows, PIN_COLUMNS, JSON_ENCODED_COLUMNS, matches_parquet, schema_kind="matches"
    )

    write_jsonl_table(gold_rows, PIN_COLUMNS, gold_jsonl)
    write_csv_table(gold_rows, PIN_COLUMNS, JSON_ENCODED_COLUMNS, gold_csv)
    pq_status_gold = try_write_parquet_table(
        gold_rows, PIN_COLUMNS, JSON_ENCODED_COLUMNS, gold_parquet, schema_kind="matches"
    )

    write_jsonl_table(hand_label_rows, HAND_LABEL_COLUMNS, hand_jsonl)
    write_csv_table(hand_label_rows, HAND_LABEL_COLUMNS, HAND_LABEL_JSON_COLUMNS, hand_csv)
    pq_status_hand = try_write_parquet_table(
        hand_label_rows,
        HAND_LABEL_COLUMNS,
        HAND_LABEL_JSON_COLUMNS,
        hand_parquet,
        schema_kind="hand_labels",
    )

    for p_path, p_stat in (
        (matches_parquet, pq_status_all),
        (gold_parquet, pq_status_gold),
        (hand_parquet, pq_status_hand),
    ):
        if p_stat.startswith("skipped") and p_path.exists():
            p_path.unlink()

    split_summaries = {
        sp: _summarize_group([r for r in all_rows if r["split"] == sp]) for sp in SPLIT_ORDER
    }
    legacy_summaries = {
        lsp: _summarize_group([r for r in all_rows if r["legacy_split"] == lsp])
        for lsp in LEGACY_SPLIT_ORDER
    }
    total_summary = _summarize_group(all_rows)

    matside_path = kb_dir / "train_v1" / "dataset_matside_1075.jsonl"
    matside_count = len(load_jsonl(matside_path)) if matside_path.is_file() else None

    created_at_utc = datetime.now(UTC).isoformat()
    git_commit = _git_short_sha()
    summary_md = render_summary_md(
        rows=all_rows,
        split_summaries=split_summaries,
        legacy_summaries=legacy_summaries,
        total_summary=total_summary,
        balance_report=balance_report,
        juvenile_counts=juvenile_counts,
        hand_label_stats=hand_label_stats,
        input_status=input_status,
        parquet_status=pq_status_all,
        matside_count=matside_count,
        git_commit=git_commit,
        created_at_utc=created_at_utc,
    )
    summary_path.write_text(summary_md, encoding="utf-8")

    artifact_candidates = [
        "matches.jsonl",
        "matches.csv",
        "matches.parquet",
        "matches_gold.jsonl",
        "matches_gold.csv",
        "matches_gold.parquet",
        "hand_burst_labels.jsonl",
        "hand_burst_labels.csv",
        "hand_burst_labels.parquet",
        "SUMMARY.md",
    ]
    artifact_names = [name for name in artifact_candidates if (out_dir / name).is_file()]
    artifacts: dict[str, dict[str, Any]] = {}
    for name in artifact_names:
        p = out_dir / name
        artifacts[name] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    manifest: dict[str, Any] = {
        "pin_version": PIN_VERSION,
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": created_at_utc,
        "git_commit": git_commit,
        "columns": list(PIN_COLUMNS),
        "hand_label_columns": list(HAND_LABEL_COLUMNS),
        "parquet_status": pq_status_all,
        "invariants": invariants,
        "rebalance_80_20": balance_report,
        "juvenile_counts_kept_in_adult_master": juvenile_counts,
        "hand_burst_labels": hand_label_stats,
        "inputs": input_status,
        "enrichment_sources": {
            "segmented_labeled_bouts_joined": len(segmented_index),
            "smoothcomp_url_map_path": (
                _display_path(smoothcomp_url_map_path)
                if smoothcomp_url_map_path is not None and smoothcomp_url_map_path.is_file()
                else None
            ),
            "smoothcomp_matches_with_reference_urls": sum(
                1 for r in all_rows if "smoothcomp" in str(r["hud_family"]).lower() and r["reference_urls"]
            ),
            "smoothcomp_validated_csv_path": (
                _display_path(resolved_sc_csv)
                if resolved_sc_csv is not None and resolved_sc_csv.is_file()
                else None
            ),
            "smoothcomp_validated_matches_verified": sum(
                1 for r in all_rows if r["confirmed_online_source"] == "smoothcomp_matchlist_verified"
            ),
            "smoothcomp_validated_winner_agrees": sum(
                1
                for r in all_rows
                if r["confirmed_online_source"] == "smoothcomp_matchlist_verified"
                and r["confirmed_online_winner"]
            ),
            "state_enrichment_path": (
                _display_path(resolved_state_path)
                if resolved_state_path is not None and resolved_state_path.is_file()
                else None
            ),
            "state_enriched_matches": total_summary["state_enriched_matches"],
        },
        "counts": {
            "total": total_summary,
            "by_split": split_summaries,
            "by_legacy_split": legacy_summaries,
        },
        "external_pools": {
            "matside_unlabeled_count": matside_count,
            "included_in_pin": False,
        },
        "artifacts": artifacts,
    }
    manifest_path_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if mirror_gcs:
        mirrored = _mirror_to_gcs(out_dir, mirror_gcs, [*artifact_names, "manifest.json"])
        manifest["mirrored_gcs_uris"] = mirrored
        manifest_path_out.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=f"Compile the canonical {PIN_VERSION} dataset pin.")
    ap.add_argument("--kb-dir", type=Path, default=DEFAULT_KB_DIR)
    ap.add_argument("--feature-cache-dir", type=Path, default=DEFAULT_FEATURE_CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--gcs-feature-prefix", default=DEFAULT_GCS_FEATURE_PREFIX)
    ap.add_argument(
        "--cloud-labels-path",
        type=Path,
        default=None,
        help="Optional path to synced cloud hand-burst consensus JSONL",
    )
    ap.add_argument(
        "--smoothcomp-url-map",
        type=Path,
        default=DEFAULT_SMOOTHCOMP_URL_MAP,
        help="Optional Smoothcomp event results/matchlist URL map JSON",
    )
    ap.add_argument(
        "--smoothcomp-validated-csv",
        type=Path,
        default=None,
        help="Optional match-level Smoothcomp validated CSV (defaults to dec10_smoothcomp_validated_all312.csv)",
    )
    ap.add_argument(
        "--state-enrichment-path",
        type=Path,
        default=None,
        help="Optional cv_decision1_states.jsonl to hydrate state_changes and visual identity columns",
    )
    ap.add_argument(
        "--mirror-gcs",
        default="",
        help="Optional GCS destination prefix (e.g. gs://rollmetrics-ibjjf-vault/pins/Dec10_Data_Pin/)",
    )
    args = ap.parse_args(argv)

    manifest = compile_pin(
        kb_dir=args.kb_dir,
        feature_cache_dir=args.feature_cache_dir,
        out_dir=args.out_dir,
        gcs_feature_prefix=args.gcs_feature_prefix,
        cloud_labels_path=args.cloud_labels_path,
        smoothcomp_url_map_path=args.smoothcomp_url_map,
        smoothcomp_validated_csv_path=args.smoothcomp_validated_csv,
        state_enrichment_path=args.state_enrichment_path,
        mirror_gcs=args.mirror_gcs.strip() or None,
    )
    tot = manifest["counts"]["total"]
    bal = manifest["rebalance_80_20"]
    print(
        f"[{PIN_VERSION}] compiled {tot['total_rows']} supervised matches "
        f"(gold_hd={tot['gold_rows']} [adult={tot['gold_adult_master']}, kids={tot['gold_kids']}], "
        f"excluded={tot['excluded_rows']}, parquet={manifest['parquet_status']}) -> {args.out_dir}",
        flush=True,
    )
    print(
        f"  80/20 balance ({bal['basis']}): train_cal={bal['train_cal_count']} "
        f"({bal['train_cal_share_pct']:.2f}%) / heldout={bal['heldout_count']} "
        f"({bal['heldout_share_pct']:.2f}%), sum_tvd={bal['sum_tvd']:.4f}, "
        f"max_dim_l1={bal['max_dim_l1']:.4f}",
        flush=True,
    )
    for sp in SPLIT_ORDER:
        s = manifest["counts"]["by_split"][sp]
        print(
            f"  {sp:<12s} total={s['total_rows']:3d} gold={s['gold_rows']:3d} "
            f"(adult={s['gold_adult_master']:3d}, kids={s['gold_kids']:3d}) "
            f"excl={s['excluded_rows']:3d} streams={s['unique_streams']:2d} feat={s['features_calculated']:3d}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
