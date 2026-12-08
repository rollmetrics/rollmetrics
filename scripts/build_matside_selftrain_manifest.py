#!/usr/bin/env python3
"""Zero-cookie HUD-less matside self-training manifest builder (matside_1075).

Audits `knowledge_base/evals/scoreboard_v2/canonical_dataset.jsonl` for HUD-less
matside rows (`footage_type in ("matside_no_scoreboard", "matside")`) and emits:
  - `knowledge_base/evals/scoreboard_v2/train_v1/dataset_matside_1075.jsonl`
  - `knowledge_base/evals/scoreboard_v2/train_v1/splits_matside_1075.json`

Enforces strict disjointness against:
  1. `dataset_train_gcs_v1.jsonl` (183 already-scored training bouts)
  2. `v2.2` and `v2.3` benchmark manifests (`match_id`, `video_id`/`event_id`,
     normalized tournament signatures across `event_name`, `wave4_ibjjf_web_catalog`
     `title_raw`, and `ground_truth.summary`, plus normalized athlete pairs), reading
     strictly metadata fields from benchmark manifests and never accessing `heldout`
     ground truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (BACKEND_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_train_gcs_v1 import (
    DEFAULT_CANONICAL_DATASET,
    DEFAULT_OUT_DIR,
    DEFAULT_V22_DATASET,
    DEFAULT_V23_SPLITS,
    STAGED_GCS_PREFIX,
    VAULT_CLIPS_PREFIX,
    check_bout_disjoint,
    load_local_bout_metadata,
    load_v22_benchmark_exclusions,
)
from harvest_train_v1 import strip_accents_lower, tournament_signatures

MATSIDE_FOOTAGE_TYPES: tuple[str, ...] = ("matside_no_scoreboard", "matside")
DEFAULT_TRAIN_GCS_V1 = DEFAULT_OUT_DIR / "dataset_train_gcs_v1.jsonl"
DEFAULT_WEB_CATALOGS: tuple[Path, ...] = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/wave4_ibjjf_web_catalog.jsonl",
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/web_catalog.jsonl",
)

NON_BOUT_RE = re.compile(
    r"\b(ceremony|graduation|ranking\s+ceremony|seminar|interview|podcast|promo|trailer|"
    r"kids?|youth|infantil|infanto|mirim)\b",
    re.IGNORECASE,
)


def load_web_catalog_map(paths: list[Path] | tuple[Path, ...] = DEFAULT_WEB_CATALOGS) -> dict[str, dict[str, Any]]:
    """Loads `title_raw` and venue metadata from local web catalog JSONL files."""
    out: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            mid = str(obj.get("match_id") or "").strip()
            if mid and mid not in out:
                out[mid] = obj
    return out


def load_excluded_match_ids(dataset_path: Path | None) -> set[str]:
    """Reads `match_id` values from an existing training manifest to avoid duplicates."""
    if dataset_path is None or not dataset_path.is_file():
        return set()
    mids: set[str] = set()
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        mid = str(obj.get("match_id") or "").strip()
        if mid:
            mids.add(mid)
    return mids


def extract_resolved_venue(row: dict[str, Any], catalog_row: dict[str, Any] | None = None) -> str:
    """Recovers the specific tournament name from `title_raw` or `event_name`."""
    cat = catalog_row or {}
    title_raw = str(cat.get("title_raw") or "").strip()
    if "/" in title_raw:
        venue = title_raw.split("/", 1)[1].strip()
        if venue:
            return venue
    en = str(row.get("event_name") or "").strip()
    if "/" in en:
        venue = en.split("/", 1)[1].strip()
        if venue:
            return venue
    return en


def expanded_venue_signatures(venue: str) -> set[str]:
    """Builds normalized tournament signatures including Gi/No-Gi and Open/International Open aliases."""
    sigs = set(tournament_signatures(venue))
    for s in list(sigs):
        s_nogi = re.sub(r"\s+", " ", re.sub(r"\bno\s*gi\b", " ", s)).strip()
        if s_nogi:
            sigs.add(s_nogi)
            if " open " in f" {s_nogi} " and "international open" not in s_nogi:
                sigs.add(re.sub(r"\bopen\b", "international open", s_nogi))
    return {s for s in sigs if s}


def expand_exclusion_signatures(raw_sigs: set[str]) -> set[str]:
    """Expands benchmark tournament signatures with No-Gi-stripped variants."""
    out = set(raw_sigs)
    for s in list(out):
        s_nogi = re.sub(r"\s+", " ", re.sub(r"\bno\s*gi\b", " ", s)).strip()
        if s_nogi:
            out.add(s_nogi)
    return out


def match_summary_against_exclusions(text: str, ex_sigs: set[str]) -> str | None:
    """Checks free-text venue or summary strings for exact benchmark tournament + year overlap."""
    norm = re.sub(r"[^a-z0-9]+", " ", strip_accents_lower(text)).strip()
    if not norm:
        return None
    for sig in sorted(ex_sigs):
        if sig in norm:
            return sig
        m = re.match(r"^(?:pbjjf\s+)?(.+?)\s+international open\s+(20\d{2})$", sig)
        if m:
            stem, yr = m.group(1).strip(), m.group(2)
            if yr in norm and re.search(rf"\b{re.escape(stem)}\b", norm):
                if sig.startswith("pbjjf ") and "pbjjf" not in norm:
                    continue
                return sig
        m2 = re.match(r"^(.+?)\s+(20\d{2})$", sig)
        if m2:
            stem, yr = m2.group(1).strip(), m2.group(2)
            if len(stem) >= 10 and yr in norm and re.search(rf"\b{re.escape(stem)}\b", norm):
                return sig
    return None


def resolve_matside_gcs_uri(
    match_id: str,
    live_gcs_uris: set[str] | None = None,
    *,
    vault_clips_prefix: str = VAULT_CLIPS_PREFIX,
    staged_prefix: str = STAGED_GCS_PREFIX,
) -> str | None:
    """Resolves the existing GCS MP4 URI for a HUD-less matside bout (`masked.mp4` preferred, else `raw.mp4`)."""
    v_pref = vault_clips_prefix.rstrip("/")
    s_pref = staged_prefix.rstrip("/")
    candidates = (
        f"{v_pref}/{match_id}/masked.mp4",
        f"{s_pref}/{match_id}/masked.mp4",
        f"{v_pref}/{match_id}/raw.mp4",
    )
    if live_gcs_uris is None:
        return candidates[-1]
    for uri in candidates:
        if uri in live_gcs_uris:
            return uri
    return None


def list_gcs_mp4_uris(prefixes: list[str]) -> set[str]:
    """Recursively lists live `.mp4` URIs under one or more GCS prefixes."""
    live: set[str] = set()
    for prefix in prefixes:
        proc = subprocess.run(
            ["gcloud", "storage", "ls", "-r", f"{prefix.rstrip('/')}/"],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in proc.stdout.splitlines():
            uri = line.strip()
            if uri.startswith("gs://") and uri.endswith(".mp4"):
                live.add(uri)
    return live


def build_matside_selftrain_manifest(
    canonical_rows: list[dict[str, Any]],
    exclusions: dict[str, set[Any]],
    *,
    excluded_train_mids: set[str] | None = None,
    local_meta: dict[str, dict[str, Any]] | None = None,
    web_catalog: dict[str, dict[str, Any]] | None = None,
    live_gcs_uris: set[str] | None = None,
    vault_clips_prefix: str = VAULT_CLIPS_PREFIX,
    staged_prefix: str = STAGED_GCS_PREFIX,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, int]]:
    """Filters canonical rows to clean, benchmark-disjoint, GCS-verified matside self-training rows."""
    train_excl = excluded_train_mids or set()
    meta_map = local_meta or {}
    cat_map = web_catalog or {}
    ex_sigs = expand_exclusion_signatures(set(exclusions.get("tournament_sigs") or set()))

    rejections: Counter[str] = Counter()
    out_rows: list[dict[str, Any]] = []
    seen_mids: set[str] = set()

    for row in canonical_rows:
        ft = str(row.get("footage_type") or "").strip()
        if ft not in MATSIDE_FOOTAGE_TYPES:
            continue

        mid = str(row.get("match_id") or "").strip()
        if not mid:
            rejections["missing_match_id"] += 1
            continue
        if mid in seen_mids:
            rejections["duplicate_match_id"] += 1
            continue
        if mid in train_excl:
            rejections["already_in_train_gcs_v1"] += 1
            continue

        cat = cat_map.get(mid) or {}
        en_raw = str(row.get("event_name") or "").strip()
        title_raw = str(cat.get("title_raw") or "").strip()
        if NON_BOUT_RE.search(strip_accents_lower(f"{en_raw} {title_raw}")):
            rejections["non_bout_or_kids"] += 1
            continue

        disjoint_ok, reason = check_bout_disjoint(row, exclusions)
        if not disjoint_ok:
            rejections[reason] += 1
            continue

        resolved_venue = extract_resolved_venue(row, cat)
        if resolved_venue and (expanded_venue_signatures(resolved_venue) & ex_sigs):
            rejections["benchmark_tournament_overlap_venue"] += 1
            continue

        gt_raw = row.get("ground_truth") or {}
        summary_text = str(gt_raw.get("summary") or "").strip()
        if match_summary_against_exclusions(f"{resolved_venue} {summary_text}", ex_sigs):
            rejections["benchmark_tournament_overlap_summary"] += 1
            continue

        gcs_uri = resolve_matside_gcs_uri(
            mid,
            live_gcs_uris,
            vault_clips_prefix=vault_clips_prefix,
            staged_prefix=staged_prefix,
        )
        if gcs_uri is None:
            rejections["missing_gcs_mp4"] += 1
            continue

        m = meta_map.get(mid) or {}
        dur_raw = row.get("duration_sec") or m.get("duration_sec")
        if dur_raw is None and m.get("end_sec") is not None:
            dur_raw = float(m["end_sec"]) - float(m.get("start_sec") or 0.0)
        duration_sec = round(float(dur_raw), 2) if dur_raw is not None else 0.0
        if duration_sec > 0.0 and duration_sec <= 5.0:
            rejections["clip_too_short"] += 1
            continue

        vid = str(row.get("video_id") or "").strip()
        event_name_out = resolved_venue or en_raw or "IBJJF Tournament"
        clean_gt: dict[str, Any] = {
            "points_a": gt_raw.get("points_a"),
            "points_b": gt_raw.get("points_b"),
            "adv_a": gt_raw.get("adv_a"),
            "adv_b": gt_raw.get("adv_b"),
            "pen_a": gt_raw.get("pen_a"),
            "pen_b": gt_raw.get("pen_b"),
            "winner": str(gt_raw.get("winner") or "unknown"),
            "method": str(gt_raw.get("method") or "unknown"),
            "verified_gold": False,
            "verification_source": str(gt_raw.get("verification_source") or "unlabeled_matside"),
            "timeline_events": [],
        }

        out_row: dict[str, Any] = {
            "match_id": mid,
            "video_id": vid,
            "event_id": vid,
            "event_name": event_name_out,
            "split": "train_unlabeled",
            "footage_type": ft,
            "hud_template": "matside_no_scoreboard",
            "mask_version": "hudmask_v1",
            "leakage_check_passed": True,
            "gcs_masked_uri": gcs_uri,
            "gcs_raw_uri": f"{vault_clips_prefix.rstrip('/')}/{mid}/raw.mp4",
            "gcs_video_uri": gcs_uri,
            "video_url": str(row.get("video_url") or ""),
            "start_sec": 0.0,
            "end_sec": duration_sec,
            "duration_sec": duration_sec,
            "athlete_a": str(row.get("athlete_a") or ""),
            "athlete_b": str(row.get("athlete_b") or ""),
            "belt": str(row.get("belt") or "unknown"),
            "uniform": str(row.get("uniform") or "unknown"),
            "ground_truth": clean_gt,
            "ground_truth_reference_urls": list(row.get("ground_truth_reference_urls") or []),
        }
        seen_mids.add(mid)
        out_rows.append(out_row)

    out_rows.sort(key=lambda r: str(r["match_id"]))
    match_ids = [r["match_id"] for r in out_rows]
    video_ids = sorted({r["video_id"] for r in out_rows})
    venues = sorted({r["event_name"] for r in out_rows if r.get("event_name")})
    by_ft = dict(sorted(Counter(r["footage_type"] for r in out_rows).items()))
    by_uri_kind = dict(sorted(Counter(Path(r["gcs_masked_uri"]).name for r in out_rows).items()))

    splits_doc: dict[str, Any] = {
        "split_version": "matside_1075_selftrain_v1",
        "zero_v22_v23_overlap_verified": True,
        "zero_train_gcs_v1_overlap_verified": True,
        "counts": {
            "total_bouts": len(out_rows),
            "total_streams": len(video_ids),
            "total_venues": len(venues),
            "by_footage_type": by_ft,
            "by_gcs_filename": by_uri_kind,
        },
        "rejections": dict(sorted(rejections.items())),
        "train_unlabeled": match_ids,
        "train_unlabeled_match_ids": match_ids,
        "train_unlabeled_video_ids": video_ids,
    }
    return out_rows, splits_doc, dict(sorted(rejections.items()))


def write_matside_manifest_files(
    rows: list[dict[str, Any]],
    splits_doc: dict[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Writes `dataset_matside_1075.jsonl` and `splits_matside_1075.json` with dataset SHA256."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = out_dir / "dataset_matside_1075.jsonl"
    splits_path = out_dir / "splits_matside_1075.json"

    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
    dataset_path.write_text(body, encoding="utf-8")

    enriched_splits = dict(splits_doc)
    enriched_splits["dataset_sha256"] = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    splits_path.write_text(json.dumps(enriched_splits, indent=2) + "\n", encoding="utf-8")
    return dataset_path, splits_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build verified zero-overlap HUD-less matside self-training manifest from canonical GCS clips",
    )
    ap.add_argument("--canonical-dataset", type=Path, default=DEFAULT_CANONICAL_DATASET)
    ap.add_argument("--train-gcs-v1", type=Path, default=DEFAULT_TRAIN_GCS_V1)
    ap.add_argument("--benchmark-dataset", type=Path, default=DEFAULT_V22_DATASET)
    ap.add_argument("--benchmark-splits", type=Path, default=DEFAULT_V23_SPLITS)
    ap.add_argument("--verify-gcs", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--gcs-uri-list",
        type=Path,
        default=None,
        help="Optional pre-listed file of gs://.../*.mp4 URIs (speeds up repeatable runs)",
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)

    canonical_rows = [
        json.loads(line)
        for line in args.canonical_dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    exclusions = load_v22_benchmark_exclusions(
        args.benchmark_dataset,
        splits_paths=[args.benchmark_splits],
    )
    excluded_train_mids = load_excluded_match_ids(args.train_gcs_v1)
    local_meta = load_local_bout_metadata(args.canonical_dataset.parent)
    web_catalog = load_web_catalog_map()

    live_uris: set[str] | None = None
    if args.gcs_uri_list is not None and args.gcs_uri_list.is_file():
        live_uris = {
            line.strip()
            for line in args.gcs_uri_list.read_text(encoding="utf-8").splitlines()
            if line.strip().startswith("gs://") and line.strip().endswith(".mp4")
        }
    elif args.verify_gcs:
        live_uris = list_gcs_mp4_uris([VAULT_CLIPS_PREFIX, STAGED_GCS_PREFIX])

    rows, splits_doc, rejections = build_matside_selftrain_manifest(
        canonical_rows,
        exclusions,
        excluded_train_mids=excluded_train_mids,
        local_meta=local_meta,
        web_catalog=web_catalog,
        live_gcs_uris=live_uris,
    )
    dataset_path, splits_path = write_matside_manifest_files(rows, splits_doc, args.out_dir)

    summary = {
        "dataset_path": str(dataset_path),
        "splits_path": str(splits_path),
        "counts": splits_doc["counts"],
        "rejections": rejections,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
