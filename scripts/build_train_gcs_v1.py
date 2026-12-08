#!/usr/bin/env python3
"""Zero-cookie multi-venue GCS training manifest builder (train_gcs_v1).

Audits `knowledge_base/evals/scoreboard_v2/canonical_dataset.jsonl` and emits:
  - `knowledge_base/evals/scoreboard_v2/train_v1/dataset_train_gcs_v1.jsonl`
  - `knowledge_base/evals/scoreboard_v2/train_v1/splits_train_gcs_v1.json`

Enforces 4-way disjointness against all `v2.2` and `v2.3` calibration and heldout
rows (`match_id`, `video_id` / `event_id`, normalized tournament signatures, and
normalized athlete pairs) while reading strictly metadata keys and never reading
`heldout` ground truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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

from harvest_train_v1 import normalize_token_str, tournament_signatures

DEFAULT_CANONICAL_DATASET = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/canonical_dataset.jsonl"
)
DEFAULT_V22_DATASET = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset.jsonl"
)
DEFAULT_V23_SPLITS = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.3/splits.json"
)
DEFAULT_LABELS_JSONL = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/labels.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/train_v1"

VAULT_CLIPS_PREFIX = "gs://rollmetrics-ibjjf-vault/clips"
STAGED_GCS_PREFIX = "gs://rollmetrics-ibjjf-vault/train_clips_gcs_v1"

# Broadcast bouts whose original vault masked.mp4 was missing or mis-tagged in legacy metadata,
# re-rendered from raw.mp4 with verified zero-pixel blackout masks under STAGED_GCS_PREFIX.
REMASKED_BROADCAST_PRESETS: dict[str, str] = {
    "youtube-colo-2e4rTCogAII": "flograppling_lower_bar",
    "youtube-colo-2j3INq1Kin0": "flograppling_lower_bar",
    "youtube-colo-HZ6QtEr_SaA": "flograppling_lower_bar",
    "youtube-colo-I22mn3v9Fps": "flograppling_lower_bar",
    "youtube-colo-NANX_awPXtE": "flograppling_lower_bar",
    "youtube-colo-cFnugII6CIc": "flograppling_lower_bar",
    "youtube-colo-zr30_uoS0wM": "flograppling_lower_bar",
    "youtube-colo-3joChbfb584": "ibjjf_crown_bottom_left",
    "youtube-colo-60iMlZq9O5s": "ibjjf_crown_bottom_left",
    "youtube-colo-9VhHuMtdV38": "ibjjf_crown_bottom_left",
    "youtube-colo-HW8NYczCCT8": "ibjjf_crown_bottom_left",
    "youtube-colo-NVw-WiuDiqA": "ibjjf_crown_bottom_left",
    "youtube-colo-nW94UQHU7as": "ibjjf_crown_bottom_left",
    "youtube-colo-sWG32V4Mg0o": "ibjjf_crown_bottom_left",
    "youtube-colo-DkUqlJxfQOE": "ibjjf_crown_bottom_left",
}

METADATA_SOURCES: tuple[str, ...] = (
    "matches.jsonl",
    "wave3_candidates.jsonl",
    "wave4_v1_candidates.jsonl",
    "wave4_ibjjf_candidates.jsonl",
)


def is_valid_ibjjf_points(points_a: Any, points_b: Any) -> bool:
    """Checks that both athlete point totals are non-negative integers and never equal 1."""
    if isinstance(points_a, bool) or isinstance(points_b, bool):
        return False
    if points_a is None or points_b is None:
        return False
    try:
        pa = int(points_a)
        pb = int(points_b)
    except (TypeError, ValueError):
        return False
    if isinstance(points_a, float) and not points_a.is_integer():
        return False
    if isinstance(points_b, float) and not points_b.is_integer():
        return False
    if pa < 0 or pb < 0:
        return False
    return pa != 1 and pb != 1


def _athlete_pair_key(athlete_a: str, athlete_b: str) -> tuple[str, str] | None:
    aa = normalize_token_str(athlete_a)
    ab = normalize_token_str(athlete_b)
    if not aa or not ab or aa == "unknown" or ab == "unknown":
        return None
    low, high = sorted((aa, ab))
    return (low, high)


def load_v22_benchmark_exclusions(
    benchmark_dataset_path: Path,
    splits_paths: list[Path] | None = None,
) -> dict[str, set[Any]]:
    """Reads strictly metadata fields from v2.2/v2.3 benchmark manifests (zero ground_truth access)."""
    match_ids: set[str] = set()
    video_ids: set[str] = set()
    tournament_sigs: set[str] = set()
    athlete_pairs: set[tuple[str, str]] = set()

    if benchmark_dataset_path.is_file():
        for line in benchmark_dataset_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            mid = str(raw.get("match_id") or "").strip()
            vid = str(raw.get("video_id") or "").strip()
            eid = str(raw.get("event_id") or "").strip()
            ename = str(raw.get("event_name") or "").strip()
            aa = str(raw.get("athlete_a") or "").strip()
            ab = str(raw.get("athlete_b") or "").strip()
            if mid:
                match_ids.add(mid)
            if vid:
                video_ids.add(vid)
            if eid:
                video_ids.add(eid)
            if ename:
                tournament_sigs |= tournament_signatures(ename)
            pair = _athlete_pair_key(aa, ab)
            if pair is not None:
                athlete_pairs.add(pair)

    for sp_path in splits_paths or []:
        if sp_path is not None and sp_path.is_file():
            sp = json.loads(sp_path.read_text(encoding="utf-8"))
            for k in ("calibration_match_ids", "heldout_match_ids"):
                match_ids.update(str(x).strip() for x in (sp.get(k) or []) if str(x).strip())
            for k in ("calibration_video_ids", "heldout_video_ids"):
                video_ids.update(str(x).strip() for x in (sp.get(k) or []) if str(x).strip())

    return {
        "match_ids": match_ids,
        "video_ids": video_ids,
        "tournament_sigs": tournament_sigs,
        "athlete_pairs": athlete_pairs,
    }


def check_bout_disjoint(
    row: dict[str, Any],
    exclusions: dict[str, set[Any]],
) -> tuple[bool, str]:
    """Verifies 4-way disjointness against benchmark match_ids, video_ids, venues, and athlete pairs."""
    mid = str(row.get("match_id") or "").strip()
    vid = str(row.get("video_id") or "").strip()
    eid = str(row.get("event_id") or "").strip()
    ename = str(row.get("event_name") or "").strip()
    aa = str(row.get("athlete_a") or "").strip()
    ab = str(row.get("athlete_b") or "").strip()

    if not mid:
        return False, "missing_match_id"
    if not vid:
        return False, "missing_video_id"
    if mid in exclusions["match_ids"]:
        return False, "benchmark_match_id_overlap"
    if vid in exclusions["video_ids"] or (eid and eid in exclusions["video_ids"]):
        return False, "benchmark_video_id_overlap"
    if ename and (tournament_signatures(ename) & exclusions["tournament_sigs"]):
        return False, "benchmark_tournament_overlap"
    pair = _athlete_pair_key(aa, ab)
    if pair is not None and pair in exclusions["athlete_pairs"]:
        return False, "benchmark_athlete_pair_overlap"
    return True, "ok"


def load_local_bout_metadata(v2_dir: Path) -> dict[str, dict[str, Any]]:
    """Loads overlay_preset and start/end timing metadata across local scoreboard_v2 catalogs."""
    out: dict[str, dict[str, Any]] = {}
    for fname in METADATA_SOURCES:
        path = v2_dir / fname
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                mid = str(obj.get("match_id") or "").strip()
                if mid:
                    out[mid] = obj
    return out


def load_labels_map(labels_path: Path) -> dict[str, dict[str, Any]]:
    """Loads per-match scoreboard event timelines from labels.jsonl."""
    if not labels_path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            mid = str(obj.get("match_id") or "").strip()
            if mid:
                out[mid] = obj
    return out


def extract_verified_timeline_events(
    match_id: str,
    points_a: int,
    points_b: int,
    duration_sec: float | None,
    labels_by_mid: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Returns normalized timeline_events when labels.jsonl sums match final points within clip bounds."""
    lbl = labels_by_mid.get(match_id)
    if not lbl:
        return []
    raw_evs = lbl.get("events") or []
    pts_evs = [e for e in raw_evs if int(e.get("pts_delta") or 0) > 0]
    if not pts_evs:
        return []

    sum_a = sum(int(e["pts_delta"]) for e in pts_evs if str(e.get("athlete") or e.get("side")) == "A")
    sum_b = sum(int(e["pts_delta"]) for e in pts_evs if str(e.get("athlete") or e.get("side")) == "B")
    if sum_a != points_a or sum_b != points_b:
        return []

    times = [float(e.get("video_sec", -1.0)) for e in pts_evs]
    if min(times) < 0.0:
        return []
    if duration_sec is not None and duration_sec > 0.0 and max(times) > duration_sec + 2.0:
        return []

    normalized: list[dict[str, Any]] = []
    for e in sorted(raw_evs, key=lambda x: float(x.get("video_sec", 0.0))):
        side = str(e.get("athlete") or e.get("side") or "")
        if side not in ("A", "B"):
            continue
        pts_d = int(e.get("pts_delta") or 0)
        adv_d = int(e.get("adv_delta") or 0)
        pen_d = int(e.get("pen_delta") or 0)
        if pts_d == 0 and adv_d == 0 and pen_d == 0:
            continue
        v_sec = round(float(e.get("video_sec", 0.0)), 3)
        if duration_sec is not None and duration_sec > 0.0 and v_sec > duration_sec + 2.0:
            continue
        normalized.append(
            {
                "video_sec": v_sec,
                "match_elapsed_sec": round(float(e.get("match_elapsed_sec", v_sec)), 3),
                "match_clock_str": str(e.get("match_clock_str") or ""),
                "athlete": side,
                "side": side,
                "pts_delta": pts_d,
                "point_delta": pts_d,
                "adv_delta": adv_d,
                "pen_delta": pen_d,
                "score_after": dict(e.get("score_after") or {}),
            }
        )
    return normalized


def resolve_train_gcs_masked_uri(
    row: dict[str, Any],
    local_meta: dict[str, dict[str, Any]],
    *,
    vault_clips_prefix: str = VAULT_CLIPS_PREFIX,
    staged_prefix: str = STAGED_GCS_PREFIX,
) -> tuple[str, str]:
    """Resolves the verified scoreboard-free `/masked.mp4` GCS URI and HUD template label."""
    mid = str(row["match_id"])
    ft = str(row.get("footage_type") or "broadcast_masked")
    m = local_meta.get(mid) or {}

    if ft in ("matside_no_scoreboard", "matside"):
        return f"{staged_prefix.rstrip('/')}/{mid}/masked.mp4", "matside_no_scoreboard"

    if mid in REMASKED_BROADCAST_PRESETS:
        preset = REMASKED_BROADCAST_PRESETS[mid]
        return f"{staged_prefix.rstrip('/')}/{mid}/masked.mp4", preset

    preset = str(row.get("hud_template") or m.get("overlay_preset") or "flograppling_lower_bar")
    return f"{vault_clips_prefix.rstrip('/')}/{mid}/masked.mp4", preset


def list_gcs_uris(prefixes: list[str]) -> set[str]:
    """Lists live `.mp4` URIs under one or more GCS prefixes."""
    live: set[str] = set()
    for prefix in prefixes:
        proc = subprocess.run(
            ["gcloud", "storage", "ls", f"{prefix.rstrip('/')}/**/*.mp4"],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in proc.stdout.splitlines():
            uri = line.strip()
            if uri.startswith("gs://"):
                live.add(uri)
    return live


def build_train_gcs_v1_manifest(
    canonical_rows: list[dict[str, Any]],
    exclusions: dict[str, set[Any]],
    *,
    local_meta: dict[str, dict[str, Any]] | None = None,
    labels_by_mid: dict[str, dict[str, Any]] | None = None,
    probe_by_mid: dict[str, dict[str, Any]] | None = None,
    live_gcs_uris: set[str] | None = None,
    vault_clips_prefix: str = VAULT_CLIPS_PREFIX,
    staged_prefix: str = STAGED_GCS_PREFIX,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, int]]:
    """Filters canonical rows to clean, disjoint, GCS-verified training records and split metadata."""
    meta_map = local_meta or {}
    lbl_map = labels_by_mid or {}
    pr_map = probe_by_mid or {}
    rejections: Counter[str] = Counter()
    train_rows: list[dict[str, Any]] = []
    seen_mids: set[str] = set()

    for row in canonical_rows:
        mid = str(row.get("match_id") or "").strip()
        if mid in seen_mids:
            rejections["duplicate_match_id"] += 1
            continue

        gt = row.get("ground_truth") or {}
        pa_raw, pb_raw = gt.get("points_a"), gt.get("points_b")
        if pa_raw is None or pb_raw is None:
            rejections["unlabeled_points"] += 1
            continue
        if not is_valid_ibjjf_points(pa_raw, pb_raw):
            rejections["invalid_ibjjf_points"] += 1
            continue

        disjoint_ok, reason = check_bout_disjoint(row, exclusions)
        if not disjoint_ok:
            rejections[reason] += 1
            continue

        gcs_masked_uri, hud_template = resolve_train_gcs_masked_uri(
            row,
            meta_map,
            vault_clips_prefix=vault_clips_prefix,
            staged_prefix=staged_prefix,
        )
        if live_gcs_uris is not None and gcs_masked_uri not in live_gcs_uris:
            rejections["missing_gcs_masked_mp4"] += 1
            continue

        pr = pr_map.get(mid) or {}
        if pr and not pr.get("ok", True):
            rejections["corrupted_video_probe"] += 1
            continue

        m = meta_map.get(mid) or {}
        dur_raw = pr.get("duration_sec") or row.get("duration_sec") or m.get("duration_sec")
        if dur_raw is None and m.get("end_sec") is not None:
            dur_raw = float(m["end_sec"]) - float(m.get("start_sec") or 0.0)
        duration_sec = round(float(dur_raw), 2) if dur_raw is not None else 0.0
        if pr and duration_sec <= 5.0:
            rejections["clip_too_short"] += 1
            continue

        pa, pb = int(pa_raw), int(pb_raw)
        timeline_events = extract_verified_timeline_events(
            mid,
            pa,
            pb,
            duration_sec if duration_sec > 0.0 else None,
            lbl_map,
        )

        vid = str(row["video_id"]).strip()
        width = int(pr.get("width") or 0)
        height = int(pr.get("height") or 0)
        fps = float(pr.get("fps") or 0.0)

        clean_gt: dict[str, Any] = {
            "points_a": pa,
            "points_b": pb,
            "adv_a": int(gt["adv_a"]) if gt.get("adv_a") is not None else 0,
            "adv_b": int(gt["adv_b"]) if gt.get("adv_b") is not None else 0,
            "pen_a": int(gt["pen_a"]) if gt.get("pen_a") is not None else 0,
            "pen_b": int(gt["pen_b"]) if gt.get("pen_b") is not None else 0,
            "winner": str(gt.get("winner") or "unknown"),
            "method": str(gt.get("method") or "unknown"),
            "verified_gold": bool(gt.get("verified_gold", False)),
            "verification_source": str(gt.get("verification_source") or "canonical_verified"),
            "timeline_events": timeline_events,
        }

        out_row: dict[str, Any] = {
            "match_id": mid,
            "video_id": vid,
            "event_id": vid,
            "event_name": str(row.get("event_name") or ""),
            "split": "train",
            "footage_type": str(row.get("footage_type") or "broadcast_masked"),
            "hud_template": hud_template,
            "mask_version": "v1",
            "leakage_check_passed": True,
            "gcs_masked_uri": gcs_masked_uri,
            "gcs_raw_uri": f"{vault_clips_prefix.rstrip('/')}/{mid}/raw.mp4",
            "gcs_video_uri": gcs_masked_uri,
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
        if width > 0 and height > 0:
            out_row["width"] = width
            out_row["height"] = height
        if fps > 0.0:
            out_row["fps"] = round(fps, 3)

        seen_mids.add(mid)
        train_rows.append(out_row)

    train_rows.sort(key=lambda r: str(r["match_id"]))
    match_ids = [r["match_id"] for r in train_rows]
    video_ids = sorted({r["video_id"] for r in train_rows})
    by_ft = dict(sorted(Counter(r["footage_type"] for r in train_rows).items()))
    by_ht = dict(sorted(Counter(r["hud_template"] for r in train_rows).items()))
    with_tl = sum(1 for r in train_rows if r["ground_truth"]["timeline_events"])

    splits_doc: dict[str, Any] = {
        "split_version": "train_gcs_v1",
        "zero_v22_v23_overlap_verified": True,
        "counts": {
            "total_bouts": len(train_rows),
            "total_streams": len(video_ids),
            "with_timeline_events": with_tl,
            "by_footage_type": by_ft,
            "by_hud_template": by_ht,
        },
        "train": match_ids,
        "train_match_ids": match_ids,
        "train_video_ids": video_ids,
    }
    return train_rows, splits_doc, dict(rejections)


def write_manifest_files(
    train_rows: list[dict[str, Any]],
    splits_doc: dict[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Writes `dataset_train_gcs_v1.jsonl` and `splits_train_gcs_v1.json` with dataset SHA256."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = out_dir / "dataset_train_gcs_v1.jsonl"
    splits_path = out_dir / "splits_train_gcs_v1.json"

    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + ("\n" if train_rows else "")
    dataset_path.write_text(body, encoding="utf-8")

    enriched_splits = dict(splits_doc)
    enriched_splits["dataset_sha256"] = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    splits_path.write_text(json.dumps(enriched_splits, indent=2) + "\n", encoding="utf-8")
    return dataset_path, splits_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build clean zero-overlap train_gcs_v1 manifest from canonical GCS clips")
    ap.add_argument("--canonical-dataset", type=Path, default=DEFAULT_CANONICAL_DATASET)
    ap.add_argument("--benchmark-dataset", type=Path, default=DEFAULT_V22_DATASET)
    ap.add_argument("--benchmark-splits", type=Path, default=DEFAULT_V23_SPLITS)
    ap.add_argument("--labels-jsonl", type=Path, default=DEFAULT_LABELS_JSONL)
    ap.add_argument("--probe-json", type=Path, default=None, help="Optional ffprobe audit JSON keyed/listed by match_id")
    ap.add_argument("--verify-gcs", action=argparse.BooleanOptionalAction, default=True)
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
    local_meta = load_local_bout_metadata(args.canonical_dataset.parent)
    labels_by_mid = load_labels_map(args.labels_jsonl)

    probe_by_mid: dict[str, dict[str, Any]] = {}
    if args.probe_json is not None and args.probe_json.is_file():
        raw_probe = json.loads(args.probe_json.read_text(encoding="utf-8"))
        items = raw_probe if isinstance(raw_probe, list) else list(raw_probe.values())
        for item in items:
            if isinstance(item, dict) and item.get("match_id"):
                probe_by_mid[str(item["match_id"])] = item

    live_uris: set[str] | None = None
    if args.verify_gcs:
        live_uris = list_gcs_uris([VAULT_CLIPS_PREFIX, STAGED_GCS_PREFIX])

    train_rows, splits_doc, rejections = build_train_gcs_v1_manifest(
        canonical_rows,
        exclusions,
        local_meta=local_meta,
        labels_by_mid=labels_by_mid,
        probe_by_mid=probe_by_mid,
        live_gcs_uris=live_uris,
    )
    dataset_path, splits_path = write_manifest_files(train_rows, splits_doc, args.out_dir)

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
