#!/usr/bin/env python3
"""Builds the unified RollMetrics canonical dataset (`calibration` / `heldout`) with online references.

Produces:
- ``knowledge_base/evals/scoreboard_v2/canonical_dataset.jsonl``
- ``knowledge_base/evals/scoreboard_v2/canonical_splits.json``
- ``knowledge_base/evals/scoreboard_v2/DATASET_OVERVIEW.md``

Preserves 100% compatibility with ``matches.jsonl``, ``labels.jsonl``, and ``splits.json``:
- ``calibration`` == all development, error-analysis, and ablation data (existing ``calibration`` + newly aggregated Wave 4 IBJJF matches)
- ``heldout``     == strictly locked generalization test set (never inspected per-match, never mutated)
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.evals.scoreboard_bench.runner import load_labels_jsonl
from rollmetrics.evals.scoreboard_bench.splits import load_and_verify_splits

V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"


def _load_jsonl_map(path: Path, key: str = "match_id") -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            if k := obj.get(key):
                out[str(k)] = obj
    return out


def main() -> int:
    splits = load_and_verify_splits(V2_DIR / "splits.json")
    cal_ids = set(splits.calibration_match_ids)
    heldout_ids = set(splits.heldout_match_ids)
    used_vids = set(splits.calibration_video_ids) | set(splits.heldout_video_ids)

    v2_matches = _load_jsonl_map(V2_DIR / "matches.jsonl")
    labels = load_labels_jsonl(V2_DIR / "labels.jsonl")
    v2_web = _load_jsonl_map(V2_DIR / "web_catalog.jsonl")
    ibjjf_cands = _load_jsonl_map(V2_DIR / "wave4_ibjjf_candidates.jsonl")
    ibjjf_web = _load_jsonl_map(V2_DIR / "wave4_ibjjf_web_catalog.jsonl")
    ref_urls_map = _load_jsonl_map(V2_DIR / "reference_urls.jsonl")

    canonical_rows: list[dict[str, Any]] = []
    extra_cal_ids: list[str] = []
    extra_cal_vids: set[str] = set()

    def _build_gt(mid: str, web_obj: dict[str, Any]) -> dict[str, Any]:
        lbl = labels.get(mid)
        if lbl is not None:
            sa, sb = lbl.final_score_a, lbl.final_score_b
            return {
                "verified_gold": bool(lbl.human_spot_checked),
                "verification_source": (
                    "web_plus_ocr_triangulated"
                    if "web_ocr" in str(lbl.labeler_id or "")
                    else ("human_verified" if lbl.human_spot_checked else "auto_ocr_draft")
                ),
                "points_a": int(sa.points),
                "points_b": int(sb.points),
                "adv_a": int(sa.advantages),
                "adv_b": int(sb.advantages),
                "pen_a": int(sa.penalties),
                "pen_b": int(sb.penalties),
                "winner": str(lbl.winner),
                "method": str(lbl.method),
                "summary": str(web_obj.get("source_summary") or lbl.notes or "").strip(),
            }
        if web_obj.get("found_official_result"):
            return {
                "verified_gold": False,
                "verification_source": "web_catalog_official",
                "points_a": web_obj.get("official_points_a"),
                "points_b": web_obj.get("official_points_b"),
                "adv_a": web_obj.get("official_adv_a"),
                "adv_b": web_obj.get("official_adv_b"),
                "pen_a": None,
                "pen_b": None,
                "winner": str(web_obj.get("official_winner_side") or "unknown"),
                "method": str(web_obj.get("official_method") or "unknown"),
                "summary": str(web_obj.get("source_summary") or "").strip(),
            }
        return {
            "verified_gold": False,
            "verification_source": "unlabeled",
            "points_a": None,
            "points_b": None,
            "adv_a": None,
            "adv_b": None,
            "pen_a": None,
            "pen_b": None,
            "winner": "unknown",
            "method": "unknown",
            "summary": "",
        }

    # 1. Add all existing calibration and heldout matches from scoreboard_v2
    for mid, m in v2_matches.items():
        if mid in cal_ids:
            split_name = "calibration"
        elif mid in heldout_ids:
            split_name = "heldout"
        else:
            continue
        web_obj = (v2_web.get(mid) or {}).get("web") or {}
        refs = (ref_urls_map.get(mid) or {}).get("reference_urls") or []
        is_broadcast = not mid.startswith("ibjjf-")
        canonical_rows.append(
            {
                "match_id": mid,
                "video_id": str(m.get("video_id") or ""),
                "split": split_name,
                "footage_type": "broadcast_masked" if is_broadcast else "matside",
                "gcs_video_uri": (
                    f"gs://rollmetrics-ibjjf-vault/clips/{mid}/masked.mp4"
                    if is_broadcast
                    else f"gs://rollmetrics-ibjjf-vault/clips/{mid}/raw.mp4"
                ),
                "video_url": str(m.get("url") or ""),
                "athlete_a": str(m.get("athlete_a") or ""),
                "athlete_b": str(m.get("athlete_b") or ""),
                "event_name": str(m.get("event_name") or ""),
                "belt": str(m.get("belt") or "unknown"),
                "uniform": str(m.get("uniform") or "unknown"),
                "ground_truth": _build_gt(mid, web_obj),
                "ground_truth_reference_urls": refs,
            }
        )

    # 2. Add all uploaded Wave 4 IBJJF matches into `calibration` (strictly disjoint from heldout)
    for mid, c in sorted(ibjjf_cands.items()):
        vid = str(c.get("video_id") or "")
        if mid in v2_matches or (vid and vid in used_vids):
            continue
        web_obj = (ibjjf_web.get(mid) or {}).get("web") or {}
        refs = (ref_urls_map.get(mid) or {}).get("reference_urls") or []
        extra_cal_ids.append(mid)
        if vid:
            extra_cal_vids.add(vid)
        canonical_rows.append(
            {
                "match_id": mid,
                "video_id": vid,
                "split": "calibration",
                "footage_type": str(c.get("footage_type") or "matside_no_scoreboard"),
                "gcs_video_uri": str(c.get("gcs_masked_uri") or c.get("gcs_raw_uri") or f"gs://rollmetrics-ibjjf-vault/clips/{mid}/raw.mp4"),
                "video_url": str(c.get("url") or ""),
                "athlete_a": str(c.get("athlete_a") or ""),
                "athlete_b": str(c.get("athlete_b") or ""),
                "event_name": str(c.get("event_name") or ""),
                "belt": str(c.get("belt") or "unknown"),
                "uniform": str(c.get("uniform") or "unknown"),
                "ground_truth": _build_gt(mid, web_obj),
                "ground_truth_reference_urls": refs,
            }
        )

    # Verify zero video_id leakage between calibration and heldout
    all_cal_vids = set(splits.calibration_video_ids) | extra_cal_vids
    heldout_vids = set(splits.heldout_video_ids)
    if all_cal_vids & heldout_vids:
        raise RuntimeError("Cross-split video_id contamination detected!")

    canonical_rows.sort(key=lambda r: ({"calibration": 0, "heldout": 1}[r["split"]], r["match_id"]))
    out_jsonl = V2_DIR / "canonical_dataset.jsonl"
    out_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in canonical_rows) + "\n",
        encoding="utf-8",
    )

    stats: dict[str, dict[str, int]] = {}
    for sp in ("calibration", "heldout"):
        sub = [r for r in canonical_rows if r["split"] == sp]
        stats[sp] = {
            "total_matches": len(sub),
            "broadcast_masked": sum(1 for r in sub if r["footage_type"] == "broadcast_masked"),
            "matside": sum(1 for r in sub if r["footage_type"] != "broadcast_masked"),
            "verified_gold": sum(1 for r in sub if r["ground_truth"]["verified_gold"]),
            "web_official_found": sum(1 for r in sub if r["ground_truth"]["verification_source"] != "unlabeled"),
            "with_clickable_ref_urls": sum(1 for r in sub if r["ground_truth_reference_urls"]),
        }

    all_cal_ids = sorted(cal_ids | set(extra_cal_ids))
    splits_out = {
        "schema_version": "rollmetrics_canonical_splits_2.0",
        "updated_at": dt.datetime.now(dt.UTC).isoformat(),
        "split_mapping": {
            "calibration": "All data used to calibrate, tune prompts, analyze errors, and run ablations",
            "heldout": "Strictly locked data never used to calibrate; tests generalization only",
        },
        "zero_video_id_overlap_verified": True,
        "canonical_dataset_sha256": hashlib.sha256(out_jsonl.read_bytes()).hexdigest(),
        "counts": stats,
        "calibration_match_ids": all_cal_ids,
        "heldout_match_ids": sorted(heldout_ids),
    }
    (V2_DIR / "canonical_splits.json").write_text(json.dumps(splits_out, indent=2) + "\n", encoding="utf-8")

    # Write clean human-readable overview markdown
    md_lines = [
        "# RollMetrics Canonical Dataset (`calibration` / `heldout`)",
        "",
        "| Split | Purpose | Total Matches | Broadcast (Masked) | Matside | Verified Gold | Web Ground Truth | Clickable Ref URLs |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    purposes = {
        "calibration": "Used to calibrate, tune, and ablate",
        "heldout": "Locked generalization test set",
    }
    for sp in ("calibration", "heldout"):
        s = stats[sp]
        md_lines.append(
            f"| **`{sp}`** | {purposes[sp]} | `{s['total_matches']}` | `{s['broadcast_masked']}` | "
            f"`{s['matside']}` | **`{s['verified_gold']}`** | `{s['web_official_found']}` | `{s['with_clickable_ref_urls']}` |"
        )
    tot = Counter()
    for s in stats.values():
        tot.update(s)
    md_lines.append(
        f"| **Total** | All GCS-backed matches | **`{tot['total_matches']}`** | **`{tot['broadcast_masked']}`** | "
        f"**`{tot['matside']}`** | **`{tot['verified_gold']}`** | **`{tot['web_official_found']}`** | **`{tot['with_clickable_ref_urls']}`** |"
    )
    (V2_DIR / "DATASET_OVERVIEW.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
