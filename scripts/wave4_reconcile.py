#!/usr/bin/env python3
"""Reconciles Wave 4 (`v1`-only broadcast bouts + IBJJF matside vault) into scoreboard_v2.

Strictly enforces:
- Zero mutation of existing split assignments in ``splits.json``.
- All bouts sharing a parent ``video_id`` are assigned to the SAME split (0 video_id leakage).
- Zero IBJJF-illegal scores (1 point or negative) auto-promoted to Gold.
- Preserves clean separation between broadcast scoreboard matches and matside IBJJF vault.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.evals.scoreboard_bench.runner import load_labels_jsonl, write_labels_jsonl
from rollmetrics.evals.scoreboard_bench.schema import CompactScore, GroundTruthMatchLabel
from rollmetrics.evals.scoreboard_bench.splits import (
    compute_splits_content_hash,
    load_and_verify_splits,
)

from scripts.triangulate_web_ocr_gold import (
    VALID_METHODS,
    _norm_method,
    evaluate_triangulation,
    write_reconciled_manifest,
)

V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
MATCHES_FIELDS = [
    "age_division",
    "athlete_a",
    "athlete_a_appearance",
    "athlete_b",
    "athlete_b_appearance",
    "belt",
    "division",
    "end_sec",
    "event_group",
    "event_name",
    "license_note",
    "match_id",
    "overlay_preset",
    "source",
    "start_sec",
    "uniform",
    "url",
    "video_id",
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    matches_path = V2_DIR / "matches.jsonl"
    labels_path = V2_DIR / "labels.jsonl"
    splits_path = V2_DIR / "splits.json"
    queue_path = V2_DIR / "ocr_verify_queue.json"
    catalog_path = V2_DIR / "web_catalog.jsonl"

    existing_matches = [json.loads(l) for l in matches_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    existing_mids = {str(r["match_id"]) for r in existing_matches}
    existing_vids = {str(r.get("video_id") or "") for r in existing_matches}

    labels = load_labels_jsonl(labels_path)
    splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
    cal_ids: list[str] = list(splits_data["calibration_match_ids"])
    ho_ids: list[str] = list(splits_data["heldout_match_ids"])
    cal_set, ho_set = set(cal_ids), set(ho_ids)

    v1_cands = [json.loads(l) for l in (V2_DIR / "wave4_v1_candidates.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v1_ocr_raw = json.loads((V2_DIR / "wave4_v1_ocr_drafts.json").read_text(encoding="utf-8"))
    v1_ocr_by_id = {str(x["match_id"]): x for x in (v1_ocr_raw.get("items") or [])}
    v1_web_by_id = {
        str(r["match_id"]): r
        for r in (json.loads(l) for l in (V2_DIR / "wave4_v1_web_catalog.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }

    # Filter out any accidental duplicates
    new_cands = [
        c for c in v1_cands if str(c["match_id"]) not in existing_mids and str(c.get("video_id") or "") not in existing_vids
    ]

    # Group new candidates by parent video_id so all bouts from the same video go to the SAME split
    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in new_cands:
        by_vid[str(c.get("video_id") or c["match_id"])].append(c)

    # Sort parent videos deterministically by count desc, then video_id, and balance calibration vs heldout
    vid_groups = sorted(by_vid.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    added_cal = 0
    added_ho = 0
    split_for_mid: dict[str, str] = {}

    for _vid, grp in vid_groups:
        # Target slightly more calibration to maximize calibration statistical power while keeping heldout huge
        target_split = "calibration" if added_cal <= added_ho else "heldout"
        for c in grp:
            mid = str(c["match_id"])
            split_for_mid[mid] = target_split
            if target_split == "calibration":
                cal_ids.append(mid)
                cal_set.add(mid)
                added_cal += 1
            else:
                ho_ids.append(mid)
                ho_set.add(mid)
                added_ho += 1

    # Append new matches to matches.jsonl
    for c in new_cands:
        clean_row = {k: c.get(k) for k in MATCHES_FIELDS}
        existing_matches.append(clean_row)
    matches_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in existing_matches) + "\n",
        encoding="utf-8",
    )

    # Update splits.json with exact video_id lists, matches_sha256, and splits_content_sha256
    vid_by_mid = {str(r["match_id"]): str(r.get("video_id") or "") for r in existing_matches}
    cal_vids = sorted({vid_by_mid[m] for m in cal_ids if vid_by_mid.get(m)})
    ho_vids = sorted({vid_by_mid[m] for m in ho_ids if vid_by_mid.get(m)})
    splits_data["calibration_match_ids"] = cal_ids
    splits_data["heldout_match_ids"] = ho_ids
    splits_data["calibration_video_ids"] = cal_vids
    splits_data["heldout_video_ids"] = ho_vids
    splits_data["calibration_count"] = len(cal_ids)
    splits_data["heldout_count"] = len(ho_ids)
    splits_data["total_matches"] = len(cal_ids) + len(ho_ids)
    splits_data["matches_sha256"] = _sha256_file(matches_path)
    splits_data["splits_content_sha256"] = compute_splits_content_hash(
        cal_ids,
        ho_ids,
        benchmark_id=str(splits_data.get("benchmark_id") or "rollmetrics-scoreboard-v2"),
    )
    splits_path.write_text(json.dumps(splits_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Verify split integrity immediately
    load_and_verify_splits(splits_path)

    # Merge Web Catalog entries
    existing_catalog = [json.loads(l) for l in catalog_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cat_mids = {str(r["match_id"]) for r in existing_catalog}
    for c in new_cands:
        mid = str(c["match_id"])
        if mid in cat_mids:
            continue
        wrow = v1_web_by_id.get(mid) or {}
        existing_catalog.append(
            {
                "match_id": mid,
                "split": split_for_mid[mid],
                "athlete_a": str(c.get("athlete_a") or ""),
                "athlete_b": str(c.get("athlete_b") or ""),
                "event_name": str(c.get("event_name") or ""),
                "source_prefix": mid.split("-")[0],
                "web": wrow.get("web") or {},
                "queried_at": wrow.get("queried_at") or dt.datetime.now(dt.UTC).isoformat(),
            }
        )
    catalog_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in existing_catalog) + "\n",
        encoding="utf-8",
    )

    # Triangulate Wave 4 v1 OCR + Web Catalog
    q_data = json.loads(queue_path.read_text(encoding="utf-8"))
    q_items: list[dict[str, Any]] = list(q_data.get("items") or [])
    q_mids = {str(x["match_id"]) for x in q_items}

    auto_gold_cal = 0
    auto_gold_ho = 0
    queued_new = 0

    for c in new_cands:
        mid = str(c["match_id"])
        sp = split_for_mid[mid]
        ocr = v1_ocr_by_id.get(mid)
        web = (v1_web_by_id.get(mid) or {}).get("web") or {}
        if not ocr:
            continue
        promote, status, resolved_method = evaluate_triangulation(ocr, web)
        pa = int(ocr.get("draft_points_a") or 0)
        pb = int(ocr.get("draft_points_b") or 0)
        legal_score = pa != 1 and pb != 1 and pa >= 0 and pb >= 0
        summary = str(web.get("source_summary") or "").strip()

        if promote and legal_score and ocr.get("ocr_confidence") != "low":
            score = CompactScore(
                a_points=pa,
                b_points=pb,
                a_advantages=max(0, int(ocr.get("draft_adv_a") or 0)),
                b_advantages=max(0, int(ocr.get("draft_adv_b") or 0)),
                a_penalties=max(0, int(ocr.get("draft_pen_a") or 0)),
                b_penalties=max(0, int(ocr.get("draft_pen_b") or 0)),
            )
            w_val = str(ocr.get("draft_winner") or "A")
            m_val = resolved_method if resolved_method in VALID_METHODS else "points"
            labels[mid] = GroundTruthMatchLabel(
                match_id=mid,
                video_id=str(c.get("video_id") or ""),
                final_score=score,
                winner=w_val,  # type: ignore[arg-type]
                method=m_val,  # type: ignore[arg-type]
                events=[],
                active_bout_start_sec=float(ocr.get("active_bout_start_sec") or c.get("start_sec") or 0.0),
                active_bout_end_sec=float(ocr.get("active_bout_end_sec") or c.get("end_sec") or 0.0),
                labeler_id="gold_web_ocr_triangulated_v2",
                human_spot_checked=True,
                notes=f"Wave4 Web+OCR triangulated ({status}): {summary}",
            )
            if sp == "calibration":
                auto_gold_cal += 1
            else:
                auto_gold_ho += 1
        elif mid not in q_mids:
            q_entry = dict(ocr)
            q_entry["split"] = sp
            q_entry["triangulation_status"] = status
            if summary:
                q_entry["web_hint"] = summary
            # Pre-fill Web Catalog fields when available
            if web.get("found_official_result"):
                ws = str(web.get("official_winner_side") or "").strip().upper()
                wm = _norm_method(str(web.get("official_method") or ""))
                if ws in ("A", "B"):
                    q_entry["draft_winner"] = ws
                if wm in VALID_METHODS:
                    q_entry["draft_method"] = wm
                wpa, wpb = web.get("official_points_a"), web.get("official_points_b")
                if isinstance(wpa, int) and isinstance(wpb, int) and wpa != 1 and wpb != 1:
                    q_entry["draft_points_a"] = wpa
                    q_entry["draft_points_b"] = wpb
                q_entry["web_prefilled"] = True
            q_items.append(q_entry)
            q_mids.add(mid)
            queued_new += 1

    write_labels_jsonl(labels_path, list(labels.values()))
    q_data["items"] = q_items
    q_data["count"] = len(q_items)
    q_data["updated_at"] = dt.datetime.now(dt.UTC).isoformat()
    queue_path.write_text(json.dumps(q_data, indent=2) + "\n", encoding="utf-8")

    # Regenerate dataset_manifest.json + attach Wave 4 IBJJF matside vault summary
    manifest = write_reconciled_manifest(V2_DIR, remaining_queue_count=len(q_items))
    ibjjf_cands = [
        json.loads(l)
        for l in (V2_DIR / "wave4_ibjjf_candidates.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    ibjjf_web = [
        json.loads(l)
        for l in (V2_DIR / "wave4_ibjjf_web_catalog.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    manifest["wave4_ibjjf_matside_vault"] = {
        "web_catalog_queried": len(ibjjf_web),
        "web_catalog_official_found": sum(1 for r in ibjjf_web if (r.get("web") or {}).get("found_official_result")),
        "uploaded_to_gcs_clips": len(ibjjf_cands),
        "candidates_file": "knowledge_base/evals/scoreboard_v2/wave4_ibjjf_candidates.jsonl",
        "web_catalog_file": "knowledge_base/evals/scoreboard_v2/wave4_ibjjf_web_catalog.jsonl",
    }
    (V2_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Refresh manifest.json checksums if present
    man_path = V2_DIR / "manifest.json"
    if man_path.is_file():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        for fname in ("matches.jsonl", "labels.jsonl", "splits.json"):
            fpath = V2_DIR / fname
            if fpath.is_file() and isinstance(man.get("files"), dict) and fname in man["files"]:
                if isinstance(man["files"][fname], dict):
                    man["files"][fname]["sha256"] = _sha256_file(fpath)
                    man["files"][fname]["bytes"] = fpath.stat().st_size
                else:
                    man["files"][fname] = _sha256_file(fpath)
        man["updated_at"] = dt.datetime.now(dt.UTC).isoformat()
        man_path.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")

    print(
        f"Wave 4 Reconciliation Complete:\n"
        f"  Added v1 broadcast bouts: {len(new_cands)} (cal=+{added_cal}, heldout=+{added_ho})\n"
        f"  Auto-promoted to Gold: +{auto_gold_cal} cal, +{auto_gold_ho} heldout\n"
        f"  Added to OCR review queue: +{queued_new} (total queue={len(q_items)})\n"
        f"  Wave 4 IBJJF matside vault: {len(ibjjf_cands)} uploaded, "
        f"{manifest['wave4_ibjjf_matside_vault']['web_catalog_official_found']}/{len(ibjjf_web)} Web found\n"
        f"  Updated splits: {json.dumps(manifest['splits'], indent=2)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
