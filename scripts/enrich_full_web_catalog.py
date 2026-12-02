#!/usr/bin/env python3
"""Enriches all 239 scoreboard_v2 matches with official online BJJ match details.

Uses Gemini 4 Hydrogen with Google Search Grounding to look up official IBJJF,
BJJ Heroes, FloGrappling, BJJEE, and Tapology results for every match in
``matches.jsonl``. Reuses cached results from ``web_triangulation_report.json``
and ``web_catalog.jsonl`` so runs are resumable and fast.

Also updates ``ocr_verify_queue.json`` so the 20 Web-vs-OCR conflict cards are
pre-filled with the Web Catalog winner/method/points (while showing the full
``web_hint`` citation for 1-click verification).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv
from google import genai
from rollmetrics.evals.scoreboard_bench.runner import load_labels_jsonl
from rollmetrics.evals.scoreboard_bench.splits import load_and_verify_splits
from rollmetrics.video.global_var_scorer import extract_interaction_text, parse_json_lenient

DEFAULT_V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
VALID_METHODS = {"points", "advantages", "penalties", "submission", "referee_decision", "dq"}


def _norm_method(raw: str) -> str:
    low = str(raw or "").strip().lower().replace(" ", "_")
    if "sub" in low or "tap" in low or "choke" in low or "armbar" in low or "heel" in low or "lock" in low:
        return "submission"
    if "ref" in low or "decision" in low:
        return "referee_decision"
    if "adv" in low:
        return "advantages"
    if "pen" in low:
        return "penalties"
    if "dq" in low or "disqual" in low:
        return "dq"
    if "point" in low or "pts" in low:
        return "points"
    return "unknown"


def _query_match_web(
    client: Any,
    match_row: dict[str, Any],
    *,
    model_id: str = "gemini-4-hydrogen",
) -> dict[str, Any]:
    a_name = str(match_row.get("athlete_a") or "").strip()
    b_name = str(match_row.get("athlete_b") or "").strip()
    event_name = str(match_row.get("event_name") or "IBJJF Tournament").strip()
    uniform = str(match_row.get("uniform") or "gi").strip()
    belt = str(match_row.get("belt") or "black").strip()
    age_div = str(match_row.get("age_division") or "adult").strip()
    prompt = (
        "Search the web (IBJJF official results / bjjcompsystem, BJJ Heroes, FloGrappling, BJJEE, Tapology, YouTube) "
        "for this exact Brazilian Jiu-Jitsu match:\n"
        f"- Athlete A: {a_name}\n"
        f"- Athlete B: {b_name}\n"
        f"- Event: {event_name}\n"
        f"- Division: {age_div} {belt} belt {uniform}\n\n"
        "Return ONLY a single JSON object (no markdown fences) with these exact keys:\n"
        "{\n"
        '  "found_official_result": true or false,\n'
        '  "official_winner_name": "name or empty string",\n'
        '  "official_winner_side": "A" or "B" or "unknown",\n'
        '  "official_method": "points" | "advantages" | "penalties" | "submission" | "referee_decision" | "dq" | "unknown",\n'
        '  "submission_type": "e.g. inside heel hook, bow and arrow, or empty string",\n'
        '  "official_points_a": integer or null (only if explicitly reported),\n'
        '  "official_points_b": integer or null (only if explicitly reported),\n'
        '  "official_adv_a": integer or null (only if explicitly reported),\n'
        '  "official_adv_b": integer or null (only if explicitly reported),\n'
        '  "source_summary": "short <=120 char citation of winner, method, score, event, and site"\n'
        "}\n"
        "Be strictly factual. Do not guess or hallucinate scores. If no public result exists, set found_official_result to false."
    )
    try:
        resp = client.interactions.create(
            model=model_id,
            input=prompt,
            tools=[{"type": "google_search"}],
            generation_config={"thinking_level": "low", "temperature": 0.0},
        )
        txt = extract_interaction_text(resp)
        parsed = parse_json_lenient(txt)
        if not isinstance(parsed, dict):
            return {"found_official_result": False, "source_summary": "Web parse error"}
        return parsed
    except Exception as exc:  # noqa: BLE001
        return {"found_official_result": False, "source_summary": f"Web lookup error: {exc}"}


def _apply_web_prefills_to_queue(
    queue_path: Path,
    catalog_by_id: dict[str, dict[str, Any]],
) -> int:
    """Applies high-confidence Web Catalog winner/method/points to conflict cards in ocr_verify_queue.json."""
    if not queue_path.is_file():
        return 0
    q_data = json.loads(queue_path.read_text(encoding="utf-8"))
    items = q_data.get("items") or []
    updated = 0
    for it in items:
        mid = str(it.get("match_id") or "")
        entry = catalog_by_id.get(mid)
        if not entry:
            continue
        web = entry.get("web") or {}
        if not web.get("found_official_result"):
            continue
        summary = str(web.get("source_summary") or "").strip()
        if summary:
            it["web_hint"] = summary
        w_side = str(web.get("official_winner_side") or "unknown").strip().upper()
        w_method = _norm_method(str(web.get("official_method") or "unknown"))
        changed = False
        if w_side in ("A", "B") and it.get("draft_winner") != w_side:
            it["draft_winner"] = w_side
            changed = True
        if w_method in VALID_METHODS and it.get("draft_method") != w_method:
            it["draft_method"] = w_method
            changed = True
        w_pa = web.get("official_points_a")
        w_pb = web.get("official_points_b")
        if (
            isinstance(w_pa, int)
            and isinstance(w_pb, int)
            and (it.get("draft_points_a") != w_pa or it.get("draft_points_b") != w_pb)
        ):
            it["draft_points_a"] = w_pa
            it["draft_points_b"] = w_pb
            changed = True
        w_aa = web.get("official_adv_a")
        w_ab = web.get("official_adv_b")
        if isinstance(w_aa, int) and isinstance(w_ab, int):
            it["draft_adv_a"] = w_aa
            it["draft_adv_b"] = w_ab
            changed = True
        if changed:
            it["web_prefilled"] = True
            updated += 1
    q_data["items"] = items
    q_data["web_prefilled_at"] = dt.datetime.now(dt.UTC).isoformat()
    queue_path.write_text(json.dumps(q_data, indent=2) + "\n", encoding="utf-8")
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(description="Enrich all 239 scoreboard_v2 matches with official Web Catalog data.")
    parser.add_argument("--v2-dir", type=Path, default=DEFAULT_V2_DIR)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--model", default="gemini-4-hydrogen")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required.")
    client = genai.Client(api_key=api_key)

    v2_dir = args.v2_dir.resolve()
    matches = [json.loads(l) for l in (v2_dir / "matches.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    splits = load_and_verify_splits(v2_dir / "splits.json")
    cal_ids = set(splits.calibration_match_ids)
    labels = load_labels_jsonl(v2_dir / "labels.jsonl")

    catalog_path = v2_dir / "web_catalog.jsonl"
    catalog_by_id: dict[str, dict[str, Any]] = {}

    # Seed from existing web_catalog.jsonl if present
    if catalog_path.is_file():
        for ln in catalog_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if mid := obj.get("match_id"):
                    catalog_by_id[str(mid)] = obj

    # Seed from web_triangulation_report.json so we never re-query the first 40 bouts
    tri_path = v2_dir / "web_triangulation_report.json"
    if tri_path.is_file():
        tri = json.loads(tri_path.read_text(encoding="utf-8"))
        for r in tri.get("results") or []:
            mid = str(r.get("match_id") or "")
            if mid and mid not in catalog_by_id:
                catalog_by_id[mid] = {
                    "match_id": mid,
                    "split": r.get("split") or ("calibration" if mid in cal_ids else "heldout"),
                    "athlete_a": r.get("athlete_a") or "",
                    "athlete_b": r.get("athlete_b") or "",
                    "source_prefix": mid.split("-")[0],
                    "web": r.get("web") or {},
                    "queried_at": tri.get("generated_at") or dt.datetime.now(dt.UTC).isoformat(),
                }

    todo = [m for m in matches if str(m["match_id"]) not in catalog_by_id]
    print(f"Web Catalog: {len(catalog_by_id)} cached, {len(todo)} remaining out of {len(matches)} total matches.")

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            fut_map = {ex.submit(_query_match_web, client, m, model_id=args.model): m for m in todo}
            for done, fut in enumerate(as_completed(fut_map), start=1):
                m = fut_map[fut]
                mid = str(m["match_id"])
                web = fut.result()
                catalog_by_id[mid] = {
                    "match_id": mid,
                    "split": "calibration" if mid in cal_ids else "heldout",
                    "athlete_a": str(m.get("athlete_a") or ""),
                    "athlete_b": str(m.get("athlete_b") or ""),
                    "event_name": str(m.get("event_name") or ""),
                    "source_prefix": mid.split("-")[0],
                    "web": web,
                    "queried_at": dt.datetime.now(dt.UTC).isoformat(),
                }
                if done % 20 == 0 or done == len(todo):
                    found_so_far = sum(1 for v in catalog_by_id.values() if v.get("web", {}).get("found_official_result"))
                    print(f"  [{done:3d}/{len(todo)}] total_found={found_so_far}/{len(catalog_by_id)}")

    # Write sorted canonical web_catalog.jsonl
    ordered_rows = [catalog_by_id[str(m["match_id"])] for m in matches if str(m["match_id"]) in catalog_by_id]
    catalog_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_rows) + "\n",
        encoding="utf-8",
    )

    # Apply Web Catalog pre-fills to remaining OCR queue cards
    prefilled = _apply_web_prefills_to_queue(v2_dir / "ocr_verify_queue.json", catalog_by_id)

    # Summarize coverage by split and source prefix
    by_src: dict[str, Counter[str]] = {}
    by_split: dict[str, Counter[str]] = {}
    for r in ordered_rows:
        src = str(r.get("source_prefix") or "other")
        sp = str(r.get("split") or "unknown")
        web = r.get("web") or {}
        found = bool(web.get("found_official_result"))
        has_pts = isinstance(web.get("official_points_a"), int) and isinstance(web.get("official_points_b"), int)
        is_sub = _norm_method(str(web.get("official_method") or "")) == "submission"
        for bucket_map, key in ((by_src, src), (by_split, sp)):
            c = bucket_map.setdefault(key, Counter())
            c["total"] += 1
            if found:
                c["found"] += 1
            if has_pts:
                c["exact_points"] += 1
            if is_sub and found:
                c["submissions"] += 1

    # Update dataset_manifest.json with web_catalog summary
    manifest_path = v2_dir / "dataset_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["updated_at"] = dt.datetime.now(dt.UTC).isoformat()
        manifest["web_catalog"] = {
            "total_matches_queried": len(ordered_rows),
            "official_results_found": sum(1 for r in ordered_rows if r.get("web", {}).get("found_official_result")),
            "by_source": {k: dict(v) for k, v in sorted(by_src.items())},
            "by_split": {k: dict(v) for k, v in sorted(by_split.items())},
            "ocr_queue_web_prefilled": prefilled,
            "labeled_matches": len(labels),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\n=== FULL WEB CATALOG SUMMARY ===")
    print("By source:", json.dumps({k: dict(v) for k, v in sorted(by_src.items())}, indent=2))
    print("By split:", json.dumps({k: dict(v) for k, v in sorted(by_split.items())}, indent=2))
    print(f"OCR queue cards updated with Web pre-fills: {prefilled}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
