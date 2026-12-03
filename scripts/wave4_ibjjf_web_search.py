#!/usr/bin/env python3
"""Wave 4 Track B2 Web Catalog ground-truth search for untapped IBJJF matches.

Queries ``data/runtime/encyclopedia/catalog.sqlite`` for all untapped ``IBJJF``
matches whose ``video_id`` is not already in
``knowledge_base/evals/scoreboard_v2/matches.jsonl`` (filtering out compilations
and ``Unknown`` vs ``Unknown`` rows and duration > 1500s), then runs Gemini 4
Hydrogen with Google Search Grounding (resumable, incremental flush) into
``knowledge_base/evals/scoreboard_v2/wave4_ibjjf_web_catalog.jsonl``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sqlite3
import sys
import threading
import time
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
from rollmetrics.video.global_var_scorer import extract_interaction_text, parse_json_lenient

DEFAULT_CATALOG_DB = REPO_ROOT / "data" / "runtime" / "encyclopedia" / "catalog.sqlite"
DEFAULT_V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
DEFAULT_OUTPUT_NAME = "wave4_ibjjf_web_catalog.jsonl"


def _norm_method(raw: str) -> str:
    low = str(raw or "").strip().lower().replace(" ", "_")
    if any(k in low for k in ("sub", "tap", "choke", "armbar", "heel", "lock", "triangle", "kimura", "rnc")):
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


def _is_compilation_or_unknown(row: dict[str, Any]) -> bool:
    a = str(row.get("athlete_a") or "").strip()
    b = str(row.get("athlete_b") or "").strip()
    title = str(row.get("title_raw") or row.get("event_name") or "").strip()
    low = title.lower()
    dur = float(row.get("duration_sec") or 0.0)
    if a.lower() in ("", "unknown") and b.lower() in ("", "unknown"):
        return True
    if any(tok in low for tok in ("every match from", "every match in", "compilation", "all matches", "supercut")):
        return True
    return dur > 1500.0


def load_untapped_ibjjf_matches(
    catalog_db: Path,
    existing_matches_path: Path,
) -> tuple[list[dict[str, Any]], int]:
    """Returns (untapped_named_candidates, filtered_out_count)."""
    existing_vids = {
        str(json.loads(line)["video_id"])
        for line in existing_matches_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    conn = sqlite3.connect(str(catalog_db))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT * FROM matches WHERE source = 'IBJJF' ORDER BY event_year DESC, match_id ASC"
        ).fetchall()
    finally:
        conn.close()

    candidates: list[dict[str, Any]] = []
    seen_vids: set[str] = set()
    filtered_out = 0
    for r in rows:
        d = dict(r)
        vid = str(d.get("video_id") or "").strip()
        if not vid or vid in existing_vids or vid in seen_vids:
            continue
        if _is_compilation_or_unknown(d):
            filtered_out += 1
            continue
        seen_vids.add(vid)
        candidates.append(d)
    return candidates, filtered_out


def _query_match_web(
    client: Any,
    match_row: dict[str, Any],
    *,
    model_id: str = "gemini-4-hydrogen",
    max_retries: int = 2,
) -> dict[str, Any]:
    a_name = str(match_row.get("athlete_a") or "").strip()
    b_name = str(match_row.get("athlete_b") or "").strip()
    event_name = str(match_row.get("event_name") or "IBJJF Tournament").strip()
    event_year = match_row.get("event_year")
    title_raw = str(match_row.get("title_raw") or "").strip()
    uniform = str(match_row.get("uniform") or "gi").strip()
    belt = str(match_row.get("belt") or "unknown").strip()
    age_div = str(match_row.get("age_division") or "adult").strip()
    year_str = f" ({event_year})" if event_year else ""

    prompt = (
        "Search the web (IBJJF official results / bjjcompsystem, BJJ Heroes, FloGrappling, BJJEE, Tapology, YouTube) "
        "for this exact Brazilian Jiu-Jitsu match:\n"
        f"- Athlete A: {a_name}\n"
        f"- Athlete B: {b_name}\n"
        f"- Event: {event_name}{year_str}\n"
        f"- Video Title: {title_raw}\n"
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
    last_err = ""
    for attempt in range(max_retries + 1):
        try:
            resp = client.interactions.create(
                model=model_id,
                input=prompt,
                tools=[{"type": "google_search"}],
                generation_config={"thinking_level": "low", "temperature": 0.0},
            )
            txt = extract_interaction_text(resp)
            parsed = parse_json_lenient(txt)
            if isinstance(parsed, dict):
                return parsed
            last_err = "Web parse error"
        except Exception as exc:  # noqa: BLE001
            last_err = f"Web lookup error: {exc}"
        if attempt < max_retries:
            time.sleep(1.5 * (attempt + 1))
    return {"found_official_result": False, "source_summary": last_err[:160]}


def _flush_jsonl(out_path: Path, candidates: list[dict[str, Any]], cached: dict[str, dict[str, Any]]) -> None:
    ordered = [cached[str(m["match_id"])] for m in candidates if str(m["match_id"]) in cached]
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    tmp_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + ("\n" if ordered else ""),
        encoding="utf-8",
    )
    tmp_path.replace(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Wave 4 Track B2 Web Catalog search on untapped IBJJF matches.")
    parser.add_argument("--catalog-db", type=Path, default=DEFAULT_CATALOG_DB)
    parser.add_argument("--v2-dir", type=Path, default=DEFAULT_V2_DIR)
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--model", default="gemini-4-hydrogen")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on new queries (0 = all).")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    api_key = (os.environ.get("ROLLMETRICS_GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY or ROLLMETRICS_GEMINI_API_KEY is required.")
    client = genai.Client(api_key=api_key)

    v2_dir = args.v2_dir.resolve()
    out_path = v2_dir / args.output_name
    candidates, filtered_out = load_untapped_ibjjf_matches(args.catalog_db.resolve(), v2_dir / "matches.jsonl")

    cached: dict[str, dict[str, Any]] = {}
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if mid := obj.get("match_id"):
                    cached[str(mid)] = obj

    todo = [m for m in candidates if str(m["match_id"]) not in cached]
    if args.limit > 0:
        todo = todo[: args.limit]

    print(
        f"[wave4_ibjjf_web] untapped_named={len(candidates)} filtered_out={filtered_out} "
        f"cached={len(cached)} remaining={len(todo)} workers={args.workers}",
        flush=True,
    )

    lock = threading.Lock()
    t0 = time.monotonic()
    if todo:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            fut_map = {ex.submit(_query_match_web, client, m, model_id=args.model): m for m in todo}
            for done, fut in enumerate(as_completed(fut_map), start=1):
                m = fut_map[fut]
                mid = str(m["match_id"])
                web = fut.result()
                rec = {
                    "match_id": mid,
                    "video_id": str(m.get("video_id") or ""),
                    "source": str(m.get("source") or "IBJJF"),
                    "source_prefix": mid.split("-")[0],
                    "athlete_a": str(m.get("athlete_a") or ""),
                    "athlete_b": str(m.get("athlete_b") or ""),
                    "event_name": str(m.get("event_name") or ""),
                    "event_year": m.get("event_year"),
                    "title_raw": str(m.get("title_raw") or ""),
                    "web": web,
                    "queried_at": dt.datetime.now(dt.UTC).isoformat(),
                }
                with lock:
                    cached[mid] = rec
                    if done % 25 == 0 or done == len(todo):
                        _flush_jsonl(out_path, candidates, cached)
                        found_so_far = sum(1 for v in cached.values() if v.get("web", {}).get("found_official_result"))
                        elapsed = round(time.monotonic() - t0, 1)
                        print(
                            f"  [{done:3d}/{len(todo)}] found={found_so_far}/{len(cached)} elapsed={elapsed}s",
                            flush=True,
                        )

    _flush_jsonl(out_path, candidates, cached)

    c: Counter[str] = Counter()
    for m in candidates:
        rec = cached.get(str(m["match_id"]))
        if not rec:
            continue
        web = rec.get("web") or {}
        found = bool(web.get("found_official_result"))
        has_pts = isinstance(web.get("official_points_a"), int) and isinstance(web.get("official_points_b"), int)
        method = _norm_method(str(web.get("official_method") or ""))
        c["total_queried"] += 1
        if found:
            c["found_official"] += 1
            c[f"method_{method}"] += 1
        if has_pts:
            c["exact_points"] += 1
        if "Web lookup error:" in str(web.get("source_summary") or ""):
            c["lookup_errors"] += 1

    print("\n=== WAVE 4 IBJJF WEB CATALOG SUMMARY ===", flush=True)
    print(json.dumps(dict(c), indent=2), flush=True)
    print(f"Wrote {len(cached)} rows to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
