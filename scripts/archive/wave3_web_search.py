#!/usr/bin/env python3
"""Wave 3 Web Catalog ground-truth search for untapped broadcast matches.

Queries ``data/runtime/encyclopedia/catalog.sqlite`` for all untapped
``FloGrappling`` and ``YouTube_ColoredBelt`` matches (filtering out compilations
and ``Unknown`` vs ``Unknown`` rows), then runs Gemini 4 Hydrogen with Google
Search Grounding to collect official IBJJF / BJJ Heroes / FloGrappling / BJJEE
results into ``knowledge_base/evals/scoreboard_v2/wave3_web_catalog.jsonl``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sqlite3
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
from rollmetrics.video.global_var_scorer import extract_interaction_text, parse_json_lenient

DEFAULT_CATALOG_DB = REPO_ROOT / "data" / "runtime" / "encyclopedia" / "catalog.sqlite"
DEFAULT_V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
TARGET_SOURCES = ("FloGrappling", "YouTube_ColoredBelt")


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


def load_untapped_matches(catalog_db: Path, existing_matches_path: Path) -> list[dict[str, Any]]:
    existing_vids = {
        str(json.loads(line)["video_id"])
        for line in existing_matches_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    conn = sqlite3.connect(str(catalog_db))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT * FROM matches WHERE source IN ('FloGrappling', 'YouTube_ColoredBelt') ORDER BY source, match_id"
        ).fetchall()
    finally:
        conn.close()

    candidates: list[dict[str, Any]] = []
    seen_vids: set[str] = set()
    for r in rows:
        d = dict(r)
        vid = str(d.get("video_id") or "").strip()
        if not vid or vid in existing_vids or vid in seen_vids:
            continue
        if _is_compilation_or_unknown(d):
            continue
        seen_vids.add(vid)
        candidates.append(d)
    return candidates


def _query_match_web(
    client: Any,
    match_row: dict[str, Any],
    *,
    model_id: str = "gemini-4-hydrogen",
) -> dict[str, Any]:
    a_name = str(match_row.get("athlete_a") or "").strip()
    b_name = str(match_row.get("athlete_b") or "").strip()
    event_name = str(match_row.get("event_name") or "IBJJF Tournament").strip()
    title_raw = str(match_row.get("title_raw") or "").strip()
    uniform = str(match_row.get("uniform") or "gi").strip()
    belt = str(match_row.get("belt") or "black").strip()
    age_div = str(match_row.get("age_division") or "adult").strip()
    prompt = (
        "Search the web (IBJJF official results / bjjcompsystem, BJJ Heroes, FloGrappling, BJJEE, Tapology, YouTube) "
        "for this exact Brazilian Jiu-Jitsu match:\n"
        f"- Athlete A: {a_name}\n"
        f"- Athlete B: {b_name}\n"
        f"- Event: {event_name}\n"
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Wave 3 Web Catalog search on untapped broadcast matches.")
    parser.add_argument("--catalog-db", type=Path, default=DEFAULT_CATALOG_DB)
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
    out_path = v2_dir / "wave3_web_catalog.jsonl"
    candidates = load_untapped_matches(args.catalog_db.resolve(), v2_dir / "matches.jsonl")

    cached: dict[str, dict[str, Any]] = {}
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if mid := obj.get("match_id"):
                    cached[str(mid)] = obj

    todo = [m for m in candidates if str(m["match_id"]) not in cached]
    print(f"Wave 3 Web Search: {len(candidates)} untapped candidates, {len(cached)} cached, {len(todo)} remaining.")

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            fut_map = {ex.submit(_query_match_web, client, m, model_id=args.model): m for m in todo}
            for done, fut in enumerate(as_completed(fut_map), start=1):
                m = fut_map[fut]
                mid = str(m["match_id"])
                web = fut.result()
                cached[mid] = {
                    "match_id": mid,
                    "video_id": str(m.get("video_id") or ""),
                    "source": str(m.get("source") or ""),
                    "source_prefix": mid.split("-")[0],
                    "athlete_a": str(m.get("athlete_a") or ""),
                    "athlete_b": str(m.get("athlete_b") or ""),
                    "event_name": str(m.get("event_name") or ""),
                    "title_raw": str(m.get("title_raw") or ""),
                    "web": web,
                    "queried_at": dt.datetime.now(dt.UTC).isoformat(),
                }
                if done % 10 == 0 or done == len(todo):
                    found_so_far = sum(1 for v in cached.values() if v.get("web", {}).get("found_official_result"))
                    print(f"  [{done:2d}/{len(todo)}] found={found_so_far}/{len(cached)}", flush=True)

    ordered = [cached[str(m["match_id"])] for m in candidates if str(m["match_id"]) in cached]
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n",
        encoding="utf-8",
    )

    by_src: dict[str, Counter[str]] = {}
    for r in ordered:
        src = str(r.get("source_prefix") or "other")
        web = r.get("web") or {}
        found = bool(web.get("found_official_result"))
        has_pts = isinstance(web.get("official_points_a"), int) and isinstance(web.get("official_points_b"), int)
        is_sub = _norm_method(str(web.get("official_method") or "")) == "submission"
        c = by_src.setdefault(src, Counter())
        c["total"] += 1
        if found:
            c["found"] += 1
        if has_pts:
            c["exact_points"] += 1
        if is_sub and found:
            c["submissions"] += 1

    print("\n=== WAVE 3 WEB CATALOG SUMMARY ===")
    print(json.dumps({k: dict(v) for k, v in sorted(by_src.items())}, indent=2))
    print(f"Wrote {len(ordered)} rows to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
