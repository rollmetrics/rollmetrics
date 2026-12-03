#!/usr/bin/env python3
"""Attaches clickable online reference URLs to every match in the RollMetrics dataset.

Queries Gemini 4 Hydrogen with Google Search Grounding for matches that have
official web results (or haven't been URL-resolved yet), extracts the grounded
citation URLs from ``resp.steps`` / ``output_text``, resolves any
``vertexaisearch.cloud.google.com/grounding-api-redirect/...`` redirect via a
fast non-body HEAD request to obtain the clean canonical URL (e.g.
``bjjheroes.com``, ``flograppling.com``, ``ibjjfdb.com``, ``bjjee.com``), and
writes resumable JSONL to ``knowledge_base/evals/scoreboard_v2/reference_urls.jsonl``.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv
from google import genai

DEFAULT_V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
URL_RE = re.compile(r"https?://[^\s\"'<>\]\)]+")


def _resolve_redirect(url: str, http_client: httpx.Client) -> str:
    clean = url.rstrip(".,;:)")
    if "vertexaisearch.cloud.google.com/grounding-api-redirect/" not in clean:
        return clean
    with contextlib.suppress(Exception):
        r = http_client.head(clean, follow_redirects=False, timeout=6.0)
        loc = r.headers.get("location")
        if loc and loc.startswith("http"):
            return loc
        r2 = http_client.get(clean, follow_redirects=False, timeout=6.0)
        loc2 = r2.headers.get("location")
        if loc2 and loc2.startswith("http"):
            return loc2
    return clean


def _extract_grounding_refs(resp_dict: dict[str, Any], http_client: httpx.Client) -> list[dict[str, str]]:
    """Extracts and resolves unique reference URLs + titles from Interactions API steps."""
    raw_refs: list[tuple[str, str]] = []
    for step in resp_dict.get("steps") or []:
        if not isinstance(step, dict):
            continue
        results = step.get("result") or step.get("results") or []
        if isinstance(results, dict):
            results = results.get("results") or results.get("items") or [results]
        if isinstance(results, list):
            for item in results:
                if not isinstance(item, dict):
                    continue
                u = str(item.get("url") or item.get("uri") or "").strip()
                t = str(item.get("title") or "").strip()
                if u.startswith("http"):
                    raw_refs.append((t, u))

    # Also scan output_text for any explicit URLs
    out_txt = str(resp_dict.get("output_text") or "")
    for u in URL_RE.findall(out_txt):
        raw_refs.append(("", u))

    seen: set[str] = set()
    resolved: list[dict[str, str]] = []
    for title, raw_u in raw_refs:
        if len(resolved) >= 4:
            break
        final_u = _resolve_redirect(raw_u, http_client)
        if not final_u.startswith("http") or final_u in seen:
            continue
        seen.add(final_u)
        domain = re.sub(r"^https?://(www\.)?", "", final_u).split("/")[0]
        resolved.append({"title": title or domain, "url": final_u})
    return resolved


def _lookup_one(
    client: Any,
    http_client: httpx.Client,
    row: dict[str, Any],
    *,
    model_id: str = "gemini-4-hydrogen",
) -> dict[str, Any]:
    mid = str(row["match_id"])
    a_name = str(row.get("athlete_a") or "").strip()
    b_name = str(row.get("athlete_b") or "").strip()
    event_name = str(row.get("event_name") or "IBJJF Tournament").strip()
    prompt = (
        f"Find the official online reference page (BJJ Heroes, IBJJF / bjjcompsystem, FloGrappling, BJJEE, or Tapology) "
        f"for the BJJ match: {a_name} vs {b_name} ({event_name}). "
        f"Return a 1-sentence confirmation of the winner/method/score."
    )
    try:
        resp = client.interactions.create(
            model=model_id,
            input=prompt,
            tools=[{"type": "google_search"}],
            generation_config={"thinking_level": "low", "temperature": 0.0},
        )
        refs = _extract_grounding_refs(resp.model_dump(), http_client)
        return {
            "match_id": mid,
            "reference_urls": refs,
            "queried_at": dt.datetime.now(dt.UTC).isoformat(),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "match_id": mid,
            "reference_urls": [],
            "error": str(exc)[:160],
            "queried_at": dt.datetime.now(dt.UTC).isoformat(),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Resolve clickable online reference URLs for RollMetrics matches.")
    parser.add_argument("--v2-dir", type=Path, default=DEFAULT_V2_DIR)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--scope", choices=["v2", "all"], default="v2")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required.")
    client = genai.Client(api_key=api_key)

    v2_dir = args.v2_dir.resolve()
    out_path = v2_dir / "reference_urls.jsonl"

    existing: dict[str, dict[str, Any]] = {}
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if mid := obj.get("match_id"):
                    existing[str(mid)] = obj

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    sources = [v2_dir / "web_catalog.jsonl"]
    if args.scope == "all" and (v2_dir / "wave4_ibjjf_web_catalog.jsonl").is_file():
        sources.append(v2_dir / "wave4_ibjjf_web_catalog.jsonl")

    for src in sources:
        if not src.is_file():
            continue
        for ln in src.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            mid = str(r.get("match_id") or "")
            if not mid or mid in seen_ids:
                continue
            seen_ids.add(mid)
            if (r.get("web") or {}).get("found_official_result"):
                rows.append(r)

    todo = [r for r in rows if str(r["match_id"]) not in existing]
    print(f"[attach_reference_urls] scope={args.scope} total_with_web={len(rows)} cached={len(existing)} todo={len(todo)}")

    if todo:
        with (
            httpx.Client(headers={"User-Agent": "RollMetrics-Dataset-Curator/1.0"}) as http_client,
            ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex,
            out_path.open("a", encoding="utf-8") as fh,
        ):
            fut_map = {ex.submit(_lookup_one, client, http_client, r): r for r in todo}
            for done, fut in enumerate(as_completed(fut_map), start=1):
                res = fut.result()
                existing[str(res["match_id"])] = res
                fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                fh.flush()
                if done % 25 == 0 or done == len(todo):
                    with_urls = sum(1 for v in existing.values() if v.get("reference_urls"))
                    print(f"  [{done:3d}/{len(todo)}] total_with_urls={with_urls}/{len(existing)}")

    with_urls = sum(1 for v in existing.values() if v.get("reference_urls"))
    print(f"Done: {with_urls}/{len(existing)} matches have resolved clickable online reference URLs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
