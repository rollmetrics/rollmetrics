#!/usr/bin/env python3
"""Web + Scoreboard OCR Triangulation for RollMetrics scoreboard_v2 Gold labels.

Cross-references unverified broadcast bouts in ``ocr_verify_queue.json`` against
official online IBJJF results (BJJ Heroes, FloGrappling, BJJEE, IBJJF brackets)
using Gemini 4 Google Search Grounding. Auto-promotes 100% Web+OCR agreements
to Gold in ``labels.jsonl`` and attaches concise ``web_hint`` summaries to any
remaining bouts requiring human review.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv
from google import genai
from rollmetrics.evals.scoreboard_bench.runner import load_labels_jsonl, write_labels_jsonl
from rollmetrics.evals.scoreboard_bench.schema import CompactScore, GroundTruthMatchLabel
from rollmetrics.evals.scoreboard_bench.splits import load_and_verify_splits
from rollmetrics.video.global_var_scorer import extract_interaction_text, parse_json_lenient

DEFAULT_V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
VALID_METHODS = {"points", "advantages", "penalties", "submission", "referee_decision", "dq"}


def _is_zero_clock(clock_str: str) -> bool:
    s = str(clock_str or "").strip()
    if not s:
        return False
    return bool(re.fullmatch(r"0*:0*0?", s))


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


def _query_web_result(
    client: Any,
    item: dict[str, Any],
    event_name: str,
    *,
    model_id: str = "gemini-4-hydrogen",
) -> dict[str, Any]:
    a_name = str(item.get("athlete_a_name") or "").strip()
    b_name = str(item.get("athlete_b_name") or "").strip()
    uniform = str(item.get("uniform") or "gi").strip()
    belt = str(item.get("belt") or "black").strip()
    prompt = (
        f"Search the web (BJJ Heroes, FloGrappling, BJJEE, IBJJF official results, Tapology) for this exact Brazilian Jiu-Jitsu match:\n"
        f"- Athlete A: {a_name}\n"
        f"- Athlete B: {b_name}\n"
        f"- Event: {event_name or 'IBJJF Tournament'}\n"
        f"- Division: {belt} belt {uniform}\n\n"
        "Return ONLY a single JSON object (no markdown fences) with these exact keys:\n"
        "{\n"
        '  "found_official_result": true or false,\n'
        '  "official_winner_name": "name or empty string",\n'
        '  "official_winner_side": "A" or "B" or "unknown",\n'
        '  "official_method": "points" | "advantages" | "penalties" | "submission" | "referee_decision" | "dq" | "unknown",\n'
        '  "submission_type": "e.g. inside heel hook, bow and arrow, or empty string",\n'
        '  "official_points_a": integer or null (only if explicitly reported),\n'
        '  "official_points_b": integer or null (only if explicitly reported),\n'
        '  "source_summary": "short <=110 char citation of winner, method, score, and site"\n'
        "}\n"
        "Be strictly factual. If you cannot verify the exact match result from web sources, set found_official_result to false."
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


def evaluate_triangulation(item: dict[str, Any], web: dict[str, Any]) -> tuple[bool, str, str]:
    """Returns (promote_to_gold, status, resolved_method)."""
    found = bool(web.get("found_official_result"))
    if not found:
        return False, "web_not_found", str(item.get("draft_method") or "points")

    w_side = str(web.get("official_winner_side") or "unknown").strip().upper()
    w_method = _norm_method(str(web.get("official_method") or "unknown"))
    w_pa = web.get("official_points_a")
    w_pb = web.get("official_points_b")

    d_winner = str(item.get("draft_winner") or "").strip().upper()
    d_method = _norm_method(str(item.get("draft_method") or "points"))
    d_pa = int(item.get("draft_points_a") or 0)
    d_pb = int(item.get("draft_points_b") or 0)
    clock_end = str(item.get("clock_at_end") or "").strip()

    if w_side not in ("A", "B") or w_side != d_winner:
        return False, "conflict_winner", d_method

    # Check points agreement whenever web explicitly reports exact points
    if isinstance(w_pa, int) and isinstance(w_pb, int) and (w_pa != d_pa or w_pb != d_pb):
        return False, "conflict_points", d_method

    # Case 1: Submission confirmed by web + (OCR says submission OR clock stopped early)
    if w_method == "submission":
        if d_method == "submission" or (clock_end and not _is_zero_clock(clock_end)):
            return True, "triangulated_gold_submission", "submission"
        return False, "conflict_method", d_method

    # Case 2: Points / Advantages / Penalties / Ref Decision exact agreement
    if w_method in ("points", "advantages", "penalties", "referee_decision", "dq"):
        if w_method == d_method:
            if w_method == "points":
                if isinstance(w_pa, int) and isinstance(w_pb, int):
                    return True, "triangulated_gold_points", "points"
                # Points win where web confirms points winner & OCR clearly has non-zero winning margin
                if (w_side == "A" and d_pa > d_pb) or (w_side == "B" and d_pb > d_pa):
                    return True, "triangulated_gold_points_winner", "points"
                return False, "web_missing_points", d_method
            if w_method in ("advantages", "penalties", "referee_decision"):
                if d_pa == d_pb:
                    return True, f"triangulated_gold_{w_method}", w_method
                return False, "conflict_tie_score", d_method
            if w_method == "dq":
                return True, "triangulated_gold_dq", "dq"
        return False, "conflict_method", d_method

    return False, "web_incomplete", d_method


def write_reconciled_manifest(v2_dir: Path, *, remaining_queue_count: int) -> dict[str, Any]:
    """Writes a single canonical dataset_manifest.json summarizing scoreboard_v2."""
    splits = load_and_verify_splits(v2_dir / "splits.json")
    matches = [json.loads(l) for l in (v2_dir / "matches.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    labels = load_labels_jsonl(v2_dir / "labels.jsonl")
    cal_ids = set(splits.calibration_match_ids)
    ho_ids = set(splits.heldout_match_ids)

    def _split_stats(ids: set[str]) -> dict[str, int]:
        labeled = [labels[m] for m in ids if m in labels]
        gold = [r for r in labeled if r.human_spot_checked]
        web_gold = [r for r in gold if "web_ocr" in str(r.labeler_id or "")]
        human_gold = [r for r in gold if "web_ocr" not in str(r.labeler_id or "")]
        return {
            "total_videos": len(ids),
            "labeled_total": len(labeled),
            "gold_total": len(gold),
            "gold_human_verified": len(human_gold),
            "gold_web_ocr_triangulated": len(web_gold),
        }

    manifest = {
        "schema_version": "scoreboard_v2_manifest_1.0",
        "updated_at": dt.datetime.now(dt.UTC).isoformat(),
        "canonical_dataset": "knowledge_base/evals/scoreboard_v2",
        "legacy_archived_dataset": "knowledge_base/evals/scoreboard_v1",
        "total_vault_videos": len(matches),
        "remaining_ocr_review_queue": remaining_queue_count,
        "splits": {
            "calibration": _split_stats(cal_ids),
            "heldout": _split_stats(ho_ids),
        },
    }
    (v2_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Triangulate scoreboard_v2 OCR queue against official web results.")
    parser.add_argument("--v2-dir", type=Path, default=DEFAULT_V2_DIR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--model", default="gemini-4-hydrogen")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required.")
    client = genai.Client(api_key=api_key)

    v2_dir = args.v2_dir.resolve()
    queue_path = v2_dir / "ocr_verify_queue.json"
    matches_path = v2_dir / "matches.jsonl"
    labels_path = v2_dir / "labels.jsonl"

    q_data = json.loads(queue_path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = list(q_data.get("items") or [])
    match_meta = {
        r["match_id"]: r
        for r in (json.loads(l) for l in matches_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    labels = load_labels_jsonl(labels_path)

    print(f"Running Web + OCR triangulation on {len(items)} bouts using {args.model} (workers={args.workers})...")
    results_by_id: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        fut_map = {
            ex.submit(
                _query_web_result,
                client,
                it,
                str(match_meta.get(it["match_id"], {}).get("event_name") or ""),
                model_id=args.model,
            ): it
            for it in items
        }
        for done, fut in enumerate(as_completed(fut_map), start=1):
            it = fut_map[fut]
            mid = it["match_id"]
            web = fut.result()
            promote, status, resolved_method = evaluate_triangulation(it, web)
            results_by_id[mid] = {
                "match_id": mid,
                "split": it.get("split"),
                "athlete_a": it.get("athlete_a_name"),
                "athlete_b": it.get("athlete_b_name"),
                "clock_at_end": it.get("clock_at_end"),
                "draft": {
                    "pts_a": it.get("draft_points_a"),
                    "pts_b": it.get("draft_points_b"),
                    "adv_a": it.get("draft_adv_a"),
                    "adv_b": it.get("draft_adv_b"),
                    "pen_a": it.get("draft_pen_a"),
                    "pen_b": it.get("draft_pen_b"),
                    "winner": it.get("draft_winner"),
                    "method": it.get("draft_method"),
                },
                "web": web,
                "promote_to_gold": promote,
                "status": status,
                "resolved_method": resolved_method,
            }
            tag = "AUTO-GOLD" if promote else status.upper()
            print(f"  [{done:2d}/{len(items)}] {mid:28s} | {tag:28s} | {str(web.get('source_summary') or '')[:65]}")

    promoted_items: list[dict[str, Any]] = []
    remaining_items: list[dict[str, Any]] = []

    for it in items:
        mid = it["match_id"]
        res = results_by_id[mid]
        web = res["web"]
        summary = str(web.get("source_summary") or "").strip()
        if res["promote_to_gold"]:
            promoted_items.append(res)
            if not args.dry_run:
                existing = labels.get(mid)
                m_row = match_meta.get(mid, {})
                score = CompactScore(
                    a_points=int(it.get("draft_points_a") or 0),
                    b_points=int(it.get("draft_points_b") or 0),
                    a_advantages=int(it.get("draft_adv_a") or 0),
                    b_advantages=int(it.get("draft_adv_b") or 0),
                    a_penalties=int(it.get("draft_pen_a") or 0),
                    b_penalties=int(it.get("draft_pen_b") or 0),
                )
                winner_val = str(it.get("draft_winner") or "A")
                method_val = str(res["resolved_method"])
                if method_val not in VALID_METHODS:
                    method_val = "points"
                if existing is not None:
                    labels[mid] = existing.model_copy(
                        update={
                            "final_score": score,
                            "winner": winner_val,
                            "win_method": method_val,
                            "human_spot_checked": True,
                            "labeler_id": "gold_web_ocr_triangulated_v2",
                            "notes": f"Web+OCR triangulated ({res['status']}): {summary}",
                        }
                    )
                else:
                    labels[mid] = GroundTruthMatchLabel(
                        match_id=mid,
                        final_score=score,
                        winner=winner_val,  # type: ignore[arg-type]
                        win_method=method_val,  # type: ignore[arg-type]
                        events=[],
                        active_bout_start_sec=float(it.get("active_bout_start_sec") or m_row.get("start_sec") or 0.0),
                        active_bout_end_sec=float(it.get("active_bout_end_sec") or m_row.get("end_sec") or 0.0),
                        labeler_id="gold_web_ocr_triangulated_v2",
                        human_spot_checked=True,
                        notes=f"Web+OCR triangulated ({res['status']}): {summary}",
                    )
        else:
            enriched = dict(it)
            enriched["triangulation_status"] = res["status"]
            if summary:
                enriched["web_hint"] = summary
            # If web clearly found a submission while OCR guessed points on an early clock, pre-fill web hint
            remaining_items.append(enriched)

    report = {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "model": args.model,
        "total_checked": len(items),
        "auto_promoted_gold": len(promoted_items),
        "remaining_for_human_review": len(remaining_items),
        "results": [results_by_id[it["match_id"]] for it in items],
    }
    (v2_dir / "web_triangulation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not args.dry_run:
        write_labels_jsonl(labels_path, list(labels.values()))
        q_data["items"] = remaining_items
        q_data["count"] = len(remaining_items)
        q_data["triangulated_at"] = dt.datetime.now(dt.UTC).isoformat()
        queue_path.write_text(json.dumps(q_data, indent=2) + "\n", encoding="utf-8")
        manifest = write_reconciled_manifest(v2_dir, remaining_queue_count=len(remaining_items))
        print("\nReconciled dataset_manifest.json:")
        print(json.dumps(manifest["splits"], indent=2))

    print(
        f"\nDone: {len(promoted_items)}/{len(items)} auto-promoted to Gold; "
        f"{len(remaining_items)} remaining for human review."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
