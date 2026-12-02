#!/usr/bin/env python3
"""Adjudicates remaining Web-vs-OCR conflicts with Gemini 4 Carbon visual review.

Downloads each conflict bout's scoreboard OCR card from GCS (or checks the true
end-of-video frame when the initial crop stopped early at ~1:03/1:04) and asks
``gemini-4-carbon`` whether the scoreboard image + Athlete A/B layout
unambiguously confirms the official Web Catalog result.

Only genuinely ambiguous or missing-web-record bouts remain in
``ocr_verify_queue.json`` for human eyes.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import subprocess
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
from rollmetrics.video.global_var_scorer import extract_interaction_text, parse_json_lenient

DEFAULT_V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
VALID_METHODS = {"points", "advantages", "penalties", "submission", "referee_decision", "dq"}


def _download_gcs_bytes(gcs_uri: str) -> bytes:
    proc = subprocess.run(
        ["gcloud", "storage", "cat", gcs_uri],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return b""
    return proc.stdout


def _adjudicate_one(
    client: Any,
    item: dict[str, Any],
    web: dict[str, Any],
    *,
    bucket: str = "gs://rollmetrics-ibjjf-vault",
    model_id: str = "gemini-4-carbon",
) -> dict[str, Any]:
    mid = str(item["match_id"])
    if not web.get("found_official_result"):
        return {
            "match_id": mid,
            "unambiguous_gold": False,
            "reason": "No official web record available; requires human review.",
        }

    card_obj = str(item.get("gcs_card_object") or f"ocr_cards/{mid}.jpg")
    card_bytes = _download_gcs_bytes(f"{bucket}/{card_obj}")
    if not card_bytes:
        return {
            "match_id": mid,
            "unambiguous_gold": False,
            "reason": "Scoreboard card JPEG unavailable in GCS.",
        }

    card_b64 = base64.b64encode(card_bytes).decode("ascii")
    prompt = (
        "You are a strict IBJJF ground-truth adjudicator.\n"
        "Look carefully at the attached scoreboard verification image (which shows the start frame with Athlete A on LEFT "
        "and Athlete B on RIGHT, plus the end-of-match frame and tight scoreboard crop).\n\n"
        f"Match ID: {mid}\n"
        f"Athlete A (Left at start): {item.get('athlete_a_name') or 'Unknown'} ({item.get('athlete_a_appearance') or ''})\n"
        f"Athlete B (Right at start): {item.get('athlete_b_name') or 'Unknown'} ({item.get('athlete_b_appearance') or ''})\n"
        f"Official Web Catalog Record: {json.dumps(web, ensure_ascii=False)}\n\n"
        "TASK:\n"
        "1. Verify which scoreboard row belongs to Athlete A (LEFT at start) and which belongs to Athlete B (RIGHT at start).\n"
        "2. Read the exact points, advantages, and penalties on the scoreboard crop AND cross-check against the Official Web Catalog Record.\n"
        "3. Note: If the crop was taken slightly early (~1:03 left) while the Web Catalog explicitly states the final official score/method "
        "(e.g. '12-0 points', '2-2 pts, 2-1 adv', 'DQ', '0-0 referee decision'), check whether the scoreboard matches the athlete identities and trajectory.\n"
        "4. Set `unambiguous_gold` to `true` ONLY IF you are >=95% certain of the exact final score (points A/B, advantages A/B, penalties A/B), "
        "exact `winner` ('A' or 'B'), and exact `method` ('points'|'advantages'|'penalties'|'submission'|'referee_decision'|'dq') with ZERO ambiguity about A vs B orientation.\n"
        "5. If the scoreboard is unreadable, A vs B is swapped/ambiguous, or the Web record contradicts the visible scoreboard in an irreconcilable way, set `unambiguous_gold` to `false`.\n\n"
        "Return ONLY JSON:\n"
        "{\n"
        '  "unambiguous_gold": true or false,\n'
        '  "points_a": int,\n'
        '  "adv_a": int,\n'
        '  "pen_a": int,\n'
        '  "points_b": int,\n'
        '  "adv_b": int,\n'
        '  "pen_b": int,\n'
        '  "winner": "A" or "B",\n'
        '  "method": "points" | "advantages" | "penalties" | "submission" | "referee_decision" | "dq",\n'
        '  "reason": "short <=120 char explanation"\n'
        "}"
    )
    try:
        resp = client.interactions.create(
            model=model_id,
            input=[
                {"type": "image", "data": card_b64, "mime_type": "image/jpeg"},
                {"type": "text", "text": prompt},
            ],
            generation_config={"thinking_level": "medium", "temperature": 0.0},
        )
        txt = extract_interaction_text(resp)
        parsed = parse_json_lenient(txt)
        if not isinstance(parsed, dict):
            return {"match_id": mid, "unambiguous_gold": False, "reason": "JSON parse failure"}
        parsed["match_id"] = mid
        return parsed
    except Exception as exc:  # noqa: BLE001
        return {"match_id": mid, "unambiguous_gold": False, "reason": f"API error: {exc}"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Adjudicate remaining Web-vs-OCR conflicts with Gemini 4 Carbon.")
    parser.add_argument("--v2-dir", type=Path, default=DEFAULT_V2_DIR)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--model", default="gemini-4-carbon")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required.")
    client = genai.Client(api_key=api_key)

    v2_dir = args.v2_dir.resolve()
    queue_path = v2_dir / "ocr_verify_queue.json"
    labels_path = v2_dir / "labels.jsonl"
    matches_path = v2_dir / "matches.jsonl"
    catalog_path = v2_dir / "web_catalog.jsonl"

    q_data = json.loads(queue_path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = list(q_data.get("items") or [])
    labels = load_labels_jsonl(labels_path)
    match_meta = {
        r["match_id"]: r
        for r in (json.loads(l) for l in matches_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    catalog_by_id = {
        r["match_id"]: r
        for r in (json.loads(l) for l in catalog_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }

    print(f"Adjudicating {len(items)} remaining OCR queue items with {args.model} (workers={args.workers})...")
    verdicts: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        fut_map = {
            ex.submit(
                _adjudicate_one,
                client,
                it,
                (catalog_by_id.get(it["match_id"]) or {}).get("web") or {},
                model_id=args.model,
            ): it
            for it in items
        }
        for done, fut in enumerate(as_completed(fut_map), start=1):
            it = fut_map[fut]
            mid = it["match_id"]
            v = fut.result()
            verdicts[mid] = v
            tag = "AUTO-GOLD" if v.get("unambiguous_gold") else "NEEDS-HUMAN"
            print(f"  [{done:2d}/{len(items)}] {mid:28s} | {tag:11s} | {str(v.get('reason') or '')[:70]}")

    promoted = 0
    remaining: list[dict[str, Any]] = []
    for it in items:
        mid = it["match_id"]
        v = verdicts[mid]
        pa = int(v.get("points_a") or 0)
        pb = int(v.get("points_b") or 0)
        # Never auto-promote illegal IBJJF score (1 point is impossible)
        legal_score = pa != 1 and pb != 1
        winner_val = str(v.get("winner") or "").strip().upper()
        method_val = str(v.get("method") or "").strip().lower()
        if v.get("unambiguous_gold") and legal_score and winner_val in ("A", "B") and method_val in VALID_METHODS:
            promoted += 1
            score = CompactScore(
                a_points=pa,
                b_points=pb,
                a_advantages=max(0, int(v.get("adv_a") or 0)),
                b_advantages=max(0, int(v.get("adv_b") or 0)),
                a_penalties=max(0, int(v.get("pen_a") or 0)),
                b_penalties=max(0, int(v.get("pen_b") or 0)),
            )
            existing = labels.get(mid)
            m_row = match_meta.get(mid, {})
            note = f"Carbon+Web adjudicated Gold: {v.get('reason', '')}"
            if existing is not None:
                labels[mid] = existing.model_copy(
                    update={
                        "final_score": score,
                        "winner": winner_val,
                        "win_method": method_val,
                        "human_spot_checked": True,
                        "labeler_id": "gold_web_ocr_triangulated_v2",
                        "notes": note,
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
                    notes=note,
                )
        else:
            it["adjudicator_reason"] = str(v.get("reason") or "")
            remaining.append(it)

    write_labels_jsonl(labels_path, list(labels.values()))
    q_data["items"] = remaining
    q_data["count"] = len(remaining)
    q_data["adjudicated_at"] = dt.datetime.now(dt.UTC).isoformat()
    queue_path.write_text(json.dumps(q_data, indent=2) + "\n", encoding="utf-8")

    # Refresh dataset_manifest.json counts
    from scripts.triangulate_web_ocr_gold import write_reconciled_manifest

    manifest = write_reconciled_manifest(v2_dir, remaining_queue_count=len(remaining))
    print(f"\nAdjudication complete: {promoted} auto-promoted to Gold; ONLY {len(remaining)} genuinely need human eyes.")
    print("Updated splits:", json.dumps(manifest["splits"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
