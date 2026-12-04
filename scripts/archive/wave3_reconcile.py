#!/usr/bin/env python3
"""Wave 3 Web + OCR triangulation and canonical scoreboard_v2 reconciliation.

Merges newly ingested Wave 3 matches (``wave3_candidates.jsonl``), Wave 3 OCR
drafts (``wave3_ocr_drafts.json``), and Wave 3 Web Catalog results
(``wave3_web_catalog.jsonl``) into the canonical ``scoreboard_v2`` dataset:

1. Appends new matches to ``matches.jsonl`` and deterministically assigns them
   to ``calibration`` (~30%) vs ``heldout`` (~70%) in ``splits.json`` without
   ever altering any existing match's split or allowing ``video_id`` overlap.
2. Runs strict Web + OCR triangulation (with unambiguous A/B orientation check):
   - Auto-promotes 100% Web + OCR agreements to Gold in ``labels.jsonl``
     (``human_spot_checked=True``, ``labeler_id="gold_web_ocr_triangulated_v2"``).
   - Appends remaining items (Web-prefilled when official web data exists) to
     ``ocr_verify_queue.json``.
3. Merges Wave 3 web lookup rows into ``web_catalog.jsonl`` and regenerates
   ``dataset_manifest.json`` and ``manifest.json``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.evals.scoreboard_bench.runner import load_labels_jsonl, write_labels_jsonl
from rollmetrics.evals.scoreboard_bench.schema import (
    CompactScore,
    GroundTruthMatchLabel,
    MatchManifestEntry,
    ScoreboardSplitManifest,
)
from rollmetrics.evals.scoreboard_bench.splits import (
    assert_no_noncommercial_vicos_in_manifest,
    compute_splits_content_hash,
    load_and_verify_splits,
    write_splits_manifest,
)

DEFAULT_V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
VALID_METHODS = {"points", "advantages", "penalties", "submission", "referee_decision", "dq"}
VALID_BELTS = {"white", "blue", "purple", "brown", "black"}
VALID_UNIFORMS = {"gi", "nogi"}
VALID_AGE_DIVS = {"juvenile", "adult", "master"}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_zero_clock(clock_str: str) -> bool:
    s = str(clock_str or "").strip()
    if not s:
        return False
    return bool(re.fullmatch(r"0*:0*0?", s))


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


def _name_tokens(name: str) -> set[str]:
    norm = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
    tokens = re.findall(r"[a-z]{2,}", norm.lower())
    stop = {"vs", "jr", "sr", "de", "da", "do", "dos", "das", "full", "match", "final", "absolute"}
    return {t for t in tokens if t not in stop}


def _name_overlap(a: str, b: str) -> float:
    ta, tb = _name_tokens(a), _name_tokens(b)
    if not ta or not tb:
        return 0.0
    matched = 0
    for tok_a in ta:
        if tok_a in tb or any(
            len(tok_a) >= 4 and len(tok_b) >= 4 and (tok_a.startswith(tok_b) or tok_b.startswith(tok_a))
            for tok_b in tb
        ):
            matched += 1
    return matched / min(len(ta), len(tb))


def _align_web_to_ocr_sides(
    ocr_item: dict[str, Any],
    web_entry: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Flips web A/B fields if OCR scoreboard A/B is unambiguously swapped vs catalog A/B."""
    web = dict(web_entry.get("web") or {})
    cat_a = str(web_entry.get("athlete_a") or "")
    cat_b = str(web_entry.get("athlete_b") or "")
    ocr_a = str(ocr_item.get("athlete_a_name") or "")
    ocr_b = str(ocr_item.get("athlete_b_name") or "")

    direct = _name_overlap(cat_a, ocr_a) + _name_overlap(cat_b, ocr_b)
    swapped = _name_overlap(cat_a, ocr_b) + _name_overlap(cat_b, ocr_a)

    if (swapped >= 0.8 and swapped > direct + 0.4) or (swapped >= 0.5 and direct == 0.0):
        w_side = str(web.get("official_winner_side") or "unknown").strip().upper()
        if w_side == "A":
            web["official_winner_side"] = "B"
        elif w_side == "B":
            web["official_winner_side"] = "A"
        web["official_points_a"], web["official_points_b"] = (
            web.get("official_points_b"),
            web.get("official_points_a"),
        )
        web["official_adv_a"], web["official_adv_b"] = (
            web.get("official_adv_b"),
            web.get("official_adv_a"),
        )
        return web, True
    return web, False


def evaluate_triangulation(item: dict[str, Any], web: dict[str, Any]) -> tuple[bool, str, str]:
    """Strict Web + OCR triangulation matching scripts/triangulate_web_ocr_gold.py."""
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

    if d_pa == 1 or d_pb == 1 or d_pa < 0 or d_pb < 0:
        return False, "illegal_ibjjf_points", d_method

    if w_side not in ("A", "B") or w_side != d_winner:
        return False, "conflict_winner", d_method

    if isinstance(w_pa, int) and isinstance(w_pb, int) and (w_pa != d_pa or w_pb != d_pb):
        return False, "conflict_points", d_method

    if w_method == "submission":
        if d_method == "submission" or (clock_end and not _is_zero_clock(clock_end)):
            return True, "triangulated_gold_submission", "submission"
        return False, "conflict_method", d_method

    if w_method in ("points", "advantages", "penalties", "referee_decision", "dq"):
        if w_method == d_method:
            if w_method == "points":
                if isinstance(w_pa, int) and isinstance(w_pb, int):
                    return True, "triangulated_gold_points", "points"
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


def _coerce_match_entry(raw: dict[str, Any], ocr_item: dict[str, Any] | None = None) -> MatchManifestEntry:
    belt = str(raw.get("belt") or (ocr_item or {}).get("belt") or "black").strip().lower()
    if belt not in VALID_BELTS:
        belt = "black"
    uniform = str(raw.get("uniform") or (ocr_item or {}).get("uniform") or "gi").strip().lower()
    if uniform not in VALID_UNIFORMS:
        uniform = "nogi" if "no-gi" in uniform or "nogi" in uniform else "gi"
    age_div = str(raw.get("age_division") or "adult").strip().lower()
    if age_div not in VALID_AGE_DIVS:
        age_div = "adult"

    start_sec = max(0.0, float(raw.get("start_sec") or 0.0))
    end_sec = float(raw.get("end_sec") or raw.get("duration_sec") or (ocr_item or {}).get("duration_sec") or 300.0)
    if end_sec <= start_sec:
        end_sec = start_sec + 300.0

    app_a = str(
        (ocr_item or {}).get("athlete_a_appearance")
        or raw.get("athlete_a_appearance")
        or ("Dark Rashguard" if uniform == "nogi" else "Blue Gi")
    ).strip()
    app_b = str(
        (ocr_item or {}).get("athlete_b_appearance")
        or raw.get("athlete_b_appearance")
        or ("Light Rashguard" if uniform == "nogi" else "White Gi")
    ).strip()

    cand_a = str(raw.get("athlete_a") or (ocr_item or {}).get("athlete_a_name") or "Athlete A")
    cand_b = str(raw.get("athlete_b") or (ocr_item or {}).get("athlete_b_name") or "Athlete B")
    if ocr_item:
        ocr_a = str(ocr_item.get("athlete_a_name") or "")
        ocr_b = str(ocr_item.get("athlete_b_name") or "")
        direct = _name_overlap(cand_a, ocr_a) + _name_overlap(cand_b, ocr_b)
        swapped = _name_overlap(cand_a, ocr_b) + _name_overlap(cand_b, ocr_a)
        if (swapped >= 0.8 and swapped > direct + 0.4) or (swapped >= 0.5 and direct == 0.0):
            cand_a, cand_b = cand_b, cand_a

    return MatchManifestEntry(
        match_id=str(raw["match_id"]),
        video_id=str(raw["video_id"]),
        url=str(raw.get("url") or f"https://www.youtube.com/watch?v={raw['video_id']}"),
        start_sec=start_sec,
        end_sec=end_sec,
        athlete_a=cand_a,
        athlete_b=cand_b,
        athlete_a_appearance=app_a,
        athlete_b_appearance=app_b,
        division=str(raw.get("division") or f"{age_div} {belt}"),
        belt=belt,  # type: ignore[arg-type]
        uniform=uniform,  # type: ignore[arg-type]
        age_division=age_div,  # type: ignore[arg-type]
        source=str(raw.get("source") or "FloGrappling"),
        event_name=str(raw.get("event_name") or "IBJJF Championship"),
        event_group=str(raw.get("event_group") or ""),
        overlay_preset=str(raw.get("overlay_preset") or "flograppling_lower_bar"),
        license_note=(
            "Public YouTube reference metadata only; raw and masked clips stored privately in "
            "gs://rollmetrics-ibjjf-vault."
        ),
    )


def _extend_splits_preserving_existing(
    existing_splits: ScoreboardSplitManifest,
    all_entries: list[MatchManifestEntry],
    new_entries: list[MatchManifestEntry],
    matches_sha256: str,
) -> ScoreboardSplitManifest:
    """Deterministically assigns new_entries to calibration (~30%) vs heldout (~70%).

    NEVER alters any existing match's split and guarantees zero video_id overlap.
    """
    cal_ids = set(existing_splits.calibration_match_ids)
    held_ids = set(existing_splits.heldout_match_ids)
    cal_vids = set(existing_splits.calibration_video_ids)
    held_vids = set(existing_splits.heldout_video_ids)

    # Map existing event group keys to their split to avoid splitting shared events if possible
    existing_group_split: dict[str, str] = {}
    for entry in all_entries:
        if entry.match_id in cal_ids:
            existing_group_split[entry.split_group_key()] = "calibration"
        elif entry.match_id in held_ids:
            existing_group_split.setdefault(entry.split_group_key(), "heldout")

    groups: dict[str, list[MatchManifestEntry]] = defaultdict(list)
    for entry in new_entries:
        if entry.match_id in cal_ids or entry.match_id in held_ids:
            continue
        if entry.video_id in cal_vids or entry.video_id in held_vids:
            raise RuntimeError(f"Duplicate video_id already present in splits.json: {entry.video_id}")
        groups[entry.split_group_key()].append(entry)

    benchmark_id = existing_splits.benchmark_id
    ratio = existing_splits.calibration_ratio_target
    ordered_keys = sorted(
        groups.keys(),
        key=lambda gk: hashlib.sha256(f"{benchmark_id}::wave3::{gk}".encode()).hexdigest(),
    )

    new_cal_count = 0
    new_total = sum(len(v) for v in groups.values())
    target_new_cal = round(new_total * ratio)

    for gk in ordered_keys:
        grp = groups[gk]
        # Deterministic ~30% calibration target for new groups
        assign_cal = new_cal_count < target_new_cal and (
            abs((new_cal_count + len(grp)) - target_new_cal) <= abs(new_cal_count - target_new_cal) + 1
        )
        for entry in grp:
            if assign_cal:
                cal_ids.add(entry.match_id)
                cal_vids.add(entry.video_id)
                new_cal_count += 1
            else:
                held_ids.add(entry.match_id)
                held_vids.add(entry.video_id)

    overlap_mids = cal_ids & held_ids
    overlap_vids = cal_vids & held_vids
    if overlap_mids or overlap_vids:
        raise RuntimeError(f"Split overlap detected: match_ids={overlap_mids}, video_ids={overlap_vids}")

    sorted_cal_ids = sorted(cal_ids)
    sorted_held_ids = sorted(held_ids)
    content_sha = compute_splits_content_hash(sorted_cal_ids, sorted_held_ids, benchmark_id=benchmark_id)

    return ScoreboardSplitManifest(
        benchmark_id=benchmark_id,
        split_unit=existing_splits.split_unit,
        calibration_ratio_target=ratio,
        total_matches=len(sorted_cal_ids) + len(sorted_held_ids),
        calibration_count=len(sorted_cal_ids),
        heldout_count=len(sorted_held_ids),
        calibration_match_ids=sorted_cal_ids,
        heldout_match_ids=sorted_held_ids,
        calibration_video_ids=sorted(cal_vids),
        heldout_video_ids=sorted(held_vids),
        matches_sha256=matches_sha256,
        splits_content_sha256=content_sha,
    )


def _prefill_queue_item(item: dict[str, Any], web: dict[str, Any], status: str) -> dict[str, Any]:
    enriched = dict(item)
    enriched["triangulation_status"] = status
    summary = str(web.get("source_summary") or "").strip()
    if summary:
        enriched["web_hint"] = summary
    if not web.get("found_official_result"):
        return enriched

    w_side = str(web.get("official_winner_side") or "unknown").strip().upper()
    w_method = _norm_method(str(web.get("official_method") or "unknown"))
    changed = False
    if w_side in ("A", "B") and enriched.get("draft_winner") != w_side:
        enriched["draft_winner"] = w_side
        changed = True
    if w_method in VALID_METHODS and enriched.get("draft_method") != w_method:
        enriched["draft_method"] = w_method
        changed = True
    w_pa = web.get("official_points_a")
    w_pb = web.get("official_points_b")
    if (
        isinstance(w_pa, int)
        and isinstance(w_pb, int)
        and (enriched.get("draft_points_a") != w_pa or enriched.get("draft_points_b") != w_pb)
    ):
        enriched["draft_points_a"] = w_pa
        enriched["draft_points_b"] = w_pb
        changed = True
    w_aa = web.get("official_adv_a")
    w_ab = web.get("official_adv_b")
    if isinstance(w_aa, int) and isinstance(w_ab, int):
        enriched["draft_adv_a"] = w_aa
        enriched["draft_adv_b"] = w_ab
        changed = True
    if changed:
        enriched["web_prefilled"] = True
    return enriched


def _load_ocr_drafts(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("items", "drafts", "results"):
            if isinstance(raw.get(key), list):
                return raw[key]
    raise ValueError(f"Unsupported wave3_ocr_drafts.json structure at {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Reconcile Wave 3 candidates, OCR drafts, and Web Catalog into scoreboard_v2.")
    parser.add_argument("--v2-dir", type=Path, default=DEFAULT_V2_DIR)
    parser.add_argument("--exclude-match-ids", nargs="*", default=["flograppling-t_gvyGGU1tg"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    excluded_ids = {str(x).strip() for x in (args.exclude_match_ids or []) if str(x).strip()}

    v2_dir = args.v2_dir.resolve()
    matches_path = v2_dir / "matches.jsonl"
    splits_path = v2_dir / "splits.json"
    labels_path = v2_dir / "labels.jsonl"
    web_cat_path = v2_dir / "web_catalog.jsonl"
    queue_path = v2_dir / "ocr_verify_queue.json"
    candidates_path = v2_dir / "wave3_candidates.jsonl"
    ocr_drafts_path = v2_dir / "wave3_ocr_drafts.json"
    wave3_web_path = v2_dir / "wave3_web_catalog.jsonl"

    for req in (matches_path, splits_path, labels_path, ocr_drafts_path, wave3_web_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required file: {req}")

    # 1. Load existing canonical files
    existing_matches_raw = [
        json.loads(l) for l in matches_path.read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    existing_entries = [MatchManifestEntry.model_validate(r) for r in existing_matches_raw]
    existing_by_id = {e.match_id: e for e in existing_entries}
    existing_vids = {e.video_id for e in existing_entries}

    existing_splits = load_and_verify_splits(splits_path)
    labels = load_labels_jsonl(labels_path)

    web_by_id: dict[str, dict[str, Any]] = {}
    if web_cat_path.is_file():
        for ln in web_cat_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if mid := obj.get("match_id"):
                    web_by_id[str(mid)] = obj

    wave3_web_by_id: dict[str, dict[str, Any]] = {}
    for ln in wave3_web_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            if mid := obj.get("match_id"):
                wave3_web_by_id[str(mid)] = obj
                web_by_id.setdefault(str(mid), obj)

    ocr_drafts = _load_ocr_drafts(ocr_drafts_path)
    ocr_by_id = {str(it["match_id"]): it for it in ocr_drafts if it.get("match_id")}

    # 2. Load new Wave 3 candidates and validate
    new_entries: list[MatchManifestEntry] = []
    if candidates_path.is_file():
        for ln in candidates_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            cand = json.loads(ln)
            mid = str(cand.get("match_id") or "")
            vid = str(cand.get("video_id") or "")
            if not mid or not vid or mid in excluded_ids:
                continue
            if mid in existing_by_id or vid in existing_vids:
                continue
            if cand.get("leakage_check_passed") is False:
                continue
            entry = _coerce_match_entry(cand, ocr_by_id.get(mid))
            new_entries.append(entry)
            existing_by_id[entry.match_id] = entry
            existing_vids.add(entry.video_id)

    all_entries = existing_entries + new_entries
    assert_no_noncommercial_vicos_in_manifest(all_entries)

    # 3. Write updated matches.jsonl & splits.json (preserving all existing splits)
    matches_payload = "\n".join(
        json.dumps(e.model_dump(mode="json"), sort_keys=True, ensure_ascii=False) for e in all_entries
    ) + "\n"
    matches_sha256 = hashlib.sha256(matches_payload.encode("utf-8")).hexdigest()
    updated_splits = _extend_splits_preserving_existing(
        existing_splits,
        all_entries,
        new_entries,
        matches_sha256=matches_sha256,
    )
    cal_ids = set(updated_splits.calibration_match_ids)
    ho_ids = set(updated_splits.heldout_match_ids)

    # 4. Run strict Web + OCR triangulation on all wave3_ocr_drafts
    q_data = json.loads(queue_path.read_text(encoding="utf-8")) if queue_path.is_file() else {"version": "v2_gold50_tight", "items": []}
    existing_queue_items: list[dict[str, Any]] = list(q_data.get("items") or [])
    existing_queue_ids = {str(it.get("match_id") or "") for it in existing_queue_items}

    promoted_gold: list[dict[str, Any]] = []
    queued_for_review: list[dict[str, Any]] = []
    skipped_already_gold: list[str] = []
    triangulation_details: list[dict[str, Any]] = []

    for it in ocr_drafts:
        mid = str(it.get("match_id") or "")
        if not mid or mid in excluded_ids or mid not in existing_by_id:
            continue
        split_name = "calibration" if mid in cal_ids else "heldout"
        it = dict(it)
        it["split"] = split_name

        # Never overwrite an existing Gold human/triangulated label
        existing_lbl = labels.get(mid)
        if existing_lbl is not None and existing_lbl.human_spot_checked:
            skipped_already_gold.append(mid)
            continue

        web_entry = web_by_id.get(mid) or {}
        aligned_web, was_swapped = _align_web_to_ocr_sides(it, web_entry)
        promote, status, resolved_method = evaluate_triangulation(it, aligned_web)
        summary = str(aligned_web.get("source_summary") or "").strip()

        detail = {
            "match_id": mid,
            "split": split_name,
            "sides_swapped_for_alignment": was_swapped,
            "promote_to_gold": promote,
            "status": status,
            "resolved_method": resolved_method,
            "source_summary": summary,
        }
        triangulation_details.append(detail)

        if promote:
            promoted_gold.append(detail)
            m_entry = existing_by_id[mid]
            score_a = CompactScore(
                points=int(it.get("draft_points_a") or 0),
                advantages=int(it.get("draft_adv_a") or 0),
                penalties=int(it.get("draft_pen_a") or 0),
            )
            score_b = CompactScore(
                points=int(it.get("draft_points_b") or 0),
                advantages=int(it.get("draft_adv_b") or 0),
                penalties=int(it.get("draft_pen_b") or 0),
            )
            winner_val = str(it.get("draft_winner") or "A").strip().upper()
            if winner_val not in ("A", "B"):
                winner_val = "A"
            method_val = resolved_method if resolved_method in VALID_METHODS else "points"
            start_s = max(0.0, float(it.get("active_bout_start_sec") or m_entry.start_sec or 0.0))
            end_s = float(it.get("active_bout_end_sec") or m_entry.end_sec or 300.0)
            if end_s <= start_s:
                end_s = max(start_s + 1.0, m_entry.end_sec)

            if existing_lbl is not None:
                labels[mid] = existing_lbl.model_copy(
                    update={
                        "final_score_a": score_a,
                        "final_score_b": score_b,
                        "winner": winner_val,
                        "method": method_val,
                        "human_spot_checked": True,
                        "labeler_id": "gold_web_ocr_triangulated_v2",
                        "notes": f"Wave3 Web+OCR triangulated ({status}): {summary}",
                    }
                )
            else:
                labels[mid] = GroundTruthMatchLabel(
                    match_id=mid,
                    video_id=m_entry.video_id,
                    active_bout_start_sec=start_s,
                    active_bout_end_sec=end_s,
                    athlete_a_appearance=str(it.get("athlete_a_appearance") or m_entry.athlete_a_appearance),
                    athlete_b_appearance=str(it.get("athlete_b_appearance") or m_entry.athlete_b_appearance),
                    events=[],
                    final_score_a=score_a,
                    final_score_b=score_b,
                    winner=winner_val,  # type: ignore[arg-type]
                    method=method_val,  # type: ignore[arg-type]
                    labeler_id="gold_web_ocr_triangulated_v2",
                    human_spot_checked=True,
                    notes=f"Wave3 Web+OCR triangulated ({status}): {summary}",
                )
            # Remove from queue if it happened to be there
            if mid in existing_queue_ids:
                existing_queue_items = [q for q in existing_queue_items if str(q.get("match_id")) != mid]
                existing_queue_ids.discard(mid)
        else:
            enriched_q = _prefill_queue_item(it, aligned_web, status)
            if mid not in existing_queue_ids:
                existing_queue_items.append(enriched_q)
                existing_queue_ids.add(mid)
                queued_for_review.append(enriched_q)

    # 5. Merge web_catalog.jsonl in matches.jsonl order
    merged_web_rows: list[dict[str, Any]] = []
    for e in all_entries:
        mid = e.match_id
        row = web_by_id.get(mid)
        if row is None:
            continue
        clean_row = dict(row)
        clean_row["split"] = "calibration" if mid in cal_ids else "heldout"
        clean_row.setdefault("source_prefix", mid.split("-")[0])
        merged_web_rows.append(clean_row)

    # 6. Compute dataset_manifest.json stats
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

    by_src: dict[str, Counter[str]] = {}
    by_split: dict[str, Counter[str]] = {}
    for r in merged_web_rows:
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

    now_iso = dt.datetime.now(dt.UTC).isoformat()
    prefilled_total = sum(1 for it in existing_queue_items if it.get("web_prefilled"))
    dataset_manifest = {
        "schema_version": "scoreboard_v2_manifest_1.0",
        "updated_at": now_iso,
        "canonical_dataset": "knowledge_base/evals/scoreboard_v2",
        "legacy_archived_dataset": "knowledge_base/evals/scoreboard_v1",
        "total_vault_videos": len(all_entries),
        "remaining_ocr_review_queue": len(existing_queue_items),
        "splits": {
            "calibration": _split_stats(cal_ids),
            "heldout": _split_stats(ho_ids),
        },
        "web_catalog": {
            "total_matches_queried": len(merged_web_rows),
            "official_results_found": sum(1 for r in merged_web_rows if r.get("web", {}).get("found_official_result")),
            "by_source": {k: dict(v) for k, v in sorted(by_src.items())},
            "by_split": {k: dict(v) for k, v in sorted(by_split.items())},
            "ocr_queue_web_prefilled": prefilled_total,
            "labeled_matches": len(labels),
        },
    }

    report = {
        "generated_at": now_iso,
        "new_matches_added": len(new_entries),
        "new_calibration_added": len(cal_ids) - existing_splits.calibration_count,
        "new_heldout_added": len(ho_ids) - existing_splits.heldout_count,
        "ocr_drafts_processed": len(triangulation_details),
        "auto_promoted_gold": len(promoted_gold),
        "appended_to_review_queue": len(queued_for_review),
        "skipped_already_gold": len(skipped_already_gold),
        "details": triangulation_details,
    }

    if not args.dry_run:
        matches_path.write_text(matches_payload, encoding="utf-8")
        write_splits_manifest(splits_path, updated_splits)
        # Verify splits integrity immediately
        load_and_verify_splits(splits_path)

        write_labels_jsonl(labels_path, list(labels.values()))
        web_cat_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in merged_web_rows) + "\n",
            encoding="utf-8",
        )
        q_data["items"] = existing_queue_items
        q_data["count"] = len(existing_queue_items)
        q_data["wave3_reconciled_at"] = now_iso
        queue_path.write_text(json.dumps(q_data, indent=2) + "\n", encoding="utf-8")

        (v2_dir / "dataset_manifest.json").write_text(
            json.dumps(dataset_manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        (v2_dir / "wave3_reconciliation_report.json").write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )

        # Also keep manifest.json hashes & counts in sync
        legacy_manifest_path = v2_dir / "manifest.json"
        if legacy_manifest_path.is_file():
            lm = json.loads(legacy_manifest_path.read_text(encoding="utf-8"))
            lm["total_matches"] = len(all_entries)
            lm["calibration_count"] = len(cal_ids)
            lm["heldout_count"] = len(ho_ids)
            lm["labeled_matches"] = len(labels)
            lm["matches_sha256"] = matches_sha256
            lm["labels_sha256"] = _sha256_file(labels_path)
            lm["splits_content_hash"] = updated_splits.splits_content_sha256
            files_map = lm.get("files") or {}
            files_map["matches.jsonl"] = matches_sha256
            files_map["labels.jsonl"] = lm["labels_sha256"]
            files_map["splits.json"] = _sha256_file(splits_path)
            lm["files"] = files_map
            legacy_manifest_path.write_text(json.dumps(lm, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== WAVE 3 RECONCILIATION SUMMARY ===")
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))
    print("Splits:", json.dumps(dataset_manifest["splits"], indent=2))
    print(f"Remaining OCR review queue: {len(existing_queue_items)} (web_prefilled={prefilled_total})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
