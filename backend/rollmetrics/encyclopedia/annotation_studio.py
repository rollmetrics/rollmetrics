"""Backend helpers for the clean human Ground-Truth Annotation Studio (/annotate)."""

from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

from rollmetrics.config import Settings
from rollmetrics.encyclopedia.gcs_vault import GCSVault
from rollmetrics.evals.scoreboard_bench.runner import (
    load_labels_jsonl,
    load_matches_jsonl,
    write_labels_jsonl,
)
from rollmetrics.evals.scoreboard_bench.schema import CompactScore, GroundTruthMatchLabel, ScoreDeltaEvent
from rollmetrics.evals.scoreboard_bench.splits import load_and_verify_splits
from rollmetrics.storage import RuntimeStateStore

SAFE_MATCH_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,80}$")

CURATED_MATSIDE_10: list[dict[str, Any]] = [
    {
        "match_id": "ibjjf--13g1yyFzRw",
        "uniform": "nogi",
        "belt": "purple",
        "start_sec": 5.0,
        "end_sec": 126.5,
        "athlete_a_appearance": "All-black rashguard and black shorts",
        "athlete_b_appearance": "White/grey rashguard and black spats",
        "winner": "B",
        "method": "submission",
    },
    {
        "match_id": "ibjjf--5kbClfJLEU",
        "uniform": "gi",
        "belt": "black",
        "start_sec": 6.0,
        "end_sec": 448.0,
        "athlete_a_appearance": "White Gi with Black Belt",
        "athlete_b_appearance": "Blue Gi with Black Belt",
        "winner": "A",
        "method": "points",
    },
    {
        "match_id": "ibjjf--LlbmjuhgvM",
        "uniform": "gi",
        "belt": "black",
        "start_sec": 8.0,
        "end_sec": 405.0,
        "athlete_a_appearance": "Black Gi with Black Belt (dark hair and beard)",
        "athlete_b_appearance": "White Gi with Black Belt (bald head)",
        "winner": "B",
        "method": "points",
    },
    {
        "match_id": "ibjjf--l8Pi4Bq1xU",
        "uniform": "gi",
        "belt": "purple",
        "start_sec": 6.0,
        "end_sec": 429.0,
        "athlete_a_appearance": "White Gi with Purple Belt",
        "athlete_b_appearance": "Black Gi with Purple Belt",
        "winner": "A",
        "method": "points",
    },
    {
        "match_id": "ibjjf-078U_oCZMV8",
        "uniform": "gi",
        "belt": "black",
        "start_sec": 6.0,
        "end_sec": 170.5,
        "athlete_a_appearance": "White Gi with Black Belt",
        "athlete_b_appearance": "White Gi with Green/Yellow Belt",
        "winner": "B",
        "method": "submission",
    },
    {
        "match_id": "ibjjf-08WWYINu4a0",
        "uniform": "nogi",
        "belt": "brown",
        "start_sec": 6.0,
        "end_sec": 223.0,
        "athlete_a_appearance": "Black short-sleeve rashguard and black shorts",
        "athlete_b_appearance": "White short-sleeve rashguard and white shorts",
        "winner": "B",
        "method": "points",
    },
    {
        "match_id": "ibjjf-0RqAVHKoOHk",
        "uniform": "gi",
        "belt": "purple",
        "start_sec": 10.0,
        "end_sec": 156.0,
        "athlete_a_appearance": "Black Gi with Green/Yellow Belt (blonde braid)",
        "athlete_b_appearance": "Black Gi with Purple Belt (dark ponytail)",
        "winner": "A",
        "method": "points",
    },
    {
        "match_id": "ibjjf-12OETbazg0I",
        "uniform": "gi",
        "belt": "black",
        "start_sec": 2.0,
        "end_sec": 143.0,
        "athlete_a_appearance": "Blue Gi with Black Belt",
        "athlete_b_appearance": "White Gi with Black Belt (blonde hair)",
        "winner": "A",
        "method": "submission",
    },
    {
        "match_id": "ibjjf-1Jl88_P33V8",
        "uniform": "gi",
        "belt": "black",
        "start_sec": 8.0,
        "end_sec": 123.0,
        "athlete_a_appearance": "Black Gi with Black Belt",
        "athlete_b_appearance": "White Gi with Black Belt",
        "winner": "B",
        "method": "points",
    },
    {
        "match_id": "ibjjf-1XGbhi-z1JU",
        "uniform": "gi",
        "belt": "purple",
        "start_sec": 4.0,
        "end_sec": 245.0,
        "athlete_a_appearance": "Blue Gi with Purple Belt",
        "athlete_b_appearance": "Black Gi with Purple Belt",
        "winner": "A",
        "method": "points",
    },
]


def _human_ledger_path(settings: Settings) -> Path:
    return settings.knowledge_dir / "evals" / "scoreboard_v2" / "human_annotations.jsonl"


def load_human_annotations_map(settings: Settings) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    path = _human_ledger_path(settings)
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if mid := obj.get("match_id"):
                    out[str(mid)] = obj
    # Merge cloud-synced RuntimeStateStore records (used on https://rollmetrics.ca/annotate)
    for rec in RuntimeStateStore(settings).list_records("human_annotations"):
        if mid := rec.get("match_id"):
            out[str(mid)] = rec
    return out


def _parse_ai_draft_scores(settings: Settings) -> dict[str, dict[str, int]]:
    res_path = settings.knowledge_dir.parent / "benchmarks" / "scoreboard_v2" / "ibjjf_matside_10_results.json"
    if not res_path.exists():
        return {}
    try:
        data = json.loads(res_path.read_text(encoding="utf-8"))
        out: dict[str, dict[str, int]] = {}
        for m in data.get("matches") or []:
            ps = str(m.get("pred_score") or "")
            # Format: "15-3 (adv 7-6)"
            m_re = re.match(r"^(\d+)-(\d+)\s*\(adv\s*(\d+)-(\d+)\)", ps)
            if m_re:
                out[str(m["match_id"])] = {
                    "pts_a": int(m_re.group(1)),
                    "pts_b": int(m_re.group(2)),
                    "adv_a": int(m_re.group(3)),
                    "adv_b": int(m_re.group(4)),
                }
        return out
    except (OSError, ValueError, TypeError, KeyError):
        return {}


def list_annotation_queue(queue: str, settings: Settings) -> dict[str, Any]:
    """Returns ordered match items for 'matside' (no-scoreboard points task) or 'heldout' (25 Gold audit)."""
    v2_dir = settings.knowledge_dir / "evals" / "scoreboard_v2"
    human_map = load_human_annotations_map(settings)
    db_path = settings.runtime_dir / "encyclopedia" / "catalog.sqlite"

    if queue == "scoreboard_ocr":
        q_path = v2_dir / "ocr_verify_queue.json"
        if not q_path.is_file():
            return {"queue": "scoreboard_ocr", "total": 0, "completed": 0, "items": []}
        raw_q = json.loads(q_path.read_text(encoding="utf-8"))
        items_ocr: list[dict[str, Any]] = []
        for row in raw_q.get("items") or []:
            mid = str(row.get("match_id") or "")
            if not mid:
                continue
            hum = human_map.get(mid)
            split_tag = str(row.get("split") or "calibration").upper()
            stripped = re.sub(r"^(ibjjf|flograppling|youtube-colo)-", "", mid)
            name_a = str(row.get("athlete_a_name") or "").strip()
            name_b = str(row.get("athlete_b_name") or "").strip()
            clock_end = str(row.get("clock_at_end") or "").strip()
            title_txt = f"{name_a} vs {name_b}" if (name_a and name_b) else mid
            items_ocr.append(
                {
                    "match_id": mid,
                    "queue": "scoreboard_ocr",
                    "title": title_txt,
                    "event_name": f"{split_tag} Gold Verification",
                    "belt": str(row.get("belt") or "black"),
                    "uniform": str(row.get("uniform") or "gi"),
                    "youtube_url": f"https://www.youtube.com/watch?v={stripped}" if len(stripped) == 11 else "",
                    "start_sec": float(row.get("active_bout_start_sec") or 0.0),
                    "end_sec": float(row.get("active_bout_end_sec") or 300.0),
                    "athlete_a_name": name_a,
                    "athlete_b_name": name_b,
                    "clock_at_end": clock_end,
                    "web_hint": str(row.get("web_hint") or "").strip(),
                    "triangulation_status": str(row.get("triangulation_status") or "").strip(),
                    "athlete_a_appearance": str((hum or {}).get("athlete_a_appearance") or row.get("athlete_a_appearance") or "Athlete A"),
                    "athlete_b_appearance": str((hum or {}).get("athlete_b_appearance") or row.get("athlete_b_appearance") or "Athlete B"),
                    "pts_a": int((hum or {}).get("pts_a", row.get("draft_points_a", 0))),
                    "adv_a": int((hum or {}).get("adv_a", row.get("draft_adv_a", 0))),
                    "pen_a": int((hum or {}).get("pen_a", row.get("draft_pen_a", 0))),
                    "pts_b": int((hum or {}).get("pts_b", row.get("draft_points_b", 0))),
                    "adv_b": int((hum or {}).get("adv_b", row.get("draft_adv_b", 0))),
                    "pen_b": int((hum or {}).get("pen_b", row.get("draft_pen_b", 0))),
                    "winner": str((hum or {}).get("winner", row.get("draft_winner", "A"))),
                    "method": str((hum or {}).get("method", row.get("draft_method", "points"))),
                    "notes": str((hum or {}).get("notes", "")),
                    "moments": [],
                    "human_annotated": mid in human_map,
                    "source_badge": split_tag,
                }
            )
        done_ocr = sum(1 for x in items_ocr if x["human_annotated"])
        return {"queue": "scoreboard_ocr", "total": len(items_ocr), "completed": done_ocr, "items": items_ocr}

    if queue == "heldout":
        entries = load_matches_jsonl(v2_dir / "matches.jsonl")
        labels = load_labels_jsonl(v2_dir / "labels.jsonl")
        splits = load_and_verify_splits(v2_dir / "splits.json")
        heldout_ids = set(splits.heldout_match_ids)
        items: list[dict[str, Any]] = []
        for e in entries:
            if e.match_id not in heldout_ids or e.match_id not in labels:
                continue
            gt = labels[e.match_id]
            hum = human_map.get(e.match_id)
            moments = [
                {
                    "video_sec": round(float(ev.video_sec or (gt.active_bout_start_sec + ev.match_elapsed_sec)), 1),
                    "label": f"{ev.athlete} +{ev.pts_delta}p" if ev.pts_delta else f"{ev.athlete} +{ev.adv_delta}a",
                }
                for ev in gt.events[:12]
            ]
            items.append(
                {
                    "match_id": e.match_id,
                    "queue": "heldout",
                    "title": f"{e.athlete_a} vs {e.athlete_b}",
                    "event_name": e.division or e.event_group,
                    "belt": e.belt,
                    "uniform": e.uniform,
                    "youtube_url": e.url,
                    "start_sec": round(float(gt.active_bout_start_sec), 1),
                    "end_sec": round(float(gt.active_bout_end_sec), 1),
                    "athlete_a_appearance": (hum or {}).get("athlete_a_appearance") or gt.athlete_a_appearance or e.athlete_a_appearance,
                    "athlete_b_appearance": (hum or {}).get("athlete_b_appearance") or gt.athlete_b_appearance or e.athlete_b_appearance,
                    "pts_a": int((hum or {}).get("pts_a", gt.final_score_a.points)),
                    "adv_a": int((hum or {}).get("adv_a", gt.final_score_a.advantages)),
                    "pen_a": int((hum or {}).get("pen_a", gt.final_score_a.penalties)),
                    "pts_b": int((hum or {}).get("pts_b", gt.final_score_b.points)),
                    "adv_b": int((hum or {}).get("adv_b", gt.final_score_b.advantages)),
                    "pen_b": int((hum or {}).get("pen_b", gt.final_score_b.penalties)),
                    "winner": str((hum or {}).get("winner", gt.winner)),
                    "method": str((hum or {}).get("method", gt.method)),
                    "notes": str((hum or {}).get("notes", "")),
                    "moments": moments,
                    "human_annotated": e.match_id in human_map,
                    "source_badge": "Broadcast (Scoreboard Verified)",
                }
            )
        done = sum(1 for x in items if x["human_annotated"])
        return {"queue": "heldout", "total": len(items), "completed": done, "items": items}

    # Default: 'matside' (no-scoreboard @ibjjf HD matside matches needing human point scores)
    ai_drafts = _parse_ai_draft_scores(settings)
    cat_by_id: dict[str, dict[str, Any]] = {}
    ann_by_id: dict[str, dict[str, Any]] = {}
    extra_matside: list[dict[str, Any]] = []
    if db_path.exists():
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        curated_ids = {c["match_id"] for c in CURATED_MATSIDE_10}
        rows = conn.execute(
            "SELECT m.*, a.payload_json FROM matches m LEFT JOIN annotations a ON a.match_id=m.match_id WHERE m.source='IBJJF' AND m.gcs_raw_uri != '' ORDER BY m.match_id LIMIT 60"
        ).fetchall()
        for r in rows:
            mid = str(r["match_id"])
            cat_by_id[mid] = dict(r)
            if r["payload_json"]:
                ann_by_id[mid] = json.loads(r["payload_json"])
            if mid not in curated_ids and len(extra_matside) < 15:
                extra_matside.append(dict(r))
        conn.close()

    items_ms: list[dict[str, Any]] = []
    for c in CURATED_MATSIDE_10:
        mid = c["match_id"]
        row = cat_by_id.get(mid, {})
        ann = ann_by_id.get(mid, {})
        hum = human_map.get(mid)
        draft = ai_drafts.get(mid, {"pts_a": 0, "pts_b": 0, "adv_a": 0, "adv_b": 0})
        moments = [
            {
                "video_sec": round(float(ev.get("video_sec") or 0.0), 1),
                "label": f"{ev.get('event_type', 'exchange')}",
            }
            for ev in (ann.get("scoring_events") or [])[:12]
            if float(ev.get("video_sec") or 0.0) > 0.0
        ]
        title = (
            f"{row.get('athlete_a', 'Athlete A')} vs {row.get('athlete_b', 'Athlete B')}"
            if row.get("athlete_a")
            else mid
        )
        items_ms.append(
            {
                "match_id": mid,
                "queue": "matside",
                "title": title,
                "event_name": str(row.get("event_name") or "IBJJF HD Matside"),
                "belt": c["belt"],
                "uniform": c["uniform"],
                "youtube_url": str(row.get("url") or f"https://www.youtube.com/watch?v={mid.removeprefix('ibjjf-')}"),
                "start_sec": c["start_sec"],
                "end_sec": c["end_sec"],
                "athlete_a_appearance": str((hum or {}).get("athlete_a_appearance") or c["athlete_a_appearance"]),
                "athlete_b_appearance": str((hum or {}).get("athlete_b_appearance") or c["athlete_b_appearance"]),
                "pts_a": int((hum or {}).get("pts_a", draft["pts_a"])),
                "adv_a": int((hum or {}).get("adv_a", draft["adv_a"])),
                "pen_a": int((hum or {}).get("pen_a", 0)),
                "pts_b": int((hum or {}).get("pts_b", draft["pts_b"])),
                "adv_b": int((hum or {}).get("adv_b", draft["adv_b"])),
                "pen_b": int((hum or {}).get("pen_b", 0)),
                "winner": str((hum or {}).get("winner", c["winner"])),
                "method": str((hum or {}).get("method", c["method"])),
                "notes": str((hum or {}).get("notes", "")),
                "moments": moments,
                "human_annotated": mid in human_map,
                "source_badge": "AI Draft Pre-Filled (Needs Human Points Check)",
            }
        )

    done_ms = sum(1 for x in items_ms if x["human_annotated"])
    return {"queue": "matside", "total": len(items_ms), "completed": done_ms, "items": items_ms}


def _resolve_ocr_asset_bytes(
    match_id: str,
    suffix: str,
    settings: Settings,
    bucket: str = "gs://rollmetrics-ibjjf-vault",
) -> bytes | None:
    """Fetches a cached Scoreboard OCR card JPEG or end-of-fight GIF from disk or GCS."""
    if not SAFE_MATCH_ID_RE.match(match_id):
        return None
    cache_dir = settings.runtime_dir / "encyclopedia" / "ocr_cards"
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_file = cache_dir / f"{match_id}{suffix}"
    if local_file.is_file() and local_file.stat().st_size > 500:
        return local_file.read_bytes()
    if settings.environment == "test":
        return None
    bkt_name = bucket.removeprefix("gs://").strip("/")
    import contextlib

    import httpx

    with contextlib.suppress(OSError, ValueError, httpx.HTTPError):
        meta_resp = httpx.get(
            "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
            headers={"Metadata-Flavor": "Google"},
            timeout=2.0,
        )
        if meta_resp.status_code == 200:
            tok = meta_resp.json().get("access_token")
            if tok:
                obj_url = f"https://storage.googleapis.com/storage/v1/b/{bkt_name}/o/ocr_cards%2F{match_id}{suffix}?alt=media"
                r = httpx.get(obj_url, headers={"Authorization": f"Bearer {tok}"}, timeout=15.0)
                if r.status_code == 200 and len(r.content) > 500:
                    local_file.write_bytes(r.content)
                    return r.content
    try:
        vault = GCSVault(bucket=bucket)
        vault.download_file(f"ocr_cards/{match_id}{suffix}", local_file)
        if local_file.is_file() and local_file.stat().st_size > 500:
            return local_file.read_bytes()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return None
    return None


def resolve_annotation_card_bytes(
    match_id: str,
    settings: Settings,
    bucket: str = "gs://rollmetrics-ibjjf-vault",
) -> bytes | None:
    """Returns cached JPEG bytes for a 4-panel Scoreboard OCR Verification Card, fetching from GCS if needed."""
    return _resolve_ocr_asset_bytes(match_id, ".jpg", settings, bucket=bucket)


def resolve_annotation_end_gif_bytes(
    match_id: str,
    settings: Settings,
    bucket: str = "gs://rollmetrics-ibjjf-vault",
) -> bytes | None:
    """Returns cached GIF bytes for the ~8s looping end-of-fight verification clip."""
    return _resolve_ocr_asset_bytes(match_id, "_end.gif", settings, bucket=bucket)


def resolve_annotation_video_path(
    match_id: str,
    settings: Settings,
    bucket: str = "gs://rollmetrics-ibjjf-vault",
) -> Path | None:
    """Returns a cached local raw.mp4 for smooth browser scrubbing, fetching once from GCS if needed."""
    if not SAFE_MATCH_ID_RE.match(match_id):
        return None
    cache_dir = settings.runtime_dir / "encyclopedia" / "annot_videos"
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_mp4 = cache_dir / f"{match_id}.mp4"
    if local_mp4.is_file() and local_mp4.stat().st_size > 10_000:
        return local_mp4
    if settings.environment in ("cloud", "test"):
        return None
    try:
        vault = GCSVault(bucket=bucket)
        vault.download_file(f"clips/{match_id}/raw.mp4", local_mp4)
        if local_mp4.is_file() and local_mp4.stat().st_size > 10_000:
            return local_mp4
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return None
    return None


def save_human_annotation(
    match_id: str,
    payload: dict[str, Any],
    annotator_email: str,
    settings: Settings,
) -> dict[str, Any]:
    """Saves Alex's human Gold annotation to human_annotations.jsonl, labels.jsonl (if in v2), and catalog.sqlite."""
    if not SAFE_MATCH_ID_RE.match(match_id):
        raise ValueError("Invalid match_id")

    winner = str(payload.get("winner") or "A").strip().upper()
    if winner not in ("A", "B", "DRAW", "REFEREE_DECISION"):
        winner = "A"
    winner_norm = winner.lower() if winner in ("DRAW", "REFEREE_DECISION") else winner

    method = str(payload.get("method") or "points").strip().lower()
    if method not in ("points", "advantages", "penalties", "submission", "dq", "referee_decision"):
        method = "points"

    record: dict[str, Any] = {
        "match_id": match_id,
        "pts_a": max(0, int(payload.get("pts_a") or 0)),
        "adv_a": max(0, int(payload.get("adv_a") or 0)),
        "pen_a": max(0, int(payload.get("pen_a") or 0)),
        "pts_b": max(0, int(payload.get("pts_b") or 0)),
        "adv_b": max(0, int(payload.get("adv_b") or 0)),
        "pen_b": max(0, int(payload.get("pen_b") or 0)),
        "winner": winner_norm,
        "method": method,
        "athlete_a_appearance": str(payload.get("athlete_a_appearance") or "").strip(),
        "athlete_b_appearance": str(payload.get("athlete_b_appearance") or "").strip(),
        "start_sec": float(payload.get("start_sec") or 0.0),
        "end_sec": float(payload.get("end_sec") or 300.0),
        "stamped_events": list(payload.get("stamped_events") or []),
        "notes": str(payload.get("notes") or "").strip(),
        "labeler_id": "Alex_human_gold_v2",
        "annotated_by": annotator_email or "local-admin",
        "annotated_at": dt.datetime.now(dt.UTC).isoformat(),
    }

    # 1. Persist in cloud-synced RuntimeStateStore + local human_annotations.jsonl ledger
    RuntimeStateStore(settings).put_record("human_annotations", match_id, record)
    ledger = _human_ledger_path(settings)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    existing = load_human_annotations_map(settings)
    existing[match_id] = record
    lines = [json.dumps(existing[k], sort_keys=True) for k in sorted(existing)]
    ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. If match is in scoreboard_v2/labels.jsonl, update its Gold label in-place
    v2_labels_path = settings.knowledge_dir / "evals" / "scoreboard_v2" / "labels.jsonl"
    if v2_labels_path.exists():
        labels_map = load_labels_jsonl(v2_labels_path)
        if match_id in labels_map:
            old_lbl = labels_map[match_id]
            new_events = list(old_lbl.events)
            if record["stamped_events"]:
                new_events = [
                    ScoreDeltaEvent(
                        match_elapsed_sec=max(0.0, float(ev.get("video_sec", 0.0)) - record["start_sec"]),
                        video_sec=float(ev.get("video_sec", 0.0)),
                        athlete=ev.get("athlete", "A"),
                        pts_delta=int(ev.get("pts_delta", 0)),
                        adv_delta=int(ev.get("adv_delta", 0)),
                        pen_delta=int(ev.get("pen_delta", 0)),
                    )
                    for ev in record["stamped_events"]
                    if ev.get("athlete") in ("A", "B")
                ]
            labels_map[match_id] = GroundTruthMatchLabel(
                match_id=match_id,
                video_id=old_lbl.video_id,
                active_bout_start_sec=record["start_sec"] or old_lbl.active_bout_start_sec,
                active_bout_end_sec=record["end_sec"] or old_lbl.active_bout_end_sec,
                athlete_a_appearance=record["athlete_a_appearance"] or old_lbl.athlete_a_appearance,
                athlete_b_appearance=record["athlete_b_appearance"] or old_lbl.athlete_b_appearance,
                events=new_events,
                final_score_a=CompactScore(
                    points=record["pts_a"],
                    advantages=record["adv_a"],
                    penalties=record["pen_a"],
                ),
                final_score_b=CompactScore(
                    points=record["pts_b"],
                    advantages=record["adv_b"],
                    penalties=record["pen_b"],
                ),
                winner=record["winner"],  # type: ignore[arg-type]
                method=record["method"],
                labeler_id="Alex_human_gold_v2",
                human_spot_checked=True,
            )
            write_labels_jsonl(v2_labels_path, [labels_map[k] for k in sorted(labels_map)])

    # 3. Also upsert into catalog.sqlite if available
    db_path = settings.runtime_dir / "encyclopedia" / "catalog.sqlite"
    if db_path.exists():
        from rollmetrics.encyclopedia.store import EncyclopediaStore

        with EncyclopediaStore(db_path) as store:
            store.upsert_ocr_label(
                match_id,
                labeler_id="Alex_human_gold_v2",
                winner=record["winner"],
                method=record["method"],
                event_count=len(record["stamped_events"]),
                payload_json=json.dumps(record),
            )

    return record
