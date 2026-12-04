"""Importer connecting the external bjj-curricula repository into RollMetrics.

- `ibjjf-adult-gi` -> imported into the global knowledge layer (`academy_id="global"`) so every
  RollMetrics user receives belt-by-belt IBJJF Gi coaching pointers by default.
- `caio-terra-online` -> imported strictly into `data/runtime/academy_references/cta.jsonl`
  (`academy_id="cta"`), never committed to git and restricted exclusively to `settings.owner_email`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from rollmetrics.config import Settings, get_settings
from rollmetrics.knowledge.academies import (
    DEFAULT_SEEDED_ACADEMY_ID,
    _academy_refs_path,
    build_academy_sqlite_index,
    list_academy_references,
    push_academy_to_gcs,
    upsert_academy,
)
from rollmetrics.knowledge.indexer import (
    build_knowledge_index,
    load_jsonl_documents,
    write_jsonl_documents,
)
from rollmetrics.knowledge.schema import (
    KnowledgeDocument,
    canonicalize_position,
    sanitize_text,
)

DEFAULT_CURRICULA_REPO = Path.home() / "Documents" / "code" / "bjj-curricula"


def _build_ibjjf_technique_doc(belt: str, tech: dict[str, Any]) -> KnowledgeDocument:
    tid = str(tech["technique_id"])
    name = sanitize_text(str(tech.get("name") or tid))
    summary = sanitize_text(str(tech.get("summary") or ""))
    exec_obj = tech.get("execution") or {}
    steps = exec_obj.get("steps") or []
    step_text = " ".join(
        sanitize_text(str(s.get("action") or "")) for s in steps[:4] if isinstance(s, dict)
    )
    grips = exec_obj.get("key_grips") or []
    grip_text = "; ".join(
        sanitize_text(f"{g.get('target', '')} ({g.get('grip_type', '')}): {g.get('purpose', '')}")
        for g in grips[:3]
        if isinstance(g, dict)
    )
    ibjjf = tech.get("ibjjf_classification") or {}
    pts = ibjjf.get("points", 0)
    scoring_cond = sanitize_text(str(ibjjf.get("scoring_conditions") or ""))
    legality = ibjjf.get("adult_gi_belt_legality") or {}
    pos_raw = str(tech.get("position_id") or tech.get("domain_id") or "all")
    pos_can = canonicalize_position(pos_raw.replace(".", " ").replace("_", " "))

    body_parts = [summary]
    if grip_text:
        body_parts.append(f"Grips: {grip_text}")
    if step_text:
        body_parts.append(f"Mechanics: {step_text}")
    if scoring_cond:
        body_parts.append(f"IBJJF ({pts} pts): {scoring_cond}")
    full_text = sanitize_text(" ".join(p for p in body_parts if p))[:2400]

    cue = sanitize_text(summary or step_text or name)[:220]
    tags = list(
        dict.fromkeys(
            [
                "ibjjf",
                "ibjjf-adult-gi",
                belt,
                str(tech.get("category") or ""),
                pos_can,
                *[str(t) for t in (tech.get("tags") or [])[:6]],
            ]
        )
    )
    tags = [t for t in tags if t]

    return KnowledgeDocument(
        doc_id=f"ibjjf-gi-{tid}",
        corpus="cta",
        academy_id="global",
        title=f"IBJJF Gi ({belt.title()}): {name}",
        section_or_belt=belt,
        position=pos_can,
        text=full_text,
        source_url=f"local://bjj-curricula/ibjjf-adult-gi/{belt}/{tid}",
        timestamp_sec=None,
        tags=tags,
        metadata={
            "academy_id": "global",
            "instructor": "IBJJF Adult Gi Curriculum",
            "min_belt": belt,
            "coaching_cue": cue,
            "source_kind": "ibjjf_adult_gi_curriculum",
            "technique_id": tid,
            "domain_id": str(tech.get("domain_id") or ""),
            "position_id": pos_raw,
            "points": pts,
            "legality_v61": legality,
        },
    )


def _load_cta_manifest_order(curricula_repo: Path) -> dict[str, dict[str, Any]]:
    """Load section/lesson/video ordering from Private Academy Curriculum manifest.json when present."""
    manifest_path = Path(curricula_repo) / "curricula" / "caio-terra-online" / "data" / "manifest.json"
    if not manifest_path.is_file():
        return {}
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    order_map: dict[str, dict[str, Any]] = {}
    for sec_idx, sec in enumerate(raw.get("sections") or [], start=1):
        sec_slug = str(sec.get("section_slug") or "").strip()
        sec_name = sanitize_text(str(sec.get("section_name") or sec_slug))
        sec_order = int(sec.get("order_index") or sec_idx)
        for les_idx, les in enumerate(sec.get("lessons") or [], start=1):
            les_id = str(les.get("lesson_id") or "").strip()
            les_title = sanitize_text(str(les.get("lesson_title") or ""))
            les_order = int(les.get("order_index") or les_idx)
            for vid_idx, vid in enumerate(les.get("videos") or [], start=1):
                vid_id = str(vid.get("video_id") or "").strip()
                if vid_id:
                    order_map[vid_id] = {
                        "section_slug": sec_slug,
                        "section_name": sec_name,
                        "section_order": sec_order,
                        "lesson_id": les_id,
                        "lesson_title": les_title,
                        "lesson_order": les_order,
                        "video_order": vid_idx,
                    }
    return order_map


def _build_cta_video_doc(
    video: dict[str, Any],
    order_meta: dict[str, Any] | None = None,
) -> KnowledgeDocument:
    vid = str(video["video_id"])
    om = order_meta or {}
    sec_name = sanitize_text(
        str(om.get("section_name") or video.get("section_name") or video.get("section_slug") or "")
    )
    lesson_title = sanitize_text(str(om.get("lesson_title") or video.get("lesson_title") or ""))
    lesson_id = str(om.get("lesson_id") or video.get("lesson_id") or "").strip()
    video_title = sanitize_text(str(video.get("video_title") or vid))
    summary = sanitize_text(str(video.get("summary") or ""))

    grips = video.get("key_grips") or []
    clean_grips = [
        {
            "hand": sanitize_text(str(g.get("hand") or "")),
            "target": sanitize_text(str(g.get("target") or "")),
            "detail": sanitize_text(str(g.get("detail") or "")),
        }
        for g in grips[:6]
        if isinstance(g, dict)
    ]
    grip_text = "; ".join(
        sanitize_text(f"{g['hand']} on {g['target']}: {g['detail']}") for g in clean_grips[:4]
    )
    micro = [sanitize_text(str(m)) for m in (video.get("caio_micro_details") or [])[:6]]
    mistakes = [sanitize_text(str(m)) for m in (video.get("common_mistakes") or [])[:5]]
    hip = [sanitize_text(str(h)) for h in (video.get("hip_and_body_mechanics") or [])[:3]]
    segments = video.get("timestamped_segments") or []
    clean_segments = [
        {
            "start_sec": float(s.get("start_sec") or 0.0),
            "end_sec": float(s.get("end_sec") or 0.0),
            "timestamp_label": sanitize_text(str(s.get("timestamp_label") or "")),
            "title": sanitize_text(str(s.get("title") or "")),
            "coaching_cues": [sanitize_text(str(c)) for c in (s.get("coaching_cues") or [])[:4]],
        }
        for s in segments[:16]
        if isinstance(s, dict)
    ]
    seg_preview = " | ".join(
        sanitize_text(f"[{s['timestamp_label']}] {s['title']}: " + " ".join(s["coaching_cues"][:3]))
        for s in clean_segments[:8]
    )
    utterances = video.get("verbatim_transcript") or []
    clean_transcript = [
        {
            "timestamp_sec": float(u.get("timestamp_sec") or 0.0),
            "timestamp_label": sanitize_text(str(u.get("timestamp_label") or "")),
            "speaker": sanitize_text(str(u.get("speaker") or "Caio Terra")),
            "text": sanitize_text(str(u.get("text") or "")),
        }
        for u in utterances
        if isinstance(u, dict) and str(u.get("text") or "").strip()
    ]
    transcript_text = " ".join(
        sanitize_text(f"[{u['timestamp_label']}] {u['text']}") for u in clean_transcript
    )

    body_parts = [summary]
    if micro:
        body_parts.append("Caio details: " + " ".join(micro))
    if grip_text:
        body_parts.append("Grips: " + grip_text)
    if hip:
        body_parts.append("Mechanics: " + " ".join(hip))
    if seg_preview:
        body_parts.append("Segments: " + seg_preview)
    if transcript_text:
        body_parts.append("Transcript: " + transcript_text)
    full_text = sanitize_text(" ".join(p for p in body_parts if p))

    cue = sanitize_text(micro[0] if micro else summary or video_title)[:220]
    first_ts = 0
    if segments and isinstance(segments[0], dict):
        with_ts = segments[0].get("start_sec")
        if isinstance(with_ts, (int, float)):
            first_ts = int(with_ts)

    low_check = f"{vid} {video_title}".lower()
    min_belt = "white"
    if any(k in low_check for k in ("kneebar", "knee bar", "toe hold", "toehold", "bicep", "calf")):
        min_belt = "brown"
    elif any(k in low_check for k in ("wristlock", "wrist lock", "wrist_lock")):
        min_belt = "blue"

    pos_can = canonicalize_position(sec_name)
    if pos_can not in (
        "closed_guard",
        "half_guard",
        "side_control",
        "mount",
        "turtle",
        "back_control",
        "butterfly_guard",
        "open_guard",
        "standing_pass",
        "takedowns",
    ):
        pos_can = canonicalize_position(video.get("section_slug") or video_title)
    s_slug = str(video.get("section_slug") or "").strip()
    fname = str(video.get("filename") or "").strip()
    from rollmetrics.config import get_settings

    gcs_bucket = str(video.get("gcs_bucket") or get_settings().cta_gcs_bucket).strip()
    gcs_object = str(
        video.get("gcs_object") or (f"curriculum/videos/{s_slug}/{fname}" if s_slug and fname else "")
    )
    gcs_uri = str(
        video.get("gcs_uri") or (f"gs://{gcs_bucket}/{gcs_object}" if gcs_bucket and gcs_object else "")
    )
    video_stream_path = f"/api/academies/cta/videos/{s_slug}/{fname}" if s_slug and fname else ""
    source_url = video_stream_path or str(
        video.get("drive_url") or video.get("page_url") or f"local://cta/{vid}"
    )
    tags = list(
        dict.fromkeys(
            [
                "cta",
                "caio-terra-online",
                s_slug,
                str(video.get("technique_category") or ""),
                pos_can,
                *[str(t) for t in (video.get("position_tags") or [])[:8]],
            ]
        )
    )
    tags = [t for t in tags if t]

    return KnowledgeDocument(
        doc_id=f"cta-online-{vid}",
        corpus="cta",
        academy_id=DEFAULT_SEEDED_ACADEMY_ID,
        title=f"CTA ({sec_name}): {video_title}",
        section_or_belt=min_belt,
        position=pos_can,
        text=full_text,
        source_url=source_url,
        timestamp_sec=first_ts,
        tags=tags,
        metadata={
            "academy_id": DEFAULT_SEEDED_ACADEMY_ID,
            "academy_name": "Private Academy Curriculum",
            "instructor": "Caio Terra",
            "min_belt": min_belt,
            "coaching_cue": cue,
            "reference_type": "video",
            "source_kind": "cta_online_multimodal",
            "section_slug": str(om.get("section_slug") or s_slug),
            "section_name": sec_name,
            "section_order": int(om.get("section_order") or 99),
            "lesson_id": lesson_id,
            "lesson_title": lesson_title,
            "lesson_order": int(om.get("lesson_order") or 999),
            "video_order": int(om.get("video_order") or 999),
            "video_title": video_title,
            "summary": summary,
            "technique_category": str(video.get("technique_category") or ""),
            "caio_micro_details": micro,
            "key_grips": clean_grips,
            "common_mistakes": mistakes,
            "timestamped_segments": clean_segments,
            "verbatim_transcript": clean_transcript,
            "page_url": str(video.get("page_url") or ""),
            "drive_path": str(video.get("drive_path") or ""),
            "drive_file_id": str(video.get("drive_file_id") or ""),
            "gcs_bucket": gcs_bucket,
            "gcs_object": gcs_object,
            "gcs_uri": gcs_uri,
            "video_stream_path": video_stream_path,
            "duration_sec": video.get("duration_sec"),
            "segment_count": len(clean_segments),
            "imported_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        },
    )


def import_ibjjf_adult_gi_global(
    curricula_repo: Path = DEFAULT_CURRICULA_REPO,
    *,
    settings: Settings | None = None,
    version: str | None = None,
    embed_cloud: bool = False,
) -> dict[str, Any]:
    """Imports all 5 Adult IBJJF Gi belt files into RollMetrics' global KB layer."""
    cfg = settings or get_settings()
    ver = version or cfg.active_index_version
    belts_dir = Path(curricula_repo) / "curricula" / "ibjjf-adult-gi" / "data" / "belts"
    if not belts_dir.is_dir():
        raise FileNotFoundError(f"IBJJF belts directory not found: {belts_dir}")

    new_docs: list[KnowledgeDocument] = []
    for belt in ("white", "blue", "purple", "brown", "black"):
        bpath = belts_dir / f"{belt}.json"
        if not bpath.is_file():
            continue
        bdata = json.loads(bpath.read_text(encoding="utf-8"))
        for tech in bdata.get("techniques", []):
            new_docs.append(_build_ibjjf_technique_doc(belt, tech))

    ver_dir = cfg.knowledge_dir / "versions" / ver
    ibjjf_jsonl = ver_dir / "ibjjf_rules.jsonl"
    cta_jsonl = ver_dir / "cta_curriculum.jsonl"
    osjj_jsonl = ver_dir / "osjj_roadmap_curriculum.jsonl"

    if not (ibjjf_jsonl.is_file() and cta_jsonl.is_file() and osjj_jsonl.is_file()):
        build_knowledge_index(
            version=ver,
            knowledge_dir=cfg.knowledge_dir,
            reuse_existing_jsonl=False,
            embed_cloud=False,
            fetch_online_pdf=False,
        )

    existing = load_jsonl_documents(osjj_jsonl) if osjj_jsonl.is_file() else []
    merged_by_id: dict[str, KnowledgeDocument] = {d.doc_id: d for d in existing}
    for doc in new_docs:
        merged_by_id[doc.doc_id] = doc

    write_jsonl_documents(osjj_jsonl, list(merged_by_id.values()))
    manifest = build_knowledge_index(
        version=ver,
        knowledge_dir=cfg.knowledge_dir,
        reuse_existing_jsonl=True,
        embed_cloud=embed_cloud,
        fetch_online_pdf=False,
    )
    return {
        "curriculum": "ibjjf-adult-gi",
        "academy_id": "global",
        "version": ver,
        "imported_count": len(new_docs),
        "total_kb_docs": manifest.get("counts", {}).get("total", len(merged_by_id)),
        "embedding_backend": manifest.get("embedding_backend", "local-ngram-768"),
    }


def import_caio_terra_private(
    curricula_repo: Path = DEFAULT_CURRICULA_REPO,
    *,
    settings: Settings | None = None,
    embed_cloud: bool = False,
    push_gcs: bool = False,
) -> dict[str, Any]:
    """Imports extracted Private Academy Curriculum videos + transcripts into runtime cta.jsonl & cta_index.sqlite."""
    cfg = settings or get_settings()
    videos_dir = Path(curricula_repo) / "curricula" / "caio-terra-online" / "data" / "videos"
    if not videos_dir.is_dir():
        raise FileNotFoundError(f"Caio Terra videos directory not found: {videos_dir}")

    upsert_academy(cfg, academy_name="Private Academy Curriculum", academy_id=DEFAULT_SEEDED_ACADEMY_ID)
    existing = list_academy_references(cfg, DEFAULT_SEEDED_ACADEMY_ID)
    by_id: dict[str, KnowledgeDocument] = {
        d.doc_id: d for d in existing if not d.doc_id.startswith("cta-online-")
    }

    manifest_order = _load_cta_manifest_order(Path(curricula_repo))
    imported = 0
    for jf in sorted(videos_dir.rglob("*.json")):
        vdata = json.loads(jf.read_text(encoding="utf-8"))
        vid_id = str(vdata.get("video_id") or "")
        doc = _build_cta_video_doc(vdata, order_meta=manifest_order.get(vid_id))
        by_id[doc.doc_id] = doc
        imported += 1

    refs_path = _academy_refs_path(cfg, DEFAULT_SEEDED_ACADEMY_ID)
    refs_path.parent.mkdir(parents=True, exist_ok=True)
    with refs_path.open("w", encoding="utf-8") as fh:
        for doc in by_id.values():
            fh.write(json.dumps(doc.model_dump(mode="json"), ensure_ascii=True, sort_keys=True) + "\n")

    idx_info = build_academy_sqlite_index(cfg, DEFAULT_SEEDED_ACADEMY_ID, embed_cloud=embed_cloud)
    gcs_synced = (
        push_academy_to_gcs(cfg, DEFAULT_SEEDED_ACADEMY_ID)
        if push_gcs
        else {"jsonl": False, "sqlite": False}
    )
    return {
        "curriculum": "caio-terra-online",
        "academy_id": DEFAULT_SEEDED_ACADEMY_ID,
        "imported_count": imported,
        "total_cta_refs": len(by_id),
        "refs_path": str(refs_path),
        "embedding_backend": idx_info["embedding_backend"],
        "index_db_path": idx_info.get("db_path"),
        "gcs_synced": gcs_synced,
    }
