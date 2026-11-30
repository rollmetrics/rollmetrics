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
        sanitize_text(str(s.get("action") or ""))
        for s in steps[:4]
        if isinstance(s, dict)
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


def _build_cta_video_doc(video: dict[str, Any]) -> KnowledgeDocument:
    vid = str(video["video_id"])
    sec_name = sanitize_text(str(video.get("section_name") or video.get("section_slug") or ""))
    lesson_title = sanitize_text(str(video.get("lesson_title") or ""))
    video_title = sanitize_text(str(video.get("video_title") or vid))
    summary = sanitize_text(str(video.get("summary") or ""))

    grips = video.get("key_grips") or []
    grip_text = "; ".join(
        sanitize_text(f"{g.get('hand', '')} on {g.get('target', '')}: {g.get('detail', '')}")
        for g in grips[:4]
        if isinstance(g, dict)
    )
    micro = [sanitize_text(str(m)) for m in (video.get("caio_micro_details") or [])[:4]]
    hip = [sanitize_text(str(h)) for h in (video.get("hip_and_body_mechanics") or [])[:3]]
    segments = video.get("timestamped_segments") or []
    seg_preview = " | ".join(
        sanitize_text(
            f"[{s.get('timestamp_label', '')}] {s.get('title', '')}: "
            + " ".join(str(c) for c in (s.get("coaching_cues") or [])[:3])
        )
        for s in segments[:8]
        if isinstance(s, dict)
    )
    utterances = video.get("verbatim_transcript") or []
    transcript_text = " ".join(
        sanitize_text(f"[{u.get('timestamp_label', '')}] {u.get('text', '')}")
        for u in utterances
        if isinstance(u, dict) and u.get("text")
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
    gcs_bucket = str(video.get("gcs_bucket") or "cta-sr").strip()
    gcs_object = str(
        video.get("gcs_object")
        or (f"curriculum/videos/{s_slug}/{fname}" if s_slug and fname else "")
    )
    gcs_uri = str(
        video.get("gcs_uri")
        or (f"gs://{gcs_bucket}/{gcs_object}" if gcs_bucket and gcs_object else "")
    )
    video_stream_path = f"/api/academies/cta/videos/{s_slug}/{fname}" if s_slug and fname else ""
    source_url = (
        video_stream_path
        or str(video.get("drive_url") or video.get("page_url") or f"local://cta/{vid}")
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
            "academy_name": "Caio Terra Association",
            "instructor": "Caio Terra",
            "min_belt": min_belt,
            "coaching_cue": cue,
            "reference_type": "video",
            "source_kind": "cta_online_multimodal",
            "lesson_title": lesson_title,
            "page_url": str(video.get("page_url") or ""),
            "drive_path": str(video.get("drive_path") or ""),
            "drive_file_id": str(video.get("drive_file_id") or ""),
            "gcs_bucket": gcs_bucket,
            "gcs_object": gcs_object,
            "gcs_uri": gcs_uri,
            "video_stream_path": video_stream_path,
            "duration_sec": video.get("duration_sec"),
            "segment_count": len(segments),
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
    """Imports extracted Caio Terra Online videos + transcripts into runtime cta.jsonl & cta_index.sqlite."""
    cfg = settings or get_settings()
    videos_dir = Path(curricula_repo) / "curricula" / "caio-terra-online" / "data" / "videos"
    if not videos_dir.is_dir():
        raise FileNotFoundError(f"Caio Terra videos directory not found: {videos_dir}")

    upsert_academy(cfg, academy_name="Caio Terra Association", academy_id=DEFAULT_SEEDED_ACADEMY_ID)
    existing = list_academy_references(cfg, DEFAULT_SEEDED_ACADEMY_ID)
    by_id: dict[str, KnowledgeDocument] = {
        d.doc_id: d for d in existing if not d.doc_id.startswith("cta-online-")
    }

    imported = 0
    for jf in sorted(videos_dir.rglob("*.json")):
        vdata = json.loads(jf.read_text(encoding="utf-8"))
        doc = _build_cta_video_doc(vdata)
        by_id[doc.doc_id] = doc
        imported += 1

    refs_path = _academy_refs_path(cfg, DEFAULT_SEEDED_ACADEMY_ID)
    refs_path.parent.mkdir(parents=True, exist_ok=True)
    with refs_path.open("w", encoding="utf-8") as fh:
        for doc in by_id.values():
            fh.write(json.dumps(doc.model_dump(mode="json"), ensure_ascii=True, sort_keys=True) + "\n")

    idx_info = build_academy_sqlite_index(cfg, DEFAULT_SEEDED_ACADEMY_ID, embed_cloud=embed_cloud)
    gcs_synced = push_academy_to_gcs(cfg, DEFAULT_SEEDED_ACADEMY_ID) if push_gcs else {"jsonl": False, "sqlite": False}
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
