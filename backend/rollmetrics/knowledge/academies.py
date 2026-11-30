"""Tenant-scoped Academy / School Reference Library storage and search."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import numpy as np

from rollmetrics.config import Settings
from rollmetrics.knowledge.indexer import (
    EMBEDDING_DIM,
    _build_sqlite_db,
    compute_cloud_embeddings,
    compute_local_embedding,
)
from rollmetrics.knowledge.schema import (
    KnowledgeDocument,
    KnowledgeHit,
    canonicalize_position,
    normalize_academy_slug,
    positions_match,
    sanitize_text,
)
from rollmetrics.storage import _get_gcs_bearer_token

DEFAULT_SEEDED_ACADEMY_ID = "cta"
DEFAULT_SEEDED_ACADEMY_NAME = "Caio Terra Association"
DEFAULT_PUBLIC_ACADEMY_ID = "osjj-roadmap"
DEFAULT_PUBLIC_ACADEMY_NAME = "Open Source Jiu-Jitsu & Roadmap"
DEFAULT_FALLBACK_ACADEMY_NAME = "Academy Library"
PRIVATE_OWNER_ONLY_ACADEMIES = frozenset({DEFAULT_SEEDED_ACADEMY_ID})


def can_access_academy(
    email: str | None,
    academy_id: str | None,
    settings: Settings | None = None,
) -> bool:
    """Restricts owner-only private academies (such as 'cta') exclusively to settings.owner_email."""
    slug = normalize_academy_slug(academy_id or "", default="")
    if slug not in PRIVATE_OWNER_ONLY_ACADEMIES:
        return True
    clean_email = (email or "").strip().lower()
    owner = (settings.owner_email if settings is not None else "").strip().lower()
    if not owner and settings is not None and settings.allowlist_emails:
        owner = settings.allowlist_emails.split(",")[0].strip().lower()
    if (
        not owner
        and settings is not None
        and settings.environment in ("local", "test")
        and settings.allow_local_dev_bypass
    ):
        return True
    return bool(clean_email and owner and clean_email == owner)


def resolve_authorized_academy_id(user: dict[str, Any], settings: Settings) -> str:
    """Resolves a user's active academy_id while guaranteeing non-owners can never access 'cta'."""
    if (
        settings.environment in ("local", "test")
        and settings.allow_local_dev_bypass
        and user.get("auth_mode") == "local_bypass"
        and not settings.owner_email.strip()
    ):
        return DEFAULT_SEEDED_ACADEMY_ID
    email = str(user.get("email") or "").strip().lower()
    def_id, _ = default_academy_for_email(email, settings)
    requested = str(user.get("academy_id") or def_id).strip() or def_id
    slug = normalize_academy_slug(requested, default=def_id)
    if not can_access_academy(email, slug, settings):
        return DEFAULT_PUBLIC_ACADEMY_ID
    return slug


def sign_cta_video_path(section: str, filename: str, secret: str) -> str:
    """Generates a deterministic HMAC-SHA256 capability token for a private CTA curriculum video."""
    clean_secret = (secret or "").strip()
    if not clean_secret:
        raise ValueError("session_secret is required to sign CTA video URLs")
    msg = f"cta-video:{section.strip('/')}/{filename.strip('/')}".encode()
    return hmac.new(clean_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def verify_cta_video_signature(
    section: str,
    filename: str,
    sig: str | None,
    secret: str | None,
) -> bool:
    """Verifies an HMAC-SHA256 capability token in constant time."""
    clean_sig = (sig or "").strip().lower()
    clean_secret = (secret or "").strip()
    if len(clean_sig) != 64 or not clean_secret:
        return False
    expected = sign_cta_video_path(section, filename, clean_secret)
    return hmac.compare_digest(clean_sig, expected)


def _academies_path(settings: Settings) -> Path:
    return settings.runtime_dir / "academies.json"


def _academy_refs_path(settings: Settings, academy_id: str) -> Path:
    slug = normalize_academy_slug(academy_id, default=DEFAULT_SEEDED_ACADEMY_ID)
    return settings.runtime_dir / "academy_references" / f"{slug}.jsonl"


def _academy_index_db_path(settings: Settings, academy_id: str) -> Path:
    slug = normalize_academy_slug(academy_id, default=DEFAULT_SEEDED_ACADEMY_ID)
    return settings.runtime_dir / "academy_references" / f"{slug}_index.sqlite"


_HYDRATED_KEYS: set[str] = set()


def _gcs_download_file(bucket: str, object_name: str, dest: Path, timeout_sec: float = 30.0) -> bool:
    token = _get_gcs_bearer_token()
    if not token or not bucket:
        return False
    url = (
        f"https://storage.googleapis.com/storage/v1/b/{quote(bucket, safe='')}/o/"
        f"{quote(object_name, safe='')}?alt=media"
    )
    with contextlib.suppress(httpx.HTTPError, OSError):
        resp = httpx.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=timeout_sec)
        if resp.status_code == 200 and resp.content:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(resp.content)
            os.replace(tmp, dest)
            return True
    return False


def push_academy_to_gcs(settings: Settings, academy_id: str, timeout_sec: float = 60.0) -> dict[str, bool]:
    """Uploads gitignored runtime academy JSONL and SQLite index to private GCS."""
    slug = normalize_academy_slug(academy_id, default=DEFAULT_SEEDED_ACADEMY_ID)
    bucket = (settings.gcs_bucket or "").strip()
    token = _get_gcs_bearer_token()
    results = {"jsonl": False, "sqlite": False}
    if not bucket or not token:
        return results

    pairs = [
        ("jsonl", _academy_refs_path(settings, slug), f"private/academy_references/{slug}.jsonl", "application/json"),
        ("sqlite", _academy_index_db_path(settings, slug), f"private/academy_references/{slug}_index.sqlite", "application/octet-stream"),
    ]
    for label, local_path, obj_name, ctype in pairs:
        if not local_path.is_file():
            continue
        url = (
            f"https://storage.googleapis.com/upload/storage/v1/b/{quote(bucket, safe='')}/o"
            f"?uploadType=media&name={quote(obj_name, safe='')}"
        )
        with contextlib.suppress(httpx.HTTPError, OSError):
            resp = httpx.post(
                url,
                content=local_path.read_bytes(),
                headers={"Authorization": f"Bearer {token}", "Content-Type": ctype},
                timeout=timeout_sec,
            )
            results[label] = resp.status_code in (200, 201)
    return results


def ensure_academy_hydrated_from_gcs(settings: Settings, academy_id: str) -> None:
    """On Cloud Run cold start, pulls private academy JSONL + SQLite index from GCS into runtime_dir."""
    if settings.environment != "cloud" or not (settings.gcs_bucket or "").strip():
        return
    slug = normalize_academy_slug(academy_id, default=DEFAULT_SEEDED_ACADEMY_ID)
    cache_key = f"{settings.runtime_dir}:{slug}"
    if cache_key in _HYDRATED_KEYS:
        return
    _HYDRATED_KEYS.add(cache_key)

    bucket = settings.gcs_bucket.strip()
    jsonl_path = _academy_refs_path(settings, slug)
    db_path = _academy_index_db_path(settings, slug)
    if not jsonl_path.is_file():
        _gcs_download_file(bucket, f"private/academy_references/{slug}.jsonl", jsonl_path)
    if not db_path.is_file():
        _gcs_download_file(bucket, f"private/academy_references/{slug}_index.sqlite", db_path)
    if jsonl_path.is_file() and db_path.is_file():
        now = time.time()
        os.utime(db_path, (now + 1.0, now + 1.0))


def _seed_defaults(data: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if DEFAULT_SEEDED_ACADEMY_ID not in data:
        data[DEFAULT_SEEDED_ACADEMY_ID] = {
            "academy_id": DEFAULT_SEEDED_ACADEMY_ID,
            "academy_name": DEFAULT_SEEDED_ACADEMY_NAME,
            "is_seeded": True,
            "created_at": "2026-01-01 00:00 UTC",
            "updated_at": "2026-01-01 00:00 UTC",
        }
    if DEFAULT_PUBLIC_ACADEMY_ID not in data:
        data[DEFAULT_PUBLIC_ACADEMY_ID] = {
            "academy_id": DEFAULT_PUBLIC_ACADEMY_ID,
            "academy_name": DEFAULT_PUBLIC_ACADEMY_NAME,
            "is_seeded": True,
            "created_at": "2026-01-01 00:00 UTC",
            "updated_at": "2026-01-01 00:00 UTC",
        }
    return data


def load_academies(settings: Settings) -> dict[str, dict[str, Any]]:
    """Loads persisted academies from data/runtime/academies.json with CTA seeded."""
    path = _academies_path(settings)
    academies: dict[str, dict[str, Any]] = {}
    if path.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key, val in raw.items():
                    if isinstance(val, dict):
                        slug = normalize_academy_slug(key, default=DEFAULT_SEEDED_ACADEMY_ID)
                        academies[slug] = {
                            "academy_id": slug,
                            "academy_name": sanitize_text(
                                str(val.get("academy_name") or DEFAULT_FALLBACK_ACADEMY_NAME)
                            )
                            or DEFAULT_FALLBACK_ACADEMY_NAME,
                            "is_seeded": bool(val.get("is_seeded", slug == DEFAULT_SEEDED_ACADEMY_ID)),
                            "created_at": str(val.get("created_at") or ""),
                            "updated_at": str(val.get("updated_at") or ""),
                        }
    return _seed_defaults(academies)


def save_academies(settings: Settings, academies: dict[str, dict[str, Any]]) -> None:
    path = _academies_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_seed_defaults(dict(academies)), indent=2, sort_keys=True), encoding="utf-8")


def upsert_academy(
    settings: Settings,
    academy_name: str,
    academy_id: str | None = None,
) -> dict[str, Any]:
    """Creates or updates an academy record in data/runtime/academies.json."""
    clean_name = sanitize_text(academy_name) or DEFAULT_FALLBACK_ACADEMY_NAME
    slug = normalize_academy_slug(academy_id or clean_name, default="academy")
    if slug == "global":
        slug = "academy-global"
    now_str = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    academies = load_academies(settings)
    existing = academies.get(slug, {})
    record = {
        "academy_id": slug,
        "academy_name": clean_name,
        "is_seeded": bool(existing.get("is_seeded", slug == DEFAULT_SEEDED_ACADEMY_ID)),
        "created_at": str(existing.get("created_at") or now_str),
        "updated_at": now_str,
    }
    academies[slug] = record
    save_academies(settings, academies)
    return record


def get_academy(settings: Settings, academy_id: str) -> dict[str, Any]:
    slug = normalize_academy_slug(academy_id, default=DEFAULT_SEEDED_ACADEMY_ID)
    academies = load_academies(settings)
    if slug in academies:
        return academies[slug]
    return {
        "academy_id": slug,
        "academy_name": DEFAULT_SEEDED_ACADEMY_NAME
        if slug == DEFAULT_SEEDED_ACADEMY_ID
        else DEFAULT_FALLBACK_ACADEMY_NAME,
        "is_seeded": slug == DEFAULT_SEEDED_ACADEMY_ID,
        "created_at": "",
        "updated_at": "",
    }


def default_academy_for_email(email: str, settings: Settings | None = None) -> tuple[str, str]:
    clean_email = (email or "").strip().lower()
    if settings is not None:
        owner = settings.owner_email.strip().lower()
        def_acad = normalize_academy_slug(settings.default_academy_id, default=DEFAULT_PUBLIC_ACADEMY_ID)
        if owner and clean_email == owner:
            if def_acad == DEFAULT_SEEDED_ACADEMY_ID:
                return DEFAULT_SEEDED_ACADEMY_ID, DEFAULT_SEEDED_ACADEMY_NAME
            rec = get_academy(settings, def_acad)
            return rec["academy_id"], rec["academy_name"]
        if def_acad == DEFAULT_PUBLIC_ACADEMY_ID and clean_email:
            return DEFAULT_PUBLIC_ACADEMY_ID, DEFAULT_PUBLIC_ACADEMY_NAME
    prefix = clean_email.split("@")[0] if "@" in clean_email else clean_email
    slug = normalize_academy_slug(f"academy-{prefix}" if prefix else "academy-personal", default="academy-personal")
    return slug, DEFAULT_FALLBACK_ACADEMY_NAME


def list_academy_references(settings: Settings, academy_id: str) -> list[KnowledgeDocument]:
    """Returns private coaching notes and reference video docs strictly for academy_id."""
    slug = normalize_academy_slug(academy_id, default=DEFAULT_SEEDED_ACADEMY_ID)
    ensure_academy_hydrated_from_gcs(settings, slug)
    path = _academy_refs_path(settings, slug)
    if not path.is_file():
        return []
    docs: list[KnowledgeDocument] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        with contextlib.suppress(ValueError, json.JSONDecodeError):
            doc = KnowledgeDocument.model_validate_json(line)
            if doc.academy_id == slug:
                docs.append(doc)
    return docs


def add_academy_reference(
    settings: Settings,
    academy_id: str,
    *,
    title: str,
    text: str,
    position: str = "all",
    belt: str = "white",
    source_url: str = "",
    reference_type: str = "note",
    instructor: str = "",
    tags: list[str] | None = None,
    timestamp_sec: int | None = None,
) -> KnowledgeDocument:
    """Appends a tenant-isolated reference note or video link into academy_references/<slug>.jsonl."""
    slug = normalize_academy_slug(academy_id, default=DEFAULT_SEEDED_ACADEMY_ID)
    if slug == "global":
        slug = "academy-global"
    academy = get_academy(settings, slug)
    clean_title = sanitize_text(title)
    clean_text = sanitize_text(text)
    if not clean_title:
        raise ValueError("Reference title is required.")
    if not clean_text:
        raise ValueError("Reference text or coaching detail is required.")

    ref_kind = "video" if str(reference_type).strip().lower() == "video" else "note"
    raw_seed = f"{slug}:{clean_title}:{clean_text[:120]}:{time.time_ns()}"
    digest = hashlib.sha256(raw_seed.encode("utf-8")).hexdigest()[:12]
    doc_id = f"acad-{slug}-{ref_kind}-{digest}"
    belt_norm = str(belt or "white").strip().lower()
    if belt_norm not in ("all", "white", "blue", "purple", "brown", "black"):
        belt_norm = "white"
    pos_can = canonicalize_position(position)
    clean_url = (source_url or "").strip() or f"local://academy/{slug}/{doc_id}"
    clean_instructor = sanitize_text(instructor) or academy["academy_name"]
    clean_tags = list(dict.fromkeys([slug, ref_kind, pos_can, *(tags or [])]))

    doc = KnowledgeDocument(
        doc_id=doc_id,
        corpus="cta",
        academy_id=slug,
        title=clean_title,
        section_or_belt=belt_norm,
        position=pos_can,
        text=clean_text,
        source_url=clean_url,
        timestamp_sec=timestamp_sec,
        tags=clean_tags,
        metadata={
            "academy_id": slug,
            "academy_name": academy["academy_name"],
            "instructor": clean_instructor,
            "min_belt": belt_norm,
            "coaching_cue": clean_text[:220],
            "reference_type": ref_kind,
            "source_kind": "academy_private_reference",
            "created_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        },
    )

    path = _academy_refs_path(settings, slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(doc.model_dump(mode="json"), ensure_ascii=True, sort_keys=True) + "\n")
    if settings.environment == "cloud" and (settings.gcs_bucket or "").strip():
        push_academy_to_gcs(settings, slug)
    return doc


def build_academy_sqlite_index(
    settings: Settings,
    academy_id: str,
    *,
    embed_cloud: bool = True,
) -> dict[str, Any]:
    """Builds a tenant-isolated SQLite FTS5 BM25 + gemini-embedding-2 + n-gram index for an academy."""
    slug = normalize_academy_slug(academy_id, default=DEFAULT_SEEDED_ACADEMY_ID)
    docs = list_academy_references(settings, slug)
    db_path = _academy_index_db_path(settings, slug)
    if not docs:
        if db_path.exists():
            db_path.unlink()
        return {"academy_id": slug, "doc_count": 0, "embedding_backend": "none"}

    embed_inputs = [
        f"{d.title} | {d.position} | {' '.join(d.tags)} | {d.text[:6000]}"
        for d in docs
    ]
    local_vecs = [compute_local_embedding(inp, EMBEDDING_DIM) for inp in embed_inputs]
    primary_vecs = local_vecs
    embedding_backend = "local-ngram-768"
    embedding_model = "local-hashed-word-char-ngram-768"

    if embed_cloud and settings.gemini_api_key:
        from google.genai.errors import APIError

        try:
            primary_vecs = compute_cloud_embeddings(
                embed_inputs,
                api_key=settings.gemini_api_key,
                model_name=settings.embedding_model,
                dim=EMBEDDING_DIM,
            )
            embedding_backend = "gemini-embedding-2"
            embedding_model = settings.embedding_model
        except (APIError, OSError, RuntimeError, ValueError, TypeError):
            primary_vecs = local_vecs

    db_path.parent.mkdir(parents=True, exist_ok=True)
    _build_sqlite_db(
        db_path=db_path,
        all_docs=docs,
        primary_vecs=primary_vecs,
        local_vecs=local_vecs,
        embedding_backend=embedding_backend,
        embedding_model=embedding_model,
        version=f"academy-{slug}",
    )
    return {
        "academy_id": slug,
        "doc_count": len(docs),
        "embedding_backend": embedding_backend,
        "db_path": str(db_path),
    }


def search_academy_references(
    settings: Settings,
    academy_id: str,
    query: str,
    top_k: int = 5,
    position: str | None = None,
) -> list[KnowledgeHit]:
    """Searches strictly within a single academy's private store using FTS5 BM25 + Gemini Embedding 2 + n-grams."""
    slug = normalize_academy_slug(academy_id, default=DEFAULT_SEEDED_ACADEMY_ID)
    ensure_academy_hydrated_from_gcs(settings, slug)
    jsonl_path = _academy_refs_path(settings, slug)
    db_path = _academy_index_db_path(settings, slug)
    q_clean = (query or "").strip()
    q_lower = q_clean.lower()
    q_pos_can = canonicalize_position(position) if position else None

    if (
        top_k > 0
        and db_path.is_file()
        and jsonl_path.is_file()
        and db_path.stat().st_mtime >= jsonl_path.stat().st_mtime
    ):
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            meta = {
                str(r["key"]): str(r["value"])
                for r in conn.execute("SELECT key, value FROM meta;").fetchall()
            }
            backend = meta.get("embedding_backend", "local-ngram-768")
            rows = conn.execute(
                "SELECT doc_id, corpus, academy_id, title, section_or_belt, position, "
                "text, source_url, timestamp_sec, metadata_json, embedding, local_embedding "
                "FROM documents WHERE academy_id = ?;",
                (slug,),
            ).fetchall()
            if rows:
                bm25_map: dict[str, float] = {}
                fts_toks = [t.lower() for t in re.findall(r"[a-zA-Z0-9]{2,}", q_clean)]
                if fts_toks:
                    fts_expr = " OR ".join(f'"{tok}"*' for tok in dict.fromkeys(fts_toks[:16]))
                    with contextlib.suppress(sqlite3.Error):
                        fts_rows = conn.execute(
                            "SELECT doc_id, -bm25(documents_fts, 0.0, 0.4, 4.0, 3.5, 2.5, 1.4, 3.0) AS sc "
                            "FROM documents_fts WHERE documents_fts MATCH ? LIMIT 120;",
                            (fts_expr,),
                        ).fetchall()
                        for fr in fts_rows:
                            bm25_map[str(fr["doc_id"])] = max(0.0, float(fr["sc"]))
                        if bm25_map:
                            mx = max(bm25_map.values())
                            if mx > 1e-8:
                                bm25_map = {k: v / mx for k, v in bm25_map.items()}

                q_local = compute_local_embedding(q_clean or (position or ""), EMBEDDING_DIM)
                q_prim = q_local
                used_cloud = False
                if backend == "gemini-embedding-2" and settings.gemini_api_key and q_clean:
                    with contextlib.suppress(Exception):
                        q_prim = compute_cloud_embeddings(
                            [q_clean],
                            api_key=settings.gemini_api_key,
                            model_name=settings.embedding_model,
                            dim=EMBEDDING_DIM,
                        )[0]
                        used_cloud = True

                q_tokens = [tok for tok in q_lower.split() if len(tok) >= 2]
                scored_sql: list[tuple[float, sqlite3.Row]] = []
                for r in rows:
                    if q_pos_can and q_pos_can != "all" and not positions_match(q_pos_can, str(r["position"])):
                        continue
                    p_vec = np.frombuffer(r["embedding"], dtype=np.float32)
                    l_vec = np.frombuffer(r["local_embedding"], dtype=np.float32)
                    sem = max(0.0, float(p_vec @ q_prim))
                    ng = max(0.0, float(l_vec @ q_local))
                    lex = bm25_map.get(str(r["doc_id"]), 0.0)
                    title_low = str(r["title"]).lower()
                    title_lex = (
                        sum(1 for tok in q_tokens if tok in title_low) / float(len(q_tokens))
                        if q_tokens
                        else 0.0
                    )
                    base = (0.40 * lex + 0.45 * sem + 0.15 * ng) if used_cloud else (0.54 * lex + 0.46 * ng)
                    sc = base + 0.22 * title_lex + 0.12
                    if len(q_lower) >= 4 and q_lower in title_low:
                        sc += 0.16
                    scored_sql.append((sc, r))

                scored_sql.sort(key=lambda pair: pair[0], reverse=True)
                return [
                    KnowledgeHit(
                        doc_id=str(r["doc_id"]),
                        corpus=str(r["corpus"]),  # type: ignore[arg-type]
                        academy_id=str(r["academy_id"]),
                        title=str(r["title"]),
                        section_or_belt=str(r["section_or_belt"]),
                        position=str(r["position"]),
                        text=str(r["text"])[:2400],
                        source_url=str(r["source_url"]),
                        timestamp_sec=r["timestamp_sec"],
                        score=round(float(sc), 4),
                        metadata=json.loads(r["metadata_json"]),
                    )
                    for sc, r in scored_sql[:top_k]
                ]
        finally:
            conn.close()

    docs = list_academy_references(settings, academy_id)
    if not docs or top_k <= 0:
        return []

    q_tokens = [tok for tok in q_lower.split() if len(tok) >= 2]
    q_vec = compute_local_embedding(q_clean or (position or ""), EMBEDDING_DIM)

    scored: list[tuple[float, KnowledgeDocument]] = []
    for doc in docs:
        if q_pos_can and q_pos_can != "all" and not positions_match(q_pos_can, doc.position):
            continue
        doc_blob = f"{doc.title} {doc.section_or_belt} {doc.position} {' '.join(doc.tags)} {doc.text}"
        d_vec = compute_local_embedding(doc_blob, EMBEDDING_DIM)
        sem = max(0.0, float(d_vec @ q_vec))
        blob_low = doc_blob.lower()
        lex = 0.0
        title_low = doc.title.lower()
        title_lex = 0.0
        if q_tokens:
            matches = sum(1 for tok in q_tokens if tok in blob_low)
            lex = matches / float(len(q_tokens))
            t_matches = sum(1 for tok in q_tokens if tok in title_low)
            title_lex = t_matches / float(len(q_tokens))
        score = 0.56 * lex + 0.44 * sem + 0.25 * title_lex + 0.12
        if len(q_lower) >= 4 and q_lower in title_low:
            score += 0.18
        scored.append((score, doc))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [
        KnowledgeHit(
            doc_id=doc.doc_id,
            corpus=doc.corpus,
            academy_id=doc.academy_id,
            title=doc.title,
            section_or_belt=doc.section_or_belt,
            position=doc.position,
            text=doc.text,
            source_url=doc.source_url,
            timestamp_sec=doc.timestamp_sec,
            score=round(float(sc), 4),
            metadata=doc.metadata,
        )
        for sc, doc in scored[:top_k]
    ]
