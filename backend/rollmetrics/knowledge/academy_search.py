"""In-memory hybrid semantic + FTS5 BM25 + graph-authority search engine for private academy curricula.

Loads hybrid_search.sqlite once per Cloud Run instance (from local path or configured private GCS
bucket), embeds queries with gemini-embedding-2 (768-dim),
and fuses cosine similarity, SQLite FTS5 Porter BM25, 4-char/word n-grams, and precomputed
embedding-graph authority scores.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np

logger = logging.getLogger(__name__)

EMBED_MODEL = "gemini-embedding-2"
EMBED_DIM = 768
TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
CURRICULUM_TO_TAB: dict[str, str] = {
    "ibjjf-adult-gi": "ibjjf",
    "caio-terra-online": "cta",
    "caio-terra-library": "library",
}
DEFAULT_CACHE_PATH = Path(tempfile.gettempdir()) / "rollmetrics_cta_hybrid_search.sqlite"


def compute_ngram_vec(text: str, dim: int = EMBED_DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    toks = TOKEN_RE.findall((text or "").lower())
    for i, tok in enumerate(toks):
        for feat, w in (
            (f"w1:{tok}", 1.0),
            (f"w2:{tok}_{toks[i + 1]}", 0.85) if i + 1 < len(toks) else ("", 0.0),
        ):
            if not feat:
                continue
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            vec[val % dim] += w * (1.0 if (val >> 63) == 0 else -1.0)
        padded = f"<{tok}>"
        for j in range(max(0, len(padded) - 3)):
            cg = f"c4:{padded[j : j + 4]}"
            digest = hashlib.blake2b(cg.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            vec[val % dim] += 0.45 * (1.0 if (val >> 63) == 0 else -1.0)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def _strip_doc_prefix(doc_id: str) -> str:
    if ":" in doc_id:
        return doc_id.split(":", 1)[1]
    return doc_id


class AcademyHybridSearchEngine:
    """Thread-safe lazy-loaded hybrid search index over the 3,509-item BJJ compendium."""

    def __init__(
        self,
        *,
        local_db_path: Path | None = None,
        gcs_bucket: str = "",
        gcs_object: str = "compendium/hybrid_search.sqlite",
        cache_path: Path = DEFAULT_CACHE_PATH,
        embed_fn: Callable[[str, str], np.ndarray] | None = None,
    ) -> None:
        from rollmetrics.config import get_settings

        self._local_db_path = local_db_path
        self._gcs_bucket = (gcs_bucket or get_settings().resolved_private_curriculum_bucket).strip()
        self._gcs_object = (gcs_object or "compendium/hybrid_search.sqlite").lstrip("/")
        self._cache_path = cache_path
        self._embed_fn = embed_fn

        self._lock = threading.Lock()
        self._loaded = False
        self._db_path: Path | None = None
        self._doc_ids: list[str] = []
        self._doc_idx: dict[str, int] = {}
        self._raw_ids: list[str] = []
        self._tabs: list[str] = []
        self._gem_mat: np.ndarray = np.zeros((0, EMBED_DIM), dtype=np.float32)
        self._ng_mat: np.ndarray = np.zeros((0, EMBED_DIM), dtype=np.float32)
        self._authority: np.ndarray = np.zeros(0, dtype=np.float32)

        self._qcache_lock = threading.Lock()
        self._qcache: OrderedDict[str, np.ndarray] = OrderedDict()

    def _download_from_gcs(self, token_provider: Callable[[], str | None]) -> Path | None:
        token = token_provider()
        if not token or not self._gcs_bucket:
            return None
        url = f"https://storage.googleapis.com/{self._gcs_bucket}/{self._gcs_object}"
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = self._cache_path.with_suffix(".sqlite.part")
        try:
            with httpx.stream(
                "GET",
                url,
                headers={"Authorization": f"Bearer {token}"},
                timeout=httpx.Timeout(60.0, connect=10.0),
            ) as resp:
                if resp.status_code != 200:
                    logger.warning(
                        "CTA hybrid_search.sqlite GCS fetch returned HTTP %s",
                        resp.status_code,
                    )
                    return None
                with part_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                        if chunk:
                            fh.write(chunk)
            part_path.replace(self._cache_path)
            return self._cache_path
        except (httpx.HTTPError, OSError) as exc:
            logger.warning("Failed downloading CTA hybrid_search.sqlite from GCS: %s", exc)
            try:
                if part_path.exists():
                    part_path.unlink()
            except OSError:
                pass
            return None

    def _resolve_db_path(self, token_provider: Callable[[], str | None]) -> Path | None:
        if self._local_db_path and self._local_db_path.is_file():
            return self._local_db_path
        env_path = os.environ.get("CTA_HYBRID_DB_PATH", "").strip()
        if env_path and Path(env_path).is_file():
            return Path(env_path)
        if self._cache_path.is_file() and self._cache_path.stat().st_size > 100_000:
            return self._cache_path
        return self._download_from_gcs(token_provider)

    def ensure_loaded(self, token_provider: Callable[[], str | None]) -> bool:
        if self._loaded:
            return True
        with self._lock:
            if self._loaded:
                return True
            db_path = self._resolve_db_path(token_provider)
            if not db_path or not db_path.is_file():
                return False

            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(docs)")}
                auth_expr = "COALESCE(authority_score, 0.75)" if "authority_score" in cols else "0.75"
                rows = conn.execute(
                    f"SELECT doc_id, curriculum, gem_vec, ng_vec, {auth_expr} "
                    "FROM docs WHERE gem_vec IS NOT NULL ORDER BY rowid"
                ).fetchall()
            finally:
                conn.close()

            if not rows:
                return False

            doc_ids: list[str] = []
            raw_ids: list[str] = []
            tabs: list[str] = []
            gem_list: list[np.ndarray] = []
            ng_list: list[np.ndarray] = []
            auth_list: list[float] = []

            for doc_id, cur, gblob, nblob, auth in rows:
                s_id = str(doc_id)
                doc_ids.append(s_id)
                raw_ids.append(_strip_doc_prefix(s_id))
                tabs.append(CURRICULUM_TO_TAB.get(str(cur), "library"))
                gv = np.frombuffer(gblob, dtype=np.float32).copy()
                nv = (
                    np.frombuffer(nblob, dtype=np.float32).copy()
                    if nblob
                    else np.zeros(EMBED_DIM, dtype=np.float32)
                )
                gem_list.append(gv)
                ng_list.append(nv)
                auth_list.append(float(auth if auth is not None else 0.75))

            gem_mat = np.vstack(gem_list).astype(np.float32)
            gnorms = np.linalg.norm(gem_mat, axis=1, keepdims=True)
            gem_mat = np.divide(gem_mat, np.where(gnorms > 1e-8, gnorms, 1.0))

            ng_mat = np.vstack(ng_list).astype(np.float32)
            nnorms = np.linalg.norm(ng_mat, axis=1, keepdims=True)
            ng_mat = np.divide(ng_mat, np.where(nnorms > 1e-8, nnorms, 1.0))

            self._db_path = db_path
            self._doc_ids = doc_ids
            self._doc_idx = {d: i for i, d in enumerate(doc_ids)}
            self._raw_ids = raw_ids
            self._tabs = tabs
            self._gem_mat = gem_mat
            self._ng_mat = ng_mat
            self._authority = np.asarray(auth_list, dtype=np.float32)
            self._loaded = True
            logger.info("Loaded CTA hybrid search index: %d docs from %s", len(doc_ids), db_path)
            return True

    def _embed_query(self, query: str, api_key: str) -> np.ndarray | None:
        key = query.strip().lower()
        with self._qcache_lock:
            cached = self._qcache.get(key)
            if cached is not None:
                self._qcache.move_to_end(key)
                return cached

        vec: np.ndarray | None = None
        if self._embed_fn is not None:
            vec = self._embed_fn(query, api_key)
        elif api_key:
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=api_key)
                resp = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=query[:1000],
                    config=types.EmbedContentConfig(output_dimensionality=EMBED_DIM),
                )
                if resp.embeddings and resp.embeddings[0].values:
                    arr = np.asarray(resp.embeddings[0].values, dtype=np.float32)
                    n = float(np.linalg.norm(arr))
                    vec = arr / n if n > 1e-8 else arr
            except Exception as exc:  # noqa: BLE001
                logger.warning("Gemini query embedding failed (falling back to lexical): %s", exc)
                vec = None

        if vec is not None:
            with self._qcache_lock:
                self._qcache[key] = vec
                self._qcache.move_to_end(key)
                while len(self._qcache) > 256:
                    self._qcache.popitem(last=False)
        return vec

    def search(
        self,
        query: str,
        *,
        scope: str = "all",
        limit: int = 40,
        api_key: str = "",
        token_provider: Callable[[], str | None],
    ) -> dict[str, Any]:
        clean_q = (query or "").strip()
        if len(clean_q) < 2:
            return {"query": clean_q, "scope": scope, "mode": "empty", "results": []}

        if not self.ensure_loaded(token_provider):
            return {"query": clean_q, "scope": scope, "mode": "unavailable", "results": []}

        n = len(self._doc_ids)
        scope_clean = scope if scope in ("all", "ibjjf", "cta", "library") else "all"
        limit_clean = max(1, min(100, int(limit)))

        # 1. SQLite FTS5 Porter BM25 lexical scores
        lex_scores = np.zeros(n, dtype=np.float32)
        toks = TOKEN_RE.findall(clean_q.lower())
        if toks and self._db_path is not None:
            expr = " OR ".join(f'"{t}"*' for t in dict.fromkeys(toks[:16]))
            conn = sqlite3.connect(f"file:{self._db_path}?mode=ro", uri=True)
            try:
                rows = conn.execute(
                    "SELECT doc_id, -bm25(docs_fts, 0.0, 0.4, 4.5, 2.0, 2.8, 1.4) AS sc "
                    "FROM docs_fts WHERE docs_fts MATCH ? LIMIT 250;",
                    (expr,),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
            finally:
                conn.close()
            if rows:
                mx = max(max(0.0, float(r[1])) for r in rows) or 1.0
                for did, sc in rows:
                    idx = self._doc_idx.get(str(did))
                    if idx is not None:
                        lex_scores[idx] = max(0.0, float(sc)) / mx

        # 2. 4-char/word n-gram cosine similarity
        q_ng = compute_ngram_vec(clean_q)
        ng_scores = np.maximum(0.0, self._ng_mat @ q_ng)

        # 3. Gemini Embedding 2 semantic similarity
        q_gem = self._embed_query(clean_q, api_key)
        if q_gem is not None and q_gem.shape == (EMBED_DIM,):
            sem_raw = np.maximum(0.0, self._gem_mat @ q_gem)
            # Rescale cosine similarity into a crisp 0..1 signal so top semantic hits pop cleanly
            sem_norm = np.clip((sem_raw - 0.42) / 0.36, 0.0, 1.0)
            rel = 0.52 * sem_norm + 0.36 * lex_scores + 0.12 * ng_scores
            mode = "hybrid_embedding"
        else:
            sem_raw = np.zeros(n, dtype=np.float32)
            rel = 0.65 * lex_scores + 0.35 * ng_scores
            mode = "lexical_fallback"

        # 4. Apply graph PageRank / catalog authority prior gently
        final_scores = rel * (0.82 + 0.18 * self._authority)

        # Scope mask
        if scope_clean != "all":
            mask = np.array([t == scope_clean for t in self._tabs], dtype=bool)
            final_scores = np.where(mask, final_scores, -1.0)

        # Top-K extraction
        k_eff = min(limit_clean, n)
        top_idx = np.argpartition(-final_scores, kth=k_eff - 1)[:k_eff]
        top_idx = top_idx[np.argsort(-final_scores[top_idx])]

        results: list[dict[str, Any]] = []
        for idx in top_idx:
            i = int(idx)
            sc = float(final_scores[i])
            if sc <= 0.02:
                continue
            results.append(
                {
                    "id": self._raw_ids[i],
                    "tab": self._tabs[i],
                    "score": round(sc, 4),
                    "semantic": round(float(sem_raw[i]), 3),
                    "lexical": round(float(lex_scores[i]), 3),
                    "authority": round(float(self._authority[i]), 3),
                }
            )

        return {
            "query": clean_q,
            "scope": scope_clean,
            "mode": mode,
            "results": results,
        }


_ENGINE_SINGLETON: AcademyHybridSearchEngine | None = None
_ENGINE_LOCK = threading.Lock()


def get_academy_search_engine(gcs_bucket: str = "") -> AcademyHybridSearchEngine:
    global _ENGINE_SINGLETON
    if _ENGINE_SINGLETON is not None:
        return _ENGINE_SINGLETON
    with _ENGINE_LOCK:
        if _ENGINE_SINGLETON is None:
            _ENGINE_SINGLETON = AcademyHybridSearchEngine(gcs_bucket=gcs_bucket)
        return _ENGINE_SINGLETON


# Backwards-compatible aliases
CtaHybridSearchEngine = AcademyHybridSearchEngine
get_cta_search_engine = get_academy_search_engine
