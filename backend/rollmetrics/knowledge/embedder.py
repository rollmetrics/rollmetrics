"""Persistent Google GenAI client singleton and cloud embedding helper."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

EMBEDDING_DIM = 768
_CLIENT_LOCK = threading.Lock()
_GENAI_CLIENT_CACHE: dict[tuple[str, int], Any] = {}


def get_genai_client(api_key: str) -> Any:
    """Returns a cached genai.Client singleton keyed by (api_key, id(genai.Client))."""
    from google import genai

    key = (api_key, id(genai.Client))
    with _CLIENT_LOCK:
        client = _GENAI_CLIENT_CACHE.get(key)
        if client is None:
            client = genai.Client(api_key=api_key)
            _GENAI_CLIENT_CACHE[key] = client
        return client


def _normalize_embedding(vals: list[float] | Any, dim: int) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float32)
    if arr.shape[0] != dim:
        resized = np.zeros(dim, dtype=np.float32)
        copy_len = min(dim, arr.shape[0])
        resized[:copy_len] = arr[:copy_len]
        arr = resized
    norm = float(np.linalg.norm(arr))
    if norm > 1e-8:
        arr = arr / norm
    return arr


def compute_cloud_embeddings(
    texts: list[str],
    api_key: str,
    model_name: str = "gemini-embedding-2",
    dim: int = EMBEDDING_DIM,
) -> list[np.ndarray]:
    """Computes L2-normalized vectors via a persistent cached genai.Client."""
    from google.genai import types

    client = get_genai_client(api_key)
    cfg = types.EmbedContentConfig(output_dimensionality=dim)
    results: list[np.ndarray] = []
    batch_size = 32
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        content_objs = [types.Content(parts=[types.Part.from_text(text=t)]) for t in batch]
        resp = client.models.embed_content(model=model_name, contents=content_objs, config=cfg)
        embeddings = resp.embeddings or []
        if len(embeddings) == len(batch):
            for emb in embeddings:
                results.append(_normalize_embedding(emb.values, dim))
        else:
            def _embed_one(item: str) -> np.ndarray:
                single = client.models.embed_content(model=model_name, contents=item, config=cfg)
                if not single.embeddings:
                    raise RuntimeError("Empty embedding response")
                return _normalize_embedding(single.embeddings[0].values, dim)

            with ThreadPoolExecutor(max_workers=8) as pool:
                results.extend(list(pool.map(_embed_one, batch)))
    return results
