"""Private academy curriculum corpus loader (runtime-only, never bundled in public git)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from rollmetrics.knowledge.schema import KnowledgeDocument


def yt_timestamp_url(video_id: str, timestamp_sec: int) -> str:
    """Formats canonical YouTube timestamp jump-link."""
    sec = max(0, int(timestamp_sec))
    return f"https://www.youtube.com/watch?v={video_id}&t={sec}s"


def build_cta_corpus() -> tuple[list[KnowledgeDocument], dict[str, Any]]:
    """Loads optional private academy curriculum JSONL from ROLLMETRICS_PRIVATE_CTA_JSONL."""
    raw_path = os.environ.get("ROLLMETRICS_PRIVATE_CTA_JSONL", "").strip()
    if raw_path:
        jsonl_path = Path(raw_path).expanduser()
        if jsonl_path.is_file():
            docs: list[KnowledgeDocument] = []
            for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    docs.append(KnowledgeDocument.model_validate_json(ln))
            return docs, {
                "total_cta_docs": len(docs),
                "source": "private_jsonl_env",
                "path": str(jsonl_path),
            }
    return [], {"total_cta_docs": 0, "source": "private_runtime_only"}
