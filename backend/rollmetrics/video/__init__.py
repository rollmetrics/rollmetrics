"""Pre-recorded film room, live mat refereeing, video ingestion, and visual media studio."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rollmetrics.video.analyzer import MatchAnalyzer
    from rollmetrics.video.ingest import (
        ExtractedFrame,
        VideoMetadata,
        download_video_url,
        extract_frame_burst,
        ingest_video_source,
        is_video_url,
        normalize_video_720p,
        resolve_binary,
        validate_video_file,
    )
    from rollmetrics.video.live_session import LiveRefereeSession
    from rollmetrics.video.media_studio import MediaStudio

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MatchAnalyzer": ("rollmetrics.video.analyzer", "MatchAnalyzer"),
    "LiveRefereeSession": ("rollmetrics.video.live_session", "LiveRefereeSession"),
    "MediaStudio": ("rollmetrics.video.media_studio", "MediaStudio"),
    "ExtractedFrame": ("rollmetrics.video.ingest", "ExtractedFrame"),
    "VideoMetadata": ("rollmetrics.video.ingest", "VideoMetadata"),
    "download_video_url": ("rollmetrics.video.ingest", "download_video_url"),
    "extract_frame_burst": ("rollmetrics.video.ingest", "extract_frame_burst"),
    "ingest_video_source": ("rollmetrics.video.ingest", "ingest_video_source"),
    "is_video_url": ("rollmetrics.video.ingest", "is_video_url"),
    "normalize_video_720p": ("rollmetrics.video.ingest", "normalize_video_720p"),
    "resolve_binary": ("rollmetrics.video.ingest", "resolve_binary"),
    "validate_video_file": ("rollmetrics.video.ingest", "validate_video_file"),
}

__all__ = [
    "ExtractedFrame",
    "LiveRefereeSession",
    "MatchAnalyzer",
    "MediaStudio",
    "VideoMetadata",
    "download_video_url",
    "extract_frame_burst",
    "ingest_video_source",
    "is_video_url",
    "normalize_video_720p",
    "resolve_binary",
    "validate_video_file",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
