"""Dual-model vision providers (Cloud Gemini 4 Hydrogen/Neon + Local Ollama Gemma)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from rollmetrics.providers.base import (
    ADJUDICATION_JSON_SCHEMA,
    FRAME_OBSERVATION_JSON_SCHEMA,
    VIDEO_ANALYSIS_JSON_SCHEMA,
    FrameObservation,
    ProviderTelemetry,
    VideoVisionResult,
    VisionProvider,
    parse_json_lenient,
)

if TYPE_CHECKING:
    from rollmetrics.providers.factory import check_providers_health, get_vision_provider
    from rollmetrics.providers.gemini_cloud import (
        GeminiCloudProvider,
        extract_interaction_text,
        extract_interaction_usage,
    )
    from rollmetrics.providers.ollama_local import (
        OllamaLocalProvider,
        select_best_ollama_vision_model,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "check_providers_health": ("rollmetrics.providers.factory", "check_providers_health"),
    "get_vision_provider": ("rollmetrics.providers.factory", "get_vision_provider"),
    "GeminiCloudProvider": ("rollmetrics.providers.gemini_cloud", "GeminiCloudProvider"),
    "extract_interaction_text": ("rollmetrics.providers.gemini_cloud", "extract_interaction_text"),
    "extract_interaction_usage": ("rollmetrics.providers.gemini_cloud", "extract_interaction_usage"),
    "OllamaLocalProvider": ("rollmetrics.providers.ollama_local", "OllamaLocalProvider"),
    "select_best_ollama_vision_model": (
        "rollmetrics.providers.ollama_local",
        "select_best_ollama_vision_model",
    ),
}

__all__ = [
    "ADJUDICATION_JSON_SCHEMA",
    "FRAME_OBSERVATION_JSON_SCHEMA",
    "VIDEO_ANALYSIS_JSON_SCHEMA",
    "FrameObservation",
    "GeminiCloudProvider",
    "OllamaLocalProvider",
    "ProviderTelemetry",
    "VideoVisionResult",
    "VisionProvider",
    "check_providers_health",
    "extract_interaction_text",
    "extract_interaction_usage",
    "get_vision_provider",
    "parse_json_lenient",
    "select_best_ollama_vision_model",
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
