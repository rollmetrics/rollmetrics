"""RollMetrics 3-part IBJJF & CTA benchmark evaluation and Multi-Model Arena package."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from rollmetrics.evals.pricing import (
    MODEL_PRICING_TABLE,
    ModelPricing,
    estimate_workload_costs,
    get_model_pricing,
    register_model_pricing,
    serialize_pricing_table,
)

if TYPE_CHECKING:
    from rollmetrics.evals.datasets import (
        default_cta_coaching_queries,
        default_ibjjf_rule_cases,
        default_match_timelines,
        ensure_eval_datasets,
    )
    from rollmetrics.evals.model_bench import (
        DEFAULT_ARENA_MODELS,
        GOLDEN_ARENA_FIXTURES,
        LIVE_HUD_LATENCY_BUDGET_MS,
        run_model_arena,
        scorecard_path_for_version,
    )
    from rollmetrics.evals.runner import run_benchmark_suite

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "default_cta_coaching_queries": ("rollmetrics.evals.datasets", "default_cta_coaching_queries"),
    "default_ibjjf_rule_cases": ("rollmetrics.evals.datasets", "default_ibjjf_rule_cases"),
    "default_match_timelines": ("rollmetrics.evals.datasets", "default_match_timelines"),
    "ensure_eval_datasets": ("rollmetrics.evals.datasets", "ensure_eval_datasets"),
    "DEFAULT_ARENA_MODELS": ("rollmetrics.evals.model_bench", "DEFAULT_ARENA_MODELS"),
    "GOLDEN_ARENA_FIXTURES": ("rollmetrics.evals.model_bench", "GOLDEN_ARENA_FIXTURES"),
    "LIVE_HUD_LATENCY_BUDGET_MS": ("rollmetrics.evals.model_bench", "LIVE_HUD_LATENCY_BUDGET_MS"),
    "run_model_arena": ("rollmetrics.evals.model_bench", "run_model_arena"),
    "scorecard_path_for_version": ("rollmetrics.evals.model_bench", "scorecard_path_for_version"),
    "run_benchmark_suite": ("rollmetrics.evals.runner", "run_benchmark_suite"),
}

__all__ = [
    "DEFAULT_ARENA_MODELS",
    "GOLDEN_ARENA_FIXTURES",
    "LIVE_HUD_LATENCY_BUDGET_MS",
    "MODEL_PRICING_TABLE",
    "ModelPricing",
    "default_cta_coaching_queries",
    "default_ibjjf_rule_cases",
    "default_match_timelines",
    "ensure_eval_datasets",
    "estimate_workload_costs",
    "get_model_pricing",
    "register_model_pricing",
    "run_benchmark_suite",
    "run_model_arena",
    "scorecard_path_for_version",
    "serialize_pricing_table",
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
