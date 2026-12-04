#!/usr/bin/env python3
"""Calibration validation, Gold annotation sync, and Tufte Error-Bar Pareto CLI.

Strictly enforces calibration split discipline for iterative Points-MAE research:
refuses ``heldout`` unless ``--locked-final-heldout`` is explicitly provided, and
never emits per-match ``heldout`` predictions.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from PIL import Image, ImageDraw, ImageFont
from rollmetrics.evals.scoreboard_bench.metrics import (
    aggregate_split_metrics,
    paired_bootstrap_mae_test,
    score_match_prediction,
)
from rollmetrics.evals.scoreboard_bench.runner import (
    load_labels_jsonl,
    load_matches_jsonl,
    write_labels_jsonl,
)
from rollmetrics.evals.scoreboard_bench.schema import (
    CompactScore,
    GroundTruthMatchLabel,
    HoldoutContaminationError,
    MatchPredictionRecord,
    ScoreDeltaEvent,
)
from rollmetrics.evals.scoreboard_bench.splits import load_and_verify_splits

DEFAULT_V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
DEFAULT_BASELINE_VISIBLE_KEY = "gemini-4-neon:id_locked_v2:global_var"
DEFAULT_BASELINE_MASKED_KEY = "gemini-4-neon:grappling_only:global_var:ref_masked"
EXCLUDED_MARKER = "EXCLUDED_NO_SCOREBOARD"
GOLD_HUMAN_LABELER_ID = "gold_human_verified_v2"

VALID_WINNERS = {"A", "B", "draw", "referee_decision"}
VALID_METHODS = {"points", "advantages", "penalties", "submission", "dq", "referee_decision"}

# Known reference strategies included on the Calibration Pareto chart when cached.
REFERENCE_PARETO_SERIES: list[tuple[str, str, Literal["Ref-Visible", "Ref-Masked"]]] = [
    ("ollama/gemma3:4b:standard_ref_aware", "Local Gemma ($0)", "Ref-Visible"),
    ("gemini-4-hydrogen:id_locked_v2:dedupe_8s", "Hydrogen Whole-Video", "Ref-Visible"),
    ("gemini-4-hydrogen:standard_ref_aware:ref_masked", "Hydrogen Ref-Masked", "Ref-Masked"),
    ("gemini-4-neon:id_locked_v2", "Neon Whole-Video", "Ref-Visible"),
    (DEFAULT_BASELINE_VISIBLE_KEY, "Consensus Global-VAR", "Ref-Visible"),
    (DEFAULT_BASELINE_MASKED_KEY, "Global-VAR Ref-Masked", "Ref-Masked"),
    ("gemini-4-neon:id_locked_v2:agentic_consensus", "agentic_consensus (gemini-4-neon)", "Ref-Visible"),
    ("gemini-4-neon:grappling_only:agentic_consensus:ref_masked", "agentic_consensus (gemini-4-neon)", "Ref-Masked"),
    ("gemini-4-hydrogen:id_locked_v2:agentic_consensus_tracked", "agentic_consensus_tracked (gemini-4-hydrogen)", "Ref-Visible"),
    ("gemini-4-hydrogen:grappling_only:agentic_consensus_tracked:ref_masked", "agentic_consensus_tracked (gemini-4-hydrogen)", "Ref-Masked"),
]


def validate_split_request(
    split: str,
    *,
    locked_final_heldout: bool = False,
) -> Literal["calibration", "heldout"]:
    """Enforces calibration-only research discipline unless locked final heldout is requested."""
    norm = str(split or "").strip().lower()
    if norm == "calibration":
        return "calibration"
    if norm == "heldout":
        if not locked_final_heldout:
            raise HoldoutContaminationError(
                "Refusing to evaluate on heldout split without --locked-final-heldout. "
                "Use --split calibration for all iterative research and validation."
            )
        return "heldout"
    raise ValueError(f"Unsupported split '{split}'. Expected 'calibration' or 'heldout'.")


def is_excluded_annotation(item: dict[str, Any]) -> bool:
    """Returns True when an exported human annotation marks a bout as EXCLUDED_NO_SCOREBOARD."""
    for field in ("notes", "status", "method", "winner"):
        val = str(item.get(field) or "")
        if EXCLUDED_MARKER in val.upper():
            return True
    return False


def fetch_annotations_from_url(
    url: str,
    *,
    auth_token: str = "",
    timeout_sec: float = 30.0,
) -> list[dict[str, Any]]:
    """Fetches exported human Gold annotations from /api/admin/annotations/export."""
    import httpx

    headers: dict[str, str] = {"Accept": "application/json"}
    token = auth_token.strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    resp = httpx.get(url, headers=headers, timeout=timeout_sec)
    resp.raise_for_status()
    payload = resp.json()
    return extract_annotation_items(payload)


def extract_annotation_items(payload: Any) -> list[dict[str, Any]]:
    """Normalizes /api/admin/annotations/export payloads (dict with 'items' or bare list)."""
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        items = payload.get("items")
        if isinstance(items, list):
            return [item for item in items if isinstance(item, dict)]
    raise ValueError("Annotation payload must be a JSON list or an object containing an 'items' list.")


def _infer_video_id(match_id: str) -> str:
    return re.sub(r"^(ibjjf|flograppling|youtube-colo)-", "", match_id)


def _normalize_winner(raw: Any) -> Literal["A", "B", "draw", "referee_decision"]:
    val = str(raw or "A").strip()
    upper = val.upper()
    if upper in ("A", "B"):
        return upper  # type: ignore[return-value]
    lower = val.lower()
    if lower in ("draw", "referee_decision"):
        return lower  # type: ignore[return-value]
    return "A"


def _normalize_method(raw: Any) -> Literal["points", "advantages", "penalties", "submission", "dq", "referee_decision"]:
    lower = str(raw or "points").strip().lower()
    if lower in VALID_METHODS:
        return lower  # type: ignore[return-value]
    return "points"


def sync_human_annotations_to_labels(
    annotations: list[dict[str, Any]],
    *,
    labels_path: Path,
    matches_path: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Merges human Gold annotations into labels.jsonl and strips EXCLUDED_NO_SCOREBOARD bouts."""
    labels_map: dict[str, GroundTruthMatchLabel] = (
        load_labels_jsonl(labels_path) if labels_path.exists() else {}
    )
    matches_map = (
        {m.match_id: m for m in load_matches_jsonl(matches_path)}
        if matches_path and matches_path.exists()
        else {}
    )

    merged_count = 0
    created_count = 0
    excluded_ids: list[str] = []
    skipped_invalid = 0

    for item in annotations:
        match_id = str(item.get("match_id") or "").strip()
        if not match_id:
            skipped_invalid += 1
            continue

        if is_excluded_annotation(item):
            labels_map.pop(match_id, None)
            excluded_ids.append(match_id)
            continue

        old_lbl = labels_map.get(match_id)
        match_entry = matches_map.get(match_id)

        start_sec = float(
            item.get("start_sec")
            if item.get("start_sec") is not None
            else (old_lbl.active_bout_start_sec if old_lbl else (match_entry.start_sec if match_entry else 0.0))
        )
        end_sec = float(
            item.get("end_sec")
            if item.get("end_sec") is not None
            else (old_lbl.active_bout_end_sec if old_lbl else (match_entry.end_sec if match_entry else 300.0))
        )
        if end_sec <= start_sec:
            end_sec = start_sec + 10.0

        stamped = item.get("stamped_events")
        events: list[ScoreDeltaEvent]
        if isinstance(stamped, list) and stamped:
            events = []
            for ev in stamped:
                if not isinstance(ev, dict):
                    continue
                athlete = str(ev.get("athlete") or "").strip().upper()
                if athlete not in ("A", "B"):
                    continue
                video_sec = max(0.0, float(ev.get("video_sec", 0.0)))
                elapsed = max(0.0, video_sec - start_sec)
                events.append(
                    ScoreDeltaEvent(
                        match_elapsed_sec=elapsed,
                        video_sec=video_sec,
                        athlete=athlete,  # type: ignore[arg-type]
                        pts_delta=max(0, int(ev.get("pts_delta", 0))),
                        adv_delta=max(0, int(ev.get("adv_delta", 0))),
                        pen_delta=max(0, int(ev.get("pen_delta", 0))),
                    )
                )
        elif old_lbl is not None:
            events = list(old_lbl.events)
        else:
            events = []

        video_id = (
            str(item.get("video_id") or "").strip()
            or (old_lbl.video_id if old_lbl else "")
            or (match_entry.video_id if match_entry else "")
            or _infer_video_id(match_id)
        )
        app_a = (
            str(item.get("athlete_a_appearance") or "").strip()
            or (old_lbl.athlete_a_appearance if old_lbl else "")
            or (match_entry.athlete_a_appearance if match_entry else "Blue Gi")
        )
        app_b = (
            str(item.get("athlete_b_appearance") or "").strip()
            or (old_lbl.athlete_b_appearance if old_lbl else "")
            or (match_entry.athlete_b_appearance if match_entry else "White Gi")
        )

        new_lbl = GroundTruthMatchLabel(
            match_id=match_id,
            video_id=video_id,
            active_bout_start_sec=max(0.0, start_sec),
            active_bout_end_sec=max(1.0, end_sec),
            athlete_a_appearance=app_a,
            athlete_b_appearance=app_b,
            events=events,
            final_score_a=CompactScore(
                points=max(0, int(item.get("pts_a", 0))),
                advantages=max(0, int(item.get("adv_a", 0))),
                penalties=max(0, int(item.get("pen_a", 0))),
            ),
            final_score_b=CompactScore(
                points=max(0, int(item.get("pts_b", 0))),
                advantages=max(0, int(item.get("adv_b", 0))),
                penalties=max(0, int(item.get("pen_b", 0))),
            ),
            winner=_normalize_winner(item.get("winner")),
            method=_normalize_method(item.get("method")),
            labeler_id=GOLD_HUMAN_LABELER_ID,
            human_spot_checked=True,
            notes=str(item.get("notes") or "").strip(),
        )
        if old_lbl is None:
            created_count += 1
        else:
            merged_count += 1
        labels_map[match_id] = new_lbl

    if not dry_run:
        write_labels_jsonl(labels_path, [labels_map[k] for k in sorted(labels_map)])

    return {
        "labels_path": str(labels_path),
        "merged_count": merged_count,
        "created_count": created_count,
        "excluded_count": len(excluded_ids),
        "excluded_match_ids": sorted(excluded_ids),
        "skipped_invalid": skipped_invalid,
        "total_labels": len(labels_map),
        "dry_run": dry_run,
    }


def load_predictions_cache(cache_path: Path) -> dict[tuple[str, str], MatchPredictionRecord]:
    """Loads predictions_cache.jsonl keeping the latest record per (match_id, model_id)."""
    cached: dict[tuple[str, str], MatchPredictionRecord] = {}
    if not cache_path.exists():
        return cached
    for raw_line in cache_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rec = MatchPredictionRecord.model_validate_json(line)
        cached[(rec.match_id, rec.model_id)] = rec
    return cached


def build_variant_key(
    model_id: str,
    prompt_variant: str,
    strategy: str,
    *,
    ref_masked: bool = False,
    dedupe_cooldown_sec: float = 0.0,
    zoom_verifier_model: str = "",
) -> str:
    """Matches the canonical variant_key naming convention used by v2_runner.py."""
    suffix = ""
    if strategy != "whole_video":
        suffix += f":{strategy}"
    if ref_masked:
        suffix += ":ref_masked"
    if zoom_verifier_model:
        suffix += f":zoom_{zoom_verifier_model}"
    elif dedupe_cooldown_sec > 0.0:
        suffix += f":dedupe_{int(dedupe_cooldown_sec)}s"
    return f"{model_id}:{prompt_variant}{suffix}"


def evaluate_variant_against_baseline(
    *,
    variant_key: str,
    label: str,
    mode: Literal["Ref-Visible", "Ref-Masked"],
    split: Literal["calibration", "heldout"],
    target_match_ids: set[str],
    labels: dict[str, GroundTruthMatchLabel],
    cache: dict[tuple[str, str], MatchPredictionRecord],
    baseline_variant_key: str,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluates one variant strictly on target_match_ids and runs paired bootstrap vs baseline."""
    eligible_ids = sorted(mid for mid in target_match_ids if mid in labels)
    cand_evals: list[dict[str, Any]] = []
    base_evals: list[dict[str, Any]] = []

    for mid in eligible_ids:
        gt = labels[mid]
        cand_pred = cache.get((mid, variant_key))
        if cand_pred is not None:
            cand_evals.append(score_match_prediction(gt, cand_pred))
        base_pred = cache.get((mid, baseline_variant_key))
        if base_pred is not None:
            base_evals.append(score_match_prediction(gt, base_pred))

    agg = aggregate_split_metrics(
        model_id=variant_key,
        split=split,
        match_evals=cand_evals,
    )
    is_baseline = variant_key == baseline_variant_key
    paired = paired_bootstrap_mae_test(
        base_evals,
        cand_evals,
        n_resamples=n_resamples,
        seed=seed,
    )

    return {
        "label": label,
        "variant_key": variant_key,
        "mode": mode,
        "split": split,
        "is_baseline": is_baseline,
        "baseline_variant_key": baseline_variant_key,
        "metrics": agg.model_dump(),
        "paired_test": paired,
    }


def _fmt_mae_ci(metrics: dict[str, Any]) -> str:
    mae = float(metrics.get("mae_points", 0.0))
    ci = metrics.get("mae_points_ci95") or []
    if len(ci) == 2:
        return f"{mae:.2f} [{float(ci[0]):.2f}, {float(ci[1]):.2f}]"
    return f"{mae:.2f}"


def _fmt_pct_ci(val: float, ci: list[float] | None) -> str:
    pct = val * 100.0
    if ci and len(ci) == 2:
        return f"{pct:.1f}% [{float(ci[0]) * 100.0:.1f}%, {float(ci[1]) * 100.0:.1f}%]"
    return f"{pct:.1f}%"


def _fmt_cost(usd: float) -> str:
    if usd <= 0.0:
        return "$0.000"
    if usd < 0.01:
        return f"${usd:.4f}"
    return f"${usd:.3f}"


def format_markdown_summary_table(
    rows: list[dict[str, Any]],
    *,
    split: str,
    baseline_label: str = "Consensus Global-VAR",
) -> str:
    """Renders a crisp Markdown table with CIs, paired bootstrap delta, p-value, and Dual Gate."""
    header_lines = [
        f"### RollMetrics Scoreboard-v2 Benchmark Summary (`{split}` split)",
        "",
        f"Baseline comparator: `{baseline_label}` (Dual Gate: `Delta MAE < 0` with paired bootstrap `p < 0.05` AND `Winner Acc >= baseline`).",
        "",
        "| Strategy | Mode | n | Points MAE (95% Boot CI) | Winner Acc (95% Wilson CI) | Exact Final Pts (95% Wilson CI) | Mean Cost | Delta MAE vs Baseline | p-value | Dual Gate |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for row in rows:
        m = row["metrics"]
        p = row["paired_test"]
        n = int(m.get("match_count", 0))
        mae_str = _fmt_mae_ci(m)
        win_str = _fmt_pct_ci(float(m.get("winner_accuracy", 0.0)), m.get("winner_accuracy_ci95"))
        exact_str = _fmt_pct_ci(
            float(m.get("exact_final_points_accuracy", 0.0)),
            m.get("exact_points_ci95"),
        )
        cost_str = _fmt_cost(float(m.get("mean_cost_per_match_usd", 0.0)))

        if row.get("is_baseline"):
            delta_str = "Baseline"
            pval_str = "1.0000"
            gate_str = "BASE"
        elif int(p.get("n_paired", 0)) == 0:
            delta_str = "n/a (0 paired)"
            pval_str = "n/a"
            gate_str = "N/A"
        else:
            delta = float(p.get("delta_mae", 0.0))
            dci = p.get("delta_ci95") or [0.0, 0.0]
            sign = "+" if delta > 0 else ""
            delta_str = f"{sign}{delta:.2f} [{float(dci[0]):.2f}, {float(dci[1]):.2f}] (n={p['n_paired']})"
            pval_str = f"{float(p.get('p_value', 1.0)):.4f}"
            gate_str = "PASS" if p.get("dual_gate_pass") else "FAIL"

        header_lines.append(
            f"| {row['label']} | {row['mode']} | {n} | {mae_str} | {win_str} | {exact_str} | {cost_str} | {delta_str} | {pval_str} | {gate_str} |"
        )

    return "\n".join(header_lines) + "\n"


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _compute_pareto_frontier_indices(points: list[tuple[float, float]]) -> list[int]:
    """Returns indices sorted by ascending cost that form the lower-left Pareto frontier."""
    indexed = sorted(enumerate(points), key=lambda item: (item[1][0], item[1][1]))
    frontier: list[int] = []
    best_mae = float("inf")
    for idx, (_cost, mae) in indexed:
        if mae < best_mae - 1e-9:
            frontier.append(idx)
            best_mae = mae
    return frontier


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    fill: str,
    width: int = 3,
    dash_len: float = 12.0,
    gap_len: float = 8.0,
) -> None:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist <= 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash_len)
        draw.line(
            [
                (p0[0] + ux * pos, p0[1] + uy * pos),
                (p0[0] + ux * end, p0[1] + uy * end),
            ],
            fill=fill,
            width=width,
        )
        pos += dash_len + gap_len


def _short_plot_label(raw_label: str) -> str:
    """Normalizes verbose strategy labels into short, scannable chart names."""
    low = raw_label.strip().lower()
    if "agentic_consensus_ref_auth" in low or "ref-auth" in low:
        return "Ref-Auth (Neon)"
    if "agentic_consensus_tracked" in low or "agentic tracked" in low:
        if "hydrogen" in low:
            return "Tracked (Hydrogen)"
        return "Agentic Tracked"
    if "agentic_consensus" in low or "agentic consensus" in low:
        return "Agentic Consensus"
    if "global-var" in low or "global_var" in low:
        return "Global-VAR"
    if "local gemma" in low or "gemma" in low:
        return "Local Gemma"
    if "hydrogen" in low:
        return "Hydrogen"
    if "neon" in low:
        return "Neon"
    return raw_label.split("(")[0].strip()


def render_tufte_error_bar_pareto(
    rows: list[dict[str, Any]],
    output_path: Path,
    *,
    title: str = "RollMetrics Calibration: Points MAE vs. Cost",
    subtitle: str = "Lower is better | Whiskers show 95% bootstrap CI",
    target_mae: float = 0.35,
) -> Path:
    """Renders a clean, high-legibility Tufte Points-MAE vs. Cost Pareto PNG."""
    valid_rows = [r for r in rows if int(r.get("metrics", {}).get("match_count", 0)) > 0]
    vis_rows = [r for r in valid_rows if r.get("mode") != "Ref-Masked"]
    masked_rows = [r for r in valid_rows if r.get("mode") == "Ref-Masked"]
    has_both_modes = bool(vis_rows and masked_rows)

    width = 1640 if has_both_modes else 1280
    height = 880
    bg = "#FAFBF8"
    ink = "#0F172A"
    muted = "#475569"
    grid = "#E2E8F0"
    frontier_green = "#0F766E"
    target_band = "#E6F9EE"
    target_text = "#065F46"

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    # Large, legible typography (min 20px everywhere)
    font_title = _load_font(34, bold=True)
    font_sub = _load_font(22, bold=False)
    font_panel = _load_font(24, bold=True)
    font_axis = _load_font(22, bold=True)
    font_tick = _load_font(20, bold=False)
    font_label = _load_font(22, bold=True)
    font_label_sub = _load_font(20, bold=False)

    # Title and subtitle
    draw.text((56, 28), title, fill=ink, font=font_title)
    draw.text((56, 74), subtitle, fill=muted, font=font_sub)

    # Shared Y axis upper bound across panels
    max_y = 2.0
    for r in valid_rows:
        m = r["metrics"]
        ci = m.get("mae_points_ci95") or []
        hi = float(ci[1]) if len(ci) == 2 else float(m.get("mae_points", 0.0))
        max_y = max(max_y, hi + 0.35)
    y_max = math.ceil(max_y)
    y_step = 1.0 if y_max >= 3.0 else 0.5

    x_min_log = math.log10(0.0018)
    x_max_log = math.log10(1.15)

    def _measure_text(txt: str, font: Any) -> tuple[int, int]:
        bb = draw.textbbox((0, 0), txt, font=font)
        return int(bb[2] - bb[0]), int(bb[3] - bb[1])

    def _draw_panel(
        panel_rows: list[dict[str, Any]],
        *,
        panel_title: str,
        left: int,
        right: int,
        top: int,
        bottom: int,
        accent_color: str,
        whisker_color: str,
        show_y_label: bool,
    ) -> None:
        plot_w = right - left
        plot_h = bottom - top

        def _x_px(cost_usd: float) -> float:
            eff = max(0.0022, cost_usd)
            frac = (math.log10(eff) - x_min_log) / (x_max_log - x_min_log)
            return left + max(0.0, min(1.0, frac)) * plot_w

        def _y_px(mae: float) -> float:
            frac = max(0.0, min(1.0, mae / y_max))
            return bottom - frac * plot_h

        # Panel heading
        draw.text((left, top - 44), panel_title, fill=ink, font=font_panel)

        # Target band (< target_mae)
        y_target = _y_px(target_mae)
        draw.rectangle([(left + 2, y_target), (right, bottom - 2)], fill=target_band)
        draw.text(
            (left + 16, bottom - 34),
            f"Target < {target_mae:.2f} MAE",
            fill=target_text,
            font=font_tick,
        )

        # Horizontal gridlines & Y ticks
        cur_y = 0.0
        while cur_y <= y_max + 1e-9:
            py = _y_px(cur_y)
            if cur_y > 0.0:
                draw.line([(left, py), (right, py)], fill=grid, width=2)
            draw.line([(left - 8, py), (left, py)], fill=ink, width=2)
            lbl = f"{cur_y:.0f}" if y_step >= 1.0 else f"{cur_y:.1f}"
            tw, th = _measure_text(lbl, font_tick)
            draw.text((left - tw - 16, py - th // 2 - 2), lbl, fill=muted, font=font_tick)
            cur_y += y_step

        if show_y_label:
            draw.text((left - 80, top - 82), "Points MAE", fill=muted, font=font_axis)

        # X ticks (clean, sparse log ticks)
        x_ticks = [(0.0022, "$0"), (0.01, "$0.01"), (0.10, "$0.10"), (0.30, "$0.30"), (1.00, "$1.00")]
        for tick_val, tick_lbl in x_ticks:
            px = _x_px(tick_val)
            draw.line([(px, bottom), (px, bottom + 8)], fill=ink, width=2)
            tw, _ = _measure_text(tick_lbl, font_tick)
            draw.text((px - tw // 2, bottom + 14), tick_lbl, fill=muted, font=font_tick)

        # Clean L-frame axes
        draw.line([(left, top), (left, bottom)], fill=ink, width=3)
        draw.line([(left, bottom), (right, bottom)], fill=ink, width=3)

        # Pareto frontier line
        coords = [
            (
                float(r["metrics"].get("mean_cost_per_match_usd", 0.0)),
                float(r["metrics"].get("mae_points", 0.0)),
            )
            for r in panel_rows
        ]
        frontier_idxs = _compute_pareto_frontier_indices(coords)
        frontier_keys = {panel_rows[i]["variant_key"] for i in frontier_idxs}
        for a, b in itertools.pairwise(frontier_idxs):
            p0 = (_x_px(coords[a][0]), _y_px(coords[a][1]))
            p1 = (_x_px(coords[b][0]), _y_px(coords[b][1]))
            _draw_dashed_line(draw, p0, p1, fill=frontier_green, width=4, dash_len=12, gap_len=8)

        # Pass 1: Draw all whiskers first so they sit behind markers & text
        for r in panel_rows:
            m = r["metrics"]
            cost = float(m.get("mean_cost_per_match_usd", 0.0))
            mae = float(m.get("mae_points", 0.0))
            ci = m.get("mae_points_ci95") or [mae, mae]
            lo = float(ci[0]) if len(ci) == 2 else mae
            hi = float(ci[1]) if len(ci) == 2 else mae
            px = _x_px(cost)
            py_lo = _y_px(lo)
            py_hi = _y_px(hi)
            draw.line([(px, py_hi), (px, py_lo)], fill=whisker_color, width=3)
            draw.line([(px - 9, py_hi), (px + 9, py_hi)], fill=whisker_color, width=3)
            draw.line([(px - 9, py_lo), (px + 9, py_lo)], fill=whisker_color, width=3)

        # Pass 2: Draw markers + non-overlapping direct labels (measured with textbbox)
        placed_boxes: list[tuple[float, float, float, float]] = []
        # Reserve target band label area in bottom-left AND all data point markers
        placed_boxes.append((left + 8, bottom - 44, left + 230, bottom - 4))
        for r in panel_rows:
            m = r["metrics"]
            dpx = _x_px(float(m.get("mean_cost_per_match_usd", 0.0)))
            dpy = _y_px(float(m.get("mae_points", 0.0)))
            placed_boxes.append((dpx - 18, dpy - 18, dpx + 18, dpy + 18))

        for r in panel_rows:
            m = r["metrics"]
            p = r.get("paired_test") or {}
            cost = float(m.get("mean_cost_per_match_usd", 0.0))
            mae = float(m.get("mae_points", 0.0))
            px = _x_px(cost)
            py = _y_px(mae)

            gate_pass = bool(p.get("dual_gate_pass"))
            if gate_pass:
                dot_color = "#059669"
            elif r["variant_key"] in frontier_keys:
                dot_color = frontier_green
            else:
                dot_color = accent_color

            rad = 11
            if gate_pass:
                diamond = [(px, py - rad - 3), (px + rad + 3, py), (px, py + rad + 3), (px - rad - 3, py)]
                draw.polygon(diamond, fill=dot_color, outline=bg)
            else:
                draw.ellipse([(px - rad, py - rad), (px + rad, py + rad)], fill=dot_color, outline=bg, width=3)

            line1 = _short_plot_label(str(r.get("label") or r["variant_key"]))
            cost_str = "$0" if cost <= 0.0005 else f"${cost:.2f}"
            line2 = f"{mae:.2f} MAE | {cost_str}"

            w1, h1 = _measure_text(line1, font_label)
            w2, h2 = _measure_text(line2, font_label_sub)
            box_w = max(w1, w2) + 16
            box_h = h1 + h2 + 16

            # Prefer left side for points on the right half so labels never clip
            prefer_left = px > (left + plot_w * 0.55)
            right_cands = [
                (18, -box_h / 2),
                (18, -box_h - 8),
                (18, 16),
                (-box_w - 18, -box_h / 2),
                (-box_w - 18, -box_h - 8),
                (-box_w - 18, 16),
            ]
            left_cands = [
                (-box_w - 18, -box_h / 2),
                (-box_w - 18, -box_h - 14),
                (-box_w + 40, -box_h - 80),
                (-box_w + 40, -box_h - 150),
                (-box_w + 40, -box_h - 230),
                (-box_w + 40, -box_h - 310),
                (-box_w / 2, -box_h - 28),
                (-box_w - 18, 16),
                (18, -box_h / 2),
                (18, -box_h - 14),
                (18, 16),
            ]
            candidates = left_cands if prefer_left else right_cands

            chosen_x = max(left + 8, min(right - box_w - 6, px + candidates[0][0]))
            chosen_y = max(top + 6, min(bottom - box_h - 6, py + candidates[0][1]))
            for ox, oy in candidates:
                tx = max(left + 8, min(right - box_w - 6, px + ox))
                ty = max(top + 6, min(bottom - box_h - 6, py + oy))
                cand = (tx, ty, tx + box_w, ty + box_h)
                overlaps = any(
                    not (cand[2] < b[0] or cand[0] > b[2] or cand[3] < b[1] or cand[1] > b[3])
                    for b in placed_boxes
                )
                if not overlaps:
                    chosen_x, chosen_y = tx, ty
                    break
            placed_boxes.append((chosen_x, chosen_y, chosen_x + box_w, chosen_y + box_h))
            draw.rounded_rectangle(
                [(chosen_x - 4, chosen_y - 2), (chosen_x + box_w - 2, chosen_y + box_h - 2)],
                radius=6,
                fill=bg,
            )
            draw.text((chosen_x + 4, chosen_y + 2), line1, fill=ink, font=font_label)
            draw.text((chosen_x + 4, chosen_y + h1 + 8), line2, fill=muted, font=font_label_sub)

        # Pass 3: Redraw markers on top so no label halo can ever obscure a data point
        for r in panel_rows:
            m = r["metrics"]
            p = r.get("paired_test") or {}
            cost = float(m.get("mean_cost_per_match_usd", 0.0))
            mae = float(m.get("mae_points", 0.0))
            px = _x_px(cost)
            py = _y_px(mae)
            gate_pass = bool(p.get("dual_gate_pass"))
            if gate_pass:
                dot_color = "#059669"
            elif r["variant_key"] in frontier_keys:
                dot_color = frontier_green
            else:
                dot_color = accent_color
            rad = 11
            if gate_pass:
                diamond = [(px, py - rad - 3), (px + rad + 3, py), (px, py + rad + 3), (px - rad - 3, py)]
                draw.polygon(diamond, fill=dot_color, outline=bg)
            else:
                draw.ellipse([(px - rad, py - rad), (px + rad, py + rad)], fill=dot_color, outline=bg, width=3)

    top, bottom = 185, height - 115
    if has_both_modes:
        mid = width // 2
        _draw_panel(
            vis_rows,
            panel_title="Ref-Visible (Tournament)",
            left=110,
            right=mid - 45,
            top=top,
            bottom=bottom,
            accent_color="#2563EB",
            whisker_color="#94A3B8",
            show_y_label=False,
        )
        _draw_panel(
            masked_rows,
            panel_title="Ref-Masked (Gym Sparring)",
            left=mid + 85,
            right=width - 55,
            top=top,
            bottom=bottom,
            accent_color="#D97706",
            whisker_color="#CBD5E1",
            show_y_label=False,
        )
    else:
        single_rows = vis_rows or masked_rows
        single_title = "Ref-Masked (Gym Sparring)" if (masked_rows and not vis_rows) else "Ref-Visible (Tournament)"
        _draw_panel(
            single_rows,
            panel_title=single_title,
            left=115,
            right=width - 65,
            top=top,
            bottom=bottom,
            accent_color="#D97706" if (masked_rows and not vis_rows) else "#2563EB",
            whisker_color="#94A3B8",
            show_y_label=False,
        )

    # Shared bottom X-axis title
    x_caption = "Mean API Cost per Match (USD, log scale)"
    xw, _ = _measure_text(x_caption, font_axis)
    draw.text(((width - xw) // 2, height - 54), x_caption, fill=ink, font=font_axis)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")
    return output_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate RollMetrics Points-MAE strategies strictly on calibration (Ref-Visible + Ref-Masked).",
    )
    parser.add_argument("--v2-dir", type=Path, default=DEFAULT_V2_DIR, help="Path to scoreboard_v2 directory.")
    parser.add_argument(
        "--split",
        default="calibration",
        choices=["calibration", "heldout"],
        help="Target split (heldout requires --locked-final-heldout).",
    )
    parser.add_argument(
        "--locked-final-heldout",
        action="store_true",
        help="Explicit lock release for one-shot final heldout evaluation (aggregate metrics only).",
    )
    parser.add_argument(
        "--strategy",
        default="global_var",
        help="Comma-separated strategy names to evaluate (e.g. global_var,agentic_consensus).",
    )
    parser.add_argument("--model-id", default="gemini-4-neon", help="Primary model ID.")
    parser.add_argument("--prompt-variant-visible", default="id_locked_v2", help="Prompt variant for Ref-Visible.")
    parser.add_argument("--prompt-variant-masked", default="grappling_only", help="Prompt variant for Ref-Masked.")
    parser.add_argument("--baseline-visible-key", default=DEFAULT_BASELINE_VISIBLE_KEY)
    parser.add_argument("--baseline-masked-key", default=DEFAULT_BASELINE_MASKED_KEY)
    parser.add_argument("--modes", default="visible,masked", help="Comma-separated modes: visible,masked.")
    parser.add_argument("--match-ids", default="", help="Optional comma-separated calibration match_ids for smoke tests.")
    parser.add_argument("--max-matches", type=int, default=None, help="Optional cap on number of matches.")
    parser.add_argument("--gold-only", action="store_true", help="Restrict evaluation to human_spot_checked=True labels.")
    parser.add_argument("--cached-only", action="store_true", help="Evaluate cached predictions only (zero API calls).")
    parser.add_argument("--force-recompute", action="store_true", help="Bypass prediction cache when running live.")
    parser.add_argument("--parallel-matches", type=int, default=1, help="Parallel worker count for live eval.")
    parser.add_argument("--include-reference-series", action="store_true", help="Include cached reference baselines in table and Pareto.")
    parser.add_argument("--sync-annotations-url", default="", help="URL to /api/admin/annotations/export.")
    parser.add_argument("--sync-annotations-json", type=Path, default=None, help="Local JSON file of exported annotations.")
    parser.add_argument("--auth-token", default="", help="Bearer token for --sync-annotations-url.")
    parser.add_argument("--sync-only", action="store_true", help="Exit immediately after syncing human annotations.")
    parser.add_argument("--pareto-out", type=Path, default=None, help="Output path for Tufte Error-Bar Pareto PNG.")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional path to write Markdown summary table.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write aggregate JSON report.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    v2_dir = Path(args.v2_dir).expanduser().resolve()
    labels_path = v2_dir / "labels.jsonl"
    matches_path = v2_dir / "matches.jsonl"

    # Optional Phase A: sync completed human Gold annotations
    sync_report: dict[str, Any] | None = None
    if args.sync_annotations_url or args.sync_annotations_json:
        if args.sync_annotations_url:
            token = args.auth_token or os.environ.get("ROLLMETRICS_ADMIN_TOKEN", "")
            items = fetch_annotations_from_url(args.sync_annotations_url, auth_token=token)
        else:
            raw_json = json.loads(Path(args.sync_annotations_json).read_text(encoding="utf-8"))
            items = extract_annotation_items(raw_json)
        sync_report = sync_human_annotations_to_labels(
            items,
            labels_path=labels_path,
            matches_path=matches_path,
        )
        print(
            f"[sync] merged={sync_report['merged_count']} created={sync_report['created_count']} "
            f"excluded={sync_report['excluded_count']} total_labels={sync_report['total_labels']}"
        )
        if args.sync_only:
            return 0

    # Strict split discipline check
    split = validate_split_request(args.split, locked_final_heldout=args.locked_final_heldout)
    splits = load_and_verify_splits(v2_dir / "splits.json")
    split_ids = set(splits.calibration_match_ids if split == "calibration" else splits.heldout_match_ids)

    labels = load_labels_jsonl(labels_path)
    if args.gold_only:
        labels = {mid: lbl for mid, lbl in labels.items() if lbl.human_spot_checked}

    target_ids = split_ids & set(labels)
    if args.match_ids.strip():
        requested = {m.strip() for m in args.match_ids.split(",") if m.strip()}
        if split == "heldout":
            raise HoldoutContaminationError("Per-match --match-ids selection is forbidden on heldout.")
        invalid = requested - split_ids
        if invalid:
            raise HoldoutContaminationError(
                f"Requested match_ids are outside the calibration split: {sorted(invalid)}"
            )
        target_ids &= requested

    if args.max_matches is not None and args.max_matches > 0:
        target_ids = set(sorted(target_ids)[: args.max_matches])

    strategies = [s.strip() for s in args.strategy.split(",") if s.strip()]
    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip()]

    # Live evaluation pass if requested
    if not args.cached_only:
        from rollmetrics.evals.scoreboard_bench.v2_runner import run_scoreboard_v2_eval

        for strat in strategies:
            for mode_name in modes:
                ref_masked = mode_name == "masked"
                pv = args.prompt_variant_masked if ref_masked else args.prompt_variant_visible
                run_scoreboard_v2_eval(
                    v2_dir=v2_dir,
                    split=split,
                    model_id=args.model_id,
                    prompt_variant=pv,  # type: ignore[arg-type]
                    strategy=strat,  # type: ignore[arg-type]
                    ref_masked=ref_masked,
                    max_matches=args.max_matches,
                    match_ids=sorted(target_ids) if (args.match_ids.strip() or args.gold_only) else None,
                    parallel_matches=args.parallel_matches,
                    tuning_mode=(split == "calibration"),
                    force_recompute=args.force_recompute,
                )

    cache = load_predictions_cache(v2_dir / "predictions_cache.jsonl")

    # Build ordered list of (variant_key, display_label, mode, baseline_key)
    eval_specs: list[tuple[str, str, Literal["Ref-Visible", "Ref-Masked"], str]] = []
    seen_keys: set[str] = set()

    if args.include_reference_series:
        for vkey, dlabel, dmode in REFERENCE_PARETO_SERIES:
            bkey = args.baseline_masked_key if dmode == "Ref-Masked" else args.baseline_visible_key
            if vkey not in seen_keys:
                eval_specs.append((vkey, dlabel, dmode, bkey))
                seen_keys.add(vkey)

    # Always include the baseline rows for requested modes so the table has a clear anchor
    if "visible" in modes and args.baseline_visible_key not in seen_keys:
        eval_specs.append((args.baseline_visible_key, "Consensus Global-VAR", "Ref-Visible", args.baseline_visible_key))
        seen_keys.add(args.baseline_visible_key)
    if "masked" in modes and args.baseline_masked_key not in seen_keys:
        eval_specs.append((args.baseline_masked_key, "Global-VAR Ref-Masked", "Ref-Masked", args.baseline_masked_key))
        seen_keys.add(args.baseline_masked_key)

    for strat in strategies:
        for mode_name in modes:
            ref_masked = mode_name == "masked"
            mode_label: Literal["Ref-Visible", "Ref-Masked"] = "Ref-Masked" if ref_masked else "Ref-Visible"
            pv = args.prompt_variant_masked if ref_masked else args.prompt_variant_visible
            vkey = build_variant_key(args.model_id, pv, strat, ref_masked=ref_masked)
            if vkey in seen_keys:
                continue
            bkey = args.baseline_masked_key if ref_masked else args.baseline_visible_key
            display = f"{strat} ({args.model_id})"
            eval_specs.append((vkey, display, mode_label, bkey))
            seen_keys.add(vkey)

    rows = [
        evaluate_variant_against_baseline(
            variant_key=vkey,
            label=dlabel,
            mode=dmode,
            split=split,
            target_match_ids=target_ids,
            labels=labels,
            cache=cache,
            baseline_variant_key=bkey,
        )
        for vkey, dlabel, dmode, bkey in eval_specs
    ]

    md_table = format_markdown_summary_table(rows, split=split)
    print(md_table)

    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_table, encoding="utf-8")

    pareto_written: str | None = None
    if args.pareto_out:
        title = (
            f"RollMetrics {split.capitalize()} Benchmark (n={len(target_ids)}): "
            "Points MAE (95% CI) vs. Cost"
        )
        out_png = render_tufte_error_bar_pareto(rows, args.pareto_out, title=title)
        pareto_written = str(out_png)
        print(f"[pareto] wrote {out_png}")

    if args.json_out:
        payload = {
            "generated_at": dt.datetime.now(dt.UTC).isoformat(),
            "split": split,
            "target_match_count": len(target_ids),
            "gold_only": bool(args.gold_only),
            "sync_report": sync_report,
            "pareto_png": pareto_written,
            "rows": rows,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
