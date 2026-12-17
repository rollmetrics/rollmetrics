#!/usr/bin/env python3
"""Renders the 2-panel matte-tatami Phase 2 Sprint 1 figure.

Left Panel:  Train-322 LOVO vs Cold Dev-Val-87 MAE (+/- SE) across Points, Advantages,
             and Penalties ($0 Baseline -> Fast Decision 2 -> Full-Signal Suite).
Right Panel: Train-322 LOVO vs Cold Dev-Val-87 F1 and Accuracy (+/- SE) across Submission F1,
             Any-Advantage F1, Any-Penalty F1, End-Method Accuracy, and Winner Accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
SPRINT1_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2/phase2_sprint1_full_signals"
RESULTS_JSON = SPRINT1_DIR / "sprint1_results.json"
OUT_JPG = Path(
    "artifacts_dir"
    "477fa123-cff9-4ab7-938a-6d4baaaff4f2/phase2_sprint1_full_signals.jpg"
)

BG_DARK = "#0B0E13"
CARD_DARK = "#121721"
GRID_COL = "#242D3D"
TEXT_MAIN = "#F8FAFC"
TEXT_MUTED = "#94A3B8"

COL_S1 = "#64748B"  # Slate ($0 Baseline)
COL_S2 = "#38BDF8"  # Sky Blue (Fast Decision 2)
COL_S3 = "#22C55E"  # Emerald (Full-Signal Suite)


def _draw_grouped_panel(
    ax: Any,
    categories: list[str],
    train_series: list[tuple[str, str, list[float], list[float]]],
    dev_series: list[tuple[str, str, list[float], list[float]]],
    *,
    ylabel: str,
    title: str,
    ylim: tuple[float, float],
    fmt: str,
) -> None:
    """Plots Train-322 (solid) and Cold Dev-Val-87 (hatched) bars side-by-side per category."""
    ax.set_facecolor(CARD_DARK)
    n_cat = len(categories)
    x = np.arange(n_cat, dtype=np.float64)
    # 6 bars per group: (S1_tr, S1_dv, S2_tr, S2_dv, S3_tr, S3_dv) grouped by stage
    w = 0.125
    offsets = [-2.6 * w, -1.55 * w, -0.52 * w, 0.52 * w, 1.55 * w, 2.6 * w]

    all_bars = [
        (train_series[0], offsets[0], 0.92, None, r"\$0 Baseline (Train)"),
        (dev_series[0], offsets[1], 0.52, "///", r"\$0 Baseline (Dev)"),
        (train_series[1], offsets[2], 0.92, None, "Fast Decision 2 (Train)"),
        (dev_series[1], offsets[3], 0.52, "///", "Fast Decision 2 (Dev)"),
        (train_series[2], offsets[4], 0.96, None, "Full-Signal Suite (Train)"),
        (dev_series[2], offsets[5], 0.58, "///", "Full-Signal Suite (Dev)"),
    ]

    for (_, color, vals, ses), off, alpha, hatch, lbl in all_bars:
        xs = x + off
        ax.bar(
            xs,
            vals,
            width=w * 0.94,
            color=color,
            alpha=alpha,
            edgecolor="#E2E8F0" if hatch else color,
            linewidth=0.7 if hatch else 0.4,
            hatch=hatch,
            label=lbl,
            zorder=3,
        )
        ax.errorbar(
            xs,
            vals,
            yerr=ses,
            fmt="none",
            ecolor="#E2E8F0",
            elinewidth=1.0,
            capsize=2.2,
            capthick=0.9,
            zorder=4,
        )
        # Annotate ONLY the Full-Signal Suite Train & Dev bars + S1 Train bar cleanly with zero overlap
        if lbl in ("Full-Signal Suite (Train)", "Full-Signal Suite (Dev)", r"\$0 Baseline (Train)"):
            for xi, v, se in zip(xs, vals, ses, strict=True):
                y_span = ylim[1] - ylim[0]
                if lbl == "Full-Signal Suite (Train)":
                    x_pos = xi - 0.025
                    y_txt = min(ylim[1] * 0.965, v + se + y_span * 0.020)
                    ha_align = "right"
                elif lbl == "Full-Signal Suite (Dev)":
                    x_pos = xi + 0.025
                    y_txt = min(ylim[1] * 0.965, v + se + y_span * 0.020)
                    ha_align = "left"
                else:
                    x_pos = xi
                    y_txt = min(ylim[1] * 0.965, v + se + y_span * 0.020)
                    ha_align = "center"
                ax.text(
                    x_pos,
                    y_txt,
                    fmt.format(v),
                    ha=ha_align,
                    va="bottom",
                    fontsize=7.1,
                    fontweight="bold" if "Full-Signal" in lbl else "normal",
                    color=TEXT_MAIN if "Full-Signal" in lbl else TEXT_MUTED,
                    zorder=5,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(categories, color=TEXT_MAIN, fontsize=9.5, fontweight="bold")
    ax.set_ylabel(ylabel, color=TEXT_MAIN, fontsize=10, fontweight="bold")
    ax.set_title(title, color=TEXT_MAIN, fontsize=11.5, fontweight="bold", pad=12)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID_COL, linestyle="-", linewidth=0.7, alpha=0.8, zorder=0)
    ax.tick_params(axis="y", colors=TEXT_MUTED, labelsize=9)
    for sp_name in ("top", "right"):
        ax.spines[sp_name].set_visible(False)
    for sp_name in ("left", "bottom"):
        ax.spines[sp_name].set_color(GRID_COL)


def main() -> int:
    res = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    tr = res["train_322_lovo"]
    dv = res["dev_val_87_cold"]
    if dv is None:
        raise RuntimeError("Cold Dev-Val-87 readout not present in sprint1_results.json yet.")

    cov = res["coverage_and_spend"]
    tot_usd = float(cov.get("total_reconciled_spend_usd", cov.get("ledger_total_pricing_table_usd", 0.0)))

    fig, (ax_l, ax_r) = plt.subplots(
        1,
        2,
        figsize=(16.5, 6.8),
        dpi=170,
        facecolor=BG_DARK,
        gridspec_kw={"width_ratios": [1.0, 1.32], "wspace": 0.16},
    )

    # Left panel: MAE (+/- SE) for Points, Advantages, Penalties (lower is better)
    cats_l = ["Points\n(err_best)", "Advantages\n(err_best)", "Penalties\n(err_best)"]

    def _mae_extract(split_d: dict[str, Any], sys_k: str) -> tuple[list[float], list[float]]:
        s = split_d[sys_k]
        vals = [
            float(s["points_err_best"]["mean_mae"]),
            float(s["advantages_err_best"]["mean_mae"]),
            float(s["penalties_err_best"]["mean_mae"]),
        ]
        ses = [
            float(s["points_err_best"]["se"]),
            float(s["advantages_err_best"]["se"]),
            float(s["penalties_err_best"]["se"]),
        ]
        return vals, ses

    tr_l = [
        ("S1", COL_S1, *_mae_extract(tr, "stage1_zero_dollar_baseline")),
        ("S2", COL_S2, *_mae_extract(tr, "stage2_fast_decision2")),
        ("S3", COL_S3, *_mae_extract(tr, "stage3_full_signal_suite")),
    ]
    dv_l = [
        ("S1", COL_S1, *_mae_extract(dv, "stage1_zero_dollar_baseline")),
        ("S2", COL_S2, *_mae_extract(dv, "stage2_fast_decision2")),
        ("S3", COL_S3, *_mae_extract(dv, "stage3_full_signal_suite")),
    ]
    max_y_l = max(max(v + e for v, e in zip(s[2], s[3], strict=True)) for s in tr_l + dv_l)
    _draw_grouped_panel(
        ax_l,
        cats_l,
        tr_l,
        dv_l,
        ylabel="Mean Absolute Error (Lower Is Better)",
        title="Scoreboard Count MAE (+/- SE): Train-322 LOVO vs Cold Dev-Val-87",
        ylim=(0.0, max(0.62, max_y_l * 1.24)),
        fmt="{:.3f}",
    )

    # Right panel: Detection F1 and Match Outcome Accuracy (higher is better, 0 to 100%)
    cats_r = ["Submission\nF1", "Any-Adv\nF1", "Any-Pen\nF1", "End-Method\nAccuracy", "Winner Side\nAccuracy"]

    def _rate_extract(split_d: dict[str, Any], sys_k: str) -> tuple[list[float], list[float]]:
        s = split_d[sys_k]
        vals = [
            100.0 * float(s["submission"]["f1"]),
            100.0 * float(s["any_advantage"]["f1"]),
            100.0 * float(s["any_penalty"]["f1"]),
            float(s["end_method_accuracy"]["accuracy_pct"]),
            float(s["winner_side_accuracy"]["accuracy_pct"]),
        ]
        ses = [
            100.0 * float(s["submission"]["f1_se"]),
            100.0 * float(s["any_advantage"]["f1_se"]),
            100.0 * float(s["any_penalty"]["f1_se"]),
            float(s["end_method_accuracy"]["se_pct"]),
            float(s["winner_side_accuracy"]["se_pct"]),
        ]
        return vals, ses

    tr_r = [
        ("S1", COL_S1, *_rate_extract(tr, "stage1_zero_dollar_baseline")),
        ("S2", COL_S2, *_rate_extract(tr, "stage2_fast_decision2")),
        ("S3", COL_S3, *_rate_extract(tr, "stage3_full_signal_suite")),
    ]
    dv_r = [
        ("S1", COL_S1, *_rate_extract(dv, "stage1_zero_dollar_baseline")),
        ("S2", COL_S2, *_rate_extract(dv, "stage2_fast_decision2")),
        ("S3", COL_S3, *_rate_extract(dv, "stage3_full_signal_suite")),
    ]
    _draw_grouped_panel(
        ax_r,
        cats_r,
        tr_r,
        dv_r,
        ylabel="Score / Accuracy % (Higher Is Better)",
        title="Event F1 & IBJJF Match Outcomes (+/- SE): Train-322 LOVO vs Cold Dev-Val-87",
        ylim=(0.0, 112.0),
        fmt="{:.1f}%",
    )

    handles, labels = ax_l.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=6,
        frameon=True,
        facecolor=CARD_DARK,
        edgecolor=GRID_COL,
        labelcolor=TEXT_MAIN,
        fontsize=8.6,
        bbox_to_anchor=(0.5, 0.015),
    )

    n_s3 = int(cov.get("stage3_neon_cached_total", 0))
    fig.suptitle(
        "RollMetrics Phase 2 Sprint 1: Full IBJJF Referee Signal Suite (409 Blind Masked Matches | Total API Spend: "
        + r"\$"
        + f"{tot_usd:.2f} | {n_s3} Neon Micro-VAR Audits)",
        color=TEXT_MAIN,
        fontsize=13.2,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.922,
        "Strict 3-way split (39-fold LOVO on Train-322, single cold pass on 11 unseen Dev-Val-87 streams, Heldout-103 locked). Solid = Train-322, Hatched = Cold Dev-Val-87.",
        ha="center",
        color=TEXT_MUTED,
        fontsize=9.0,
    )

    plt.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.17)
    OUT_JPG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_JPG, dpi=170, facecolor=BG_DARK, pil_kwargs={"quality": 93})
    plt.close(fig)
    print(f"Saved figure to {OUT_JPG}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
