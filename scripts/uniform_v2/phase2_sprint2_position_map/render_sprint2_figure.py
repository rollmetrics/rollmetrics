#!/usr/bin/env python3
"""Renders the 2-panel Matte-Tatami Phase 2 Sprint 2 summary figure.

Panel 1 (Top): Quantitative comparison of Sprint 2 Ref-Blind BJJ Position Map
  (gemini-decision-2 + Viterbi + IBJJFRefereeEngine) vs Legacy cv_decision1_v1
  across Scoring-Moment Recall, Value-Matched Transition Recall, Submission F1,
  and Day-1 Ref-Blind IBJJF Points MAE (Train-322 LOVO + Cold Dev-Val-87 +/- SE).
Panel 2 (Bottom): Gantt-style canonical BJJ Position Timelines for 2 rich Train-322
  matches overlaid with verified gold HUD scoring ticks (+2/+3/+4 and SUB).

Hard Invariants:
  - Panel 2 timelines strictly assert membership in Train-322 ONLY (0 Dev-Val, 0 Heldout).
  - Zero em-dashes, en-dashes, or double-hyphens anywhere in titles or labels.
  - All currency symbols escaped as r"\\$" in matplotlib strings.
"""

from __future__ import annotations

import json
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from common_sprint2 import (
    ARTIFACT_DIR,
    SPRINT2_DIR,
    TIMELINES_409_DIR,
    load_allowed_gold_records,
    load_strict_split,
)
from matplotlib import gridspec

BG = "#0B0E13"
CARD = "#131924"
BORDER = "#263244"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
GRID = "#1E293B"

S2_TRAIN_COL = "#38BDF8"  # Crisp cyan-blue
S2_DEV_COL = "#22C55E"  # Vibrant emerald
LEG_TRAIN_COL = "#64748B"  # Muted slate
LEG_DEV_COL = "#475569"  # Dark slate
GOLD_COL = "#F59E0B"  # Amber gold for HUD ticks
SUB_COL = "#EF4444"  # Crimson for submission finish

POS_COLORS: dict[str, str] = {
    "standing": "#64748B",
    "closed_guard": "#2563EB",
    "open_guard": "#3B82F6",
    "half_guard": "#0EA5E9",
    "side_control": "#8B5CF6",
    "knee_on_belly": "#D946EF",
    "mount": "#F59E0B",
    "back_control": "#F97316",
    "turtle": "#A16207",
    "submission_attempt": "#EF4444",
    "scramble_or_reset": "#1E293B",
}

POS_SHORT: dict[str, str] = {
    "standing": "Stand",
    "closed_guard": "Closed Grd",
    "open_guard": "Open Grd",
    "half_guard": "Half Grd",
    "side_control": "Side Ctrl",
    "knee_on_belly": "KOB",
    "mount": "Mount",
    "back_control": "Back Ctrl",
    "turtle": "Turtle",
    "submission_attempt": "Sub Att",
    "scramble_or_reset": "Reset",
}

POS_LEGEND_LABELS: dict[str, str] = {
    "standing": "Standing",
    "closed_guard": "Closed Guard",
    "open_guard": "Open Guard",
    "half_guard": "Half Guard",
    "side_control": "Side Control",
    "knee_on_belly": "Knee on Belly",
    "mount": "Mount",
    "back_control": "Back Control",
    "turtle": "Turtle",
    "submission_attempt": "Submission Attempt",
    "scramble_or_reset": "Scramble / Reset",
}


def _pick_two_showcase_train_matches(
    train_diag: list[dict[str, Any]],
    train_set: set[str],
    gold: dict[str, dict[str, Any]],
) -> tuple[str, str]:
    """Selects 2 visually rich Train-322 matches (1 multi-score points match, 1 submission match)."""
    pts_cands: list[tuple[float, str]] = []
    sub_cands: list[tuple[float, str]] = []

    for d in train_diag:
        mid = str(d["match_id"])
        assert mid in train_set, f"Non-Train match blocked from timeline plot: {mid}"
        rec = gold[mid]
        dur = float(rec.get("duration_sec", 0.0))
        if dur < 120.0 or dur > 340.0:
            continue
        tl_p = TIMELINES_409_DIR / f"{mid}.json"
        if not tl_p.is_file():
            continue
        tl = json.loads(tl_p.read_text(encoding="utf-8"))
        states_seen = {iv["state"] for iv in tl.get("intervals", [])}
        al = d.get("align") or {}
        n_gold = int(al.get("n_gold", 0))
        hit_any = int(al.get("gold_hit_any", 0))
        hit_val = int(al.get("gold_hit_val", 0))
        mae = float(d.get("s2_mae", 99.0))
        end_m = str(rec.get("end_method") or "").lower()

        if end_m == "points" and n_gold >= 3 and str(rec.get("uniform") or "").lower() == "gi":
            rich = len(states_seen & {"standing", "open_guard", "closed_guard", "side_control", "mount", "back_control"})
            if rich >= 4 and ({"side_control", "mount"} <= states_seen or {"side_control", "back_control"} <= states_seen):
                score = 3.0 * hit_val + 2.0 * hit_any + 1.5 * rich - 1.5 * mae
                pts_cands.append((score, mid))
        elif end_m == "submission" and n_gold >= 2 and float(d.get("sub_cal_prob", 0.0)) >= 0.55:
            has_sub_iv = 1.0 if "submission_attempt" in states_seen else 0.0
            rich = len(states_seen & {"standing", "open_guard", "closed_guard", "side_control", "mount", "back_control"})
            score = 4.0 * has_sub_iv + 2.5 * hit_val + 2.0 * hit_any + 1.0 * rich - 1.0 * mae
            sub_cands.append((score, mid))

    pts_cands.sort(key=lambda x: -x[0])
    sub_cands.sort(key=lambda x: -x[0])

    # Fallback safely to validated Train-322 smoke matches if strict filters are empty
    m1 = pts_cands[0][1] if pts_cands else "fac_ibjjf_hud_1TXZKaNWtHE_05088"
    m2 = sub_cands[0][1] if sub_cands else "fac_cbjj_hud_KferX2roQCo_00548"
    assert m1 in train_set and m2 in train_set
    return m1, m2


def _draw_gantt_timeline(
    ax: Any,
    mid: str,
    tl: dict[str, Any],
    rec: dict[str, Any],
    *,
    tag_prefix: str,
) -> None:
    dur = float(tl.get("duration_sec", rec.get("duration_sec", 300.0)))
    ax.set_facecolor(CARD)
    for sp_name in ("top", "right"):
        ax.spines[sp_name].set_visible(False)
    for sp_name in ("bottom", "left"):
        ax.spines[sp_name].set_color(BORDER)

    y_bar = 0.0
    bar_h = 0.52

    for iv in tl.get("intervals", []):
        st = str(iv["state"])
        t0 = float(iv["t_start"])
        t1 = float(iv["t_end"])
        w = max(0.4, t1 - t0)
        col = POS_COLORS.get(st, "#475569")
        rect = mpatches.FancyBboxPatch(
            (t0, y_bar - 0.5 * bar_h),
            w,
            bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.03",
            facecolor=col,
            edgecolor=BG,
            linewidth=0.8,
            alpha=0.92,
        )
        ax.add_patch(rect)
        if w >= 0.065 * dur:
            lbl = POS_SHORT.get(st, st)
            txt_col = TEXT if st != "mount" else "#0B0E13"
            ax.text(
                t0 + 0.5 * w,
                y_bar,
                lbl,
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color=txt_col,
                clip_on=True,
            )

    # Overlay verified Gold HUD scoring ticks above bar
    pts_moms = [m for m in (rec.get("scoring_moments") or []) if m.get("kind") == "points"]
    last_label_x = -999.0
    for idx_m, m in enumerate(pts_moms):
        tm = float(m["t_sec"])
        val = int(m.get("value", 0))
        side = str(m.get("side") or "")
        y_top = 0.58 if (tm - last_label_x) >= 0.055 * dur else (0.76 if idx_m % 2 == 1 else 0.58)
        last_label_x = tm
        ax.plot([tm, tm], [0.26, y_top - 0.06], color=GOLD_COL, linestyle="--", linewidth=1.1, alpha=0.9)
        ax.scatter([tm], [0.31], color=GOLD_COL, s=28, zorder=5, edgecolors=BG, linewidths=0.6)
        ax.text(
            tm,
            y_top,
            f"+{val}{side}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=GOLD_COL,
            bbox={"boxstyle": "round,pad=0.16", "facecolor": BG, "edgecolor": GOLD_COL, "linewidth": 0.7},
        )

    # Mark gold submission finish near active end if submission match
    if str(rec.get("end_method") or "").lower() == "submission":
        t_sub = float(tl.get("submission_features", {}).get("t_last_active", dur - 4.0))
        ax.plot([t_sub, t_sub], [-0.30, 0.62], color=SUB_COL, linestyle="-", linewidth=1.6, alpha=0.95)
        ax.text(
            min(dur * 0.96, t_sub),
            0.66,
            "GOLD SUB",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=TEXT,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": SUB_COL, "edgecolor": TEXT, "linewidth": 0.7},
        )

    # Overlay Sprint 2 ref-blind awarded transitions below bar
    trs = [tr for tr in (tl.get("scoring_transitions") or []) if int(tr.get("awarded_pts", 0)) > 0]
    last_bot_x = -999.0
    for idx_t, tr in enumerate(trs):
        tt = float(tr["t_sec"])
        k_short = {
            "takedown": "TD+2",
            "sweep": "SW+2",
            "knee_on_belly": "KOB+2",
            "guard_pass": "PASS+3",
            "mount": "MNT+4",
            "back_control": "BACK+4",
        }.get(str(tr["kind"]), f"+{tr['awarded_pts']}")
        y_bot = -0.58 if (tt - last_bot_x) >= 0.065 * dur else (-0.77 if idx_t % 2 == 1 else -0.58)
        last_bot_x = tt
        ax.plot([tt, tt], [-0.26, y_bot + 0.08], color=S2_TRAIN_COL, linestyle=":", linewidth=1.1, alpha=0.9)
        ax.scatter([tt], [-0.31], marker="^", color=S2_TRAIN_COL, s=26, zorder=5)
        ax.text(
            tt,
            y_bot,
            k_short,
            ha="center",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color=S2_TRAIN_COL,
        )

    ga, gb = int(rec["final_points_a"]), int(rec["final_points_b"])
    pa, pb = int(tl["engine_points_a"]), int(tl["engine_points_b"])
    uni = str(rec.get("uniform", "gi")).upper()
    end_m = str(rec.get("end_method", "points")).upper()
    sub_p = float(tl.get("submission_finish_prob", 0.0))

    ax.set_xlim(0.0, dur)
    ax.set_ylim(-0.98, 0.98)
    ax.set_yticks([])
    ax.tick_params(axis="x", colors=MUTED, labelsize=8.5)
    ax.set_xlabel("Match Time (seconds)", color=MUTED, fontsize=8.5, labelpad=3)
    ax.grid(axis="x", color=GRID, linewidth=0.7, alpha=0.7)
    ax.set_title(
        f"{tag_prefix}: {mid} ({uni}, Gold {ga} to {gb} {end_m}) | "
        f"Ref-Blind Engine: {pa} to {pb} | Sub Prob: {sub_p:.2f}",
        loc="left",
        color=TEXT,
        fontsize=9.5,
        fontweight="bold",
        pad=6,
    )


def main() -> int:
    sp = load_strict_split()
    gold = load_allowed_gold_records(sp)
    res = json.loads((SPRINT2_DIR / "sprint2_results.json").read_text(encoding="utf-8"))
    train_diag = json.loads((SPRINT2_DIR / "train322_diagnostics.json").read_text(encoding="utf-8"))

    tr = res["train322_lovo"]
    dv = res["dev_val87_cold"]
    hyg = res["hygiene_and_spend"]

    fig = plt.figure(figsize=(16.5, 10.6), dpi=190, facecolor=BG)
    gs = gridspec.GridSpec(
        3,
        2,
        height_ratios=[1.18, 0.72, 0.72],
        width_ratios=[1.48, 1.0],
        hspace=0.46,
        wspace=0.22,
        left=0.055,
        right=0.975,
        top=0.885,
        bottom=0.085,
    )

    # Super Title
    fig.text(
        0.055,
        0.952,
        "RollMetrics Phase 2 Sprint 2: Ref-Blind True BJJ Position Mapping",
        color=TEXT,
        fontsize=15.5,
        fontweight="bold",
    )
    fig.text(
        0.055,
        0.922,
        f"100% Masked Video | Ref-Blind Athlete Crops ({hyg['ref_masked_pct']:.1f}% frames masked, "
        f"{hyg['ref_masked_given_in_crop_pct']:.1f}% when in crop) | "
        f"gemini-decision-2 + Viterbi + IBJJFRefereeEngine | "
        f"Total Spend: \\${hyg['cumulative_total_api_usd']:.2f} / \\$10.00 Cap | Heldout-103 Locked",
        color=MUTED,
        fontsize=9.6,
    )

    # ---- TOP LEFT: Panel A1 (Alignment Recall, Value-Matched Recall, Submission F1) ----
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(CARD)
    for sp_name in ("top", "right"):
        ax1.spines[sp_name].set_visible(False)
    for sp_name in ("bottom", "left"):
        ax1.spines[sp_name].set_color(BORDER)

    metrics = [
        "Scoring-Moment\nAny Recall (%)",
        "Value-Matched\n(+2/+3/+4) Recall (%)",
        "Submission\nFinish F1 (%)",
    ]
    s2_tr_vals = [
        tr["benchmark_a_alignment_awarded"]["cand"]["any_recall"]["pct"],
        tr["benchmark_a_alignment_awarded"]["cand"]["value_matched_recall"]["pct"],
        tr["benchmark_b_submission_calibrated"]["cand"]["f1"]["pct"],
    ]
    s2_tr_se = [
        tr["benchmark_a_alignment_awarded"]["cand"]["any_recall"]["se_pct"],
        tr["benchmark_a_alignment_awarded"]["cand"]["value_matched_recall"]["se_pct"],
        tr["benchmark_b_submission_calibrated"]["cand"]["f1"]["se_pct"],
    ]
    s2_dv_vals = [
        dv["benchmark_a_alignment_awarded"]["cand"]["any_recall"]["pct"],
        dv["benchmark_a_alignment_awarded"]["cand"]["value_matched_recall"]["pct"],
        dv["benchmark_b_submission_calibrated"]["cand"]["f1"]["pct"],
    ]
    s2_dv_se = [
        dv["benchmark_a_alignment_awarded"]["cand"]["any_recall"]["se_pct"],
        dv["benchmark_a_alignment_awarded"]["cand"]["value_matched_recall"]["se_pct"],
        dv["benchmark_b_submission_calibrated"]["cand"]["f1"]["se_pct"],
    ]
    lg_tr_vals = [
        tr["benchmark_a_alignment_awarded"]["legacy"]["any_recall"]["pct"],
        tr["benchmark_a_alignment_awarded"]["legacy"]["value_matched_recall"]["pct"],
        tr["benchmark_b_submission_calibrated"]["legacy"]["f1"]["pct"],
    ]
    lg_tr_se = [
        tr["benchmark_a_alignment_awarded"]["legacy"]["any_recall"]["se_pct"],
        tr["benchmark_a_alignment_awarded"]["legacy"]["value_matched_recall"]["se_pct"],
        tr["benchmark_b_submission_calibrated"]["legacy"]["f1"]["se_pct"],
    ]
    lg_dv_vals = [
        dv["benchmark_a_alignment_awarded"]["legacy"]["any_recall"]["pct"],
        dv["benchmark_a_alignment_awarded"]["legacy"]["value_matched_recall"]["pct"],
        dv["benchmark_b_submission_calibrated"]["legacy"]["f1"]["pct"],
    ]
    lg_dv_se = [
        dv["benchmark_a_alignment_awarded"]["legacy"]["any_recall"]["se_pct"],
        dv["benchmark_a_alignment_awarded"]["legacy"]["value_matched_recall"]["se_pct"],
        dv["benchmark_b_submission_calibrated"]["legacy"]["f1"]["se_pct"],
    ]

    x = np.arange(len(metrics))
    w = 0.19
    series = [
        (-1.5 * w, lg_tr_vals, lg_tr_se, LEG_TRAIN_COL, "Legacy* cv_dec1_v1 (Train-322)"),
        (-0.5 * w, lg_dv_vals, lg_dv_se, LEG_DEV_COL, "Legacy* cv_dec1_v1 (Cold Dev-87)"),
        (+0.5 * w, s2_tr_vals, s2_tr_se, S2_TRAIN_COL, "Sprint 2 Ref-Blind (Train-322 LOVO)"),
        (+1.5 * w, s2_dv_vals, s2_dv_se, S2_DEV_COL, "Sprint 2 Ref-Blind (Cold Dev-87)"),
    ]
    for dx, vals, ses, col, lbl in series:
        bars = ax1.bar(
            x + dx,
            vals,
            width=w * 0.92,
            yerr=ses,
            capsize=3,
            color=col,
            edgecolor=BG,
            linewidth=0.6,
            error_kw={"ecolor": TEXT, "elinewidth": 1.0, "capthick": 1.0},
            label=lbl,
            zorder=3,
        )
        for rect, v, se in zip(bars, vals, ses, strict=True):
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + se + 1.8,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.7,
                fontweight="bold",
                color=TEXT if col in (S2_TRAIN_COL, S2_DEV_COL) else MUTED,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, color=TEXT, fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Percentage (% +/- SE, 20k Bootstrap)", color=MUTED, fontsize=9.0)
    ax1.set_ylim(0, 102.0)
    ax1.tick_params(axis="y", colors=MUTED, labelsize=8.5)
    ax1.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8, zorder=0)
    ax1.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor=BG,
        edgecolor=BORDER,
        labelcolor=TEXT,
        fontsize=7.6,
    )
    ax1.text(
        0.01,
        0.74,
        "*Legacy cv_dec1_v1 was oracle-anchored at gold HUD timestamps (t-4.0s, t-0.5s); Sprint 2 is 100% blind.",
        transform=ax1.transAxes,
        color=MUTED,
        fontsize=7.2,
        style="italic",
    )
    tr_auc = tr["benchmark_b_submission_calibrated"]["cand"]["auroc"]["val"]
    dv_auc = dv["benchmark_b_submission_calibrated"]["cand"]["auroc"]["val"]
    ax1.set_title(
        f"Benchmarks A & B: Alignment & Submission Detection (Sub AUROC: Train {tr_auc:.3f} | Dev {dv_auc:.3f})",
        loc="left",
        color=TEXT,
        fontsize=9.8,
        fontweight="bold",
        pad=8,
    )

    # ---- TOP RIGHT: Panel A2 (Benchmark C: Day-1 Ref-Blind IBJJF Points MAE) ----
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(CARD)
    for sp_name in ("top", "right"):
        ax2.spines[sp_name].set_visible(False)
    for sp_name in ("bottom", "left"):
        ax2.spines[sp_name].set_color(BORDER)

    splits_lbl = ["Train-322\n(39-Fold LOVO)", "Cold Dev-Val-87\n(11 Unseen Streams)"]
    tr_bc = tr["benchmark_c_ref_blind_mae"]
    dv_bc = dv["benchmark_c_ref_blind_mae"]

    leg_mae = [tr_bc["legacy_cv_decision1"]["mean_mae"], dv_bc["legacy_cv_decision1"]["mean_mae"]]
    leg_se = [tr_bc["legacy_cv_decision1"]["se"], dv_bc["legacy_cv_decision1"]["se"]]
    s2_mae = [tr_bc["cand_ref_blind"]["mean_mae"], dv_bc["cand_ref_blind"]["mean_mae"]]
    s2_se = [tr_bc["cand_ref_blind"]["se"], dv_bc["cand_ref_blind"]["se"]]
    s2_ex = [tr_bc["cand_ref_blind"]["exact_pct"], dv_bc["cand_ref_blind"]["exact_pct"]]
    s2_le2 = [tr_bc["cand_ref_blind"]["le2_pct"], dv_bc["cand_ref_blind"]["le2_pct"]]

    x2 = np.arange(2)
    w2 = 0.30
    b_leg = ax2.bar(
        x2 - 0.5 * w2,
        leg_mae,
        width=w2 * 0.90,
        yerr=leg_se,
        capsize=4,
        color=[LEG_TRAIN_COL, LEG_DEV_COL],
        edgecolor=BG,
        linewidth=0.7,
        error_kw={"ecolor": TEXT, "elinewidth": 1.1},
        label="Legacy cv_decision1_v1 (Engine)",
        zorder=3,
    )
    b_s2 = ax2.bar(
        x2 + 0.5 * w2,
        s2_mae,
        width=w2 * 0.90,
        yerr=s2_se,
        capsize=4,
        color=[S2_TRAIN_COL, S2_DEV_COL],
        edgecolor=BG,
        linewidth=0.7,
        error_kw={"ecolor": TEXT, "elinewidth": 1.1},
        label="Sprint 2 Ref-Blind Position Map",
        zorder=3,
    )

    for rect, v, se in zip(b_leg, leg_mae, leg_se, strict=True):
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0,
            v + se + 0.08,
            f"{v:.2f}\n+/- {se:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=MUTED,
            fontweight="bold",
        )
    for rect, v, se, ex, le2 in zip(b_s2, s2_mae, s2_se, s2_ex, s2_le2, strict=True):
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0,
            v + se + 0.08,
            f"{v:.2f} +/- {se:.2f}\n(Ex {ex:.0f}%, <=2 {le2:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=TEXT,
            fontweight="bold",
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(splits_lbl, color=TEXT, fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("IBJJF Points MAE (+/- SE, Lower is Better)", color=MUTED, fontsize=9.0)
    ax2.set_ylim(0, max(max(leg_mae), max(s2_mae)) + 1.45)
    ax2.tick_params(axis="y", colors=MUTED, labelsize=8.5)
    ax2.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8, zorder=0)
    ax2.legend(
        loc="upper left",
        frameon=True,
        facecolor=BG,
        edgecolor=BORDER,
        labelcolor=TEXT,
        fontsize=7.8,
    )
    p_tr = tr_bc["paired_vs_legacy"]["p_one_sided_improve"]
    p_dv = dv_bc["paired_vs_legacy"]["p_one_sided_improve"]
    ax2.set_title(
        f"Benchmark C: Ref-Blind IBJJF Points MAE (p_tr={p_tr:.4f}, p_dv={p_dv:.4f})",
        loc="left",
        color=TEXT,
        fontsize=9.6,
        fontweight="bold",
        pad=8,
    )

    # ---- BOTTOM TWO ROWS: Panel B (2 Train-322 Gantt BJJ Position Timelines) ----
    m1, m2 = _pick_two_showcase_train_matches(train_diag, sp["train_set"], gold)
    tl1 = json.loads((TIMELINES_409_DIR / f"{m1}.json").read_text(encoding="utf-8"))
    tl2 = json.loads((TIMELINES_409_DIR / f"{m2}.json").read_text(encoding="utf-8"))

    ax3 = fig.add_subplot(gs[1, :])
    _draw_gantt_timeline(ax3, m1, tl1, gold[m1], tag_prefix="Train-322 Points Showcase")

    ax4 = fig.add_subplot(gs[2, :])
    _draw_gantt_timeline(ax4, m2, tl2, gold[m2], tag_prefix="Train-322 Submission Showcase")

    # Shared bottom canonical position legend
    legend_handles = [
        mpatches.Patch(facecolor=POS_COLORS[k], edgecolor=BORDER, label=POS_LEGEND_LABELS[k])
        for k in POS_COLORS
    ]
    legend_handles.append(
        mpatches.Patch(facecolor=GOLD_COL, edgecolor=BG, label="Gold HUD Tick (+2/+3/+4)")
    )
    legend_handles.append(
        mpatches.Patch(facecolor=S2_TRAIN_COL, edgecolor=BG, label="Sprint 2 Detected Transition")
    )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.515, 0.008),
        ncol=7,
        frameon=True,
        facecolor=CARD,
        edgecolor=BORDER,
        labelcolor=TEXT,
        fontsize=8.0,
        columnspacing=1.0,
        handlelength=1.2,
    )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    out_jpg = ARTIFACT_DIR / "phase2_sprint2_position_map.jpg"
    fig.savefig(out_jpg, dpi=190, facecolor=BG, format="jpeg", pil_kwargs={"quality": 93})
    plt.close(fig)
    print(f"[render] Saved matte-tatami 2-panel figure to {out_jpg} (showcases: {m1}, {m2})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
