#!/usr/bin/env python3
r"""Renders the 5-second-scannable RollMetrics Phase 2 Sprint 3 Executive Scorecard JPG.

Design discipline:
  - Matte dark-tatami background (#0B0E13), subtle #131822 cards, crisp #F8FAFC typography.
  - Plain English labels ONLY (zero jargon, zero hatched bars, zero em-dashes).
  - All '$' signs escaped as r"\$" for matplotlib mathtext safety.
  - Strictly aggregate Cold Dev-Val-87 metrics (n = 87 unseen matches, 0 tuning).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SPRINT3_DIR = Path(__file__).resolve().parent
if str(SPRINT3_DIR) not in sys.path:
    sys.path.insert(0, str(SPRINT3_DIR))

from common_sprint3 import ARTIFACT_DIR

RESULTS_JSON = SPRINT3_DIR / "sprint3_results.json"
OUT_JPG = ARTIFACT_DIR / "phase2_sprint3_unified_scorecard.jpg"
OUT_LOCAL_JPG = SPRINT3_DIR / "phase2_sprint3_unified_scorecard.jpg"

BG = "#0B0E13"
CARD = "#131822"
CARD_ALT = "#171E2B"
BORDER = "#243044"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
DIM = "#64748B"
GREEN = "#10B981"
GREEN_BG = "#0D2F27"
BLUE = "#3B82F6"
BLUE_BG = "#122642"
AMBER = "#F59E0B"
AMBER_BG = "#2F2411"
SLATE_BAR = "#475569"


def _add_card(
    ax: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = CARD,
    ec: str = BORDER,
    lw: float = 1.2,
    rad: float = 0.012,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={rad}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        transform=ax.transAxes,
        zorder=2,
    )
    ax.add_patch(patch)


def _add_pill(
    ax: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    *,
    fg: str = GREEN,
    bg: str = GREEN_BG,
    fontsize: float = 9.5,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0,rounding_size=0.008",
        facecolor=bg,
        edgecolor=fg,
        linewidth=0.9,
        alpha=0.95,
        transform=ax.transAxes,
        zorder=4,
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.5 * w,
        y + 0.5 * h,
        label,
        color=fg,
        fontsize=fontsize,
        fontweight="bold",
        ha="center",
        va="center",
        transform=ax.transAxes,
        zorder=5,
    )


def render_scorecard() -> None:
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    dv = data["dev_val_87_cold"]
    base = dv["starting_baseline"]
    s1 = dv["sprint1_stage3_alone"]
    rb = dv["ref_blind_athletes_only"]
    fast = dv["fast_live_ready_joint"]
    fast_pts_ref = dv["fast_live_ready_step6b_points_ref"]
    # Choose primary Sprint 3 unified key saved in results
    uni_key = str(data.get("primary_unified_key") or "sprint3_unified_full")
    uni = dv[uni_key]

    spend_usd = float(data["coverage_and_spend"]["ledger_total_pricing_table_usd"])

    # Extract clean Dev-Val-87 numbers
    pts_base = float(base["points_err_best"]["mean_mae"])
    pts_uni = float(uni["points_err_best"]["mean_mae"])
    pts_uni_ex = float(uni["points_err_best"]["exact_pct"])
    pts_drop_pct = round(100.0 * (pts_base - pts_uni) / max(1e-6, pts_base))

    adv_base = float(base["advantages_err_best"]["mean_mae"])
    adv_uni = float(uni["advantages_err_best"]["mean_mae"])
    adv_uni_f1 = 100.0 * float(uni["any_advantage"]["f1"])
    adv_drop_pct = round(100.0 * (adv_base - adv_uni) / max(1e-6, adv_base))

    pen_uni = float(uni["penalties_err_best"]["mean_mae"])
    pen_uni_ex = float(uni["penalties_err_best"]["exact_pct"])

    sub_s1 = 100.0 * float(s1["submission"]["f1"])
    sub_uni = 100.0 * float(uni["submission"]["f1"])
    sub_gain_s1 = sub_uni - sub_s1

    win_base = float(base["winner_side_accuracy"]["accuracy_pct"])
    win_s1 = float(s1["winner_side_accuracy"]["accuracy_pct"])
    win_uni = float(uni["winner_side_accuracy"]["accuracy_pct"])
    win_gain_base = win_uni - win_base

    rb_pts = float(rb["points_err_best"]["mean_mae"])
    rb_sub = 100.0 * float(rb["submission"]["f1"])
    fast_pts = float(fast_pts_ref["mean_mae"])
    fast_sub = 100.0 * float(fast["submission"]["f1"])
    fast_win = float(fast["winner_side_accuracy"]["accuracy_pct"])

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16.0, 9.6), dpi=160, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ------------------------------------------------------------------
    # HEADER
    # ------------------------------------------------------------------
    ax.text(
        0.032,
        0.946,
        "RollMetrics",
        color=TEXT,
        fontsize=24,
        fontweight="bold",
        ha="left",
        va="center",
        transform=ax.transAxes,
    )
    ax.text(
        0.168,
        0.945,
        "Unified Match Scoring Scorecard",
        color=MUTED,
        fontsize=17,
        fontweight="normal",
        ha="left",
        va="center",
        transform=ax.transAxes,
    )
    ax.text(
        0.032,
        0.908,
        "Combining Referee Signals + Athlete Position Tracking on 87 Unseen Test Matches (Zero Tuning)",
        color=DIM,
        fontsize=11.5,
        ha="left",
        va="center",
        transform=ax.transAxes,
    )
    _add_pill(
        ax,
        0.742,
        0.922,
        0.226,
        0.042,
        "100% Masked Video  |  Heldout Locked",
        fg=MUTED,
        bg=CARD,
        fontsize=9.5,
    )

    # ------------------------------------------------------------------
    # TOP ROW: 5 BIG KPI CARDS
    # ------------------------------------------------------------------
    kpis = [
        {
            "title": "POINTS ERROR",
            "big": f"{pts_uni:.2f} pts",
            "sub": f"{pts_uni_ex:.0f}% exact final score",
            "pill": f"-{pts_drop_pct}% error vs start" if pts_drop_pct > 0 else "On par with start",
            "fg": GREEN,
            "bg": GREEN_BG,
        },
        {
            "title": "ADVANTAGES ERROR",
            "big": f"{adv_uni:.2f} adv",
            "sub": f"{adv_uni_f1:.0f}% detection F1",
            "pill": f"-{adv_drop_pct}% error vs start" if adv_drop_pct > 0 else "On par with start",
            "fg": GREEN,
            "bg": GREEN_BG,
        },
        {
            "title": "PENALTIES ERROR",
            "big": f"{pen_uni:.2f} pen",
            "sub": f"{pen_uni_ex:.0f}% exact score",
            "pill": "IBJJF 4-step cascade",
            "fg": BLUE,
            "bg": BLUE_BG,
        },
        {
            "title": "SUBMISSIONS CAUGHT",
            "big": f"{sub_uni:.1f}% F1",
            "sub": "Ref + Athlete Position",
            "pill": f"+{sub_gain_s1:.1f} pts vs Ref Alone" if sub_gain_s1 >= 0 else f"{sub_gain_s1:.1f} pts vs Ref Alone",
            "fg": GREEN if sub_gain_s1 >= 0 else AMBER,
            "bg": GREEN_BG if sub_gain_s1 >= 0 else AMBER_BG,
        },
        {
            "title": "CORRECT WINNER",
            "big": f"{win_uni:.1f}%",
            "sub": "Rules + Visual Tie-Break",
            "pill": f"+{win_gain_base:.1f} pts vs start" if win_gain_base >= 0 else f"{win_gain_base:.1f} pts vs start",
            "fg": GREEN if win_gain_base >= 0 else AMBER,
            "bg": GREEN_BG if win_gain_base >= 0 else AMBER_BG,
        },
    ]

    card_y = 0.625
    card_h = 0.240
    margin_x = 0.032
    gap_x = 0.015
    card_w = (1.0 - 2 * margin_x - 4 * gap_x) / 5.0

    for i, k in enumerate(kpis):
        cx = margin_x + i * (card_w + gap_x)
        _add_card(ax, cx, card_y, card_w, card_h)
        ax.text(
            cx + 0.014,
            card_y + card_h - 0.032,
            k["title"],
            color=MUTED,
            fontsize=9.5,
            fontweight="bold",
            ha="left",
            va="center",
            transform=ax.transAxes,
            zorder=4,
        )
        ax.text(
            cx + 0.014,
            card_y + card_h - 0.095,
            k["big"],
            color=TEXT,
            fontsize=25,
            fontweight="bold",
            ha="left",
            va="center",
            transform=ax.transAxes,
            zorder=4,
        )
        ax.text(
            cx + 0.014,
            card_y + card_h - 0.145,
            k["sub"],
            color=MUTED,
            fontsize=10.5,
            ha="left",
            va="center",
            transform=ax.transAxes,
            zorder=4,
        )
        _add_pill(
            ax,
            cx + 0.012,
            card_y + 0.022,
            card_w - 0.024,
            0.044,
            k["pill"],
            fg=k["fg"],
            bg=k["bg"],
            fontsize=9.2,
        )

    # ------------------------------------------------------------------
    # BOTTOM LEFT PANEL: BEFORE VS AFTER (UNSEEN TEST MATCHES)
    # ------------------------------------------------------------------
    lp_x, lp_y, lp_w, lp_h = 0.032, 0.070, 0.458, 0.518
    _add_card(ax, lp_x, lp_y, lp_w, lp_h)

    ax.text(
        lp_x + 0.018,
        lp_y + lp_h - 0.036,
        "Before vs After on 87 Unseen Matches",
        color=TEXT,
        fontsize=14,
        fontweight="bold",
        ha="left",
        va="center",
        transform=ax.transAxes,
        zorder=4,
    )
    # Clean inline legend (2 tiny color swatches)
    ax.add_patch(
        FancyBboxPatch(
            (lp_x + 0.018, lp_y + lp_h - 0.076),
            0.014,
            0.016,
            boxstyle="round,pad=0,rounding_size=0.003",
            facecolor=SLATE_BAR,
            edgecolor="none",
            transform=ax.transAxes,
            zorder=4,
        )
    )
    ax.text(
        lp_x + 0.038,
        lp_y + lp_h - 0.068,
        "Before Joint Fusion",
        color=MUTED,
        fontsize=9.8,
        ha="left",
        va="center",
        transform=ax.transAxes,
        zorder=4,
    )
    ax.add_patch(
        FancyBboxPatch(
            (lp_x + 0.195, lp_y + lp_h - 0.076),
            0.014,
            0.016,
            boxstyle="round,pad=0,rounding_size=0.003",
            facecolor=GREEN,
            edgecolor="none",
            transform=ax.transAxes,
            zorder=4,
        )
    )
    ax.text(
        lp_x + 0.215,
        lp_y + lp_h - 0.068,
        "Sprint 3 Unified System",
        color=TEXT,
        fontsize=9.8,
        fontweight="bold",
        ha="left",
        va="center",
        transform=ax.transAxes,
        zorder=4,
    )

    # Sub-section 1: Lower Error is Better
    ax.text(
        lp_x + 0.018,
        lp_y + lp_h - 0.114,
        "SCORING ERROR (LOWER IS BETTER)",
        color=DIM,
        fontsize=8.8,
        fontweight="bold",
        ha="left",
        va="center",
        transform=ax.transAxes,
        zorder=4,
    )

    def _draw_pair_row(
        row_top_y: float,
        label: str,
        v_before: float,
        v_after: float,
        max_val: float,
        fmt_before: str,
        fmt_after: str,
    ) -> None:
        bar_x0 = lp_x + 0.130
        bar_max_w = lp_w - 0.246
        bar_h = 0.025

        ax.text(
            lp_x + 0.018,
            row_top_y - 0.019,
            label,
            color=TEXT,
            fontsize=11.0,
            fontweight="bold",
            ha="left",
            va="center",
            transform=ax.transAxes,
            zorder=4,
        )

        # Before bar
        w_b = max(0.012, bar_max_w * min(1.0, v_before / max(1e-6, max_val)))
        ax.add_patch(
            FancyBboxPatch(
                (bar_x0, row_top_y - 0.016),
                w_b,
                bar_h,
                boxstyle="round,pad=0,rounding_size=0.004",
                facecolor=SLATE_BAR,
                edgecolor="none",
                transform=ax.transAxes,
                zorder=4,
            )
        )
        ax.text(
            bar_x0 + w_b + 0.009,
            row_top_y - 0.016 + 0.5 * bar_h,
            fmt_before,
            color=MUTED,
            fontsize=10.0,
            ha="left",
            va="center",
            transform=ax.transAxes,
            zorder=5,
        )

        # After bar
        w_a = max(0.012, bar_max_w * min(1.0, v_after / max(1e-6, max_val)))
        ax.add_patch(
            FancyBboxPatch(
                (bar_x0, row_top_y - 0.048),
                w_a,
                bar_h,
                boxstyle="round,pad=0,rounding_size=0.004",
                facecolor=GREEN,
                edgecolor="none",
                transform=ax.transAxes,
                zorder=4,
            )
        )
        ax.text(
            bar_x0 + w_a + 0.009,
            row_top_y - 0.048 + 0.5 * bar_h,
            fmt_after,
            color=GREEN,
            fontsize=10.5,
            fontweight="bold",
            ha="left",
            va="center",
            transform=ax.transAxes,
            zorder=5,
        )

    err_scale = max(pts_base, adv_base, 0.65) * 1.05
    _draw_pair_row(
        lp_y + lp_h - 0.140,
        "Points Error",
        pts_base,
        pts_uni,
        err_scale,
        f"Start: {pts_base:.2f} pts",
        f"{pts_uni:.2f} pts (-{pts_drop_pct}%)",
    )
    _draw_pair_row(
        lp_y + lp_h - 0.228,
        "Advantages",
        adv_base,
        adv_uni,
        err_scale,
        f"Start: {adv_base:.2f} adv",
        f"{adv_uni:.2f} adv (-{adv_drop_pct}%)",
    )

    # Subtle divider line between Error and Accuracy sections
    div_y = lp_y + lp_h - 0.296
    ax.plot(
        [lp_x + 0.018, lp_x + lp_w - 0.018],
        [div_y, div_y],
        color=BORDER,
        linewidth=1.0,
        transform=ax.transAxes,
        zorder=3,
    )

    ax.text(
        lp_x + 0.018,
        div_y - 0.024,
        "DETECTION & WINNER ACCURACY (HIGHER IS BETTER)",
        color=DIM,
        fontsize=8.8,
        fontweight="bold",
        ha="left",
        va="center",
        transform=ax.transAxes,
        zorder=4,
    )

    _draw_pair_row(
        div_y - 0.052,
        "Submissions",
        sub_s1,
        sub_uni,
        100.0,
        f"Ref only: {sub_s1:.1f}%",
        f"{sub_uni:.1f}% (+{sub_gain_s1:.1f})",
    )
    _draw_pair_row(
        div_y - 0.140,
        "Winner Side",
        win_base,
        win_uni,
        100.0,
        f"Start: {win_base:.1f}%",
        f"{win_uni:.1f}% (+{win_gain_base:.1f})",
    )

    # ------------------------------------------------------------------
    # BOTTOM RIGHT PANEL: THREE SYSTEM MODES COMPARISON
    # ------------------------------------------------------------------
    rp_x, rp_y, rp_w, rp_h = 0.510, 0.070, 0.458, 0.518
    _add_card(ax, rp_x, rp_y, rp_w, rp_h)

    ax.text(
        rp_x + 0.018,
        rp_y + rp_h - 0.036,
        "Three System Modes (87 Unseen Matches)",
        color=TEXT,
        fontsize=14,
        fontweight="bold",
        ha="left",
        va="center",
        transform=ax.transAxes,
        zorder=4,
    )
    ax.text(
        rp_x + 0.018,
        rp_y + rp_h - 0.068,
        "Choose between camera-blind speed, live affordability, or full referee + position accuracy",
        color=MUTED,
        fontsize=9.6,
        ha="left",
        va="center",
        transform=ax.transAxes,
        zorder=4,
    )

    modes = [
        {
            "name": "Athletes Only (No Ref)",
            "cost": r"\$0.01 / match",
            "desc": "Works with zero referee visibility (positions + submissions only)",
            "pts_txt": f"{rb_pts:.2f} pts",
            "sub_txt": f"{rb_sub:.1f}% F1",
            "win_txt": "No wristbands",
            "sub_val": rb_sub,
            "color": AMBER,
            "bg": AMBER_BG,
        },
        {
            "name": "Fast Live-Ready",
            "cost": r"\$0.015 / match",
            "desc": "Real-time lightweight referee + position tracking (zero heavy AI)",
            "pts_txt": f"{fast_pts:.2f} pts",
            "sub_txt": f"{fast_sub:.1f}% F1",
            "win_txt": f"{fast_win:.1f}% win",
            "sub_val": fast_sub,
            "color": BLUE,
            "bg": BLUE_BG,
        },
        {
            "name": "Full Unified System",
            "cost": r"~\$0.20 / match",
            "desc": "Full referee signals + athlete position map + targeted AI review",
            "pts_txt": f"{pts_uni:.2f} pts",
            "sub_txt": f"{sub_uni:.1f}% F1",
            "win_txt": f"{win_uni:.1f}% win",
            "sub_val": sub_uni,
            "color": GREEN,
            "bg": GREEN_BG,
        },
    ]

    row_h = 0.122
    row_gap = 0.016
    top_row_y = rp_y + rp_h - 0.105 - row_h

    for idx, m in enumerate(modes):
        ry = top_row_y - idx * (row_h + row_gap)
        rx = rp_x + 0.016
        rw = rp_w - 0.032
        _add_card(
            ax,
            rx,
            ry,
            rw,
            row_h,
            fc=CARD_ALT,
            ec=m["color"] if idx == 2 else BORDER,
            lw=1.6 if idx == 2 else 1.0,
            rad=0.010,
        )
        # Mode title & cost pill
        ax.text(
            rx + 0.014,
            ry + row_h - 0.025,
            m["name"],
            color=TEXT,
            fontsize=11.5,
            fontweight="bold",
            ha="left",
            va="center",
            transform=ax.transAxes,
            zorder=4,
        )
        _add_pill(
            ax,
            rx + rw - 0.126,
            ry + row_h - 0.041,
            0.114,
            0.030,
            m["cost"],
            fg=m["color"],
            bg=m["bg"],
            fontsize=9.0,
        )
        ax.text(
            rx + 0.014,
            ry + row_h - 0.054,
            m["desc"],
            color=MUTED,
            fontsize=8.9,
            ha="left",
            va="center",
            transform=ax.transAxes,
            zorder=4,
        )

        # Clean 3-stat strip inside each mode card
        stat_y = ry + 0.026
        stats_line = [
            ("Points Err", m["pts_txt"]),
            ("Submissions", m["sub_txt"]),
            ("Winner", m["win_txt"]),
        ]
        for si, (sk, sv) in enumerate(stats_line):
            sx = rx + 0.014 + si * 0.142
            ax.text(
                sx,
                stat_y + 0.016,
                sk.upper(),
                color=DIM,
                fontsize=7.6,
                fontweight="bold",
                ha="left",
                va="center",
                transform=ax.transAxes,
                zorder=4,
            )
            ax.text(
                sx,
                stat_y - 0.008,
                sv,
                color=m["color"] if si < 2 or idx > 0 else MUTED,
                fontsize=10.8,
                fontweight="bold",
                ha="left",
                va="center",
                transform=ax.transAxes,
                zorder=4,
            )

    # ------------------------------------------------------------------
    # FOOTER
    # ------------------------------------------------------------------
    ax.text(
        0.032,
        0.032,
        (
            f"RollMetrics Phase 2 Sprint 3 Joint Fusion  |  Ref Alone Sub F1: {sub_s1:.1f}%, "
            f"Winner: {win_s1:.1f}%  |  Sprint 3 API Spend: "
            + r"\$"
            + f"{spend_usd:.2f} (<= "
            + r"\$"
            + "10.00 cap)"
        ),
        color=DIM,
        fontsize=9.5,
        ha="left",
        va="center",
        transform=ax.transAxes,
    )

    OUT_JPG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_JPG, dpi=160, facecolor=BG, format="jpg", pil_kwargs={"quality": 95})
    fig.savefig(OUT_LOCAL_JPG, dpi=160, facecolor=BG, format="jpg", pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved executive scorecard to {OUT_JPG} and {OUT_LOCAL_JPG}")


if __name__ == "__main__":
    render_scorecard()
