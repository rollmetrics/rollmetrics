#!/usr/bin/env python3
"""Render Step 7 (Cycle u7) matte-tatami 2-panel results chart and send plain-English review email."""

from __future__ import annotations

import json
import smtplib
import ssl
import subprocess
import sys
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP7_DIR = UNIFORM_DIR / "step7_agentic_blowout"
ARTIFACT_DIR = Path("artifacts_dir")

CHART_JPG = ARTIFACT_DIR / "uniform_v2_step7_results.jpg"
EMAIL_NOTE_MD = STEP7_DIR / "email_note.md"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def render_chart(s7: dict[str, Any], s6b: dict[str, Any]) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": "#F8FAFC",
            "axes.labelcolor": "#E2E8F0",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 1.0,
        }
    )

    bg_outer = "#0B0E13"
    bg_panel = "#11161F"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.8, 7.2), gridspec_kw={"width_ratios": [1.28, 1.0]}
    )
    fig.patch.set_facecolor(bg_outer)
    for ax in (ax1, ax2):
        ax.set_facecolor(bg_panel)

    # -------------------------------------------------------------------------
    # Panel A: Uniform-v2 Progression (Train-322 LOVO vs Cold Dev-Val-87)
    # -------------------------------------------------------------------------
    m7 = s7["models"]
    models_a = [
        ("Hero T5\nBaseline", m7["uniform_baseline_v7_hero_t5"]["train_322"], m7["uniform_baseline_v7_hero_t5"]["dev_val_87"]),
        ("Adaptive\nZoom v3", m7["uniform_adaptive_zoom_v3"]["train_322"], m7["uniform_adaptive_zoom_v3"]["dev_val_87"]),
        ("Step 4\nChampion", m7["step4_lovo_champion"]["train_322"], m7["step4_lovo_champion"]["dev_val_87"]),
        ("Step 6A\n4-Witness", m7["step6_4witness_consensus"]["train_322"], m7["step6_4witness_consensus"]["dev_val_87"]),
        ("Step 7 (u7)\nChampion*", m7["step7_lovo_frozen_champion"]["train_322"], m7["step7_lovo_frozen_champion"]["dev_val_87"]),
    ]

    x = np.arange(len(models_a))
    w = 0.36
    tr_m = [m[1]["mean_mae"] for m in models_a]
    tr_se = [m[1]["se"] for m in models_a]
    dv_m = [m[2]["mean_mae"] for m in models_a]
    dv_se = [m[2]["se"] for m in models_a]

    tr_colors = ["#2563EB", "#2563EB", "#2563EB", "#2563EB", "#3B82F6"]
    dv_colors = ["#7C3AED", "#7C3AED", "#7C3AED", "#7C3AED", "#10B981"]

    b1 = ax1.bar(
        x - w / 2,
        tr_m,
        w,
        yerr=tr_se,
        capsize=4.0,
        color=tr_colors,
        alpha=0.92,
        edgecolor="#60A5FA",
        linewidth=0.9,
        error_kw={"ecolor": "#BFDBFE", "elinewidth": 1.2},
        label="Train-322 (39-Fold Stream-Disjoint LOVO)",
    )
    b2 = ax1.bar(
        x + w / 2,
        dv_m,
        w,
        yerr=dv_se,
        capsize=4.0,
        color=dv_colors,
        alpha=0.94,
        edgecolor="#DDD6FE",
        linewidth=0.9,
        error_kw={"ecolor": "#E9D5FF", "elinewidth": 1.2},
        label="Cold Untouched Dev-Val-87 (11 Unseen Streams, Green = Step 7 New Low)",
    )

    for idx_b, (bar, mean, se) in enumerate(zip(b1, tr_m, tr_se, strict=True)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            mean + se + 0.018,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#93C5FD" if idx_b < 4 else "#F8FAFC",
        )
    for idx_b, (bar, mean, se) in enumerate(zip(b2, dv_m, dv_se, strict=True)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            mean + se + 0.018,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#DDD6FE" if idx_b < 4 else "#34D399",
        )

    ax1.axhline(
        0.404,
        color="#F59E0B",
        linestyle="--",
        linewidth=1.3,
        alpha=0.90,
        zorder=2,
        label="Heldout Unlock Target (0.404 Cold Dev-Val)",
    )
    ax1.text(
        4.48,
        0.404,
        " 0.404",
        ha="left",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#FBBF24",
    )

    champ = m7["step7_lovo_frozen_champion"]
    note_a = (
        "*Step 7 PROMOTED (39/39 LOVO Folds, Heldout-103 Locked):\n"
        f"Train-322: {champ['train_322']['mean_mae']:.4f} +/- {champ['train_322']['se']:.4f} "
        f"(p={champ['train_vs_step6_4witness']['p_two_sided']:.4f} vs Step 6A, 18W/7L)\n"
        f"Cold Dev-Val-87: {champ['dev_val_87']['mean_mae']:.4f} +/- {champ['dev_val_87']['se']:.4f} "
        f"(78.2% Exact, p={champ['dev_vs_hero_t5']['p_two_sided']:.4f} vs Hero, 7W/2L)\n"
        f"Combined 409: {champ['combined_409']['mean_mae']:.4f} +/- {champ['combined_409']['se']:.4f} "
        f"(delta=-0.0501, p={champ['comb409_vs_step6_4witness']['p_two_sided']:.4f})"
    )
    ax1.text(
        0.98,
        0.97,
        note_a,
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        color="#ECFDF5",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#064E3B",
            "edgecolor": "#34D399",
            "linewidth": 1.1,
            "alpha": 0.92,
        },
        zorder=6,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models_a], fontsize=8.8, fontweight="bold")
    ax1.set_xlim(-0.55, 4.92)
    ax1.set_ylim(0.0, 1.06)
    ax1.set_ylabel("Mean MAE +/- SE (pts per fighter, lower is better)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. Uniform-v2 Progression: Train-322 LOVO vs Cold Dev-Val-87", fontsize=11.2, fontweight="bold", pad=12, color="#F8FAFC")
    ax1.grid(axis="y", linestyle="-", alpha=0.18, color="#94A3B8")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=8.4)

    # -------------------------------------------------------------------------
    # Panel B: High-Scoring Blowout Slice Ablation (Train-322) + Tier Comparison
    # -------------------------------------------------------------------------
    sl = s7["train322_only_diagnostics"]["slice_ablation_train322"]
    f_d2 = s6b["models"]["fast_cv_v4_plus_decision2_standalone"]

    slices_b = [
        ("Blowouts\n>=10 pts\n(n=67)", sl["blowout_max_tot_ge_10"]["step6_4w"], sl["blowout_max_tot_ge_10"]["step7_lovo"], "p=0.029"),
        ("All Step 7\nTargets\n(n=140)", sl["all_step7_targets"]["step6_4w"], sl["all_step7_targets"]["step7_lovo"], "p=0.003"),
        ("Truncated\nVAR >30s\n(n=56)", sl["prev_var_truncated"]["step6_4w"], sl["prev_var_truncated"]["step7_lovo"], "7W/4L"),
        ("Fast Tier\nvs Step 7\n(Train 322)", f_d2["train_322"], champ["train_322"], "Tier Gap"),
    ]

    xb = np.arange(len(slices_b))
    wb = 0.36
    base_m = [s[1]["mean_mae"] for s in slices_b]
    base_se = [s[1]["se"] for s in slices_b]
    new_m = [s[2]["mean_mae"] for s in slices_b]
    new_se = [s[2]["se"] for s in slices_b]

    r1 = ax2.bar(
        xb - wb / 2,
        base_m,
        wb,
        yerr=base_se,
        capsize=4.0,
        color=["#64748B", "#64748B", "#64748B", "#D97706"],
        alpha=0.92,
        edgecolor="#CBD5E1",
        linewidth=0.9,
        error_kw={"ecolor": "#E2E8F0", "elinewidth": 1.1},
        label="Baseline (Step 6A 4-Witness; Amber = Fast Tier v4+Decision 2)",
    )
    r2 = ax2.bar(
        xb + wb / 2,
        new_m,
        wb,
        yerr=new_se,
        capsize=4.0,
        color="#10B981",
        alpha=0.94,
        edgecolor="#A7F3D0",
        linewidth=0.9,
        error_kw={"ecolor": "#D1FAE5", "elinewidth": 1.1},
        label="Step 7 Uncapped 8 fps VAR Champion (Weighted High-Tempo)",
    )

    for bar, mean, se in zip(r1, base_m, base_se, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            mean + se + 0.022,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#CBD5E1",
        )
    for idx_s, (bar, mean, se) in enumerate(zip(r2, new_m, new_se, strict=True)):
        delta = mean - base_m[idx_s]
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            mean + se + 0.022,
            f"{mean:.3f}\n({delta:+.3f})",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#34D399",
        )

    box_b = (
        "Step 7 Telemetry & Dual-Tier Production Stack:\n"
        r"Step 7 Total Spend: \$13.68 / \$18.50 cap (171/171 cached, 168/171 flex)" + "\n"
        r"100% HTTP-Range (0 full downloads), 62 matches uncapped >38s (up to 83.7s)" + "\n"
        r"Fast Tier (v4+D2): \$0.002/m, 31.6s, 0.632 Dev | Step 7: \$0.078/trig, 0.356 Dev"
    )
    ax2.text(
        0.5,
        0.97,
        box_b,
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=7.8,
        color="#FEF3C7",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#1E293B",
            "edgecolor": "#F59E0B",
            "linewidth": 1.0,
            "alpha": 0.94,
        },
        zorder=6,
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[0] for s in slices_b], fontsize=8.4, fontweight="bold")
    ax2.set_ylim(0.0, 1.68)
    ax2.set_ylabel("Mean MAE +/- SE on Train-322 Slices (lower is better)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. High-Scoring Blowout Ablation & Fast vs Frontier Tier", fontsize=11.2, fontweight="bold", pad=12, color="#F8FAFC")
    ax2.grid(axis="y", linestyle="-", alpha=0.18, color="#94A3B8")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=8.4)

    fig.suptitle(
        "RollMetrics Uniform-v2 Step 7 (Cycle u7): Uncapped 8 fps Micro-VAR Reaches 0.356 Cold Dev-Val & 0.444 Train-322",
        fontsize=12.6,
        fontweight="bold",
        y=0.975,
        color="#F8FAFC",
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.875, bottom=0.22, wspace=0.16)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_JPG, dpi=180, format="jpeg", pil_kwargs={"quality": 94})
    plt.close(fig)


def write_email_note() -> str:
    body = (
        "What we changed:\n"
        "- Kept: Uncapped our slow-motion referee verifier from 38s to 96s on active matches and weighted its recovered scores higher, dropping unseen error from 0.431 to 0.356 (78.2% exact) and training error to 0.444 ($13.68).\n"
        "- Not kept: Full-match agentic video without hand zooms lost precision on backlit clips.\n\n"
        "What we spotted & trying next (Cycle u8):\n"
        "- Spotted: Top misses occur when referees leave frame or hands clip the top border.\n"
        "- Next: Align event timestamps across models instead of averaging match totals.\n"
    )
    words = len(body.split())
    assert words <= 90, f"Email note exceeds 90 words: {words} words"
    EMAIL_NOTE_MD.write_text(body, encoding="utf-8")
    return body


def send_email() -> None:
    pw = subprocess.check_output(
        ["security", "find-generic-password", "-a", "owner@example.com", "-s", "agy-gmail-smtp", "-w"],
        text=True,
    ).strip()
    msg = EmailMessage()
    msg["From"] = "REDACTED_PRIVATE REDACTED_PRIVATE (Antigravity) <owner@example.com>"
    msg["To"] = "owner@example.com"
    msg["Subject"] = "RollMetrics Step 7 PROMOTED: 0.356 Cold Dev-Val & 0.444 Train-322 ($13.68)"
    msg.set_content(EMAIL_NOTE_MD.read_text(encoding="utf-8"))
    msg.add_attachment(CHART_JPG.read_bytes(), maintype="image", subtype="jpeg", filename=CHART_JPG.name)

    ctx = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ctx, timeout=20) as server:
        server.login("owner@example.com", pw)
        server.send_message(msg)
    print("Sent Step 7 summary email + chart to owner@example.com")


def main() -> int:
    s7 = _load(STEP7_DIR / "step7_results.json")
    s6b = _load(UNIFORM_DIR / "step6b_decision2/step6b_results.json")
    render_chart(s7, s6b)
    body = write_email_note()
    print(f"Rendered {CHART_JPG}")
    print(f"Wrote {EMAIL_NOTE_MD} ({len(body.split())} words)")
    if "--send-email" in sys.argv:
        send_email()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
