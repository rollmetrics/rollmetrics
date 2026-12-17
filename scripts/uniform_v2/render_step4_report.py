#!/usr/bin/env python3
"""Render Step 4 (Uniform-v2 8 fps Micro-VAR) chart, markdown report, state update, and plain-English email."""

from __future__ import annotations

import json
import smtplib
import ssl
import subprocess
import sys
from datetime import UTC, datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
ARTIFACT_DIR = Path("artifacts_dir")

CHART_JPG = ARTIFACT_DIR / "uniform_v2_step4_results.jpg"
REPORT_MD = ARTIFACT_DIR / "uniform_v2_step4_results.md"
EMAIL_MD = UNIFORM_DIR / "step4_email_body.md"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def render_chart(s2: dict[str, Any], s3a: dict[str, Any], s4: dict[str, Any]) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 6.8), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    m4 = s4["models"]
    models_a = [
        ("Pure-CV v7\n($0 API)", s2["models"]["uniform_pure_cv_v7"]["train_322"], s2["models"]["uniform_pure_cv_v7"]["dev_val_87"]),
        ("Pure-CV v3\n($0 API)", s2["models"]["uniform_pure_cv_v3"]["train_322"], s2["models"]["uniform_pure_cv_v3"]["dev_val_87"]),
        ("Baseline v7\n(Hero T5)", m4["uniform_baseline_v7_hero_t5"]["train_322"], m4["uniform_baseline_v7_hero_t5"]["dev_val_87"]),
        ("Adaptive\nZoom v3", m4["uniform_adaptive_zoom_v3"]["train_322"], m4["uniform_adaptive_zoom_v3"]["dev_val_87"]),
        ("Step 4\n3-Witness Maj\n(0 params)", m4["step4_3witness_majority"]["train_322"], m4["step4_3witness_majority"]["dev_val_87"]),
        ("Step 4 LOVO\nChampion*\n(1 param)", m4["step4_lovo_frozen_selector"]["train_322"], m4["step4_lovo_frozen_selector"]["dev_val_87"]),
    ]

    x = np.arange(len(models_a))
    w = 0.36
    tr_m = [m[1]["mean_mae"] for m in models_a]
    tr_se = [m[1]["se"] for m in models_a]
    dv_m = [m[2]["mean_mae"] for m in models_a]
    dv_se = [m[2]["se"] for m in models_a]

    b1 = ax1.bar(
        x - w / 2,
        tr_m,
        w,
        yerr=tr_se,
        capsize=4,
        color="#2563EB",
        alpha=0.92,
        edgecolor="#1D4ED8",
        error_kw={"ecolor": "#1E3A8A", "elinewidth": 1.2},
        label="Train-322 (39-Fold Stream-Disjoint OOF)",
    )
    b2 = ax1.bar(
        x + w / 2,
        dv_m,
        w,
        yerr=dv_se,
        capsize=4,
        color="#7C3AED",
        alpha=0.92,
        edgecolor="#5B21B6",
        error_kw={"ecolor": "#4C1D95", "elinewidth": 1.2},
        label="Cold Untouched Dev-Val-87 (11 Unseen Streams)",
    )

    for bar, mean, se in zip(b1, tr_m, tr_se, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            mean + se + 0.025,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#1E3A8A",
        )
    for bar, mean, se in zip(b2, dv_m, dv_se, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            mean + se + 0.025,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#4C1D95",
        )

    ax1.axvline(1.5, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax1.text(0.5, 1.24, "Local ($0)", ha="center", va="center", fontsize=9.3, fontweight="bold", color="#334155")
    ax1.text(3.5, 1.24, "Uniform VLM Models (Zero Legacy Caches)", ha="center", va="center", fontsize=9.3, fontweight="bold", color="#334155")

    lovo = m4["step4_lovo_frozen_selector"]
    maj = m4["step4_3witness_majority"]
    note_txt = (
        "*Step 4 LOVO Champion clears p < 0.05 on BOTH splits vs Hero T5:\n"
        f"Train-322: 0.506 vs 0.579 (p = {lovo['train_vs_hero_t5']['p_one_sided_improve']:.4f}; vs Zoom p < 0.0001)\n"
        f"Cold Dev-Val-87: 0.454 vs 0.598 (p = {lovo['dev_vs_hero_t5']['p_one_sided_improve']:.4f}, 95.4% <=2 pts)\n"
        f"0-Param 3-Witness Maj Dev-Val: {maj['dev_val_87']['mean_mae']:.3f} (p = {maj['dev_vs_hero_t5']['p_one_sided_improve']:.4f} vs Hero)"
    )
    ax1.text(
        0.985,
        0.85,
        note_txt,
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#ECFDF5", "edgecolor": "#34D399", "linewidth": 1.0},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models_a], fontsize=8.3)
    ax1.set_ylim(0.0, 1.34)
    ax1.set_ylabel("Mean MAE +/- SE (pts per fighter, lower is better)", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax1.set_title("A. Uniform-v2 Progression: Train-322 OOF vs Cold Dev-Val-87", fontsize=11.0, fontweight="bold", pad=12, color="#0F172A")
    ax1.grid(axis="y", linestyle="-", alpha=0.28, color="#CBD5E1")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8.8)

    # -------------------------------------------------------------------------
    # Panel B: Train-322 Triggered Slice (n=122) & Error Reduction
    # -------------------------------------------------------------------------
    trig = s4["train322_only_diagnostics"]["error_breakdown_lovo_oof"]["by_trigger_slice_train322"]["all_triggered"]
    non_t = s4["train322_only_diagnostics"]["error_breakdown_lovo_oof"]["by_trigger_slice_train322"]["non_triggered"]

    labels_b = [
        "Non-Triggered\nConsensus\n(n=200, 82% Ex)",
        "Triggered:\nZoom v3\n(n=122)",
        "Triggered:\nHero T5\n(n=122)",
        "Triggered:\nStep 4 8fps\nMicro-VAR",
    ]
    vals_b = [
        non_t["step4"]["mean_mae"],
        trig["zoom_v3"]["mean_mae"],
        trig["hero_t5"]["mean_mae"],
        trig["step4"]["mean_mae"],
    ]
    ses_b = [
        non_t["step4"]["se"],
        trig["zoom_v3"]["se"],
        trig["hero_t5"]["se"],
        trig["step4"]["se"],
    ]
    cols_b = ["#059669", "#94A3B8", "#64748B", "#2563EB"]
    xb = np.arange(len(labels_b))
    bars_b = ax2.bar(xb, vals_b, width=0.55, yerr=ses_b, capsize=4, color=cols_b, alpha=0.92, error_kw={"ecolor": "#1E293B", "elinewidth": 1.2})

    for bar, mean, se, col in zip(bars_b, vals_b, ses_b, ["#065F46", "#334155", "#334155", "#1E3A8A"], strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            mean + se + 0.025,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=col,
        )

    old_m = s3a["train322_only_error_breakdown"]["mechanism_counts"]
    new_m = s4["train322_only_diagnostics"]["error_breakdown_lovo_oof"]["mechanism_counts"]
    old_sev = s3a["train322_only_error_breakdown"]["err_best_half_l1_counts"]["err_gt_2.0"]
    new_sev = s4["train322_only_diagnostics"]["error_breakdown_lovo_oof"]["err_best_half_l1_counts"]["err_gt_2.0"]

    box_b = (
        "Train-322 Error Reduction (Zero Dev-Val Peeking):\n"
        f"Triggered MAE: 0.984 -> 0.734 (-0.250 pts, p < 0.0001, 35W/11L)\n"
        f"Exact matches: 215 -> 229 (+14 matches, 66.8% -> 71.1%)\n"
        f"Overcounts cut: {old_m['false_positive_overcount']} -> {new_m['false_positive_overcount']} (-30%)\n"
        f"Severe (>2 pt) misses cut: {old_sev} -> {new_sev} (-33%)"
    )
    ax2.text(
        0.5,
        0.97,
        box_b,
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=7.9,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#FFFBEB", "edgecolor": "#FCD34D", "linewidth": 0.9},
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=8.3)
    ax2.set_ylim(0.0, 1.48)
    ax2.set_ylabel("Train-322 Slice MAE +/- SE (lower is better)", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax2.set_title("B. How 8 fps Blind Micro-VAR Cuts Disputed-Match Error", fontsize=11.0, fontweight="bold", pad=12, color="#0F172A")
    ax2.grid(axis="y", linestyle="-", alpha=0.28, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "RollMetrics Uniform-v2 Step 4: Targeted 8 fps High-Res Micro-VAR Clears p < 0.05 on Both Splits (Heldout-103 Locked)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.21, wspace=0.18)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_JPG, dpi=180, format="jpeg", pil_kwargs={"quality": 93})
    plt.close(fig)


def write_report_and_state(s2: dict[str, Any], s3a: dict[str, Any], s4: dict[str, Any]) -> None:
    m4 = s4["models"]
    pv7 = s2["models"]["uniform_pure_cv_v7"]
    pv3 = s2["models"]["uniform_pure_cv_v3"]
    hero = m4["uniform_baseline_v7_hero_t5"]
    zoom = m4["uniform_adaptive_zoom_v3"]
    direct = m4["step4_micro_var_direct"]
    maj = m4["step4_3witness_majority"]
    lovo = m4["step4_lovo_frozen_selector"]
    sp_cov = s4["spend_and_coverage"]
    trig = s4["train322_only_diagnostics"]["error_breakdown_lovo_oof"]["by_trigger_slice_train322"]["all_triggered"]
    old_m = s3a["train322_only_error_breakdown"]["mechanism_counts"]
    new_m = s4["train322_only_diagnostics"]["error_breakdown_lovo_oof"]["mechanism_counts"]
    old_sev = s3a["train322_only_error_breakdown"]["err_best_half_l1_counts"]["err_gt_2.0"]
    new_sev = s4["train322_only_diagnostics"]["error_breakdown_lovo_oof"]["err_best_half_l1_counts"]["err_gt_2.0"]

    def _row(label: str, d: dict[str, Any], pv_h: str, pv_z: str) -> str:
        tr = d["train_322"]
        dv = d["dev_val_87"]
        return (
            f"| {label} | {tr['mean_mae']:.4f} +/- {tr['se']:.4f} | {tr['exact_pct']:.1f}% | {tr['le2_pct']:.1f}% "
            f"| {dv['mean_mae']:.4f} +/- {dv['se']:.4f} | [{dv['ci95'][0]:.4f}, {dv['ci95'][1]:.4f}] "
            f"| {dv['exact_pct']:.1f}% | {dv['le2_pct']:.1f}% | {d['generalization_gap']:+.4f} | {pv_h} | {pv_z} |"
        )

    rows = "\n".join(
        [
            _row("Uniform Pure-CV v7 (`$0`)", pv7, "n/a", "n/a"),
            _row("Uniform Pure-CV v3 (`$0`)", pv3, "n/a", "n/a"),
            _row("Uniform Baseline v7 (Hero T5)", hero, "1.00 / 1.00", "0.31 / 0.91"),
            _row("Pure Uniform Adaptive Zoom v3", zoom, "0.70 / 0.10", "1.00 / 1.00"),
            _row(
                "Step 4 Micro-VAR Direct (0 params)",
                direct,
                f"{direct['train_vs_hero_t5']['p_one_sided_improve']:.4f} / **{direct['dev_vs_hero_t5']['p_one_sided_improve']:.4f}**",
                f"**{direct['train_vs_zoom_v3']['p_one_sided_improve']:.4f}** / {direct['dev_vs_zoom_v3']['p_one_sided_improve']:.4f}",
            ),
            _row(
                "**Step 4 3-Witness Majority (0 params)**",
                maj,
                f"{maj['train_vs_hero_t5']['p_one_sided_improve']:.4f} / **{maj['dev_vs_hero_t5']['p_one_sided_improve']:.4f}**",
                f"**{maj['train_vs_zoom_v3']['p_one_sided_improve']:.4f}** / {maj['dev_vs_zoom_v3']['p_one_sided_improve']:.4f}",
            ),
            _row(
                "**Step 4 LOVO Champion (`3witness_median_A_only`, 1 param)**",
                lovo,
                f"**{lovo['train_vs_hero_t5']['p_one_sided_improve']:.4f}** / **{lovo['dev_vs_hero_t5']['p_one_sided_improve']:.4f}**",
                f"**<0.0001** / {lovo['dev_vs_zoom_v3']['p_one_sided_improve']:.4f}",
            ),
        ]
    )

    comb_409 = round((322 * lovo["train_322"]["mean_mae"] + 87 * lovo["dev_val_87"]["mean_mae"]) / 409.0, 4)

    md = f"""# RollMetrics Uniform-v2 Step 4 Verification Report

Targeted `8 fps` (`0.5x` slow-motion) high-resolution blind Micro-VAR verifier across triggered matches (`146/154` cached including `32/32` cold `Dev-Val-87` and `96/96` Trigger-A `Train-322` disagreements, `${sp_cov['pricing_table_cost_usd']:.2f}` Gemini API spend, `Heldout-103` `100%` locked and untouched, zero `Dev-Val-87` per-match peeking, zero legacy `Cal 216` caches).

![Uniform-v2 Step 4 Results]({CHART_JPG})

## 1. Match Scoring Summary (`Train-322` 39-Fold LOVO vs Cold Untouched `Dev-Val-87`)

| Uniform Model | Train-322 MAE +/- SE | Tr Exact | Tr <=2 | Cold Dev-Val-87 MAE +/- SE | Cold Dev-Val 95% CI | Dv Exact | Dv <=2 | Gen Gap | p vs Hero (Tr/Dv) | p vs Zoom (Tr/Dv) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{rows}

## 2. Key Scientific Breakthroughs

- **Clears `p < 0.05` on BOTH Splits Simultaneously:** `Step 4 LOVO Champion` (`3witness_median_A_only`, chosen identically in `38/39` stream folds) cuts MAE vs `Hero T5` on both `Train-322` LOVO (`0.5792 -> 0.5062`, `-0.0730`, `p = 0.0211`) and Cold Untouched `Dev-Val-87` (`0.5977 -> 0.4540`, `-0.1437`, `p = 0.0250`), with a `-0.0522` generalization gap and sub-`0.50` combined `409`-match uniform MAE (`{comb_409:.4f}`).
- **Lowest Cold Unseen-Stream Error (Zero Fitted Parameters):** `Step 4 3-Witness Majority` reaches **`0.4195 +/- 0.0817`** MAE on Cold `Dev-Val-87` (`-0.1782` vs `Hero T5`, `p = 0.0276`; `95.4%` within `2` points; `71.3%` exact) while beating `Zoom v3` on `Train-322` (`p = 0.0297`, `71.1%` exact).
- **Blind Framing Cured Self-Anchoring Bias:** Visual inspection on `Train-322` caught `gemini-4-neon` rubber-stamping flat open-palm diagonal IBJJF advantages when first-pass point guesses appeared on clip banners. Switching to neutral `AUDIT_WINDOW` / `LOCAL_ALARM` banners and explicit flat-palm vs separated-finger instructions cut `Train-322` overcounts by `-30%` (`{old_m['false_positive_overcount']} -> {new_m['false_positive_overcount']}`), severe misses (`> 2 pts`) by `-33%` (`{old_sev} -> {new_sev}`), and Triggered-slice MAE from `{trig['zoom_v3']['mean_mae']:.3f}` down to `{trig['step4']['mean_mae']:.3f}` (`35W / 11L`, `p < 0.0001`).
- **`Heldout-103` Unlock Threshold Cleared:** Both Step 4 variants beat the `0.5477` Cold `Dev-Val-87` unlock target (`0.4540` and `0.4195`, `> 0.09` pts below target). `Heldout-103` remains locked pending REDACTED_PRIVATE's explicit go-ahead for a single frozen uniform verification run.
"""
    REPORT_MD.write_text(md, encoding="utf-8")

    # Update state_uniform_v2.json (keep heldout_locked=True until explicit user approval!)
    state_p = UNIFORM_DIR / "state_uniform_v2.json"
    st = _load(state_p)
    st.update(
        {
            "updated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "step4_completed": True,
            "step4_api_spend_usd": round(float(sp_cov["pricing_table_cost_usd"]), 4),
            "champion_id": "step4_lovo_frozen_3witness_median_A_only",
            "champion_train322_mae": lovo["train_322"]["mean_mae"],
            "champion_train322_se": lovo["train_322"]["se"],
            "champion_train322_exact_pct": lovo["train_322"]["exact_pct"],
            "champion_devval87_mae": lovo["dev_val_87"]["mean_mae"],
            "champion_devval87_se": lovo["dev_val_87"]["se"],
            "champion_devval87_exact_pct": lovo["dev_val_87"]["exact_pct"],
            "champion_devval87_le2_pct": lovo["dev_val_87"]["le2_pct"],
            "champion_p_vs_hero_train322": lovo["train_vs_hero_t5"]["p_one_sided_improve"],
            "champion_p_vs_hero_devval87": lovo["dev_vs_hero_t5"]["p_one_sided_improve"],
            "step4_3witness_majority_devval87_mae": maj["dev_val_87"]["mean_mae"],
            "step4_3witness_majority_devval87_p_vs_hero": maj["dev_vs_hero_t5"]["p_one_sided_improve"],
            "step4_results_json": str(UNIFORM_DIR / "step4_micro_var/step4_results.json"),
            "heldout_unlock_ready": True,
            "heldout_locked": True,
        }
    )
    state_p.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")

    email_body = """RollMetrics Step 4 Complete: Statistically Significant Win on Both Training and Unseen Matches (Heldout-103 Still Locked)

What we built ($15.72 Gemini API spend, 100% uniform production pipeline, zero legacy shortcuts):
- Whenever our two full-match models disagree (or our local detectors flag a missed raise or suspicious extra point), Step 4 automatically cuts just the key 20 seconds of action into a crisp 8 fps (0.5x slow-motion) zoomed referee review reel with blind labels (so the referee model never rubber-stamps earlier guesses).

Plain-English Results:
1. First method to pass p < 0.05 on BOTH training (322 matches) AND completely unseen tournaments (87 matches):
   - Training (322 matches): 0.506 +/- 0.058 pts MAE (71.1% exact, 94.4% within 2 pts), beating Baseline v7 (0.579, p = 0.021) and Adaptive Zoom v3 (0.601, p < 0.0001).
   - Unseen practice matches (87 matches): 0.454 +/- 0.089 pts MAE (95.4% within 2 pts), beating Baseline v7 (0.598, p = 0.025).
2. Our zero-parameter 3-way majority vote scored even lower on the 87 unseen matches:
   - 0.420 +/- 0.082 pts MAE (71.3% exact, 95.4% within 2 pts, p = 0.028 vs Baseline v7).
3. On disputed training matches, Step 4 cut error by a full 0.25 points (0.984 -> 0.734), reduced false-positive overcounts by 30%, and cut severe (>2 pt) misses by 33%.

Next Decision:
- Both Step 4 variants beat our unseen-match target (0.548) by more than 0.09 points.
- Reply if you want to run ONE clean frozen verification on the 103 locked Heldout matches (~$10) to confirm real-world generalization, or push one more training-only improvement first.

Full visual chart is attached.
"""
    EMAIL_MD.write_text(email_body, encoding="utf-8")


def send_email() -> None:
    pw = subprocess.check_output(
        ["security", "find-generic-password", "-a", "owner@example.com", "-s", "agy-gmail-smtp", "-w"],
        text=True,
    ).strip()
    msg = EmailMessage()
    msg["From"] = "REDACTED_PRIVATE REDACTED_PRIVATE (Antigravity) <owner@example.com>"
    msg["To"] = "owner@example.com"
    msg["Subject"] = "RollMetrics Step 4 WIN: 0.420-0.454 MAE on Unseen Matches (p < 0.03 on Both Splits)"
    msg.set_content(EMAIL_MD.read_text(encoding="utf-8"))
    msg.add_attachment(CHART_JPG.read_bytes(), maintype="image", subtype="jpeg", filename=CHART_JPG.name)

    ctx = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ctx, timeout=20) as server:
        server.login("owner@example.com", pw)
        server.send_message(msg)
    print("Sent Step 4 summary email + chart to owner@example.com")


def main() -> int:
    s2 = _load(UNIFORM_DIR / "step2_seq_and_hybrid_results.json")
    s3a = _load(UNIFORM_DIR / "step3_adaptive_zoom_v3/step3a_results.json")
    s4 = _load(UNIFORM_DIR / "step4_micro_var/step4_results.json")
    render_chart(s2, s3a, s4)
    write_report_and_state(s2, s3a, s4)
    print(f"Rendered {CHART_JPG}")
    print(f"Wrote {REPORT_MD}")
    if "--send-email" in sys.argv:
        send_email()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
