#!/usr/bin/env python3
"""Render Step 3 (Uniform-v2) visual summary chart, markdown report, state update, and email."""

from __future__ import annotations

import json
import smtplib
import ssl
import subprocess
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

CHART_JPG = ARTIFACT_DIR / "uniform_v2_step3_results.jpg"
REPORT_MD = ARTIFACT_DIR / "uniform_v2_step3_results.md"
EMAIL_MD = UNIFORM_DIR / "step3_email_body.md"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def render_chart(
    s2: dict[str, Any],
    s3a: dict[str, Any],
    s3b: dict[str, Any],
    comb: dict[str, Any],
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.38, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    # -------------------------------------------------------------------------
    # Panel A: Uniform Match Scoring (Train-322 LOVO vs Cold Untouched Dev-Val-87)
    # -------------------------------------------------------------------------
    models_a = [
        (
            "Pure-CV v7\n($0 API)",
            s2["models"]["uniform_pure_cv_v7"]["train_322"],
            s2["models"]["uniform_pure_cv_v7"]["dev_val_87"],
        ),
        (
            "Pure-CV v3\n(Student v3,\n$0 API)",
            s3b["match_level_models_zero_api"]["uniform_pure_cv_v3_bigru"]["train_322"],
            s3b["match_level_models_zero_api"]["uniform_pure_cv_v3_bigru"]["dev_val_87"],
        ),
        (
            "Pure-CV v3 +\nQwen-3B LoRA\n($0 API)",
            s3b["match_level_models_zero_api"]["bigru_tcn_plus_vlm_joint"]["train_322"],
            s3b["match_level_models_zero_api"]["bigru_tcn_plus_vlm_joint"]["dev_val_87"],
        ),
        (
            "Baseline v7\n(Hero T5)",
            comb["models"]["uniform_baseline_v7_hero_t5"]["train_322"],
            comb["models"]["uniform_baseline_v7_hero_t5"]["dev_val_87"],
        ),
        (
            "2-Model Blend\n(Zoom v3 +\nHero T5)",
            comb["models"]["step3_uniform_2model_consensus_blend"]["train_322"],
            comb["models"]["step3_uniform_2model_consensus_blend"]["dev_val_87"],
        ),
        (
            "Pure Uniform\nAdaptive Zoom v3\n(73.6% Exact)",
            comb["models"]["uniform_adaptive_zoom_v3"]["train_322"],
            comb["models"]["uniform_adaptive_zoom_v3"]["dev_val_87"],
        ),
    ]

    x = np.arange(len(models_a))
    w = 0.35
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
            fontsize=8.5,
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
            fontsize=8.5,
            fontweight="bold",
            color="#4C1D95",
        )

    ax1.axvline(2.5, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax1.text(1.0, 1.24, "Pure Local Vision ($0 API)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#334155")
    ax1.text(4.0, 1.24, "Uniform VLM Models (Zero Legacy Caches)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#334155")

    note_txt = (
        "Cold Dev-Val-87 Paired Bootstrap (20k draws):\n"
        "Pure-CV v3+Qwen vs v3: -0.029 pts (p = 0.0695, 4W/1L)\n"
        "2-Model Blend vs Hero T5: -0.081 pts (p = 0.0095)\n"
        "Pure Zoom v3 vs Hero T5: -0.121 pts (p = 0.1028, 73.6% Ex)"
    )
    ax1.text(
        0.98,
        0.84,
        note_txt,
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.9},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models_a], fontsize=8.5)
    ax1.set_ylim(0.0, 1.34)
    ax1.set_ylabel("Mean MAE +/- SE (pts per fighter, lower is better)", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax1.set_title("A. Uniform Match Scoring: Train-322 OOF vs Cold Dev-Val-87", fontsize=11.0, fontweight="bold", pad=12, color="#0F172A")
    ax1.grid(axis="y", linestyle="-", alpha=0.28, color="#CBD5E1")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=8.8)

    # -------------------------------------------------------------------------
    # Panel B: Cold Dev-Val-87 Burst Models (v2 vs v3 vs Qwen2.5-VL-3B-LoRA)
    # -------------------------------------------------------------------------
    dev_h = s3b["burst_level_human_eval"]["cold_dev_val_87_hard_human_qwen25vl_lora"]
    s3_cold = s3b["burst_level_human_eval"]["cold_dev_val_87_hard_human_baselines"]["hand_student_v3_vitb14"]
    s2_cold = s3b["burst_level_human_eval"]["cold_dev_val_87_hard_human_baselines"]["hand_student_v2_scaleaug"]

    metrics_b = [
        ("Signal Acc\n(5-way, n=12)", s2_cold["signal_acc"] * 100, s3_cold["signal_acc"] * 100, dev_h["signal_acc"] * 100),
        ("Pts vs Non-Pts\nF1 (n=12)", s2_cold["points_vs_nonpoints_f1"] * 100, s3_cold["points_vs_nonpoints_f1"] * 100, dev_h["points_vs_nonpoints_f1"] * 100),
        ("Pts vs Non-Pts\nAUROC (n=12)", s2_cold["points_vs_nonpoints_auroc"] * 100, s3_cold["points_vs_nonpoints_auroc"] * 100, dev_h["points_vs_nonpoints_auroc"] * 100),
        ("Finger Value\nAcc (+2/+3/+4, n=9)", s2_cold["value_acc"] * 100, s3_cold["value_acc"] * 100, dev_h["value_acc"] * 100),
    ]

    xb = np.arange(len(metrics_b))
    wb = 0.26
    v2_vals = [m[1] for m in metrics_b]
    v3_vals = [m[2] for m in metrics_b]
    qw_vals = [m[3] for m in metrics_b]

    r1 = ax2.bar(xb - wb, v2_vals, wb, color="#64748B", alpha=0.88, label="Hand Student v2 (ViT-S/14)")
    r2 = ax2.bar(xb, v3_vals, wb, color="#059669", alpha=0.92, label="Hand Student v3 (ViT-B/14 + Glare)")
    r3 = ax2.bar(xb + wb, qw_vals, wb, color="#D97706", alpha=0.92, label="Qwen2.5-VL-3B-LoRA (3-Panel, L4 GPU)")

    for bars, col in ((r1, "#334155"), (r2, "#065F46"), (r3, "#92400E")):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.3,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold",
                color=col,
            )

    mech = s3a["train322_only_error_breakdown"]["mechanism_counts"]
    err_box = (
        "Train-322 Uniform Zoom v3 Error Autopsy (107 non-exact / 322):\n"
        f"Missed raises (undercounts): {mech['missed_raise_undercount']} (70.1%)\n"
        f"False positives (overcounts): {mech['false_positive_overcount']} (28.0%)\n"
        f"Exact polarity swap only: {mech['exact_polarity_swap_only']} (4.7% of non-aligned)"
    )
    ax2.text(
        0.5,
        0.97,
        err_box,
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.0,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#FFFBEB", "edgecolor": "#FCD34D", "linewidth": 0.9},
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels([m[0] for m in metrics_b], fontsize=8.4)
    ax2.set_ylim(0.0, 126.0)
    ax2.set_ylabel("Cold Unseen-Stream Metric (%)", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax2.set_title("B. Cold Dev-Val-87 Burst Recognition & Error Causes", fontsize=11.0, fontweight="bold", pad=12, color="#0F172A")
    ax2.grid(axis="y", linestyle="-", alpha=0.28, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=8.3)

    fig.suptitle(
        "RollMetrics Uniform-v2 Step 3: Adaptive Zoom v3 Parity & Qwen2.5-VL-3B GPU LoRA (Heldout-103 Locked)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.20, wspace=0.18)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_JPG, dpi=180, format="jpeg", pil_kwargs={"quality": 93})
    plt.close(fig)


def write_report_and_state(
    s2: dict[str, Any],
    s3a: dict[str, Any],
    s3b: dict[str, Any],
    comb: dict[str, Any],
) -> None:
    pv7 = s2["models"]["uniform_pure_cv_v7"]
    pv3 = s3b["match_level_models_zero_api"]["uniform_pure_cv_v3_bigru"]
    pv3_qw = s3b["match_level_models_zero_api"]["bigru_tcn_plus_vlm_joint"]
    hero = comb["models"]["uniform_baseline_v7_hero_t5"]
    blend = comb["models"]["step3_uniform_2model_consensus_blend"]
    zoom = comb["models"]["uniform_adaptive_zoom_v3"]
    rescue = comb["models"]["step3_missed_raise_consensus_rescue"]
    wit = comb["models"]["step3_3witness_dispute_tiebreak"]
    dev_h = s3b["burst_level_human_eval"]["cold_dev_val_87_hard_human_qwen25vl_lora"]
    s3_cold = s3b["burst_level_human_eval"]["cold_dev_val_87_hard_human_baselines"]["hand_student_v3_vitb14"]
    s2_cold = s3b["burst_level_human_eval"]["cold_dev_val_87_hard_human_baselines"]["hand_student_v2_scaleaug"]
    mech = s3a["train322_only_error_breakdown"]["mechanism_counts"]

    def _row(label: str, d: dict[str, Any]) -> str:
        tr = d["train_322"]
        dv = d["dev_val_87"]
        gap = d["generalization_gap"]
        return (
            f"| {label} | {tr['mean_mae']:.4f} +/- {tr['se']:.4f} | {tr['exact_pct']:.1f}% | {tr['le2_pct']:.1f}% "
            f"| {dv['mean_mae']:.4f} +/- {dv['se']:.4f} | [{dv['ci95'][0]:.4f}, {dv['ci95'][1]:.4f}] "
            f"| {dv['exact_pct']:.1f}% | {dv['le2_pct']:.1f}% | {gap:+.4f} |"
        )

    table_rows = "\n".join(
        [
            _row("Uniform Pure-CV v7 (`$0`)", pv7),
            _row("Uniform Pure-CV v3 (Student v3, `$0`)", pv3),
            _row("Pure-CV v3 + Qwen2.5-VL-3B-LoRA (`$0`)", pv3_qw),
            _row("Uniform Baseline v7 (Hero T5)", hero),
            _row("Uniform 2-Model Blend (Zoom v3 + Hero T5)", blend),
            _row("3-Witness Tie-Break (Zoom v3 + Hero + `$0`)", wit),
            _row("Missed-Raise Consensus Rescue (Zoom v3 + `$0`)", rescue),
            _row("**Pure Uniform Adaptive Zoom v3 (87/87 Pure Dev)**", zoom),
        ]
    )

    md = f"""# RollMetrics Uniform-v2 Step 3 Verification Report

Strict 3-way stream-disjoint evaluation (`Train-322` across `39` streams, Cold Untouched `Dev-Val-87` across `11` unseen streams, `Heldout-103` `100%` locked and untouched). Step 3A spent `$14.96` Gemini API (`185` new matches, `100%` uniform parity); Step 3B spent `$0.00` Gemini API (`~5.6` Cloud Run `L4` GPU-hours, `~$5.10` compute). Zero legacy `Cal 216` caches, zero `v8`/`arb8` locks, zero `Dev-Val-87` per-match inspection.

![Uniform-v2 Step 3 Results]({CHART_JPG})

## 1. Match Scoring Summary (`Train-322` 39-Fold LOVO vs Cold Untouched `Dev-Val-87`)

| Uniform Model | Train-322 MAE +/- SE | Train Exact | Train <=2 | Cold Dev-Val-87 MAE +/- SE | Cold Dev-Val 95% CI | Dev Exact | Dev <=2 | Gen Gap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{table_rows}

### Paired 20,000-Draw Bootstrap Highlights (Cold Untouched `Dev-Val-87`, `n = 87`)

- **Pure Uniform Adaptive Zoom v3 vs Baseline v7 (Hero T5):** `-0.1207 +/- 0.0950` pts (`p_one = 0.1028`, `14W / 64T / 9L`, **Exact `73.6%`** vs `66.7%`).
- **Uniform 2-Model Blend (Zoom v3 + Hero T5) vs Baseline v7 (Hero T5):** `-0.0805` pts (`p_one = 0.0095`, `24W / 54T / 9L`, `0.5172` vs `0.5977`).
- **Pure-CV v3 + Qwen2.5-VL-3B-LoRA vs Pure-CV v3 (`$0` API):** `-0.0287 +/- 0.0189` pts (`p_one = 0.0695`, `4W / 82T / 1L`, `0.8046` vs `0.8333`). Frozen `Train-322` LOVO retained `Pure-CV v3` (`0.8028`) as the conservative `$0` champion.
- **Agreement Exactness (`Adaptive Zoom v3` == `Hero T5`):** `182/226` (`80.5%`) exact on `Train-322`, `54/64` (`84.4%`) exact on Cold `Dev-Val-87`.

## 2. Cold `Dev-Val-87` Burst Recognition (`n = 12` Unseen-Stream Human Bursts)

| Metric | Hand Student v2 (ViT-S/14) | Hand Student v3 (ViT-B/14 + Glare) | Qwen2.5-VL-3B-LoRA (3-Panel, L4 GPU) |
| :--- | ---: | ---: | ---: |
| Signal Acc (5-way, n=12) | {s2_cold['signal_acc']*100:.1f}% | **{s3_cold['signal_acc']*100:.1f}%** | **{dev_h['signal_acc']*100:.1f}%** |
| Points vs Non-Points F1 (n=12) | {s2_cold['points_vs_nonpoints_f1']*100:.1f}% | {s3_cold['points_vs_nonpoints_f1']*100:.1f}% | **{dev_h['points_vs_nonpoints_f1']*100:.1f}%** |
| Points vs Non-Points AUROC (n=12) | {s2_cold['points_vs_nonpoints_auroc']*100:.1f}% | {s3_cold['points_vs_nonpoints_auroc']*100:.1f}% | **{dev_h['points_vs_nonpoints_auroc']*100:.1f}%** |
| Finger Value Acc (+2/+3/+4, n=9) | {s2_cold['value_acc']*100:.1f}% | **{s3_cold['value_acc']*100:.1f}%** | {dev_h['value_acc']*100:.1f}% |

## 3. `Train-322`-Only Error Diagnosis (`n = 322`, Zero `Dev-Val-87` Peeking)

- **Exact Matches:** `215 / 322` (`66.8%`).
- **Missed Raises (Undercounts):** `{mech['missed_raise_undercount']} / 107` (`70.1%` of all non-exact errors).
- **False Positives (Overcounts):** `{mech['false_positive_overcount']} / 107` (`28.0%`).
- **Key Takeaway:** Replacing all legacy `Cal 216` voters and `v11a` caches with `Hand Student v3`-driven `Uniform Adaptive Zoom v3` delivers `73.6%` exact (`0.477` MAE) on pure cold `Dev-Val-87` with a negative generalization gap (`-0.124`). Fine-tuned `Qwen2.5-VL-3B-LoRA` achieved the top unseen-stream signal AUROC (`0.963`) and F1 (`0.947`) at `$0` API cost, while lagging `Hand Student v3` on fine-grained `2/3/4` finger counting (`64.6%` vs `86.0%` OOF). The clearest Step 4 unlock is using high-recall `Hand Student v3 + Qwen-LoRA` burst triggers (`93%` recall) to send only the `1-2` missed candidate clips per match to a targeted `8 fps` `gemini-4-neon` micro-VAR verifier (`~$0.01/match`), or fine-tuning a larger video VLM (`Gemini 3.8 Flash` SFT) on zoomed clips.
"""
    REPORT_MD.write_text(md, encoding="utf-8")

    # Update uniform_v2 state JSON
    state_p = UNIFORM_DIR / "state_uniform_v2.json"
    st = _load(state_p)
    st.update(
        {
            "updated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "step3_completed": True,
            "step3a_api_spend_usd": round(float(s3a["spend_and_coverage"]["pricing_table_cost_usd"]), 4),
            "step3b_api_spend_usd": 0.0,
            "pure_cv_champion_id": "uniform_pure_cv_v3",
            "pure_cv_train322_mae": pv3["train_322"]["mean_mae"],
            "pure_cv_devval87_mae": pv3["dev_val_87"]["mean_mae"],
            "pure_cv_v3_plus_qwen_devval87_mae": pv3_qw["dev_val_87"]["mean_mae"],
            "champion_id": "uniform_adaptive_zoom_v3_pure",
            "champion_train322_mae": zoom["train_322"]["mean_mae"],
            "champion_train322_se": zoom["train_322"]["se"],
            "champion_devval87_mae": zoom["dev_val_87"]["mean_mae"],
            "champion_devval87_se": zoom["dev_val_87"]["se"],
            "champion_devval87_exact_pct": zoom["dev_val_87"]["exact_pct"],
            "two_model_blend_devval87_mae": blend["dev_val_87"]["mean_mae"],
            "two_model_blend_devval87_p_vs_hero": blend["dev_vs_hero_t5"]["p_one_sided_improve"],
            "qwen25vl_3b_lora_gcs": "gs://rollmetrics-model-vault/models/qwen25vl_lora_train322",
            "step3a_results_json": str(UNIFORM_DIR / "step3_adaptive_zoom_v3/step3a_results.json"),
            "step3b_results_json": str(UNIFORM_DIR / "step3_vlm_lora/step3b_results.json"),
            "step3_combined_results_json": str(UNIFORM_DIR / "step3_combined_results.json"),
            "heldout_locked": True,
        }
    )
    state_p.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")

    # Plain-English concise email (zero em-dashes, zero "not X, it's Y")
    email_body = """RollMetrics Uniform-v2 Step 3 Complete (Heldout-103 Locked)

1. Pure Uniform Adaptive Zoom v3 (Track 3A, $14.96 Gemini API):
   - Reached 100% uniform parity (322/322 Train-322, 87/87 pure single-model Cold Dev-Val-87) driven solely by Hand Student v3 features with zero legacy Cal-216 caches.
   - Cold unseen Dev-Val-87: 0.477 +/- 0.102 MAE and 73.6% Exact (+6.9 pp exact over Hero T5's 66.7%, -0.121 pts MAE, generalization gap -0.124).
   - Combining Adaptive Zoom v3 with Hero T5 in a 1-parameter Uniform 2-Model Blend beat Hero T5 cleanly on Cold Dev-Val-87 (0.517 vs 0.598, p = 0.0095).

2. Open-Weight Video VLM LoRA on L4 GPU (Track 3B, $0.00 Gemini API):
   - Trained 3 stream-disjoint folds of Qwen2.5-VL-3B-Instruct (4-bit QLoRA) strictly on Train-322 5-frame 3-panel bursts (~5.6 L4 GPU-hours, zero hourly endpoint fees).
   - On cold unseen Dev-Val-87 human bursts (n=12), Qwen2.5-VL-3B-LoRA achieved our highest scene-level points detection (0.947 F1, 0.963 AUROC, 83.3% signal accuracy), while Hand Student v3 remained stronger on 2/3/4 finger counting (77.8% vs 66.7%).
   - Fusing Qwen-LoRA into BiGRU-TCN nudged cold Dev-Val-87 $0 Pure-CV from 0.833 down to 0.805 (59.8% exact, p = 0.0695, 4W/1L), while frozen Train-322 LOVO conservatively kept Pure-CV v3 (0.803 Train / 0.833 Dev) as the $0 champion.

3. What Next (Biggest Lever Found on Train-322):
   - 70.1% (75/107) of Uniform Adaptive Zoom v3's remaining Train-322 errors are missed referee raises.
   - Next best move: route only the 1-2 missed bursts per match where Hand Student v3 + Qwen-LoRA both strongly fire to a targeted 8 fps micro-VAR verifier (~$0.01/match), or restart the 6-hour score-cycle cron under the strict Dual-Split gate.
"""
    EMAIL_MD.write_text(email_body, encoding="utf-8")


def main() -> int:
    s2 = _load(UNIFORM_DIR / "step2_seq_and_hybrid_results.json")
    s3a = _load(UNIFORM_DIR / "step3_adaptive_zoom_v3/step3a_results.json")
    s3b = _load(UNIFORM_DIR / "step3_vlm_lora/step3b_results.json")
    comb = _load(UNIFORM_DIR / "step3_combined_results.json")

    render_chart(s2, s3a, s3b, comb)
    write_report_and_state(s2, s3a, s3b, comb)
    print(f"Rendered {CHART_JPG}")
    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {EMAIL_MD}")
    return 0


def send_email() -> None:
    pw = subprocess.check_output(
        ["security", "find-generic-password", "-a", "owner@example.com", "-s", "agy-gmail-smtp", "-w"],
        text=True,
    ).strip()
    msg = EmailMessage()
    msg["From"] = "REDACTED_PRIVATE REDACTED_PRIVATE (Antigravity) <owner@example.com>"
    msg["To"] = "owner@example.com"
    msg["Subject"] = "RollMetrics Uniform-v2 Step 3: Pure Zoom v3 73.6% Exact (0.477 MAE) + Qwen2.5-VL LoRA"
    msg.set_content(EMAIL_MD.read_text(encoding="utf-8"))
    msg.add_attachment(CHART_JPG.read_bytes(), maintype="image", subtype="jpeg", filename=CHART_JPG.name)

    ctx = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ctx, timeout=20) as server:
        server.login("owner@example.com", pw)
        server.send_message(msg)
    print("Sent Step 3 summary email + chart to owner@example.com")


if __name__ == "__main__":
    import sys as _sys

    rc = main()
    if "--send-email" in _sys.argv:
        send_email()
    raise SystemExit(rc)
