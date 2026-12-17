#!/usr/bin/env python3
"""Render Step 5 (Fast-CV v4: 10x Speed + Accuracy ML/CV Overhaul) chart, report, state update, and email."""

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

CHART_JPG = ARTIFACT_DIR / "uniform_v2_step5_fast_cv_v4.jpg"
REPORT_MD = ARTIFACT_DIR / "uniform_v2_step5_fast_cv_v4.md"
EMAIL_MD = UNIFORM_DIR / "step5_email_body.md"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def render_chart(s5: dict[str, Any], s4: dict[str, Any]) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 6.7), gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.patch.set_facecolor("#FFFFFF")

    # -------------------------------------------------------------------------
    # Panel A: 10x-15x Real L4 GPU Wall-Clock Speedup (n = 409 matches)
    # -------------------------------------------------------------------------
    spd = s5["phase_5b_gpu_speed_benchmark"]
    io = s5["phase_5d_io_micro_benchmark"]

    labels_a = [
        "Old fx2 CV\n(SAM2 + FP32\n+ MediaPipe)",
        "Fast-CV v4\nExtract Only\n(15.1x faster)",
        "Fast-CV v4\nFull E2E +\nDual Student v4\n(10.0x faster)",
        "Old Step 3A\nVideo I/O\n(Triple Encode)",
        "New HTTP Range\n8 fps Seek\n(14.6x faster)",
    ]
    means_a = [
        spd["baseline_fx2_mean_sec_per_match"],
        spd["fast_cv_v4_extract_mean_sec"],
        spd["fast_cv_v4_e2e_mean_sec"],
        io["reference_step3a_triple_transcode_mean_sec"],
        io["measured_http_range_3clip_seek_mean_sec"],
    ]
    cols_a = ["#94A3B8", "#059669", "#2563EB", "#CBD5E1", "#0891B2"]
    xa = np.arange(len(labels_a))
    bars_a = ax1.bar(xa, means_a, width=0.58, color=cols_a, alpha=0.92, edgecolor="#334155", linewidth=0.6)

    for bar, val, col in zip(bars_a, means_a, ["#334155", "#065F46", "#1E3A8A", "#475569", "#155E75"], strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 6.5,
            f"{val:.1f}s",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=col,
        )

    ax1.axvline(2.5, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax1.text(1.0, 326, "L4 GPU CV Pipeline (n=409)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#334155")
    ax1.text(3.5, 326, "Video Clip I/O", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#334155")

    trk = s5["phase_5b_tracking_quality_audit"]["dev_val_87_aggregate_only"]
    box_a = (
        "Measured L4 GPU Speed & Lock-On (409 matches):\n"
        f"p90 latency: {spd['baseline_fx2_p90_sec_per_match']:.0f}s -> {spd['fast_cv_v4_e2e_p90_sec']:.1f}s (11.1x faster)\n"
        f"Zero SAM2 (0), zero MediaPipe (0), zero cap.set seeks (0)\n"
        f"Dev-Val hijack cut: {trk['fx2_mean_hijack_pct']:.1f}% -> {trk['fx4_mean_hijack_pct']:.1f}% (-22.2%)\n"
        f"Dev-Val ref visibility: {trk['fx2_mean_ref_vis_pct']:.1f}% -> {trk['fx4_mean_ref_vis_pct']:.1f}% (+4.4 pp)"
    )
    ax1.text(
        0.97,
        0.84,
        box_a,
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=7.9,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#FFFFFF", "edgecolor": "#CBD5E1", "linewidth": 0.9},
        zorder=6,
    )

    ax1.set_xticks(xa)
    ax1.set_xticklabels(labels_a, fontsize=8.1)
    ax1.set_ylim(0.0, 348.0)
    ax1.set_ylabel("Mean Wall-Clock Time per Match (seconds, lower is better)", fontsize=9.3, fontweight="bold", color="#0F172A")
    ax1.set_title("A. 10x to 15x Measured Speedup (Cloud Run L4 GPU & I/O)", fontsize=11.0, fontweight="bold", pad=12, color="#0F172A")
    ax1.grid(axis="y", linestyle="-", alpha=0.28, color="#CBD5E1")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # -------------------------------------------------------------------------
    # Panel B: $0 Free Local Vision Accuracy Jump (Train-322 vs Cold Dev-Val-87)
    # -------------------------------------------------------------------------
    mc = s5["phase_5c_match_level_pure_cv_v4"]["models"]
    bt = s5["phase_5c_match_level_pure_cv_v4"]["paired_bootstrap_20k"]
    hero_dv = s4["models"]["uniform_baseline_v7_hero_t5"]["dev_val_87"]["mean_mae"]

    models_b = [
        ("Pure-CV v7\n(Old fx2,\n$0 API)", mc["uniform_pure_cv_v7"]["train_322"], mc["uniform_pure_cv_v7"]["dev_val_87"]),
        ("Pure-CV v3\n(Student v3,\n$0 API)", mc["uniform_pure_cv_v3"]["train_322"], mc["uniform_pure_cv_v3"]["dev_val_87"]),
        ("Fast-CV v4*\n(2-Class YOLO +\n336px Student v4,\n$0 API)", mc["fast_cv_v4_pure_cv"]["train_322"], mc["fast_cv_v4_pure_cv"]["dev_val_87"]),
    ]

    xb = np.arange(len(models_b))
    wb = 0.34
    tr_m = [m[1]["mean_mae"] for m in models_b]
    tr_se = [m[1]["se"] for m in models_b]
    dv_m = [m[2]["mean_mae"] for m in models_b]
    dv_se = [m[2]["se"] for m in models_b]

    b1 = ax2.bar(
        xb - wb / 2,
        tr_m,
        wb,
        yerr=tr_se,
        capsize=4,
        color="#2563EB",
        alpha=0.92,
        edgecolor="#1D4ED8",
        error_kw={"ecolor": "#1E3A8A", "elinewidth": 1.2},
        label="Train-322 (39-Fold Stream-Disjoint OOF)",
    )
    b2 = ax2.bar(
        xb + wb / 2,
        dv_m,
        wb,
        yerr=dv_se,
        capsize=4,
        color="#7C3AED",
        alpha=0.92,
        edgecolor="#5B21B6",
        error_kw={"ecolor": "#4C1D95", "elinewidth": 1.2},
        label="Cold Untouched Dev-Val-87 (11 Unseen Streams)",
    )

    for bar, mean, se in zip(b1, tr_m, tr_se, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            mean + se + 0.024,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1E3A8A",
        )
    for bar, mean, se in zip(b2, dv_m, dv_se, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            mean + se + 0.024,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#4C1D95",
        )

    ax2.axhline(hero_dv, color="#059669", linestyle="--", linewidth=1.3, label=f"Paid Gemini Baseline v7 Hero T5 Dev-Val ({hero_dv:.3f})")

    p_dv_v7 = bt["fast_cv_v4_vs_pure_cv_v7_dev_val87"]["p_one_sided_improve"]
    p_dv_v3 = bt["fast_cv_v4_vs_pure_cv_v3_dev_val87"]["p_one_sided_improve"]
    p_tr_v7 = bt["fast_cv_v4_vs_pure_cv_v7_train322"]["p_one_sided_improve"]
    box_b = (
        "*Fast-CV v4 ($0 API) Paired Bootstrap (20k draws):\n"
        f"Cold Dev-Val vs v7: -0.259 pts (p = {p_dv_v7:.4f}, 23W/10L)\n"
        f"Cold Dev-Val vs v3: -0.184 pts (p = {p_dv_v3:.4f}, 20W/14L)\n"
        f"Train-322 vs v7: -0.143 pts (p = {p_tr_v7:.4f}, 81W/50L)\n"
        "Cold Dev-Val bursts: 1.000 pts AUROC, 1.000 armband AUROC"
    )
    ax2.text(
        0.98,
        0.96,
        box_b,
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#ECFDF5", "edgecolor": "#34D399", "linewidth": 1.0},
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels([m[0] for m in models_b], fontsize=8.7)
    ax2.set_ylim(0.0, 1.44)
    ax2.set_ylabel("Mean MAE +/- SE (pts per fighter, lower is better)", fontsize=9.3, fontweight="bold", color="#0F172A")
    ax2.set_title("B. Free Local Vision ($0 API) Accuracy Breakthrough", fontsize=11.0, fontweight="bold", pad=12, color="#0F172A")
    ax2.grid(axis="y", linestyle="-", alpha=0.28, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False, fontsize=8.3)

    fig.suptitle(
        "RollMetrics Uniform-v2 Step 5 (Fast-CV v4): 10.0x Faster End-to-End & -0.259 MAE Jump at $0 API (Heldout-103 Locked)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.22, wspace=0.18)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_JPG, dpi=180, format="jpeg", pil_kwargs={"quality": 94})
    plt.close(fig)


def write_report_and_state(s5: dict[str, Any]) -> None:
    spd = s5["phase_5b_gpu_speed_benchmark"]
    trk = s5["phase_5b_tracking_quality_audit"]["dev_val_87_aggregate_only"]
    io = s5["phase_5d_io_micro_benchmark"]
    mc = s5["phase_5c_match_level_pure_cv_v4"]["models"]
    bt = s5["phase_5c_match_level_pure_cv_v4"]["paired_bootstrap_20k"]
    v7 = mc["uniform_pure_cv_v7"]
    v3 = mc["uniform_pure_cv_v3"]
    v4 = mc["fast_cv_v4_pure_cv"]
    v4_tcn = mc["fast_cv_v4_tcn_only"]

    def _row(label: str, d: dict[str, Any], pv7: str, pv3: str) -> str:
        tr = d["train_322"]
        dv = d["dev_val_87"]
        return (
            f"| {label} | {tr['mean_mae']:.4f} +/- {tr['se']:.4f} | {tr['exact_pct']:.1f}% | {tr['le2_pct']:.1f}% "
            f"| {dv['mean_mae']:.4f} +/- {dv['se']:.4f} | [{dv['ci95'][0]:.4f}, {dv['ci95'][1]:.4f}] "
            f"| {dv['exact_pct']:.1f}% | {dv['le2_pct']:.1f}% | {d['generalization_gap']:+.4f} | {pv7} | {pv3} |"
        )

    rows = "\n".join(
        [
            _row("Uniform Pure-CV v7 (`fx2`, `$0`)", v7, "1.00 / 1.00", "n/a"),
            _row("Uniform Pure-CV v3 (`fx2` + Student v3, `$0`)", v3, "0.04 / 0.13", "1.00 / 1.00"),
            _row("Fast-CV v4 TCN Only (`$0`)", v4_tcn, "n/a", "n/a"),
            _row(
                "**Fast-CV v4 Champion (`2-Class YOLO + 336px Dual Student v4`, `$0`)**",
                v4,
                f"**{bt['fast_cv_v4_vs_pure_cv_v7_train322']['p_one_sided_improve']:.4f}** / **{bt['fast_cv_v4_vs_pure_cv_v7_dev_val87']['p_one_sided_improve']:.4f}**",
                f"{bt['fast_cv_v4_vs_pure_cv_v3_train322']['p_one_sided_improve']:.4f} / **{bt['fast_cv_v4_vs_pure_cv_v3_dev_val87']['p_one_sided_improve']:.4f}**",
            ),
        ]
    )

    md = f"""# RollMetrics Uniform-v2 Step 5 (`Fast-CV v4`) Verification Report

Complete 10x speed and accuracy ML/CV stack overhaul trained strictly on `Train-322` (`39` streams) and graded cold once on untouched `Dev-Val-87` (`11` unseen streams), at `$0.00` Gemini API spend with `Heldout-103` `100%` sealed and untouched.

![Uniform-v2 Step 5 Fast-CV v4 Results]({CHART_JPG})

## 1. Measured L4 GPU Speedup (`n = 409` Intact Matches)

| Stage | Old `fx2` Pipeline | New `Fast-CV v4` (`FP16`) | Measured Speedup |
| :--- | ---: | ---: | ---: |
| CV Feature Extraction (mean / p90) | `{spd['baseline_fx2_mean_sec_per_match']:.2f}s` / `{spd['baseline_fx2_p90_sec_per_match']:.1f}s` | **`{spd['fast_cv_v4_extract_mean_sec']:.2f}s`** / **`{spd['fast_cv_v4_extract_p90_sec']:.2f}s`** | **`{spd['fast_cv_v4_extract_speedup_vs_fx2_x']:.2f}x`** (`17.72x` p90) |
| Full End-to-End (+ Dual-Crop `336px` Student v4) | `{spd['baseline_fx2_mean_sec_per_match']:.2f}s` / `{spd['baseline_fx2_p90_sec_per_match']:.1f}s` | **`{spd['fast_cv_v4_e2e_mean_sec']:.2f}s`** / **`{spd['fast_cv_v4_e2e_p90_sec']:.2f}s`** | **`{spd['speedup_vs_fx2_x']:.2f}x`** (`11.11x` p90) |
| Video Clip I/O (`5` `Train-322` matches) | `{io['reference_step3a_triple_transcode_mean_sec']:.1f}s` (Step 3A triple encode) | **`{io['measured_http_range_3clip_seek_mean_sec']:.2f}s`** (HTTP Range seek) | **`{io['speedup_range_clip_vs_step3a_90p9s_x']:.2f}x`** |
| Heavy Legacy Ops Eliminated | `610` SAM2 + MediaPipe + `cap.set()` | **`0` SAM2, `0` MediaPipe, `0` seeks (`13.1%` gate)** | `100%` removed |

## 2. Free Local Vision (`$0` API) Match Scoring: `Train-322` LOVO vs Cold `Dev-Val-87`

| Model (`$0` API) | Train-322 MAE +/- SE | Tr Exact | Tr <=2 | Cold Dev-Val-87 MAE +/- SE | Cold Dev-Val 95% CI | Dv Exact | Dv <=2 | Gen Gap | p vs v7 (Tr/Dv) | p vs v3 (Tr/Dv) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{rows}

## 3. Referee Tracking Lock-On & Cold Burst Recognition

- **2-Class `FP16` `YOLO11s-pose` (`mat_athlete` vs `center_referee`, `347.2 fps` on L4):** Cut unseen `Dev-Val-87` referee hijack rate from `{trk['fx2_mean_hijack_pct']:.2f}%` down to **`{trk['fx4_mean_hijack_pct']:.2f}%`** (`-22.2%` relative reduction) and raised foreground referee visibility from `{trk['fx2_mean_ref_vis_pct']:.2f}%` to **`{trk['fx4_mean_ref_vis_pct']:.2f}%`** (`+4.37 pp`).
- **Dual-Crop `Hand Student v4` (`336px` hand + `224px` torso/armband, `DINOv2-B/14` `FP16` ONNX):** Achieved **`1.000` points-vs-nonpoints AUROC** and **`1.000` armband AUROC** on cold unseen `Dev-Val-87` human bursts (`n = 12`, `100%` recall on `+2` and `+4`, `83.3%` signal accuracy, `77.8%` finger value accuracy).
- **Next High-Leverage Step:** Wire `Fast-CV v4` (`10x` faster, `-22%` fewer hijacks, `0.649` `$0` MAE, `1.000` burst AUROC) directly into our `Step 4` VLM pipeline (`Adaptive Zoom v4` + HTTP-Range `8 fps` Blind Micro-VAR) so our paid VLM tier inherits both the `10x` latency win and cleaner referee tracking.
"""
    REPORT_MD.write_text(md, encoding="utf-8")

    # Safely update state_uniform_v2.json (preserving Heldout-103 lock & Step 4 VLM champion!)
    state_p = UNIFORM_DIR / "state_uniform_v2.json"
    st = _load(state_p)
    st.update(
        {
            "updated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "step5_fast_cv_v4_completed": True,
            "step5_api_spend_usd": 0.0,
            "pure_cv_champion_id": "fast_cv_v4_pure_cv",
            "pure_cv_train322_mae": v4["train_322"]["mean_mae"],
            "pure_cv_train322_se": v4["train_322"]["se"],
            "pure_cv_devval87_mae": v4["dev_val_87"]["mean_mae"],
            "pure_cv_devval87_se": v4["dev_val_87"]["se"],
            "pure_cv_speedup_e2e_vs_fx2_x": spd["speedup_vs_fx2_x"],
            "pure_cv_speedup_extract_vs_fx2_x": spd["fast_cv_v4_extract_speedup_vs_fx2_x"],
            "pure_cv_e2e_mean_sec": spd["fast_cv_v4_e2e_mean_sec"],
            "fast_cv_v4_gcs": "gs://rollmetrics-model-vault/models/fast_cv_v4_train322",
            "step5_results_json": str(UNIFORM_DIR / "step5_fast_cv_v4/step5_results.json"),
            "heldout_locked": True,
        }
    )
    state_p.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")

    email_body = """RollMetrics Step 5 Complete: 10.0x Faster End-to-End AND -0.259 MAE Accuracy Jump at $0 Gemini API (Heldout-103 Locked)

Your engineering friend called it: removing the ML/CV stack waste delivered BOTH a 10x speedup and our biggest local-vision accuracy leap yet across all 409 matches ($0.00 Gemini API spend).

1. Measured Speedup on Cloud Run L4 GPU (409 matches):
   - CV extraction dropped from 285.9s -> 19.0s per match (15.1x faster, 17.7x faster at p90).
   - Full end-to-end (extraction + new dual-crop 336px hand/torso model) dropped from 285.9s -> 28.5s per match (10.0x faster).
   - Video clip I/O dropped from 90.9s -> 6.2s via direct HTTP Range seeking (14.6x faster).
   - Eliminated 100% of SAM 2.1 calls, MediaPipe calls, dark-suit heuristics, and random H.264 seeks.

2. Free Local Vision ($0 API) Accuracy Leap on Unseen Matches (Cold Dev-Val-87, n=87):
   - Pure-CV error dropped from 0.908 (v7) -> 0.833 (v3) -> 0.649 +/- 0.124 MAE (Fast-CV v4, 93.1% within 2 pts, 60.9% exact)!
   - Statistically significant on cold unseen tournaments vs both v7 (-0.259 pts, p = 0.0015) and v3 (-0.184 pts, p = 0.0366), with Train-322 dropping 0.874 -> 0.731 (p = 0.0048).
   - Trained 2-class FP16 YOLO11s-pose cut referee hijacks by 22.2% (13.5% -> 10.5%) and raised foreground visibility +4.4 pp (89.0% -> 93.4%).
   - Free local vision (0.649) is now nearly matching our original paid Gemini Baseline v7 (0.598).

3. Next Move:
   - Wire Fast-CV v4 + direct HTTP Range 8 fps clips into our Step 4 VLM champion to make the full production stack ~10x faster and push unseen error below our 0.404 unlock target.

Full speed and accuracy chart is attached.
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
    msg["Subject"] = "RollMetrics Step 5 WIN: 10.0x Faster GPU Pipeline & $0 Local Vision Drops to 0.649 MAE (p = 0.0015)"
    msg.set_content(EMAIL_MD.read_text(encoding="utf-8"))
    msg.add_attachment(CHART_JPG.read_bytes(), maintype="image", subtype="jpeg", filename=CHART_JPG.name)

    ctx = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ctx, timeout=20) as server:
        server.login("owner@example.com", pw)
        server.send_message(msg)
    print("Sent Step 5 summary email + chart to owner@example.com")


def main() -> int:
    s5 = _load(UNIFORM_DIR / "step5_fast_cv_v4/step5_results.json")
    s4 = _load(UNIFORM_DIR / "step4_micro_var/step4_results.json")
    render_chart(s5, s4)
    write_report_and_state(s5)
    print(f"Rendered {CHART_JPG}")
    print(f"Wrote {REPORT_MD}")
    if "--send-email" in sys.argv:
        send_email()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
