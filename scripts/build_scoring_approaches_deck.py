"""Generate the Tufte-style RollMetrics video-to-BJJ scoring approaches slide deck.

Reads exact calibration metrics from benchmarks/scoreboard_v2/decision1_calibration_report.json
and writes docs/presentations/scoring_approaches_deck.html with mathematically positioned SVG figures.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

REPORT_PATH = Path("benchmarks/scoreboard_v2/decision1_calibration_report.json")
OUT_HTML = Path("docs/presentations/scoring_approaches_deck.html")

INK = "#111111"
MUTED = "#4A4A44"
RULE = "#D6D3C7"
RULE_FAINT = "#E9E6DC"
PAPER = "#FFFFF8"
VERMILION = "#9E2A2B"
PINE = "#1B5E4B"
SLATE_BLUE = "#2B4C7E"


def svg_mini_pareto() -> str:
    """Compact high-ink Tufte Pareto spark-figure for Slide 1 cover."""
    w, h = 760, 260
    ml, mr, mt, mb = 64, 168, 28, 62
    pw, ph = w - ml - mr, h - mt - mb

    def cx(cost: float) -> float:
        if cost <= 0.00001:
            return ml
        lo, hi = math.log10(0.004), math.log10(0.50)
        frac = (math.log10(cost) - lo) / (hi - lo)
        return ml + (0.16 + 0.84 * max(0.0, min(1.0, frac))) * pw

    def cy(mae: float) -> float:
        return mt + (1.0 - mae / 3.0) * ph

    # (name, cost, mae, color, dx, dy, anchor, bold)
    pts = [
        ("Local Gemma", 0.0, 2.68, MUTED, 10, 4, "start", False),
        ("Pure-CV (all 254)", 0.0, 1.20, SLATE_BLUE, 10, -4, "start", False),
        ("Pure-CV (clean 194)", 0.0, 0.68, PINE, 10, 5, "start", True),
        ("Hydrogen", 0.010, 1.32, MUTED, 10, 4, "start", False),
        ("Neon (single-pass)", 0.073, 0.91, INK, 0, 18, "middle", False),
        ("Global-VAR", 0.205, 0.82, INK, 0, -11, "middle", False),
        ("Agentic Consensus", 0.350, 0.66, VERMILION, 10, 4, "start", True),
    ]

    frontier = [(0.0, 1.20), (0.073, 0.91), (0.205, 0.82), (0.350, 0.66)]
    f_path = " ".join(f"{'M' if i == 0 else 'L'} {cx(x):.1f} {cy(y):.1f}" for i, (x, y) in enumerate(frontier))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" role="img" aria-label="Pareto frontier of Points MAE versus API cost per match">',
        f'<line x1="{ml}" y1="{cy(0.68):.1f}" x2="{ml + pw}" y2="{cy(0.68):.1f}" stroke="{RULE_FAINT}" stroke-width="1" stroke-dasharray="2,3"/>',
        f'<line x1="{ml - 10}" y1="{cy(2.68):.1f}" x2="{ml - 10}" y2="{cy(0.66):.1f}" stroke="{INK}" stroke-width="1"/>',
        f'<line x1="{cx(0.0):.1f}" y1="{mt + ph + 10}" x2="{cx(0.35):.1f}" y2="{mt + ph + 10}" stroke="{INK}" stroke-width="1"/>',
        f'<path d="{f_path}" fill="none" stroke="{VERMILION}" stroke-width="1.25" stroke-dasharray="3,3" opacity="0.78"/>',
    ]

    for yv in (0.66, 1.20, 2.00, 2.68):
        yy = cy(yv)
        parts.append(f'<line x1="{ml - 14}" y1="{yy:.1f}" x2="{ml - 10}" y2="{yy:.1f}" stroke="{INK}" stroke-width="1"/>')
        parts.append(f'<text x="{ml - 18}" y="{yy + 4:.1f}" text-anchor="end" font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{yv:.2f}</text>')

    for xv, lbl in ((0.0, "$0"), (0.01, "$0.01"), (0.073, "$0.07"), (0.205, "$0.21"), (0.35, "$0.35")):
        xx = cx(xv)
        parts.append(f'<line x1="{xx:.1f}" y1="{mt + ph + 10}" x2="{xx:.1f}" y2="{mt + ph + 15}" stroke="{INK}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{mt + ph + 31}" text-anchor="middle" font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{lbl}</text>')

    parts.append(f'<text x="{ml - 10}" y="{mt - 10}" text-anchor="start" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="14" fill="{MUTED}">Points MAE (lower is better)</text>')
    parts.append(f'<text x="{ml + pw * 0.50:.1f}" y="{mt + ph + 52}" text-anchor="middle" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="14" fill="{MUTED}">Mean API cost per match (USD, log scale)</text>')

    for name, xv, yv, col, dx, dy, anchor, bold in pts:
        xx, yy = cx(xv), cy(yv)
        r = 4.2 if bold else 3.4
        weight = "600" if bold else "400"
        parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{r}" fill="{col}" stroke="{PAPER}" stroke-width="1.2"/>')
        parts.append(
            f'<text x="{xx + dx:.1f}" y="{yy + dy:.1f}" text-anchor="{anchor}" '
            f'paint-order="stroke" stroke="{PAPER}" stroke-width="4" stroke-linejoin="round" '
            f'font-family="EB Garamond, Georgia, serif" font-size="14" font-weight="{weight}" fill="{col if bold else INK}">'
            f'{name} <tspan font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{yv:.2f}</tspan></text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def svg_full_pareto() -> str:
    """Publication-grade Tufte log-cost vs Points MAE scatter with 95% bootstrap whiskers (Slide 3)."""
    w, h = 790, 462
    ml, mr, mt, mb = 64, 218, 32, 58
    pw, ph = w - ml - mr, h - mt - mb

    def cx(cost: float) -> float:
        if cost <= 0.00001:
            return ml
        lo, hi = math.log10(0.004), math.log10(0.45)
        frac = (math.log10(cost) - lo) / (hi - lo)
        return ml + (0.14 + 0.86 * max(0.0, min(1.0, frac))) * pw

    def cy(mae: float) -> float:
        return mt + (1.0 - mae / 4.0) * ph

    # Carefully placed non-overlapping direct labels
    items = [
        ("Local Gemma (n=11)", 0.0, 2.68, 1.55, 3.86, MUTED, 11, 4, "start", False),
        ("Pure-CV, all 254 (LOVO)", 0.0, 1.20, None, None, SLATE_BLUE, 11, -3, "start", False),
        ("Pure-CV, clean 194", 0.0, 0.68, None, None, PINE, 11, 5, "start", True),
        ("Hydrogen whole-video", 0.010, 1.32, 0.64, 2.07, MUTED, 11, -18, "start", False),
        ("Neon whole-video", 0.073, 0.91, 0.09, 2.09, INK, -10, -10, "end", False),
        ("Global-VAR (ref-masked)", 0.205, 1.27, 0.87, 1.69, MUTED, 10, -4, "start", True),
        ("Global-VAR (ref-visible)", 0.205, 0.82, 0.51, 1.18, INK, -10, 16, "end", False),
        ("Agentic Consensus (ref-vis)", 0.349, 0.72, 0.41, 1.05, INK, 11, -8, "start", False),
        ("Agentic Consensus (ref-masked)", 0.359, 0.66, 0.35, 1.02, VERMILION, 11, 12, "start", True),
    ]

    frontier = [(0.0, 1.20), (0.073, 0.91), (0.205, 0.82), (0.359, 0.66)]
    f_d = " ".join(f"{'M' if i == 0 else 'L'} {cx(x):.1f} {cy(y):.1f}" for i, (x, y) in enumerate(frontier))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" role="img" aria-label="Calibration Points MAE with 95 percent confidence intervals versus API cost">',
        f'<line x1="{ml}" y1="{cy(1.0):.1f}" x2="{ml + pw}" y2="{cy(1.0):.1f}" stroke="{RULE_FAINT}" stroke-width="1"/>',
        f'<line x1="{ml}" y1="{cy(2.0):.1f}" x2="{ml + pw}" y2="{cy(2.0):.1f}" stroke="{RULE_FAINT}" stroke-width="1"/>',
        # Range-frame axes
        f'<line x1="{ml - 12}" y1="{cy(3.86):.1f}" x2="{ml - 12}" y2="{cy(0.09):.1f}" stroke="{INK}" stroke-width="1"/>',
        f'<line x1="{cx(0.0):.1f}" y1="{mt + ph + 12}" x2="{cx(0.359):.1f}" y2="{mt + ph + 12}" stroke="{INK}" stroke-width="1"/>',
        # Pareto frontier
        f'<path d="{f_d}" fill="none" stroke="{VERMILION}" stroke-width="1.3" stroke-dasharray="3,3" opacity="0.8"/>',
    ]

    for yv in (0.0, 0.66, 1.0, 2.0, 3.0, 3.86):
        yy = cy(yv)
        if 0.09 <= yv <= 3.86:
            parts.append(f'<line x1="{ml - 16}" y1="{yy:.1f}" x2="{ml - 12}" y2="{yy:.1f}" stroke="{INK}" stroke-width="1"/>')
        lbl = f"{yv:.2f}" if yv in (0.66, 3.86) else f"{yv:.1f}"
        parts.append(f'<text x="{ml - 20}" y="{yy + 4:.1f}" text-anchor="end" font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{lbl}</text>')

    for xv, lbl in ((0.0, "$0"), (0.01, "$0.01"), (0.073, "$0.07"), (0.205, "$0.21"), (0.359, "$0.36")):
        xx = cx(xv)
        parts.append(f'<line x1="{xx:.1f}" y1="{mt + ph + 12}" x2="{xx:.1f}" y2="{mt + ph + 17}" stroke="{INK}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{mt + ph + 34}" text-anchor="middle" font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{lbl}</text>')

    parts.append(f'<text x="{ml - 12}" y="{mt - 12}" text-anchor="start" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="14" fill="{MUTED}">Points MAE (lower is better; whiskers show 95% bootstrap CI)</text>')
    parts.append(f'<text x="{ml + pw * 0.50:.1f}" y="{mt + ph + 53}" text-anchor="middle" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="14" fill="{MUTED}">Mean API cost per match (USD, log scale)</text>')

    for label, xv, yv, lo, hi, col, dx, dy, anchor, hollow in items:
        xx, yy = cx(xv), cy(yv)
        if lo is not None and hi is not None:
            parts.append(f'<line x1="{xx:.1f}" y1="{cy(hi):.1f}" x2="{xx:.1f}" y2="{cy(lo):.1f}" stroke="{col}" stroke-width="1" opacity="0.55"/>')
            parts.append(f'<line x1="{xx - 3.5:.1f}" y1="{cy(hi):.1f}" x2="{xx + 3.5:.1f}" y2="{cy(hi):.1f}" stroke="{col}" stroke-width="1" opacity="0.55"/>')
            parts.append(f'<line x1="{xx - 3.5:.1f}" y1="{cy(lo):.1f}" x2="{xx + 3.5:.1f}" y2="{cy(lo):.1f}" stroke="{col}" stroke-width="1" opacity="0.55"/>')
        fill = PAPER if hollow else col
        parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.3" fill="{fill}" stroke="{col}" stroke-width="1.8"/>')
        fw = "600" if col in (VERMILION, PINE, SLATE_BLUE) else "400"
        parts.append(
            f'<text x="{xx + dx:.1f}" y="{yy + dy:.1f}" text-anchor="{anchor}" '
            f'paint-order="stroke" stroke="{PAPER}" stroke-width="4.5" stroke-linejoin="round" '
            f'font-family="EB Garamond, Georgia, serif" font-size="14" font-weight="{fw}" fill="{col if fw == "600" else INK}">'
            f'{label} <tspan font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{yv:.2f}</tspan></text>'
        )

    # Compact inline legend (upper right)
    lx = ml + pw - 95
    parts.append(f'<circle cx="{lx}" cy="{mt + 10}" r="3.8" fill="{INK}" stroke="{INK}" stroke-width="1.5"/>')
    parts.append(f'<text x="{lx + 10}" y="{mt + 14}" font-family="EB Garamond, Georgia, serif" font-size="13.5" fill="{MUTED}">Ref-visible / full calibration</text>')
    parts.append(f'<circle cx="{lx}" cy="{mt + 30}" r="3.8" fill="{PAPER}" stroke="{VERMILION}" stroke-width="1.6"/>')
    parts.append(f'<text x="{lx + 10}" y="{mt + 34}" font-family="EB Garamond, Georgia, serif" font-size="13.5" fill="{MUTED}">Ref-masked or clean-194 subset</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_slopegraph() -> str:
    """Tufte Slopegraph comparing hand_student_v2 vs gemini-decision-1 vs Hybrid on 254 human bursts (Slide 4)."""
    w, h = 760, 424
    x1, x2, x3 = 192, 422, 622
    mt, mb = 60, 34
    ph = h - mt - mb

    def cy(pct: float) -> float:
        return mt + (1.0 - (pct - 40.0) / 60.0) * ph

    # (name, v1, v2, v3, col, dy1, dy2, dy3)
    series = [
        ("Points AUROC", 95.4, 89.5, 96.7, PINE, 4, 17, 4),
        ("Advantage recall", 81.1, 91.9, 86.5, VERMILION, 4, -10, 9),
        ("2/3/4 finger acc", 87.5, 74.1, 87.5, SLATE_BLUE, 4, 17, -6),
        ("5-way signal acc", 76.4, 63.4, 77.6, INK, 4, 17, 4),
        ("Unusable recall", 45.5, 41.8, 49.1, MUTED, 4, 17, 4),
    ]

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" role="img" aria-label="Slopegraph comparing hand_student_v2, gemini-decision-1, and hybrid blend on 254 bursts">',
        f'<text x="{x1}" y="24" text-anchor="middle" font-family="EB Garamond, Georgia, serif" font-size="16.5" font-weight="600" fill="{INK}">hand_student_v2</text>',
        f'<text x="{x1}" y="42" text-anchor="middle" font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">$0.00 ONNX (OOF)</text>',
        f'<text x="{x2}" y="24" text-anchor="middle" font-family="EB Garamond, Georgia, serif" font-size="16.5" font-weight="600" fill="{INK}">gemini-decision-1</text>',
        f'<text x="{x2}" y="42" text-anchor="middle" font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">zero-shot ($0.00016)</text>',
        f'<text x="{x3}" y="24" text-anchor="middle" font-family="EB Garamond, Georgia, serif" font-size="16.5" font-weight="600" fill="{INK}">Hybrid Blend</text>',
        f'<text x="{x3}" y="42" text-anchor="middle" font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">0.65 v2 + 0.35 d1</text>',
        f'<line x1="{x1}" y1="{mt}" x2="{x1}" y2="{h - mb}" stroke="{RULE_FAINT}" stroke-width="1"/>',
        f'<line x1="{x2}" y1="{mt}" x2="{x2}" y2="{h - mb}" stroke="{RULE_FAINT}" stroke-width="1"/>',
        f'<line x1="{x3}" y1="{mt}" x2="{x3}" y2="{h - mb}" stroke="{RULE_FAINT}" stroke-width="1"/>',
    ]

    for name, v1, v2, v3, col, dy1, dy2, dy3 in series:
        y1, y2, y3 = cy(v1), cy(v2), cy(v3)
        sw = 2.0 if col in (PINE, VERMILION) else 1.35
        parts.append(f'<polyline points="{x1},{y1:.1f} {x2},{y2:.1f} {x3},{y3:.1f}" fill="none" stroke="{col}" stroke-width="{sw}"/>')
        for xx, yy in ((x1, y1), (x2, y2), (x3, y3)):
            parts.append(f'<circle cx="{xx}" cy="{yy:.1f}" r="3.6" fill="{col}" stroke="{PAPER}" stroke-width="1"/>')
        parts.append(
            f'<text x="{x1 - 12}" y="{y1 + dy1:.1f}" text-anchor="end" font-family="EB Garamond, Georgia, serif" font-size="14.5" fill="{col if sw > 1.5 else INK}">'
            f'{name} <tspan font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{v1:.1f}%</tspan></text>'
        )
        parts.append(
            f'<text x="{x2}" y="{y2 + dy2:.1f}" text-anchor="middle" '
            f'paint-order="stroke" stroke="{PAPER}" stroke-width="5" stroke-linejoin="round" '
            f'font-family="Source Code Pro, monospace" font-size="12" font-weight="600" fill="{col}">{v2:.1f}%</text>'
        )
        parts.append(
            f'<text x="{x3 + 12}" y="{y3 + dy3:.1f}" text-anchor="start" '
            f'paint-order="stroke" stroke="{PAPER}" stroke-width="4" stroke-linejoin="round" '
            f'font-family="Source Code Pro, monospace" font-size="12.5" font-weight="600" fill="{col}">{v3:.1f}%</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def svg_20bout_control(per_bout: list[dict]) -> str:
    """Tufte paired dot plot of the 20 masked-video bouts (Exp 2B), exposing the 0-0 control failure."""
    w, h = 790, 470
    ml, mr, mt, mb = 166, 44, 38, 44
    pw, ph = w - ml - mr, h - mt - mb

    c_bouts = sorted([b for b in per_bout if b["group"] == "bucket_c"], key=lambda x: -x["gt_tot"])
    cl_nz = sorted([b for b in per_bout if b["group"] == "clean" and b["gt_tot"] > 0], key=lambda x: -x["gt_tot"])
    cl_z = [b for b in per_bout if b["group"] == "clean" and b["gt_tot"] == 0]
    ordered = c_bouts + cl_nz + cl_z

    def cx(pts: float) -> float:
        return ml + (pts / 30.0) * pw

    row_h = ph / (len(ordered) + 1.4)

    def short_id(mid: str) -> str:
        # Crisp, non-clipped venue+clip identifiers
        if "SEQ03RpW5_I_" in mid:
            return "SEQ03_" + mid.split("_")[-1]
        toks = mid.split("_")
        return f"{toks[-2][:5]}_{toks[-1]}"

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" role="img" aria-label="Paired dot plot of 20 calibration bouts comparing ground truth, Pure-CV, and Decision-1 expected sum">',
        f'<circle cx="{ml}" cy="16" r="4.2" fill="{INK}"/>',
        f'<text x="{ml + 10}" y="20" font-family="EB Garamond, Georgia, serif" font-size="14" fill="{INK}">Ground truth (HUD OCR)</text>',
        f'<circle cx="{ml + 185}" cy="16" r="4.0" fill="{PAPER}" stroke="{SLATE_BLUE}" stroke-width="1.8"/>',
        f'<text x="{ml + 195}" y="20" font-family="EB Garamond, Georgia, serif" font-size="14" fill="{SLATE_BLUE}">Pure-CV ($0)</text>',
        f'<circle cx="{ml + 305}" cy="16" r="4.2" fill="{VERMILION}"/>',
        f'<text x="{ml + 315}" y="20" font-family="EB Garamond, Georgia, serif" font-size="14" fill="{VERMILION}">Decision-1 expected sum (20s clips)</text>',
    ]

    for xv in (0, 5, 10, 15, 20, 25, 30):
        xx = cx(xv)
        if xv in (0, 10, 20, 30):
            parts.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" stroke="{RULE_FAINT}" stroke-width="1"/>')
        parts.append(f'<line x1="{xx:.1f}" y1="{mt + ph + 4}" x2="{xx:.1f}" y2="{mt + ph + 8}" stroke="{INK}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{mt + ph + 23}" text-anchor="middle" font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{xv}</text>')

    parts.append(f'<line x1="{cx(0):.1f}" y1="{mt + ph + 4}" x2="{cx(30):.1f}" y2="{mt + ph + 4}" stroke="{INK}" stroke-width="1"/>')
    parts.append(f'<text x="{ml + pw}" y="{mt + ph + 40}" text-anchor="end" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="13.5" fill="{MUTED}">Total match points (both athletes)</text>')

    y_cursor = mt + 10
    for idx, b in enumerate(ordered):
        if idx == 10:
            y_cursor += 9
            parts.append(f'<line x1="10" y1="{y_cursor - 9:.1f}" x2="{ml + pw}" y2="{y_cursor - 9:.1f}" stroke="{RULE}" stroke-width="0.75" stroke-dasharray="2,2"/>')
        elif idx == 15:
            y_cursor += 9
            parts.append(f'<line x1="10" y1="{y_cursor - 9:.1f}" x2="{ml + pw}" y2="{y_cursor - 9:.1f}" stroke="{VERMILION}" stroke-width="0.75" stroke-dasharray="2,2" opacity="0.5"/>')

        yy = y_cursor
        gt_x, cv_x, exp_x = cx(b["gt_tot"]), cx(b["cv_tot"]), cx(b["sum_exp_pts"])
        is_zero = b["gt_tot"] == 0

        if is_zero:
            parts.append(f'<line x1="{gt_x:.1f}" y1="{yy:.1f}" x2="{exp_x:.1f}" y2="{yy:.1f}" stroke="{VERMILION}" stroke-width="1.3" opacity="0.55"/>')
        else:
            parts.append(f'<line x1="{min(gt_x, cv_x):.1f}" y1="{yy:.1f}" x2="{max(gt_x, cv_x):.1f}" y2="{yy:.1f}" stroke="{RULE}" stroke-width="1.2"/>')

        lbl_col = VERMILION if is_zero else MUTED
        tag = " (0-0)" if is_zero else ""
        parts.append(f'<text x="{ml - 10}" y="{yy + 4:.1f}" text-anchor="end" font-family="Source Code Pro, monospace" font-size="12" fill="{lbl_col}">{short_id(b["mid"])}{tag}</text>')

        parts.append(f'<circle cx="{exp_x:.1f}" cy="{yy:.1f}" r="3.8" fill="{VERMILION}" stroke="{PAPER}" stroke-width="0.8"/>')
        parts.append(f'<circle cx="{cv_x:.1f}" cy="{yy:.1f}" r="3.6" fill="{PAPER}" stroke="{SLATE_BLUE}" stroke-width="1.6"/>')
        parts.append(f'<circle cx="{gt_x:.1f}" cy="{yy:.1f}" r="3.8" fill="{INK}"/>')

        y_cursor += row_h

    y_z0 = mt + 10 + 15 * row_h + 18
    y_z1 = y_z0 + 4 * row_h
    parts.append(f'<text x="{cx(22.6):.1f}" y="{(y_z0 + y_z1) / 2 + 4:.1f}" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="14" fill="{VERMILION}">mean 17.5 pts on 0-0 bouts</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_html() -> str:
    rep = json.loads(REPORT_PATH.read_text())
    per_bout = rep["exp2b_masked_video_windows_20_bouts"]["per_bout"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>RollMetrics: Video-to-BJJ Score Approaches</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,500;0,600;0,700;1,400;1,500&family=Source+Code+Pro:wght@400;500;600&display=swap" rel="stylesheet" />
<style>
  :root {{
    --paper: {PAPER};
    --desk: #E5E8EC;
    --ink: {INK};
    --muted: {MUTED};
    --rule: {RULE};
    --rule-faint: {RULE_FAINT};
    --vermilion: {VERMILION};
    --pine: {PINE};
    --slate: {SLATE_BLUE};
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  ::selection {{
    background: #EFE8D2;
    color: var(--ink);
  }}

  html, body {{
    background: var(--desk);
    color: var(--ink);
    font-family: 'EB Garamond', 'ETBook', Georgia, serif;
    font-size: 16px;
    line-height: 1.48;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
  }}

  .deck {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 28px;
    padding: 28px 16px 72px;
  }}

  .slide {{
    width: 1280px;
    height: 720px;
    background: var(--paper);
    color: var(--ink);
    padding: 44px 64px 36px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    position: relative;
    overflow: hidden;
    box-shadow: 0 2px 14px rgba(17, 17, 17, 0.08);
    page-break-after: always;
    break-after: page;
  }}

  .tufte-grid {{
    display: grid;
    grid-template-columns: 790px 1fr;
    gap: 44px;
    align-items: start;
    flex: 1;
    margin-top: 16px;
  }}

  .tufte-grid-wide {{
    display: grid;
    grid-template-columns: 760px 1fr;
    gap: 48px;
    align-items: start;
    flex: 1;
    margin-top: 14px;
  }}

  h1 {{
    font-family: 'EB Garamond', Georgia, serif;
    font-size: 46px;
    font-weight: 500;
    line-height: 1.08;
    letter-spacing: -0.015em;
    color: var(--ink);
  }}

  h2 {{
    font-family: 'EB Garamond', Georgia, serif;
    font-size: 30px;
    font-weight: 500;
    line-height: 1.15;
    letter-spacing: -0.01em;
    color: var(--ink);
    padding-bottom: 10px;
    border-bottom: 0.75px solid var(--rule);
  }}

  h3 {{
    font-family: 'EB Garamond', Georgia, serif;
    font-size: 18px;
    font-weight: 600;
    color: var(--ink);
    margin-bottom: 4px;
  }}

  .lead {{
    font-size: 19px;
    font-style: italic;
    color: var(--muted);
    line-height: 1.42;
    max-width: 72ch;
    margin-top: 10px;
  }}

  .sidenote {{
    font-size: 15px;
    line-height: 1.46;
    color: var(--muted);
    padding-top: 2px;
  }}

  .sidenote p {{
    margin-bottom: 13px;
  }}

  .sidenote strong {{
    color: var(--ink);
    font-weight: 600;
  }}

  .sidenote-title {{
    font-style: italic;
    font-weight: 600;
    color: var(--ink);
    display: block;
    margin-bottom: 4px;
    font-size: 15.5px;
  }}

  .mono {{
    font-family: 'Source Code Pro', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 13px;
  }}

  .vermilion {{ color: var(--vermilion); }}
  .pine {{ color: var(--pine); }}
  .slate {{ color: var(--slate); }}

  table.booktabs {{
    width: 100%;
    border-collapse: collapse;
    font-size: 15px;
    margin-top: 6px;
  }}
  table.booktabs thead th {{
    text-align: left;
    font-weight: 600;
    font-style: italic;
    font-size: 14px;
    color: var(--muted);
    padding: 7px 10px 8px;
    border-top: 1.4px solid var(--ink);
    border-bottom: 0.8px solid var(--ink);
  }}
  table.booktabs tbody td {{
    padding: 8.5px 10px;
    border-bottom: 0.6px solid var(--rule-faint);
    vertical-align: top;
    line-height: 1.36;
  }}
  table.booktabs tbody tr:last-child td {{
    border-bottom: 1.4px solid var(--ink);
  }}
  table.booktabs .num {{
    text-align: right;
    font-family: 'Source Code Pro', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 13px;
    white-space: nowrap;
  }}

  .multiples {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    column-gap: 44px;
    row-gap: 24px;
    flex: 1;
    margin-top: 18px;
    align-content: start;
  }}

  .multiple {{
    border-top: 0.75px solid var(--rule);
    padding-top: 10px;
  }}

  .multiple-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 7px;
  }}

  .multiple-head .title {{
    font-size: 16.5px;
    font-weight: 600;
    color: var(--ink);
  }}

  .multiple-head .gt {{
    font-family: 'Source Code Pro', monospace;
    font-size: 12.5px;
    color: var(--muted);
  }}

  .multiple img {{
    width: 100%;
    height: 94px;
    object-fit: cover;
    display: block;
    border: 0.5px solid var(--rule);
    margin-bottom: 8px;
  }}

  .prob-row {{
    display: grid;
    grid-template-columns: 108px 1fr 188px;
    align-items: center;
    gap: 10px;
    font-size: 14px;
    margin-bottom: 5px;
  }}

  .bar-track {{
    height: 6px;
    background: var(--rule-faint);
    position: relative;
  }}

  .bar-fill {{
    height: 6px;
    position: absolute;
    left: 0;
    top: 0;
  }}

  .stage-row {{
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 36px;
    padding-top: 12px;
    padding-bottom: 8px;
    border-top: 1.2px solid var(--ink);
    margin-top: 8px;
  }}

  .stage-item p {{
    font-size: 14.5px;
    color: var(--muted);
    margin-top: 4px;
    line-height: 1.38;
  }}

  .folio {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding-top: 10px;
    border-top: 0.6px solid var(--rule);
    font-size: 12.5px;
    font-style: italic;
    color: var(--muted);
  }}

  .folio .pg {{
    font-family: 'Source Code Pro', monospace;
    font-style: normal;
    font-size: 12px;
    color: var(--muted);
  }}

  .brand-mark {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-style: normal;
    font-weight: 600;
    color: var(--ink);
  }}

  .brand-mark svg {{
    width: 14px;
    height: 14px;
  }}

  .nav-hint {{
    position: fixed;
    bottom: 14px;
    right: 18px;
    background: var(--paper);
    border: 0.75px solid var(--rule);
    padding: 6px 12px;
    font-family: 'Source Code Pro', monospace;
    font-size: 12px;
    color: var(--muted);
  }}

  @media print {{
    @page {{ size: 1280px 720px; margin: 0; }}
    html, body {{ background: var(--paper); }}
    .deck {{ padding: 0; gap: 0; display: block; }}
    .slide {{ box-shadow: none; margin: 0; }}
    .nav-hint {{ display: none; }}
  }}
</style>
</head>
<body>
<div class="deck">

<!-- ======================== SLIDE 1: MONOGRAPH TITLE & THESIS FIGURE ======================== -->
<section class="slide">
  <div>
    <h1>Video to Brazilian Jiu-Jitsu Score</h1>
    <p class="lead">
      Five empirical approaches to blind-video IBJJF scoring, validated against audited broadcast HUD OCR across 254 calibration matches with 100% solid scoreboard blackout.
    </p>
  </div>

  <div class="tufte-grid-wide" style="align-items: center; margin-top: 6px;">
    <div>
      {svg_mini_pareto()}
    </div>
    <div class="sidenote">
      <span class="sidenote-title">The central trade-off</span>
      <p>
        Local computer vision (<span class="mono">Pure-CV</span>) already reaches <strong class="pine">0.68 MAE</strong> at <strong class="pine">$0.00</strong> on typical matches, yet under-counts high-scoring chains by <strong>4.4 points</strong>.
      </p>
      <p>
        Multi-pass reasoning (<span class="mono">Agentic Consensus</span>) reaches <strong class="vermilion">0.66 MAE</strong> even with the referee blacked out, at <strong>$0.35</strong> per match.
      </p>
      <p>
        Between them, single-prefill System-1 models (<span class="mono">gemini-decision-1</span> / Jev) fail as wide-video scorers yet excel as <span class="mono">$0.00016</span> offline auto-labelers.
      </p>
    </div>
  </div>

  <div class="folio">
    <span class="brand-mark">
      <svg viewBox="0 0 128 128" fill="none"><path fill="#111111" fill-rule="evenodd" d="M 64.0 4.0 L 124.0 64.0 L 64.0 124.0 L 4.0 64.0 Z M 64.0 23.4 L 23.4 64.0 L 64.0 104.6 L 104.6 64.0 Z"/><path fill="#111111" d="M 64.0 33.62 L 94.38 64.0 L 76.64 81.74 L 66.94 72.04 L 74.98 64.0 L 54.3 43.32 Z"/><path fill="#111111" d="M 64.0 94.38 L 33.62 64.0 L 51.36 46.26 L 61.06 55.96 L 53.02 64.0 L 73.7 84.68 Z"/></svg>
      RollMetrics
    </span>
    <span>Calibration split only &middot; Issue #5 &middot; December 2026</span>
    <span class="pg">1 / 7</span>
  </div>
</section>

<!-- ======================== SLIDE 2: WHAT EACH APPROACH WATCHES ======================== -->
<section class="slide">
  <h2>What Each Approach Watches (and How It Is Validated)</h2>

  <div class="tufte-grid">
    <div>
      <table class="booktabs">
        <thead>
          <tr>
            <th>Approach</th>
            <th>Referee signal</th>
            <th>Athlete grappling</th>
            <th>Inference style</th>
            <th class="num">Cost / bout</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>1. Pure-CV Streaming</strong></td>
            <td>Primary (<span class="mono">RTMW-133</span> + <span class="mono">student_v2</span>)</td>
            <td>Pose FSM (<span class="mono">RTMPose-17</span>)</td>
            <td>Local ONNX + Bayes-L1 DP</td>
            <td class="num pine">$0.000</td>
          </tr>
          <tr>
            <td><strong>2. System-1 Decisions</strong></td>
            <td>Hand-crop bursts (Exp 1 &amp; 2A)</td>
            <td>20s mat clips (Exp 2B)</td>
            <td>Single prefill, 0 output tokens</td>
            <td class="num">$0.0001–0.004</td>
          </tr>
          <tr>
            <td><strong>3. Whole-Video VLM</strong></td>
            <td>Visible or masked</td>
            <td>Full masked video</td>
            <td>Single generative pass + FSM</td>
            <td class="num">$0.00–$0.073</td>
          </tr>
          <tr>
            <td><strong>4. Two-Pass Global-VAR</strong></td>
            <td>Used when visible</td>
            <td>14–26s zoomed clips</td>
            <td>Proposal + zoomed Neon VAR</td>
            <td class="num">$0.205</td>
          </tr>
          <tr>
            <td><strong>5. Agentic Consensus</strong></td>
            <td><strong>Optional</strong> (0.66 ref-masked)</td>
            <td>Full + 4 fps Carbon</td>
            <td>k=3 Neon + Carbon tie-breaker</td>
            <td class="num vermilion">$0.350</td>
          </tr>
        </tbody>
      </table>

      <p style="margin-top: 20px; font-size: 16px; color: var(--ink); max-width: 72ch;">
        <strong>Validation protocol.</strong> Ground-truth timelines are extracted via broadcast HUD OCR, cross-checked against federation brackets, and visually audited for corrupted clips (<span class="mono">audit_60_report.md</span>). Before any model sees a frame, solid <span class="mono">#000</span> blackout masks cover every score digit, athlete name, and clock (verified 0.0% pixel leakage).
      </p>
    </div>

    <div class="sidenote">
      <span class="sidenote-title">Ref-only vs. biomechanics</span>
      <p>
        Only <strong>Exp 1 &amp; 2A</strong> of System-1 look exclusively at referee hands.
      </p>
      <p>
        <strong>Pure-CV</strong> is referee-primary yet already couples opponent-masked athlete skeletons to block duplicate pins and illegal standing awards.
      </p>
      <p>
        <strong>VLM tiers (#3–#5)</strong> watch both athletes and referee; in the <em>Ref-Masked</em> ablation, the referee is blacked out completely to simulate gym sparring with no official.
      </p>
    </div>
  </div>

  <div class="folio">
    <span>RollMetrics &middot; Zero-leakage HUD blackout gate across all 5 model families</span>
    <span class="pg">2 / 7</span>
  </div>
</section>

<!-- ======================== SLIDE 3: PARETO FRONTIER ======================== -->
<section class="slide">
  <h2>Calibration Accuracy Versus API Cost (with 95% Confidence Intervals)</h2>

  <div class="tufte-grid">
    <div>
      {svg_full_pareto()}
    </div>

    <div class="sidenote">
      <span class="sidenote-title">Reading the frontier</span>
      <p>
        <strong>Pure-CV ($0.00)</strong> achieves <strong class="slate">1.20 LOVO MAE</strong> across all 254 calibration bouts and <strong class="pine">0.68 MAE</strong> on the 194 clean non-outlier bouts.
      </p>
      <p>
        <strong>Why all-254 sits at 1.20:</strong> 37 high-scoring <em>Bucket C</em> bouts account for <strong>33.9% of total error</strong>, where Pure-CV under-counts by <span class="mono vermilion">-4.43 pts</span> on missed chains and occluded raises.
      </p>
      <p>
        <strong>Ref-masked surprise:</strong> Agentic Consensus scores <strong class="vermilion">0.66 MAE</strong> with the referee hidden (90.0% winner acc, 62.5% exact), slightly beating its own ref-visible run (0.72) by trusting 3.0s grappling control directly.
      </p>
      <p>
        <strong>Local Gemma ($0.00)</strong> trails Pure-CV sharply at 2.68 MAE (27.3% winner accuracy).
      </p>
    </div>
  </div>

  <div class="folio">
    <span>Sources: hand_student_v2_report.json (n=254), calibration_51_summary.md (n=11–51), audit_60_report.json</span>
    <span class="pg">3 / 7</span>
  </div>
</section>

<!-- ======================== SLIDE 4: TUFTE SLOPEGRAPH (EXP 1) ======================== -->
<section class="slide">
  <h2>System-1 Decisions on 254 Human-Labeled Referee Hand Bursts</h2>

  <div class="tufte-grid-wide">
    <div>
      {svg_slopegraph()}
    </div>

    <div class="sidenote">
      <span class="sidenote-title">Fast, orthogonal second opinion</span>
      <p>
        Each burst sends up to 8 native hand crops in one high-resolution prefill call to <span class="mono">gemini-decision-1</span>: <strong>576 ms</strong> median latency, <strong>$0.00016</strong> per burst, zero generated text.
      </p>
      <p>
        <strong class="vermilion">Advantage recall jumps +10.8 pts:</strong> zero-shot Decision-1 catches <strong>91.9%</strong> of open-palm advantages versus <span class="mono">student_v2</span>&rsquo;s <strong>81.1%</strong>.
      </p>
      <p>
        <strong class="pine">28% less ranking error:</strong> blending <span class="mono">0.65 v2 + 0.35 d1</span> raises Points-vs-NonPoints AUROC from <strong>0.954 to 0.967</strong>. Escalating only the 29.1% most uncertain bursts (<span class="mono">&tau;=0.65</span>) captures the F1 gain at <strong>$0.00005</strong>/burst.
      </p>
      <p>
        <strong>Prompting rule:</strong> forced multi-way <span class="mono">choice</span> (0.895 AUROC) beat binary <span class="mono">noul</span> (0.801) by nearly 10 points.
      </p>
    </div>
  </div>

  <div class="folio">
    <span>Benchmark: knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl &middot; 1/254 safety-filter false positive (0.4%)</span>
    <span class="pg">4 / 7</span>
  </div>
</section>

<!-- ======================== SLIDE 5: SMALL MULTIPLES (REAL HAND CROPS) ======================== -->
<section class="slide">
  <h2>Four Real Calibration Bursts: Where Decision-1 Helps and Where Local CV Wins</h2>

  <div class="multiples">
    <div class="multiple">
      <div class="multiple-head">
        <span class="title">A. Clean two-point raise (both agree)</span>
        <span class="gt">Human: two (2 pts)</span>
      </div>
      <img src="../assets/decision_eval/ex1_both_right.jpg" alt="Clean two-point referee hand sequence" />
      <div class="prob-row">
        <span class="mono">student_v2</span>
        <div class="bar-track"><div class="bar-fill" style="width:94%; background:var(--pine);"></div></div>
        <span class="mono">pts 94% &middot; two 93%</span>
      </div>
      <div class="prob-row">
        <span class="mono">decision-1</span>
        <div class="bar-track"><div class="bar-fill" style="width:95%; background:var(--pine);"></div></div>
        <span class="mono">pts 95% &middot; two 84%</span>
      </div>
    </div>

    <div class="multiple">
      <div class="multiple-head">
        <span class="title">B. Decision-1 catches missed advantage</span>
        <span class="gt">Human: advantage</span>
      </div>
      <img src="../assets/decision_eval/ex2_d1_catches_adv.jpg" alt="Open-palm advantage referee hand sequence" />
      <div class="prob-row">
        <span class="mono">student_v2</span>
        <div class="bar-track"><div class="bar-fill" style="width:13%; background:var(--muted);"></div></div>
        <span class="mono vermilion">adv 13% &middot; other 84%</span>
      </div>
      <div class="prob-row">
        <span class="mono">decision-1</span>
        <div class="bar-track"><div class="bar-fill" style="width:85%; background:var(--pine);"></div></div>
        <span class="mono pine">adv 85% &middot; pts 3%</span>
      </div>
    </div>

    <div class="multiple">
      <div class="multiple-head">
        <span class="title">C. Decision-1 vetoes empty crop false positive</span>
        <span class="gt">Human: hand_not_visible</span>
      </div>
      <img src="../assets/decision_eval/ex3_d1_stops_fp.jpg" alt="Empty torso crop with no referee hand visible" />
      <div class="prob-row">
        <span class="mono">student_v2</span>
        <div class="bar-track"><div class="bar-fill" style="width:45%; background:var(--vermilion);"></div></div>
        <span class="mono vermilion">pts 45% &middot; two 91% (FP)</span>
      </div>
      <div class="prob-row">
        <span class="mono">decision-1</span>
        <div class="bar-track"><div class="bar-fill" style="width:62%; background:var(--pine);"></div></div>
        <span class="mono pine">unusable 62% &middot; pts 2%</span>
      </div>
    </div>

    <div class="multiple">
      <div class="multiple-head">
        <span class="title">D. Local student_v2 wins blurry finger count</span>
        <span class="gt">Human: three (3 pts)</span>
      </div>
      <img src="../assets/decision_eval/ex4_v2_beats_d1_fingers.jpg" alt="Blurry three-finger referee hand sequence" />
      <div class="prob-row">
        <span class="mono">student_v2</span>
        <div class="bar-track"><div class="bar-fill" style="width:99%; background:var(--pine);"></div></div>
        <span class="mono pine">pts 76% &middot; three 99%</span>
      </div>
      <div class="prob-row">
        <span class="mono">decision-1</span>
        <div class="bar-track"><div class="bar-fill" style="width:34%; background:var(--vermilion);"></div></div>
        <span class="mono vermilion">two 42% / three 34%</span>
      </div>
    </div>
  </div>

  <div class="folio">
    <span>Unaltered 6-frame native crop strips from docs/assets/decision_eval/ &middot; Bar length shows probability on the target class</span>
    <span class="pg">5 / 7</span>
  </div>
</section>

<!-- ======================== SLIDE 6: 20-BOUT ZERO-ZERO CONTROL DOT PLOT ======================== -->
<section class="slide">
  <h2>Why System-1 Fails on Wide 20-Second Video: The 0-0 Control Test</h2>

  <div class="tufte-grid">
    <div>
      {svg_20bout_control(per_bout)}
    </div>

    <div class="sidenote">
      <span class="sidenote-title">Calibration breaks under summation</span>
      <p>
        We sliced 20 masked matches (10 high-scoring Bucket C, 5 low-scoring Clean, and 5 <strong>0-0 controls</strong>) into 368 twenty-second clips (1.4s median, <strong>$0.0037</strong> per full match).
      </p>
      <p>
        <strong class="vermilion">The 0-0 control failure:</strong> quiet grappling still receives ~0.25 residual non-zero probability per clip. Summed across 20 windows, Decision-1 predicts a mean of <strong class="vermilion">17.5 points on 0-0 matches</strong>, virtually identical to Bucket C (18.1).
      </p>
      <p>
        <strong>Hard argmax</strong> suppresses 0-0 noise (mean 0.4 pts) yet misses almost all Bucket C scoring (mean 2.9 vs 15.9 true).
      </p>
      <p>
        <strong>End-to-end bout MAE (Exp 2A):</strong> post-hoc hand-crop blending improved Clean bouts slightly (0.435 &rarr; 0.413) while worsening Bucket C (2.65 &rarr; 2.80).
      </p>
    </div>
  </div>

  <div class="folio">
    <span>Experiment 2B (368 masked 640p 2 fps clips, r = 0.30 vs Pure-CV r = 0.62; window ranking AUROC = 0.758)</span>
    <span class="pg">6 / 7</span>
  </div>
</section>

<!-- ======================== SLIDE 7: COMPARATIVE SYNTHESIS & UNIFIED STACK ======================== -->
<section class="slide">
  <h2>Comparative Strengths, Weaknesses, and Unified Production Stack</h2>

  <div style="flex: 1; display: flex; flex-direction: column; justify-content: space-between; margin-top: 8px;">
    <table class="booktabs" style="font-size: 14.5px;">
      <thead>
        <tr>
          <th style="width: 22%;">Approach</th>
          <th style="width: 39%;">Core strength</th>
          <th style="width: 39%;">Primary weakness</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>1. Pure-CV Streaming</strong><br /><span class="mono pine">$0.00 &middot; live</span></td>
          <td>Zero API cost; <strong>0.68 MAE</strong> on clean bouts; <strong>87.5%</strong> finger count; zero-shot federation transfer (1.24 LOFO).</td>
          <td>Under-counts high-scoring Bucket C chains by <strong>-4.4 pts</strong>; weaker on advantages (81.1%) and occluded refs.</td>
        </tr>
        <tr>
          <td><strong>2. System-1 Decisions</strong><br /><span class="mono">$0.00016 / burst</span></td>
          <td><strong>575 ms</strong> calibrated probabilities; <strong>91.9%</strong> advantage recall; cuts hybrid hand AUROC error by 28%.</td>
          <td>Trails <span class="mono">student_v2</span> on blurry finger counts (74.1%); 17.5 fake expected pts on 0-0 wide video; 0.4% safety blocks.</td>
        </tr>
        <tr>
          <td><strong>3. Whole-Video VLM</strong><br /><span class="mono">$0.01–$0.073</span></td>
          <td>Single cloud call (Neon <strong>0.91 MAE</strong>); generates timestamped coaching breakdowns alongside the score.</td>
          <td>Single pass misses tight 3.0s hold borders; local Gemma ($0) trails Pure-CV heavily (2.68 MAE).</td>
        </tr>
        <tr>
          <td><strong>4. Two-Pass Global-VAR</strong><br /><span class="mono">$0.205 / bout</span></td>
          <td><strong>0.82 MAE</strong> and <strong>87.5%</strong> winner accuracy with zoomed 14–26s verification clips per exchange.</td>
          <td>Degrades when the referee is hidden (0.82 &rarr; 1.27 MAE); slower multi-clip orchestration.</td>
        </tr>
        <tr>
          <td><strong>5. Agentic Consensus</strong><br /><span class="mono vermilion">$0.35 / bout</span></td>
          <td>Highest accuracy ceiling (<strong>0.66 MAE ref-masked</strong>, 90% winner, 62.5% exact) purely from grappling biomechanics.</td>
          <td>Highest API cost ($0.35) and 30–60s+ latency; unsuitable for live streaming or large unpaid archives.</td>
        </tr>
      </tbody>
    </table>

    <div class="stage-row">
      <div class="stage-item">
        <h3>I. Default &amp; Live (<span class="mono pine">$0.00</span>)</h3>
        <p>Run <strong>Pure-CV Streaming</strong> on every <span class="mono">/ws/live</span> feed and uploaded match. Fix Bucket C upstream via <span class="mono">feature_extractor</span> + Pillar 4 recall.</p>
      </div>
      <div class="stage-item">
        <h3>II. Offline Teacher (<span class="mono">$0.00016</span>/burst)</h3>
        <p>Run <strong>gemini-decision-1 / Jev</strong> offline over <span class="mono">venue_scan_v1</span> crops to label advantages and unusable negatives, distilling gains into <span class="mono">student_v2</span>.</p>
      </div>
      <div class="stage-item">
        <h3>III. Escalation (<span class="mono vermilion">$0.07–$0.35</span>)</h3>
        <p>Route referee-occluded matches, coaching film study, and high-action Bucket C audits to <strong>Neon / Agentic Consensus</strong> for System-2 3.0s verification.</p>
      </div>
    </div>
  </div>

  <div class="folio">
    <span>RollMetrics &middot; Compiled report: benchmarks/scoreboard_v2/decision1_calibration_report.json</span>
    <span class="pg">7 / 7</span>
  </div>
</section>

</div>

<div class="nav-hint">Arrow keys to step slides &middot; Cmd+P for PDF</div>

<script>
  const slides = Array.from(document.querySelectorAll('.slide'));
  let cur = 0;
  function go(idx) {{
    cur = Math.max(0, Math.min(slides.length - 1, idx));
    slides[cur].scrollIntoView({{ behavior: 'smooth', block: 'center' }});
  }}
  window.addEventListener('keydown', (e) => {{
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown' || e.key === 'PageDown' || e.key === ' ') {{
      e.preventDefault(); go(cur + 1);
    }} else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp' || e.key === 'PageUp') {{
      e.preventDefault(); go(cur - 1);
    }}
  }});
</script>
</body>
</html>
"""


def main() -> None:
    html = build_html()
    assert "\u2014" not in html, "Em-dash found in generated deck HTML!"
    OUT_HTML.write_text(html)
    print(f"Wrote {OUT_HTML} ({len(html):,} chars)")


if __name__ == "__main__":
    main()
