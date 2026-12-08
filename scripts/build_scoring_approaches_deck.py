"""Generate the visual-first Tufte RollMetrics slide deck (8 slides).

Combines clean Tufte box diagrams, real annotated dataset frames, and crisp performance plots:
  - Slide 1: Cover + high-level system box diagram
  - Slide 2: Real 4-stage CV walkthrough (Segmentation -> Person ID -> Selective Pose -> Hand Burst)
  - Slide 3: Dataset gallery (6 real masked matches across CBJJ, IBJJF, and Smoothcomp)
  - Slide 4: 5-stage Pure-CV streaming cascade box diagram
  - Slide 5: Performance Plots I (Pareto MAE vs. Cost + 254-bout Calibration Error Breakdown)
  - Slide 6: Performance Plots II (254-burst System-1 Slopegraph + 20-bout 0-0 Control Dot Plot)
  - Slide 7: Four real calibration hand bursts (hand_student_v2 vs. gemini-decision-1)
  - Slide 8: Concise strengths/weaknesses matrix + 3-tier production stack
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


def svg_system_overview() -> str:
    """Clean, airy Tufte box-and-arrow diagram of the RollMetrics scoring landscape (Slide 1)."""
    w, h = 1152, 340
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" role="img" aria-label="System overview box diagram from masked video to verified IBJJF score">',
        (
            '<defs>'
            f'<marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
            f'<path d="M 0 1 L 9 5 L 0 9 z" fill="{INK}"/></marker>'
            f'<marker id="arr-m" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
            f'<path d="M 0 1 L 9 5 L 0 9 z" fill="{MUTED}"/></marker>'
            '</defs>'
        ),
    ]

    def box(x: float, y: float, bw: float, bh: float, title: str, sub: str, stroke: str = INK, sw: float = 1.2, accent: str | None = None) -> str:
        tcol = accent or INK
        return (
            f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" fill="{PAPER}" stroke="{stroke}" stroke-width="{sw}"/>'
            f'<text x="{x + bw / 2:.1f}" y="{y + bh / 2 - 6:.1f}" text-anchor="middle" '
            f'font-family="EB Garamond, Georgia, serif" font-size="18" font-weight="600" fill="{tcol}">{title}</text>'
            f'<text x="{x + bw / 2:.1f}" y="{y + bh / 2 + 16:.1f}" text-anchor="middle" '
            f'font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{sub}</text>'
        )

    parts.append(box(12, 118, 200, 92, "HUD-Masked Video", "100% #000 blackout", INK, 1.3))
    parts.append(box(290, 22, 370, 82, "1. Pure-CV Streaming Cascade", "$0.00 / bout · 0.68 MAE clean · live", PINE, 1.5, PINE))
    parts.append(box(290, 124, 370, 82, "2. System-1 Hand Decisions", "$0.00016 / burst · 575 ms · Jev / Decision-1", SLATE_BLUE, 1.3, SLATE_BLUE))
    parts.append(box(290, 226, 370, 82, "3–5. Cloud VLM Reasoning", "$0.07–$0.35 / bout · 0.66 MAE ref-masked", VERMILION, 1.3, VERMILION))
    parts.append(box(738, 118, 186, 92, "IBJJF v6.1 Rules", "3.0s hold · DP decode", INK, 1.3))
    parts.append(box(972, 118, 168, 92, "Match Score", "vs. HUD OCR GT", INK, 1.6))

    parts.append(f'<path d="M 212 164 L 252 164 L 252 63 L 288 63" fill="none" stroke="{INK}" stroke-width="1.2" marker-end="url(#arr)"/>')
    parts.append(f'<line x1="212" y1="164" x2="288" y2="164" stroke="{INK}" stroke-width="1.2" marker-end="url(#arr)"/>')
    parts.append(f'<path d="M 252 164 L 252 267 L 288 267" fill="none" stroke="{INK}" stroke-width="1.2" marker-end="url(#arr)"/>')
    parts.append(f'<path d="M 660 63 L 698 63 L 698 164 L 736 164" fill="none" stroke="{INK}" stroke-width="1.2" marker-end="url(#arr)"/>')
    parts.append(f'<line x1="660" y1="164" x2="736" y2="164" stroke="{MUTED}" stroke-width="1.1" stroke-dasharray="4,3" marker-end="url(#arr-m)"/>')
    parts.append(f'<path d="M 660 267 L 698 267 L 698 164" fill="none" stroke="{INK}" stroke-width="1.2"/>')
    parts.append(f'<line x1="924" y1="164" x2="970" y2="164" stroke="{INK}" stroke-width="1.3" marker-end="url(#arr)"/>')

    parts.append(f'<path d="M 475 124 L 475 106" fill="none" stroke="{SLATE_BLUE}" stroke-width="1.2" stroke-dasharray="3,2" marker-end="url(#arr-m)"/>')
    parts.append(f'<text x="486" y="118" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="13.5" fill="{SLATE_BLUE}">offline distillation</text>')
    parts.append(f'<text x="1056" y="232" text-anchor="middle" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="14" fill="{MUTED}">254 calibration bouts</text>')
    parts.append(f'<text x="112" y="232" text-anchor="middle" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="14" fill="{MUTED}">0.0% HUD leakage</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_cascade_architecture() -> str:
    """Clean Tufte box-and-arrow diagram of the 5-stage Pure-CV Streaming Cascade (Slide 4)."""
    w, h = 1152, 420
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" role="img" aria-label="Five-stage Pure-CV streaming cascade architecture box diagram">',
        (
            '<defs>'
            f'<marker id="a1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
            f'<path d="M 0 1 L 9 5 L 0 9 z" fill="{INK}"/></marker>'
            f'<marker id="a-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
            f'<path d="M 0 1 L 9 5 L 0 9 z" fill="{VERMILION}"/></marker>'
            f'<marker id="a-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
            f'<path d="M 0 1 L 9 5 L 0 9 z" fill="{PINE}"/></marker>'
            '</defs>'
        ),
    ]

    def node(x: float, y: float, bw: float, bh: float, step: str, title: str, detail: str, stroke: str = INK, tcol: str = INK) -> str:
        return (
            f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" fill="{PAPER}" stroke="{stroke}" stroke-width="1.3"/>'
            f'<text x="{x + 12}" y="{y + 20}" font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{step}</text>'
            f'<text x="{x + 12}" y="{y + 44}" font-family="EB Garamond, Georgia, serif" font-size="18.5" font-weight="600" fill="{tcol}">{title}</text>'
            f'<text x="{x + 12}" y="{y + 66}" font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{detail}</text>'
        )

    parts.append(node(8, 152, 168, 86, "STAGE 1", "Segmentation", "YOLO26s-seg masks", INK))
    parts.append(node(214, 152, 180, 86, "STAGE 2", "Person ID", "BoT-SORT · REF / A / B", INK))
    parts.append(f'<line x1="176" y1="195" x2="212" y2="195" stroke="{INK}" stroke-width="1.3" marker-end="url(#a1)"/>')

    parts.append(f'<path d="M 394 195 L 424 195 L 424 88 L 452 88" fill="none" stroke="{VERMILION}" stroke-width="1.4" marker-end="url(#a-r)"/>')
    parts.append(f'<path d="M 424 195 L 424 302 L 452 302" fill="none" stroke="{PINE}" stroke-width="1.4" marker-end="url(#a-g)"/>')
    parts.append(f'<text x="454" y="28" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="16" font-weight="600" fill="{VERMILION}">Referee Gesture Branch (primary signal)</text>')
    parts.append(f'<text x="454" y="242" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="16" font-weight="600" fill="{PINE}">Athlete Grappling Branch (legality &amp; context)</text>')

    parts.append(node(454, 44, 196, 86, "STAGE 3A", "Referee Pose", "RTMW-133 · arm raise", VERMILION, VERMILION))
    parts.append(node(688, 44, 212, 86, "STAGE 4", "Zoomed Hand Read", "hand_student_v2 (87.5%)", VERMILION, VERMILION))
    parts.append(f'<line x1="650" y1="88" x2="686" y2="88" stroke="{VERMILION}" stroke-width="1.3" marker-end="url(#a-r)"/>')

    parts.append(node(454, 258, 196, 86, "STAGE 3B", "Athlete Pose", "Masked RTMPose-17", PINE, PINE))
    parts.append(node(688, 258, 212, 86, "STATE GRAPH", "IBJJF Positions", "9 states · 3.0s hold", PINE, PINE))
    parts.append(f'<line x1="650" y1="302" x2="686" y2="302" stroke="{PINE}" stroke-width="1.3" marker-end="url(#a-g)"/>')

    parts.append(f'<path d="M 900 88 L 928 88 L 928 195 L 952 195" fill="none" stroke="{INK}" stroke-width="1.3" marker-end="url(#a1)"/>')
    parts.append(f'<path d="M 900 302 L 928 302 L 928 195" fill="none" stroke="{INK}" stroke-width="1.3"/>')

    parts.append(node(954, 144, 190, 102, "STAGE 5", "Temporal DP", "1D TCN + Bayes-L1", INK, INK))
    parts.append(f'<text x="966" y="232" font-family="Source Code Pro, monospace" font-size="12" fill="{PINE}">$0.00 · pts_A - pts_B</text>')

    parts.append(f'<line x1="8" y1="382" x2="1144" y2="382" stroke="{RULE}" stroke-width="0.75"/>')
    parts.append(f'<text x="8" y="404" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="14.5" fill="{MUTED}">Runs on cached features.npz in milliseconds on CPU, or live over /ws/live at $0.00 API cost. Adjacent mats are rejected at Stage 2.</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_pareto_panel() -> str:
    """Left panel of Slide 5: Pareto Frontier with 95% CI whiskers."""
    w, h = 610, 420
    ml, mr, mt, mb = 56, 152, 32, 54
    pw, ph = w - ml - mr, h - mt - mb

    def cx(cost: float) -> float:
        if cost <= 0.00001:
            return ml
        lo, hi = math.log10(0.004), math.log10(0.45)
        frac = (math.log10(cost) - lo) / (hi - lo)
        return ml + (0.14 + 0.86 * max(0.0, min(1.0, frac))) * pw

    def cy(mae: float) -> float:
        return mt + (1.0 - mae / 4.0) * ph

    items = [
        ("Local Gemma", 0.0, 2.68, 1.55, 3.86, MUTED, 10, 4, "start", False),
        ("Pure-CV (all)", 0.0, 1.20, None, None, SLATE_BLUE, 10, 13, "start", False),
        ("Pure-CV (clean)", 0.0, 0.68, None, None, PINE, 10, 6, "start", True),
        ("Hydrogen", 0.010, 1.32, 0.64, 2.07, MUTED, 10, -10, "start", False),
        ("Neon (single)", 0.073, 0.91, 0.09, 2.09, INK, -8, -11, "end", False),
        ("Global-VAR", 0.205, 0.82, 0.51, 1.18, INK, -8, 17, "end", False),
        ("Consensus (vis)", 0.349, 0.72, 0.41, 1.05, INK, 10, -7, "start", False),
        ("Consensus (masked)", 0.359, 0.66, 0.35, 1.02, VERMILION, 10, 11, "start", True),
    ]

    frontier = [(0.0, 1.20), (0.073, 0.91), (0.205, 0.82), (0.359, 0.66)]
    f_d = " ".join(f"{'M' if i == 0 else 'L'} {cx(x):.1f} {cy(y):.1f}" for i, (x, y) in enumerate(frontier))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" role="img" aria-label="Pareto frontier of Points MAE with 95 percent CI versus API cost">',
        f'<line x1="{ml}" y1="{cy(1.0):.1f}" x2="{ml + pw}" y2="{cy(1.0):.1f}" stroke="{RULE_FAINT}" stroke-width="1"/>',
        f'<line x1="{ml}" y1="{cy(2.0):.1f}" x2="{ml + pw}" y2="{cy(2.0):.1f}" stroke="{RULE_FAINT}" stroke-width="1"/>',
        f'<line x1="{ml - 10}" y1="{cy(3.86):.1f}" x2="{ml - 10}" y2="{cy(0.09):.1f}" stroke="{INK}" stroke-width="1"/>',
        f'<line x1="{cx(0.0):.1f}" y1="{mt + ph + 10}" x2="{cx(0.359):.1f}" y2="{mt + ph + 10}" stroke="{INK}" stroke-width="1"/>',
        f'<path d="{f_d}" fill="none" stroke="{VERMILION}" stroke-width="1.3" stroke-dasharray="3,3" opacity="0.8"/>',
    ]

    for yv in (0.66, 1.0, 2.0, 3.0, 3.86):
        yy = cy(yv)
        parts.append(f'<line x1="{ml - 14}" y1="{yy:.1f}" x2="{ml - 10}" y2="{yy:.1f}" stroke="{INK}" stroke-width="1"/>')
        lbl = f"{yv:.2f}" if yv in (0.66, 3.86) else f"{yv:.1f}"
        parts.append(f'<text x="{ml - 18}" y="{yy + 4:.1f}" text-anchor="end" font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{lbl}</text>')

    for xv, lbl in ((0.0, "$0"), (0.01, "$0.01"), (0.073, "$0.07"), (0.205, "$0.21"), (0.359, "$0.36")):
        xx = cx(xv)
        parts.append(f'<line x1="{xx:.1f}" y1="{mt + ph + 10}" x2="{xx:.1f}" y2="{mt + ph + 15}" stroke="{INK}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{mt + ph + 31}" text-anchor="middle" font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{lbl}</text>')

    parts.append(f'<text x="{ml - 10}" y="{mt - 12}" font-family="EB Garamond, Georgia, serif" font-size="16" font-weight="600" fill="{INK}">A. Accuracy vs. Cost (95% CI)</text>')
    parts.append(f'<text x="{ml + pw * 0.50:.1f}" y="{mt + ph + 49}" text-anchor="middle" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="13.5" fill="{MUTED}">Mean API cost per match (USD, log scale)</text>')

    for label, xv, yv, lo, hi, col, dx, dy, anchor, hollow in items:
        xx, yy = cx(xv), cy(yv)
        if lo is not None and hi is not None:
            parts.append(f'<line x1="{xx:.1f}" y1="{cy(hi):.1f}" x2="{xx:.1f}" y2="{cy(lo):.1f}" stroke="{col}" stroke-width="1" opacity="0.5"/>')
            parts.append(f'<line x1="{xx - 3:.1f}" y1="{cy(hi):.1f}" x2="{xx + 3:.1f}" y2="{cy(hi):.1f}" stroke="{col}" stroke-width="1" opacity="0.5"/>')
            parts.append(f'<line x1="{xx - 3:.1f}" y1="{cy(lo):.1f}" x2="{xx + 3:.1f}" y2="{cy(lo):.1f}" stroke="{col}" stroke-width="1" opacity="0.5"/>')
        fill = PAPER if hollow else col
        parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.1" fill="{fill}" stroke="{col}" stroke-width="1.7"/>')
        fw = "600" if col in (VERMILION, PINE, SLATE_BLUE) else "400"
        parts.append(
            f'<text x="{xx + dx:.1f}" y="{yy + dy:.1f}" text-anchor="{anchor}" '
            f'paint-order="stroke" stroke="{PAPER}" stroke-width="4" stroke-linejoin="round" '
            f'font-family="EB Garamond, Georgia, serif" font-size="13.5" font-weight="{fw}" fill="{col if fw == "600" else INK}">'
            f'{label} <tspan font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{yv:.2f}</tspan></text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def svg_cohort_mae_bars() -> str:
    """Right panel of Slide 5: Pure-CV 254-bout calibration cohort error breakdown."""
    w, h = 510, 420
    ml, mr, mt, mb = 220, 56, 42, 54
    pw, ph = w - ml - mr, h - mt - mb

    # Real cohorts from audit_60_report.json & hand_student_v2_report.json
    rows = [
        ("Clean bouts (n=194)", 0.68, "42% of MAE", PINE),
        ("Zero-human venues (n=174)", 0.94, "unseen", SLATE_BLUE),
        ("All calibration LOVO (n=254)", 1.20, "overall", INK),
        ("Unseen federation (n=254)", 1.24, "zero-shot", INK),
        ("Bucket B: batch dump (n=7)", 2.57, "6% of MAE", MUTED),
        ("Bucket C: high-scoring (n=37)", 2.65, "34% of MAE", VERMILION),
        ("Bucket A: OCR-corrupt (n=13)", 3.35, "14% of MAE", MUTED),
    ]

    def bx(mae: float) -> float:
        return (mae / 3.6) * pw

    row_h = ph / len(rows)
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" role="img" aria-label="Horizontal bar chart of Pure-CV Points MAE across calibration cohorts">',
        f'<text x="4" y="20" font-family="EB Garamond, Georgia, serif" font-size="16" font-weight="600" fill="{INK}">B. Pure-CV Error Breakdown (254 Bouts)</text>',
        # Reference line at overall 1.20
        f'<line x1="{ml + bx(1.20):.1f}" y1="{mt}" x2="{ml + bx(1.20):.1f}" y2="{mt + ph}" stroke="{RULE}" stroke-width="1" stroke-dasharray="2,3"/>',
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="{INK}" stroke-width="1"/>',
        f'<line x1="{ml}" y1="{mt + ph + 8}" x2="{ml + bx(3.35):.1f}" y2="{mt + ph + 8}" stroke="{INK}" stroke-width="1"/>',
    ]

    for xv in (0.0, 1.0, 2.0, 3.0):
        xx = ml + bx(xv)
        parts.append(f'<line x1="{xx:.1f}" y1="{mt + ph + 8}" x2="{xx:.1f}" y2="{mt + ph + 13}" stroke="{INK}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{mt + ph + 28}" text-anchor="middle" font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{xv:.1f}</text>')
    parts.append(f'<text x="{ml + pw * 0.5:.1f}" y="{mt + ph + 46}" text-anchor="middle" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="13.5" fill="{MUTED}">Points MAE (lower is better)</text>')

    for idx, (label, val, note, col) in enumerate(rows):
        yc = mt + (idx + 0.5) * row_h
        bw = bx(val)
        fw = "600" if col in (VERMILION, PINE) else "400"
        parts.append(f'<text x="{ml - 10}" y="{yc + 4:.1f}" text-anchor="end" font-family="EB Garamond, Georgia, serif" font-size="14" font-weight="{fw}" fill="{col if fw == "600" else INK}">{label}</text>')
        parts.append(f'<rect x="{ml}" y="{yc - 7:.1f}" width="{bw:.1f}" height="14" fill="{col}" opacity="0.88"/>')
        parts.append(f'<text x="{ml + bw + 8:.1f}" y="{yc + 4:.1f}" font-family="Source Code Pro, monospace" font-size="12" font-weight="600" fill="{col}">{val:.2f}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def svg_slopegraph_compact() -> str:
    """Left panel of Slide 6: 254-burst System-1 Slopegraph."""
    w, h = 540, 420
    x1, x2, x3 = 166, 326, 466
    mt, mb = 64, 30
    ph = h - mt - mb

    def cy(pct: float) -> float:
        return mt + (1.0 - (pct - 40.0) / 60.0) * ph

    series = [
        ("Points AUROC", 95.4, 89.5, 96.7, PINE, 4, 17, 4),
        ("Advantage recall", 81.1, 91.9, 86.5, VERMILION, 4, -10, 9),
        ("2/3/4 fingers", 87.5, 74.1, 87.5, SLATE_BLUE, 4, 17, -6),
        ("5-way signal", 76.4, 63.4, 77.6, INK, 4, 17, 4),
        ("Unusable veto", 45.5, 41.8, 49.1, MUTED, 4, 17, 4),
    ]

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" role="img" aria-label="Slopegraph comparing hand_student_v2, gemini-decision-1, and hybrid blend">',
        f'<text x="4" y="18" font-family="EB Garamond, Georgia, serif" font-size="16" font-weight="600" fill="{INK}">A. 254 Human-Labeled Hand Bursts</text>',
        f'<text x="{x1}" y="44" text-anchor="middle" font-family="Source Code Pro, monospace" font-size="12" font-weight="600" fill="{INK}">student_v2</text>',
        f'<text x="{x2}" y="44" text-anchor="middle" font-family="Source Code Pro, monospace" font-size="12" font-weight="600" fill="{INK}">decision-1</text>',
        f'<text x="{x3}" y="44" text-anchor="middle" font-family="Source Code Pro, monospace" font-size="12" font-weight="600" fill="{INK}">hybrid</text>',
        f'<line x1="{x1}" y1="{mt}" x2="{x1}" y2="{h - mb}" stroke="{RULE_FAINT}" stroke-width="1"/>',
        f'<line x1="{x2}" y1="{mt}" x2="{x2}" y2="{h - mb}" stroke="{RULE_FAINT}" stroke-width="1"/>',
        f'<line x1="{x3}" y1="{mt}" x2="{x3}" y2="{h - mb}" stroke="{RULE_FAINT}" stroke-width="1"/>',
    ]

    for name, v1, v2, v3, col, dy1, dy2, dy3 in series:
        y1, y2, y3 = cy(v1), cy(v2), cy(v3)
        sw = 2.0 if col in (PINE, VERMILION) else 1.35
        parts.append(f'<polyline points="{x1},{y1:.1f} {x2},{y2:.1f} {x3},{y3:.1f}" fill="none" stroke="{col}" stroke-width="{sw}"/>')
        for xx, yy in ((x1, y1), (x2, y2), (x3, y3)):
            parts.append(f'<circle cx="{xx}" cy="{yy:.1f}" r="3.4" fill="{col}" stroke="{PAPER}" stroke-width="1"/>')
        parts.append(
            f'<text x="{x1 - 10}" y="{y1 + dy1:.1f}" text-anchor="end" font-family="EB Garamond, Georgia, serif" font-size="13.5" fill="{col if sw > 1.5 else INK}">'
            f'{name} <tspan font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{v1:.1f}</tspan></text>'
        )
        parts.append(
            f'<text x="{x2}" y="{y2 + dy2:.1f}" text-anchor="middle" paint-order="stroke" stroke="{PAPER}" stroke-width="4.5" '
            f'font-family="Source Code Pro, monospace" font-size="12" font-weight="600" fill="{col}">{v2:.1f}%</text>'
        )
        parts.append(
            f'<text x="{x3 + 10}" y="{y3 + dy3:.1f}" text-anchor="start" paint-order="stroke" stroke="{PAPER}" stroke-width="4" '
            f'font-family="Source Code Pro, monospace" font-size="12" font-weight="600" fill="{col}">{v3:.1f}%</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def svg_20bout_compact(per_bout: list[dict]) -> str:
    """Right panel of Slide 6: 20-bout 0-0 Control Dot Plot."""
    w, h = 580, 420
    ml, mr, mt, mb = 148, 22, 54, 42
    pw, ph = w - ml - mr, h - mt - mb

    c_bouts = sorted([b for b in per_bout if b["group"] == "bucket_c"], key=lambda x: -x["gt_tot"])
    cl_nz = sorted([b for b in per_bout if b["group"] == "clean" and b["gt_tot"] > 0], key=lambda x: -x["gt_tot"])
    cl_z = [b for b in per_bout if b["group"] == "clean" and b["gt_tot"] == 0]
    ordered = c_bouts + cl_nz + cl_z

    def cx(pts: float) -> float:
        return ml + (pts / 30.0) * pw

    row_h = ph / (len(ordered) + 1.4)

    def short_id(mid: str) -> str:
        if "SEQ03RpW5_I_" in mid:
            return "SEQ03_" + mid.split("_")[-1]
        toks = mid.split("_")
        return f"{toks[-2][:5]}_{toks[-1]}"

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" role="img" aria-label="20-bout dot plot exposing Decision-1 expected points on 0-0 controls">',
        f'<text x="4" y="18" font-family="EB Garamond, Georgia, serif" font-size="16" font-weight="600" fill="{INK}">B. Wide 20s Video Test (20 Bouts, 368 Clips)</text>',
        f'<circle cx="{ml}" cy="39" r="3.8" fill="{INK}"/>',
        f'<text x="{ml + 8}" y="43" font-family="EB Garamond, Georgia, serif" font-size="13" fill="{INK}">GT</text>',
        f'<circle cx="{ml + 44}" cy="39" r="3.6" fill="{PAPER}" stroke="{SLATE_BLUE}" stroke-width="1.6"/>',
        f'<text x="{ml + 52}" y="43" font-family="EB Garamond, Georgia, serif" font-size="13" fill="{SLATE_BLUE}">Pure-CV</text>',
        f'<circle cx="{ml + 120}" cy="39" r="3.8" fill="{VERMILION}"/>',
        f'<text x="{ml + 128}" y="43" font-family="EB Garamond, Georgia, serif" font-size="13" fill="{VERMILION}">Decision-1 sum E[pts]</text>',
    ]

    for xv in (0, 10, 20, 30):
        xx = cx(xv)
        parts.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" stroke="{RULE_FAINT}" stroke-width="1"/>')
        parts.append(f'<line x1="{xx:.1f}" y1="{mt + ph + 3}" x2="{xx:.1f}" y2="{mt + ph + 8}" stroke="{INK}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{mt + ph + 22}" text-anchor="middle" font-family="Source Code Pro, monospace" font-size="12" fill="{MUTED}">{xv}</text>')
    parts.append(f'<line x1="{cx(0):.1f}" y1="{mt + ph + 3}" x2="{cx(30):.1f}" y2="{mt + ph + 3}" stroke="{INK}" stroke-width="1"/>')
    parts.append(f'<text x="{ml + pw}" y="{mt + ph + 37}" text-anchor="end" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="13" fill="{MUTED}">Total match points</text>')

    y_cur = mt + 8
    for idx, b in enumerate(ordered):
        if idx == 10:
            y_cur += 8
            parts.append(f'<line x1="6" y1="{y_cur - 8:.1f}" x2="{ml + pw}" y2="{y_cur - 8:.1f}" stroke="{RULE}" stroke-width="0.7" stroke-dasharray="2,2"/>')
        elif idx == 15:
            y_cur += 8
            parts.append(f'<line x1="6" y1="{y_cur - 8:.1f}" x2="{ml + pw}" y2="{y_cur - 8:.1f}" stroke="{VERMILION}" stroke-width="0.7" stroke-dasharray="2,2" opacity="0.5"/>')

        yy = y_cur
        gt_x, cv_x, exp_x = cx(b["gt_tot"]), cx(b["cv_tot"]), cx(b["sum_exp_pts"])
        is_zero = b["gt_tot"] == 0
        if is_zero:
            parts.append(f'<line x1="{gt_x:.1f}" y1="{yy:.1f}" x2="{exp_x:.1f}" y2="{yy:.1f}" stroke="{VERMILION}" stroke-width="1.2" opacity="0.55"/>')
        else:
            parts.append(f'<line x1="{min(gt_x, cv_x):.1f}" y1="{yy:.1f}" x2="{max(gt_x, cv_x):.1f}" y2="{yy:.1f}" stroke="{RULE}" stroke-width="1.1"/>')

        lbl_col = VERMILION if is_zero else MUTED
        tag = " (0-0)" if is_zero else ""
        parts.append(f'<text x="{ml - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="Source Code Pro, monospace" font-size="12" fill="{lbl_col}">{short_id(b["mid"])}{tag}</text>')
        parts.append(f'<circle cx="{exp_x:.1f}" cy="{yy:.1f}" r="3.4" fill="{VERMILION}" stroke="{PAPER}" stroke-width="0.7"/>')
        parts.append(f'<circle cx="{cv_x:.1f}" cy="{yy:.1f}" r="3.3" fill="{PAPER}" stroke="{SLATE_BLUE}" stroke-width="1.5"/>')
        parts.append(f'<circle cx="{gt_x:.1f}" cy="{yy:.1f}" r="3.4" fill="{INK}"/>')
        y_cur += row_h

    y_zmid = mt + 8 + 17 * row_h + 16
    parts.append(f'<text x="{cx(21.8):.1f}" y="{y_zmid + 4:.1f}" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="13.5" fill="{VERMILION}">17.5 avg on 0-0</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_html() -> str:
    rep = json.loads(REPORT_PATH.read_text())
    per_bout = rep["exp2b_masked_video_windows_20_bouts"]["per_bout"]

    gallery_items = [
        ("gallery_1.jpg", "Brasilia IO (No-Gi)", "CBJJ top mask · +2 raise · GT 0-17"),
        ("gallery_2.jpg", "Charlotte Fall IO (Gi)", "IBJJF top mask · +3 raise · GT 15-2"),
        ("gallery_3.jpg", "PBJJF Bilbao Open (No-Gi)", "Smoothcomp bottom mask · +2 · GT 3-19"),
        ("gallery_4.jpg", "Brasilia IO (No-Gi)", "CBJJ top mask · +4 mount · GT 10-0"),
        ("gallery_5.jpg", "Charlotte Fall IO (Gi)", "IBJJF top mask · +3 pass · GT 9-0"),
        ("gallery_6.jpg", "Brasilia IO (No-Gi)", "CBJJ top mask · +3 pass · GT 8-0"),
    ]
    gallery_html = "\n".join(
        f"""    <div class="gal-item">
      <img src="../assets/dataset_gallery/{fn}" alt="{title}: {cap}" />
      <div class="gal-cap"><strong>{title}</strong><span class="sub">{cap}</span></div>
    </div>"""
        for fn, title, cap in gallery_items
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>RollMetrics: Video-to-BJJ Scoring Cascade &amp; Approaches</title>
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
  ::selection {{ background: #EFE8D2; color: var(--ink); }}

  html, body {{
    background: var(--desk);
    color: var(--ink);
    font-family: 'EB Garamond', 'ETBook', Georgia, serif;
    font-size: 16px;
    line-height: 1.45;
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

  h1 {{
    font-family: 'EB Garamond', Georgia, serif;
    font-size: 46px;
    font-weight: 500;
    line-height: 1.08;
    letter-spacing: -0.015em;
  }}

  h2 {{
    font-family: 'EB Garamond', Georgia, serif;
    font-size: 30px;
    font-weight: 500;
    line-height: 1.15;
    letter-spacing: -0.01em;
    padding-bottom: 10px;
    border-bottom: 0.75px solid var(--rule);
  }}

  h3 {{
    font-family: 'EB Garamond', Georgia, serif;
    font-size: 18px;
    font-weight: 600;
    margin-bottom: 3px;
  }}

  .lead {{
    font-size: 19px;
    font-style: italic;
    color: var(--muted);
    margin-top: 8px;
  }}

  .mono {{
    font-family: 'Source Code Pro', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 13px;
  }}

  .vermilion {{ color: var(--vermilion); }}
  .pine {{ color: var(--pine); }}
  .slate {{ color: var(--slate); }}

  /* Slide 2: 2x2 CV stages */
  .stage-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    column-gap: 36px;
    row-gap: 18px;
    flex: 1;
    margin-top: 16px;
    align-content: start;
  }}

  .stage-panel img {{
    width: 100%;
    height: 202px;
    object-fit: cover;
    display: block;
    border: 0.75px solid var(--rule);
    background: #111;
  }}

  .stage-cap {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-top: 6px;
    font-size: 15.5px;
  }}

  .stage-cap .sub {{
    font-family: 'Source Code Pro', monospace;
    font-size: 12.5px;
    color: var(--muted);
  }}

  /* Slide 3: 3x2 Dataset gallery */
  .gallery-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    column-gap: 24px;
    row-gap: 18px;
    flex: 1;
    margin-top: 16px;
    align-content: start;
  }}

  .gal-item img {{
    width: 100%;
    height: 184px;
    object-fit: cover;
    display: block;
    border: 0.75px solid var(--rule);
    background: #111;
  }}

  .gal-cap {{
    margin-top: 6px;
    font-size: 15px;
    line-height: 1.32;
  }}

  .gal-cap strong {{ display: block; color: var(--ink); }}
  .gal-cap .sub {{
    font-family: 'Source Code Pro', monospace;
    font-size: 12px;
    color: var(--muted);
  }}

  /* Slides 5 & 6: clean 2-panel side-by-side Tufte plots */
  .two-plots {{
    display: grid;
    grid-template-columns: 610px 1fr;
    gap: 32px;
    align-items: center;
    flex: 1;
    margin-top: 10px;
  }}

  .two-plots-eq {{
    display: grid;
    grid-template-columns: 540px 1fr;
    gap: 32px;
    align-items: center;
    flex: 1;
    margin-top: 10px;
  }}

  .plot-caption {{
    margin-top: 6px;
    font-size: 14.5px;
    font-style: italic;
    color: var(--muted);
    line-height: 1.38;
  }}

  /* Slide 7: 4 hand-crop small multiples */
  .multiples {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    column-gap: 44px;
    row-gap: 20px;
    flex: 1;
    margin-top: 16px;
    align-content: start;
  }}

  .multiple {{
    border-top: 0.75px solid var(--rule);
    padding-top: 8px;
  }}

  .multiple-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 6px;
  }}

  .multiple-head .title {{ font-size: 16.5px; font-weight: 600; }}
  .multiple-head .gt {{ font-family: 'Source Code Pro', monospace; font-size: 12.5px; color: var(--muted); }}

  .multiple img {{
    width: 100%;
    height: 88px;
    object-fit: cover;
    display: block;
    border: 0.5px solid var(--rule);
    margin-bottom: 7px;
  }}

  .prob-row {{
    display: grid;
    grid-template-columns: 104px 1fr 180px;
    align-items: center;
    gap: 10px;
    font-size: 14px;
    margin-bottom: 4px;
  }}

  .bar-track {{ height: 6px; background: var(--rule-faint); position: relative; }}
  .bar-fill {{ height: 6px; position: absolute; left: 0; top: 0; }}

  .takeaway-line {{
    border-top: 0.75px solid var(--rule);
    padding-top: 10px;
    font-size: 16px;
    font-style: italic;
    color: var(--ink);
  }}

  /* Slide 8: booktabs + 3-box stack */
  table.booktabs {{
    width: 100%;
    border-collapse: collapse;
    font-size: 15.5px;
    margin-top: 8px;
  }}
  table.booktabs thead th {{
    text-align: left;
    font-weight: 600;
    font-style: italic;
    font-size: 14px;
    color: var(--muted);
    padding: 8px 10px;
    border-top: 1.4px solid var(--ink);
    border-bottom: 0.8px solid var(--ink);
  }}
  table.booktabs tbody td {{
    padding: 10px 10px;
    border-bottom: 0.6px solid var(--rule-faint);
    vertical-align: top;
    line-height: 1.35;
  }}
  table.booktabs tbody tr:last-child td {{ border-bottom: 1.4px solid var(--ink); }}

  .stack-row {{
    display: grid;
    grid-template-columns: 1fr 24px 1fr 24px 1fr;
    align-items: stretch;
    gap: 10px;
    margin-top: 18px;
  }}

  .stack-box {{
    border: 1px solid var(--ink);
    padding: 14px 18px;
    background: var(--paper);
  }}

  .stack-box p {{
    font-size: 14.5px;
    color: var(--muted);
    margin-top: 3px;
  }}

  .stack-arrow {{
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'Source Code Pro', monospace;
    font-size: 20px;
    color: var(--muted);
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

  .brand-mark svg {{ width: 14px; height: 14px; }}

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

<!-- ======================== SLIDE 1: COVER + SYSTEM BOX DIAGRAM ======================== -->
<section class="slide">
  <div>
    <h1>How RollMetrics Scores a BJJ Match</h1>
    <p class="lead">
      Blind-video IBJJF scoring verified against broadcast HUD OCR (100% solid scoreboard blackout).
    </p>
  </div>

  <div style="flex: 1; display: flex; align-items: center;">
    {svg_system_overview()}
  </div>

  <div class="folio">
    <span class="brand-mark">
      <svg viewBox="0 0 128 128" fill="none"><path fill="#111111" fill-rule="evenodd" d="M 64.0 4.0 L 124.0 64.0 L 64.0 124.0 L 4.0 64.0 Z M 64.0 23.4 L 23.4 64.0 L 64.0 104.6 L 104.6 64.0 Z"/><path fill="#111111" d="M 64.0 33.62 L 94.38 64.0 L 76.64 81.74 L 66.94 72.04 L 74.98 64.0 L 54.3 43.32 Z"/><path fill="#111111" d="M 64.0 94.38 L 33.62 64.0 L 51.36 46.26 L 61.06 55.96 L 53.02 64.0 L 73.7 84.68 Z"/></svg>
      RollMetrics
    </span>
    <span>Issue #5 &middot; Calibration Split Only &middot; December 2026</span>
    <span class="pg">1 / 8</span>
  </div>
</section>

<!-- ======================== SLIDE 2: REAL 4-STAGE CV WALKTHROUGH ======================== -->
<section class="slide">
  <h2>Inside the Pure-CV Cascade: Real Masked Match Frame</h2>

  <div class="stage-grid">
    <div class="stage-panel">
      <img src="../assets/cascade_stages/stage1_segmentation.jpg" alt="Stage 1 pixel segmentation masks on referee and both athletes" />
      <div class="stage-cap">
        <strong>1. Pixel Segmentation</strong>
        <span class="sub">YOLO26s-seg masks · HUD blacked out</span>
      </div>
    </div>

    <div class="stage-panel">
      <img src="../assets/cascade_stages/stage2_person_id.jpg" alt="Stage 2 persistent person IDs locking center referee and both athletes" />
      <div class="stage-cap">
        <strong>2. Person ID &amp; Role Lock</strong>
        <span class="sub">BoT-SORT · REF / ATH A / ATH B</span>
      </div>
    </div>

    <div class="stage-panel">
      <img src="../assets/cascade_stages/stage3_selective_pose.jpg" alt="Stage 3 selective skeletons on referee and both grappling athletes" />
      <div class="stage-cap">
        <strong>3. Selective Pose &amp; Annotation</strong>
        <span class="sub">RTMW-133 ref + masked RTMPose-17</span>
      </div>
    </div>

    <div class="stage-panel">
      <img src="../assets/cascade_stages/stage4_hand_read.jpg" alt="Stage 4 zoomed three-frame referee hand burst showing two fingers" />
      <div class="stage-cap">
        <strong>4. Zoomed Hand Burst &rarr; +2 Points</strong>
        <span class="sub">hand_student_v2 ONNX · 87.5% acc</span>
      </div>
    </div>
  </div>

  <div class="folio">
    <span>Real calibration bout KferX2roQCo_04530 @ t = 469.3s (+2 pts) &middot; Adjacent background referee cleanly rejected</span>
    <span class="pg">2 / 8</span>
  </div>
</section>

<!-- ======================== SLIDE 3: MULTI-VENUE DATASET GALLERY ======================== -->
<section class="slide">
  <h2>Dataset Gallery: Real Masked Matches Across Venues &amp; Rulesets</h2>

  <div class="gallery-grid">
{gallery_html}
  </div>

  <div class="folio">
    <span>Six calibration bouts across CBJJ, IBJJF, and Smoothcomp broadcasts &middot; Vermilion = center ref &amp; wrist ring; pine/slate = athletes</span>
    <span class="pg">3 / 8</span>
  </div>
</section>

<!-- ======================== SLIDE 4: CLEAN CASCADE BOX DIAGRAM ======================== -->
<section class="slide">
  <h2>From Pixels to Points: The 5-Stage Streaming Cascade</h2>

  <div style="flex: 1; display: flex; align-items: center;">
    {svg_cascade_architecture()}
  </div>

  <div class="folio">
    <span>Pure-CV Streaming Pipeline (streaming_state_cascade.py + temporal_match_decoder.py) &middot; $0.00 match-time API cost</span>
    <span class="pg">4 / 8</span>
  </div>
</section>

<!-- ======================== SLIDE 5: PERFORMANCE PLOTS I ======================== -->
<section class="slide">
  <h2>Performance I: Accuracy vs. Cost &amp; Calibration Error Breakdown</h2>

  <div class="two-plots">
    <div>
      {svg_pareto_panel()}
      <p class="plot-caption">Pure-CV ($0) matches cloud VLM accuracy on clean bouts (0.68 MAE); Agentic Consensus reaches 0.66 MAE even with the referee blacked out.</p>
    </div>
    <div>
      {svg_cohort_mae_bars()}
      <p class="plot-caption">37 high-scoring Bucket C bouts cause 34% of Pure-CV calibration error (-4.4 pts under-count); 13 OCR-corrupt clips add 14%.</p>
    </div>
  </div>

  <div class="folio">
    <span>Sources: hand_student_v2_report.json (n=254), audit_60_report.json, calibration_51_summary.md</span>
    <span class="pg">5 / 8</span>
  </div>
</section>

<!-- ======================== SLIDE 6: PERFORMANCE PLOTS II ======================== -->
<section class="slide">
  <h2>Performance II: System-1 Hand Bursts vs. Wide-Video 0-0 Controls</h2>

  <div class="two-plots-eq">
    <div>
      {svg_slopegraph_compact()}
      <p class="plot-caption">On cropped hands ($0.00016/burst), Decision-1 adds +10.8% advantage recall and cuts hybrid AUROC error by 28%.</p>
    </div>
    <div>
      {svg_20bout_compact(per_bout)}
      <p class="plot-caption">On wide 20s video ($0.0037/bout), ~0.25 residual noise sums to 17.5 fake expected points on 0-0 bouts (r = 0.30 vs. CV 0.62).</p>
    </div>
  </div>

  <div class="folio">
    <span>Experiments 1 (254 human bursts) &amp; 2B (20 masked matches, 368 clips) &middot; decision1_calibration_report.json</span>
    <span class="pg">6 / 8</span>
  </div>
</section>

<!-- ======================== SLIDE 7: REAL SYSTEM-1 HAND EXAMPLES ======================== -->
<section class="slide">
  <h2>System-1 Decisions on Real Referee Hands (575 ms, $0.00016)</h2>

  <div class="multiples">
    <div class="multiple">
      <div class="multiple-head">
        <span class="title">A. Clean two-point raise (both agree)</span>
        <span class="gt">GT: two (2 pts)</span>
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
        <span class="gt">GT: advantage</span>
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
        <span class="title">C. Decision-1 vetoes empty crop</span>
        <span class="gt">GT: hand_not_visible</span>
      </div>
      <img src="../assets/decision_eval/ex3_d1_stops_fp.jpg" alt="Empty crop with no hand visible" />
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
        <span class="title">D. Local CV wins blurry finger count</span>
        <span class="gt">GT: three (3 pts)</span>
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

  <div class="takeaway-line">
    Takeaway: Decision-1 boosts advantage recall (+10.8%) and vetoes empty crops, while local student_v2 wins fine finger counting (87.5% vs. 74.1%).
  </div>

  <div class="folio">
    <span>254 human-labeled calibration bursts (hand_burst_labels_v1.jsonl) &middot; Hybrid blend lifts AUROC 0.954 &rarr; 0.967</span>
    <span class="pg">7 / 8</span>
  </div>
</section>

<!-- ======================== SLIDE 8: CONCISE MATRIX + 3-BOX STACK ======================== -->
<section class="slide">
  <h2>Strengths, Weaknesses, and the Production Stack</h2>

  <div style="flex: 1; display: flex; flex-direction: column; justify-content: space-between; margin-top: 8px;">
    <table class="booktabs">
      <thead>
        <tr>
          <th style="width: 24%;">Approach</th>
          <th style="width: 38%;">Strength</th>
          <th style="width: 38%;">Weakness</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>1. Pure-CV Streaming</strong> <span class="mono pine">$0</span></td>
          <td>Real-time live mat scoring; 0.68 MAE clean; 87.5% fingers.</td>
          <td>Under-counts high-scoring Bucket C chains (-4.4 pts).</td>
        </tr>
        <tr>
          <td><strong>2. System-1 Decisions</strong> <span class="mono">$0.00016</span></td>
          <td>575 ms; 91.9% advantage recall; cheap offline auto-labeler.</td>
          <td>Weaker finger count (74.1%); 17.5 fake pts on 0-0 video.</td>
        </tr>
        <tr>
          <td><strong>3. Whole-Video VLM</strong> <span class="mono">$0.07</span></td>
          <td>Single cloud call (Neon 0.91 MAE) + coaching notes.</td>
          <td>Misses tight 3.0s borders; local Gemma lags (2.68 MAE).</td>
        </tr>
        <tr>
          <td><strong>4. Global-VAR</strong> <span class="mono">$0.21</span></td>
          <td>0.82 MAE ref-visible; zoomed clips per exchange.</td>
          <td>Drops to 1.27 MAE when referee is masked.</td>
        </tr>
        <tr>
          <td><strong>5. Agentic Consensus</strong> <span class="mono vermilion">$0.35</span></td>
          <td>0.66 MAE ref-masked; 90% winner from biomechanics alone.</td>
          <td>Highest API spend ($0.35) and 30–60s+ runtime.</td>
        </tr>
      </tbody>
    </table>

    <div class="stack-row">
      <div class="stack-box">
        <h3>I. Live &amp; Default (<span class="mono pine">$0.00</span>)</h3>
        <p><strong>Pure-CV Cascade</strong> on every <span class="mono">/ws/live</span> feed and match.</p>
      </div>
      <div class="stack-arrow">&rarr;</div>
      <div class="stack-box">
        <h3>II. Offline Teacher (<span class="mono">$0.00016</span>)</h3>
        <p><strong>Decision-1 / Jev</strong> auto-labels harvested crops to train <span class="mono">student_v2</span>.</p>
      </div>
      <div class="stack-arrow">&rarr;</div>
      <div class="stack-box">
        <h3>III. Escalation (<span class="mono vermilion">$0.07–$0.35</span>)</h3>
        <p><strong>Neon / Consensus</strong> for occluded refs and Bucket C audits.</p>
      </div>
    </div>
  </div>

  <div class="folio">
    <span>RollMetrics &middot; benchmarks/scoreboard_v2/decision1_calibration_report.json</span>
    <span class="pg">8 / 8</span>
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
