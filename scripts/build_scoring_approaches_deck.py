"""Generate the simplified, visual-first Tufte RollMetrics slide deck (6 slides).

Features:
  - Slide 1: Cover + high-level system box diagram (HUD blackout -> 3 families -> IBJJF rules -> score)
  - Slide 2: Real 4-stage visual progression (Segmentation -> Person ID -> Selective Pose -> Hand Burst)
  - Slide 3: Clean Tufte box-and-arrow cascade diagram (pixels to Bayes-L1 score at $0.00)
  - Slide 4: Simplified 5-approach Pareto plot (Accuracy vs. Cost)
  - Slide 5: Four real hand-crop bursts (hand_student_v2 vs. gemini-decision-1)
  - Slide 6: Ultra-concise strengths/weaknesses matrix + 3-tier production stack
"""

from __future__ import annotations

import math
from pathlib import Path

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
    """Clean, airy Tufte box-and-arrow diagram of the entire RollMetrics scoring landscape (Slide 1)."""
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

    # Left input box
    parts.append(box(12, 118, 200, 92, "HUD-Masked Video", "100% #000 blackout", INK, 1.3))

    # Three middle parallel tracks
    parts.append(box(290, 22, 370, 82, "1. Pure-CV Streaming Cascade", "$0.00 / bout · 0.68 MAE clean · live", PINE, 1.5, PINE))
    parts.append(box(290, 124, 370, 82, "2. System-1 Hand Decisions", "$0.00016 / burst · 575 ms · Jev / Decision-1", SLATE_BLUE, 1.3, SLATE_BLUE))
    parts.append(box(290, 226, 370, 82, "3–5. Cloud VLM Reasoning", "$0.07–$0.35 / bout · 0.66 MAE ref-masked", VERMILION, 1.3, VERMILION))

    # Right convergence: IBJJF Rules -> Verified Score
    parts.append(box(738, 118, 186, 92, "IBJJF v6.1 Rules", "3.0s hold · DP decode", INK, 1.3))
    parts.append(box(972, 118, 168, 92, "Match Score", "vs. HUD OCR GT", INK, 1.6))

    # Arrows: Input -> 3 tracks
    parts.append(f'<path d="M 212 164 L 252 164 L 252 63 L 288 63" fill="none" stroke="{INK}" stroke-width="1.2" marker-end="url(#arr)"/>')
    parts.append(f'<line x1="212" y1="164" x2="288" y2="164" stroke="{INK}" stroke-width="1.2" marker-end="url(#arr)"/>')
    parts.append(f'<path d="M 252 164 L 252 267 L 288 267" fill="none" stroke="{INK}" stroke-width="1.2" marker-end="url(#arr)"/>')

    # Arrows: 3 tracks -> IBJJF Rules
    parts.append(f'<path d="M 660 63 L 698 63 L 698 164 L 736 164" fill="none" stroke="{INK}" stroke-width="1.2" marker-end="url(#arr)"/>')
    parts.append(f'<line x1="660" y1="164" x2="736" y2="164" stroke="{MUTED}" stroke-width="1.1" stroke-dasharray="4,3" marker-end="url(#arr-m)"/>')
    parts.append(f'<path d="M 660 267 L 698 267 L 698 164" fill="none" stroke="{INK}" stroke-width="1.2"/>')

    # Arrow: IBJJF Rules -> Score
    parts.append(f'<line x1="924" y1="164" x2="970" y2="164" stroke="{INK}" stroke-width="1.3" marker-end="url(#arr)"/>')

    # Small dashed distillation loop from Track 2 up to Track 1
    parts.append(f'<path d="M 475 124 L 475 106" fill="none" stroke="{SLATE_BLUE}" stroke-width="1.2" stroke-dasharray="3,2" marker-end="url(#arr-m)"/>')
    parts.append(f'<text x="486" y="118" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="13.5" fill="{SLATE_BLUE}">offline distillation</text>')

    # Subtle validation annotation underneath
    parts.append(f'<text x="1056" y="232" text-anchor="middle" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="14" fill="{MUTED}">254 calibration bouts</text>')
    parts.append(f'<text x="112" y="232" text-anchor="middle" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="14" fill="{MUTED}">0.0% HUD leakage</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def svg_cascade_architecture() -> str:
    """Clean, detailed Tufte box-and-arrow diagram of the 5-stage Pure-CV Streaming Cascade (Slide 3)."""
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

    # Stage 1 & 2 (shared front-end, centered vertically)
    parts.append(node(8, 152, 168, 86, "STAGE 1", "Segmentation", "YOLO26s-seg masks", INK))
    parts.append(node(214, 152, 180, 86, "STAGE 2", "Person ID", "BoT-SORT · REF / A / B", INK))

    # Arrow 1 -> 2
    parts.append(f'<line x1="176" y1="195" x2="212" y2="195" stroke="{INK}" stroke-width="1.3" marker-end="url(#a1)"/>')

    # Fork lines from Stage 2 to Upper (Referee) and Lower (Athletes)
    parts.append(f'<path d="M 394 195 L 424 195 L 424 88 L 452 88" fill="none" stroke="{VERMILION}" stroke-width="1.4" marker-end="url(#a-r)"/>')
    parts.append(f'<path d="M 424 195 L 424 302 L 452 302" fill="none" stroke="{PINE}" stroke-width="1.4" marker-end="url(#a-g)"/>')

    # Track labels
    parts.append(f'<text x="454" y="28" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="16" font-weight="600" fill="{VERMILION}">Referee Gesture Branch (primary signal)</text>')
    parts.append(f'<text x="454" y="242" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="16" font-weight="600" fill="{PINE}">Athlete Grappling Branch (legality &amp; context)</text>')

    # Upper track: Stage 3a -> Stage 4a
    parts.append(node(454, 44, 196, 86, "STAGE 3A", "Referee Pose", "RTMW-133 · arm raise", VERMILION, VERMILION))
    parts.append(node(688, 44, 212, 86, "STAGE 4", "Zoomed Hand Read", "hand_student_v2 (87.5%)", VERMILION, VERMILION))
    parts.append(f'<line x1="650" y1="88" x2="686" y2="88" stroke="{VERMILION}" stroke-width="1.3" marker-end="url(#a-r)"/>')

    # Lower track: Stage 3b -> State Graph
    parts.append(node(454, 258, 196, 86, "STAGE 3B", "Athlete Pose", "Masked RTMPose-17", PINE, PINE))
    parts.append(node(688, 258, 212, 86, "STATE GRAPH", "IBJJF Positions", "9 states · 3.0s hold", PINE, PINE))
    parts.append(f'<line x1="650" y1="302" x2="686" y2="302" stroke="{PINE}" stroke-width="1.3" marker-end="url(#a-g)"/>')

    # Merge into Stage 5 (right)
    parts.append(f'<path d="M 900 88 L 928 88 L 928 195 L 952 195" fill="none" stroke="{INK}" stroke-width="1.3" marker-end="url(#a1)"/>')
    parts.append(f'<path d="M 900 302 L 928 302 L 928 195" fill="none" stroke="{INK}" stroke-width="1.3"/>')

    parts.append(node(954, 144, 190, 102, "STAGE 5", "Temporal DP", "1D TCN + Bayes-L1", INK, INK))
    parts.append(f'<text x="966" y="232" font-family="Source Code Pro, monospace" font-size="12" fill="{PINE}">$0.00 · pts_A - pts_B</text>')

    # Bottom timing strip (pure Tufte annotation line)
    parts.append(f'<line x1="8" y1="382" x2="1144" y2="382" stroke="{RULE}" stroke-width="0.75"/>')
    parts.append(f'<text x="8" y="404" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="14.5" fill="{MUTED}">Runs on cached features.npz in milliseconds on CPU, or live over /ws/live at $0.00 API cost. Background mats are rejected at Stage 2.</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def svg_simple_pareto() -> str:
    """Clean, uncluttered 5-approach Pareto plot (Slide 4) with only headline points."""
    w, h = 760, 440
    ml, mr, mt, mb = 64, 185, 30, 56
    pw, ph = w - ml - mr, h - mt - mb

    def cx(cost: float) -> float:
        if cost <= 0.00001:
            return ml
        lo, hi = math.log10(0.004), math.log10(0.45)
        frac = (math.log10(cost) - lo) / (hi - lo)
        return ml + (0.16 + 0.84 * max(0.0, min(1.0, frac))) * pw

    def cy(mae: float) -> float:
        return mt + (1.0 - mae / 3.0) * ph

    # Clean, non-crowded headline points only
    pts = [
        ("Local Gemma", 0.0, 2.68, MUTED, 12, 4, "start", False),
        ("Pure-CV (all 254)", 0.0, 1.20, SLATE_BLUE, 12, -2, "start", False),
        ("Pure-CV (clean 194)", 0.0, 0.68, PINE, 12, 5, "start", True),
        ("Neon (single-pass)", 0.073, 0.91, INK, 0, -13, "middle", False),
        ("Global-VAR", 0.205, 0.82, INK, -10, 18, "end", False),
        ("Agentic Consensus", 0.350, 0.66, VERMILION, 12, 4, "start", True),
    ]

    frontier = [(0.0, 1.20), (0.073, 0.91), (0.205, 0.82), (0.350, 0.66)]
    f_d = " ".join(f"{'M' if i == 0 else 'L'} {cx(x):.1f} {cy(y):.1f}" for i, (x, y) in enumerate(frontier))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" role="img" aria-label="Simplified Pareto chart of Points MAE versus API cost">',
        f'<line x1="{ml}" y1="{cy(1.0):.1f}" x2="{ml + pw}" y2="{cy(1.0):.1f}" stroke="{RULE_FAINT}" stroke-width="1"/>',
        f'<line x1="{ml}" y1="{cy(2.0):.1f}" x2="{ml + pw}" y2="{cy(2.0):.1f}" stroke="{RULE_FAINT}" stroke-width="1"/>',
        # Range-frame axes
        f'<line x1="{ml - 12}" y1="{cy(2.68):.1f}" x2="{ml - 12}" y2="{cy(0.66):.1f}" stroke="{INK}" stroke-width="1.1"/>',
        f'<line x1="{cx(0.0):.1f}" y1="{mt + ph + 12}" x2="{cx(0.350):.1f}" y2="{mt + ph + 12}" stroke="{INK}" stroke-width="1.1"/>',
        f'<path d="{f_d}" fill="none" stroke="{VERMILION}" stroke-width="1.4" stroke-dasharray="3,3" opacity="0.8"/>',
    ]

    for yv in (0.66, 1.20, 2.00, 2.68):
        yy = cy(yv)
        parts.append(f'<line x1="{ml - 16}" y1="{yy:.1f}" x2="{ml - 12}" y2="{yy:.1f}" stroke="{INK}" stroke-width="1"/>')
        parts.append(f'<text x="{ml - 20}" y="{yy + 4:.1f}" text-anchor="end" font-family="Source Code Pro, monospace" font-size="12.5" fill="{MUTED}">{yv:.2f}</text>')

    for xv, lbl in ((0.0, "$0"), (0.01, "$0.01"), (0.073, "$0.07"), (0.205, "$0.21"), (0.350, "$0.35")):
        xx = cx(xv)
        parts.append(f'<line x1="{xx:.1f}" y1="{mt + ph + 12}" x2="{xx:.1f}" y2="{mt + ph + 17}" stroke="{INK}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{mt + ph + 34}" text-anchor="middle" font-family="Source Code Pro, monospace" font-size="12.5" fill="{MUTED}">{lbl}</text>')

    parts.append(f'<text x="{ml - 12}" y="{mt - 10}" text-anchor="start" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="15" fill="{MUTED}">Points MAE (lower is better)</text>')
    parts.append(f'<text x="{ml + pw * 0.50:.1f}" y="{mt + ph + 53}" text-anchor="middle" font-family="EB Garamond, Georgia, serif" font-style="italic" font-size="15" fill="{MUTED}">Mean API cost per match (USD, log scale)</text>')

    for name, xv, yv, col, dx, dy, anchor, hollow in pts:
        xx, yy = cx(xv), cy(yv)
        fill = PAPER if hollow else col
        parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.8" fill="{fill}" stroke="{col}" stroke-width="2"/>')
        fw = "600" if col in (VERMILION, PINE, SLATE_BLUE) else "400"
        parts.append(
            f'<text x="{xx + dx:.1f}" y="{yy + dy:.1f}" text-anchor="{anchor}" '
            f'paint-order="stroke" stroke="{PAPER}" stroke-width="4.5" stroke-linejoin="round" '
            f'font-family="EB Garamond, Georgia, serif" font-size="15.5" font-weight="{fw}" fill="{col if fw == "600" else INK}">'
            f'{name} <tspan font-family="Source Code Pro, monospace" font-size="12.5" fill="{MUTED}">{yv:.2f}</tspan></text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def build_html() -> str:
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

  ::selection {{
    background: #EFE8D2;
    color: var(--ink);
  }}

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
    padding: 46px 64px 36px;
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

  /* Slide 2: 2x2 real annotated CV stage grid */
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

  /* Slide 4: Pareto + clean 5-line list */
  .pareto-split {{
    display: grid;
    grid-template-columns: 760px 1fr;
    gap: 44px;
    align-items: center;
    flex: 1;
    margin-top: 10px;
  }}

  .short-list {{
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}

  .short-list li {{
    border-top: 0.6px solid var(--rule);
    padding-top: 10px;
    font-size: 15.5px;
    line-height: 1.38;
    color: var(--muted);
  }}

  .short-list strong {{
    color: var(--ink);
    display: block;
    font-size: 16.5px;
    margin-bottom: 2px;
  }}

  /* Slide 5: 4 hand-crop small multiples */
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

  /* Slide 6: clean booktabs + 3-box bottom flow */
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
    <span class="pg">1 / 6</span>
  </div>
</section>

<!-- ======================== SLIDE 2: REAL 4-STAGE VISUAL PROGRESSION ======================== -->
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
    <span class="pg">2 / 6</span>
  </div>
</section>

<!-- ======================== SLIDE 3: CLEAN CASCADE BOX DIAGRAM ======================== -->
<section class="slide">
  <h2>From Pixels to Points: The 5-Stage Streaming Cascade</h2>

  <div style="flex: 1; display: flex; align-items: center;">
    {svg_cascade_architecture()}
  </div>

  <div class="folio">
    <span>Pure-CV Streaming Pipeline (streaming_state_cascade.py + temporal_match_decoder.py) &middot; $0.00 match-time API cost</span>
    <span class="pg">3 / 6</span>
  </div>
</section>

<!-- ======================== SLIDE 4: SIMPLIFIED 5-APPROACH PARETO ======================== -->
<section class="slide">
  <h2>Five Scoring Approaches: Accuracy Versus Cost</h2>

  <div class="pareto-split">
    <div>
      {svg_simple_pareto()}
    </div>

    <ul class="short-list">
      <li>
        <strong class="pine">1. Pure-CV Streaming ($0.00)</strong>
        Ref-primary + athlete pose. 0.68 MAE on clean bouts; misses -4.4 pts on high-scoring chains.
      </li>
      <li>
        <strong class="slate">2. System-1 Decisions ($0.00016)</strong>
        Single prefill (Decision-1 / Jev). Strong on cropped hands (0.967 hybrid AUROC); fails on 0-0 wide video.
      </li>
      <li>
        <strong>3. Whole-Video VLM ($0.01–$0.07)</strong>
        One cloud pass (Neon 0.91 MAE). Reads athletes + ref and writes coaching notes.
      </li>
      <li>
        <strong>4. Two-Pass Global-VAR ($0.21)</strong>
        Global proposals + zoomed 14–26s Neon clips. 0.82 MAE ref-visible; drops to 1.27 ref-masked.
      </li>
      <li>
        <strong class="vermilion">5. Agentic Consensus ($0.35)</strong>
        k=3 Neon + 4 fps Carbon. Best accuracy at 0.66 MAE even with referee completely hidden.
      </li>
    </ul>
  </div>

  <div class="folio">
    <span>Calibration benchmarks: 254 bouts (Pure-CV), 254 hand bursts (System-1), cal-40 / cal-51 (VLMs)</span>
    <span class="pg">4 / 6</span>
  </div>
</section>

<!-- ======================== SLIDE 5: REAL SYSTEM-1 HAND EXAMPLES ======================== -->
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
    Takeaway: Decision-1 boosts advantage recall (+10.8%) and vetoes empty crops, while local student_v2 wins fine finger counting (87.5% vs. 74.1%). On 20s wide video, Decision-1 predicts 17.5 expected points on 0-0 bouts.
  </div>

  <div class="folio">
    <span>254 human-labeled calibration bursts (hand_burst_labels_v1.jsonl) &middot; Hybrid blend lifts AUROC 0.954 &rarr; 0.967</span>
    <span class="pg">5 / 6</span>
  </div>
</section>

<!-- ======================== SLIDE 6: CONCISE MATRIX + 3-BOX STACK ======================== -->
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
    <span class="pg">6 / 6</span>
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
