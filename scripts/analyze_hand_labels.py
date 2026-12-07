#!/usr/bin/env python3
"""Cross-checks human hand-burst labels against the scoreboard and reports where crops fail ($0.00, local).

Part A (scoreboard-aligned clips, hand_harvest_v2 windows):
  - value agreement: human +2/+3/+4 vs the HUD change the window was built around
  - quiet / advantage windows: how often a human sees a scoring signal where the HUD shows none
  - signal-to-scoreboard delay: burst start relative to the next matching atomic HUD event (event_labels_v1)
  - side mapping: is armband-hand <-> HUD side (A/B) consistent within a match?
Part B (all labels): failure rates (ref not tracked, hand not in crop, too blurry, count unclear) per venue and
  by referee size in frame, which points at referee tracking and crop fixes.

Usage:
  .venv/bin/python scripts/analyze_hand_labels.py [--out data/runtime/hand_crops/label_analysis]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

LABELS = Path("knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl")
EVENTS = Path("knowledge_base/evals/scoreboard_v2/event_labels_v1.jsonl")
POOLS = [Path("data/runtime/hand_crops/hand_harvest_v2"), Path("data/runtime/hand_crops/venue_scan_v1")]
VAL = {"two": 2, "three": 3, "four": 4}
UNUSABLE = {"ref_not_tracked", "hand_not_visible", "cant_tell"}
FAIL_KEYS = ["ref_not_tracked", "hand_not_visible", "cant_tell", "points_unclear"]


def load_labels() -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for x in LABELS.read_text().splitlines():
        if x.strip():
            r = json.loads(x)
            latest[r["burst_id"]] = r
    return [r for r in latest.values() if r["label"] != "skip"]


def load_crop_meta() -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """(match_id, win_idx) -> window info, and match_id -> crop rows (for referee size per burst)."""
    wins: dict[tuple[str, str], dict[str, Any]] = {}
    crops: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for root in POOLS:
        p = root / "crops_meta.jsonl"
        if not p.exists():
            continue
        for x in p.read_text().splitlines():
            if not x.strip():
                continue
            m = json.loads(x)
            if m.get("kind", "crop") != "crop":
                continue
            crops[m["match_id"]].append(m)
            key = (m["match_id"], str(m.get("win_idx")))
            if key not in wins:
                wins[key] = {"side": m.get("win_side"), "hud_t": m.get("hud_t"), "value": m.get("win_value"),
                             "type": m.get("win_type"), "family": m.get("family")}
    return wins, crops


def load_events() -> dict[str, list[dict[str, Any]]]:
    ev: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if EVENTS.exists():
        for x in EVENTS.read_text().splitlines():
            if x.strip():
                e = json.loads(x)
                ev[e["match_id"]].append(e)
    for v in ev.values():
        v.sort(key=lambda e: e["hud_t"])
    return ev


def ref_size(r: dict[str, Any], crops: dict[str, list[dict[str, Any]]]) -> float | None:
    hs = [c["ref_h_frac"] for c in crops.get(r["match_id"], []) if c["arm"] == r["arm"]
          and r["t0"] - 0.01 <= c["t"] <= r["t1"] + 0.01 and c.get("ref_h_frac")]
    return statistics.median(hs) if hs else None


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f}% ({a}/{b})" if b else "n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/runtime/hand_crops/label_analysis"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    wins, crops = load_crop_meta()
    events = load_events()
    md: list[str] = ["# Hand-burst label analysis", "", f"{len(labels)} labeled clips (skips excluded).", ""]
    out: dict[str, Any] = {"n_labels": len(labels)}

    # Part A: scoreboard cross-check
    aligned = [r for r in labels if r.get("win_type") in ("pos", "quiet", "adv", "neg")]
    md += ["## A. Labels vs the scoreboard", "", f"{len(aligned)} labels come from scoreboard-aligned windows.", ""]
    pos = [r for r in aligned if r.get("win_type") == "pos"]
    usable_pos = [r for r in pos if r["label"] not in UNUSABLE]
    pts = [r for r in usable_pos if r["label"] in VAL]
    agree = [r for r in pts if VAL[r["label"]] == r.get("hud_value")]
    conf = Counter((r.get("hud_value"), r["label"]) for r in usable_pos)
    md += [
        "**Score windows (HUD shows a points change):**",
        f"- usable for checking: {len(usable_pos)} of {len(pos)} (the rest are ref not tracked / hand not in crop / too blurry)",
        f"- human read +2/+3/+4: {pct(len(pts), len(usable_pos))}",
        f"- human value equals the HUD value: **{pct(len(agree), len(pts))}**",
        "", "| HUD value | human label | clips |", "| ---: | :--- | ---: |",
        *[f"| {h} | {lab} | {n} |" for (h, lab), n in sorted(conf.items(), key=lambda kv: (-kv[1], str(kv[0])))], ""]
    disagree = [r for r in pts if VAL[r["label"]] != r.get("hud_value")]
    if disagree:
        md += ["Value disagreements to inspect (HUD merged jumps or late corrections, or a misread):", ""]
        md += [f"- {r['sample_id']}: HUD +{r.get('hud_value')}, human {r['label']}, {r['venue']}" for r in disagree]
        md += [""]
    quiet = [r for r in aligned if r.get("win_type") in ("quiet", "neg")]
    q_pts = [r for r in quiet if r["label"] in VAL or r["label"] == "points_unclear"]
    adv = [r for r in aligned if r.get("win_type") == "adv"]
    md += ["**Quiet windows (no score change on the HUD):**",
           f"- human saw a points signal anyway: {pct(len(q_pts), len(quiet))}",
           f"- labels there: {dict(Counter(r['label'] for r in quiet))}",
           "", "**Advantage windows:**", f"- labels there: {dict(Counter(r['label'] for r in adv))}", ""]

    # signal-to-scoreboard delay from atomic 8 fps HUD events
    lags: list[float] = []
    side_pairs: dict[str, Counter] = defaultdict(Counter)
    fam_of: dict[str, str] = {}
    for r in labels:
        if r["label"] not in VAL:
            continue
        evs = [e for e in events.get(r["match_id"], []) if e.get("kind") == "points"]
        nxt = [e for e in evs if 0.0 <= e["hud_t"] - r["t0"] <= 20.0 and e.get("value") == VAL[r["label"]]]
        if nxt:
            e = nxt[0]
            lags.append(round(e["hud_t"] - r["t0"], 2))
            if r.get("hand") in ("armband", "no_armband") and e.get("side") in ("A", "B"):
                side_pairs[r["match_id"]][(r["hand"], e["side"])] += 1
                fam_of[r["match_id"]] = e.get("hud_template", "")
            continue
        w = wins.get((r["match_id"], r["burst_id"].split("@")[1]))  # fall back to the window's HUD side
        if w and r.get("win_type") == "pos" and r.get("hand") in ("armband", "no_armband") and w.get("side") in ("A", "B"):
            side_pairs[r["match_id"]][(r["hand"], w["side"])] += 1
            fam_of[r["match_id"]] = w.get("family") or ""
    if lags:
        q = statistics.quantiles(lags, n=4) if len(lags) >= 4 else [min(lags), statistics.median(lags), max(lags)]
        md += ["**Delay from referee signal to scoreboard change** (human +2/+3/+4 matched to the next equal-value HUD event within 20 s):",
               f"- matched {len(lags)} signals; median **{statistics.median(lags):.1f} s**, middle half {q[0]:.1f} to {q[-1]:.1f} s, max {max(lags):.1f} s", ""]
    out["lags"] = lags
    # side mapping consistency: within a match, armband should always map to the same HUD side
    consistent = mixed = 0
    fam_map: dict[str, Counter] = defaultdict(Counter)
    for mid, cnt in side_pairs.items():
        maps = Counter("same" if (h == "armband") == (s == "A") else "swap" for (h, s), n in cnt.items() for _ in range(n))
        if len(maps) == 1:
            consistent += 1
        else:
            mixed += 1
        fam_map[fam_of.get(mid, "?")].update(maps)
    md += ["**Armband hand vs scoreboard side:**",
           f"- matches with 1+ sided signals: {len(side_pairs)}; consistent mapping within the match: {consistent}, mixed: {mixed}",
           *[f"- {fam}: armband = side A in {c['same']}, armband = side B in {c['swap']}" for fam, c in sorted(fam_map.items())], ""]

    # Part B: failure rates
    md += ["## B. Where crops and tracking fail", ""]
    by_venue: dict[str, Counter] = defaultdict(Counter)
    for r in labels:
        by_venue[r["venue"]]["n"] += 1
        by_venue[r["venue"]][r["label"]] += 1
    tot = Counter(r["label"] for r in labels)
    md += ["| failure | clips | share |", "| :--- | ---: | ---: |",
           *[f"| {k} | {tot[k]} | {100 * tot[k] / len(labels):.0f}% |" for k in FAIL_KEYS], ""]
    worst = sorted(((v, c) for v, c in by_venue.items() if sum(c[k] for k in FAIL_KEYS[:3]) > 0),
                   key=lambda vc: -sum(vc[1][k] for k in FAIL_KEYS[:3]))
    md += ["Venues with unusable clips:", "", "| venue | labeled | ref not tracked | hand not in crop | too blurry |",
           "| :--- | ---: | ---: | ---: | ---: |",
           *[f"| {v} | {c['n']} | {c['ref_not_tracked']} | {c['hand_not_visible']} | {c['cant_tell']} |" for v, c in worst[:15]], ""]
    buckets = [(0.0, 0.25, "small (<25% of frame height)"), (0.25, 0.4, "medium (25-40%)"), (0.4, 9.0, "large (>40%)")]
    md += ["**By referee size in frame** (median referee height over the burst):", "",
           "| referee size | clips | ref not tracked | hand not in crop | too blurry | count unclear |",
           "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    sized = [(ref_size(r, crops), r) for r in labels]
    for lo, hi, name in buckets:
        rs = [r for s, r in sized if s is not None and lo <= s < hi]
        c = Counter(r["label"] for r in rs)
        md.append(f"| {name} | {len(rs)} | {pct(c['ref_not_tracked'], len(rs))} | {pct(c['hand_not_visible'], len(rs))} | "
                  f"{pct(c['cant_tell'], len(rs))} | {pct(c['points_unclear'], len(rs))} |")
    md += ["", "Notes from labels:", "", *[f"- {r['sample_id']} ({r['label']}): {r['comment']}" for r in labels if r.get("comment")], ""]
    (args.out / "report.md").write_text("\n".join(md))
    (args.out / "summary.json").write_text(json.dumps(out | {"failures": {k: tot[k] for k in FAIL_KEYS}}, indent=1))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
