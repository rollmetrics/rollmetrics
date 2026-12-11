#!/usr/bin/env python3
"""Data science on hand-burst label yield: which sources give the most well-labeled clips ($0.00, local).

Joins every burst (both pools) with its best label (human human label, else the Neon teacher label) and the
clip tracker flags, then reports per source family and per venue:
  usable share, finger-count yield, confident-teacher share, hand-out-of-frame rate, referee size, bursts per match.
Also writes a labeling priority list for Human (most valuable clips first): teacher-unsure finger counts, rare
classes, and venues with few human labels.

Usage:
  .venv/bin/python scripts/analyze_label_sources.py
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_hand_bursts as LB

LABELS = Path("knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl")
PRELABELS = Path("data/runtime/hand_crops/vlm_pilot_v1/prelabels_v1.jsonl")
POOLS = [Path("data/runtime/hand_crops/hand_harvest_v2"), Path("data/runtime/hand_crops/venue_scan_v1")]
OUT = Path("data/runtime/hand_crops/source_analysis")
PRIORITY = Path("data/runtime/hand_crops/label_priority_v1.json")
UNUSABLE = {"cant_tell", "hand_not_visible", "ref_not_tracked", "other_mat_ref"}
FINGERS = {"two", "three", "four"}
RARE = {"three", "four", "penalty", "deduction", "dq", "cancel_score"}


def family(match_id: str) -> str:
    m = re.match(r"fac_([a-z]+_[a-z]+)_", match_id)
    if m:
        return m.group(1)
    if match_id.startswith("ibjjf-"):
        return "ibjjf_youtube_scan"
    if match_id.startswith(("flo-", "flograppling")):
        return "flograppling_scan"
    return match_id.split("-")[0].split("_")[0] + "_other"


def latest(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if path.exists():
        for x in path.read_text().splitlines():
            try:
                r = json.loads(x)
            except json.JSONDecodeError:
                continue
            out[r["burst_id"]] = r
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    human, teach = latest(LABELS), latest(PRELABELS)
    rows: list[dict[str, Any]] = []
    for root in POOLS:
        meta = [json.loads(x) for x in (root / "crops_meta.jsonl").read_text().splitlines() if x.strip()]
        ref_h: dict[str, list[float]] = defaultdict(list)
        for m in meta:
            if m.get("kind", "crop") == "crop" and m.get("ref_h_frac"):
                ref_h[m["match_id"]].append(m["ref_h_frac"])
        for b in LB.build_bursts(root, 7):
            bid = b["burst_id"]
            h, t = human.get(bid), teach.get(bid)
            label = h["label"] if h else (t or {}).get("signal")
            if label in (None, "skip"):
                continue
            tj = root / "videos" / f"{LB._safe(bid)}_track.json"
            flags = json.loads(tj.read_text()) if tj.exists() else {}
            rows.append({"burst_id": bid, "sample_id": LB.sample_id(bid), "match_id": b["match_id"], "venue": b["venue"],
                         "family": family(b["match_id"]), "pool": root.name, "label": label, "src": "human" if h else "teacher",
                         "route": (t or {}).get("route"), "conf": (t or {}).get("confidence"),
                         "oof": flags.get("hand_out_of_frame"), "ref_h": statistics.median(ref_h[b["match_id"]]) if ref_h[b["match_id"]] else None})
    md = ["# Where the well-labeled clips come from", "",
          f"{len(rows)} labeled clips ({sum(r['src'] == 'human' for r in rows)} human, {sum(r['src'] == 'teacher' for r in rows)} Neon teacher).",
          "Usable = not ref-not-tracked / hand-not-in-crop / too blurry / other mat. Good finger label = +2/+3/+4 from a human or a confident teacher.", ""]
    by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_f[r["family"]].append(r)

    def stats(rs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rs)
        usable = sum(r["label"] not in UNUSABLE for r in rs)
        good_f = sum(r["label"] in FINGERS and (r["src"] == "human" or r["route"] == "accept") for r in rs)
        matches = len({r["match_id"] for r in rs})
        oofs = [r["oof"] for r in rs if r["oof"] is not None]
        refs = [r["ref_h"] for r in rs if r["ref_h"] is not None]
        return {"n": n, "matches": matches, "venues": len({r["venue"] for r in rs}), "usable": usable / max(1, n),
                "good_fingers": good_f, "good_per_match": good_f / max(1, matches),
                "accept": sum(r["route"] == "accept" for r in rs) / max(1, sum(r["route"] is not None for r in rs)),
                "oof": statistics.mean(oofs) if oofs else float("nan"), "ref_h": statistics.median(refs) if refs else float("nan")}
    fam_stats = {f: stats(rs) for f, rs in by_f.items()}
    md += ["## By source family", "",
           "| source | clips | matches | venues | usable | good finger labels | per match | Neon confident | hand leaves frame | referee height |",
           "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for f, s in sorted(fam_stats.items(), key=lambda kv: -kv[1]["good_per_match"]):
        md.append(f"| {f} | {s['n']} | {s['matches']} | {s['venues']} | {s['usable']:.0%} | {s['good_fingers']} | {s['good_per_match']:.2f} | "
                  f"{s['accept']:.0%} | {s['oof']:.0%} | {s['ref_h']:.0%} |")
    # referee size buckets across everything
    md += ["", "## By referee size in frame", "", "| referee height | clips | usable | good finger labels | per clip |", "| :--- | ---: | ---: | ---: | ---: |"]
    for lo, hi, name in ((0, 0.2, "< 20%"), (0.2, 0.3, "20-30%"), (0.3, 0.45, "30-45%"), (0.45, 9, "> 45%")):
        rs = [r for r in rows if r["ref_h"] is not None and lo <= r["ref_h"] < hi]
        s = stats(rs)
        md.append(f"| {name} | {s['n']} | {s['usable']:.0%} | {s['good_fingers']} | {s['good_fingers'] / max(1, s['n']):.2f} |")
    # venues
    by_v: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_v[r["venue"]].append(r)
    vs = sorted(((v, stats(rs)) for v, rs in by_v.items() if len(rs) >= 4), key=lambda kv: (-kv[1]["usable"], -kv[1]["n"]))
    md += ["", "## Best and worst venues (4+ clips)", "", "| venue | family | clips | usable | good finger labels |", "| :--- | :--- | ---: | ---: | ---: |"]
    for v, s in vs[:10] + [("...", None)] + vs[-8:]:
        if s is None:
            md.append("| ... | | | | |")
            continue
        md.append(f"| {v} | {by_v[v][0]['family']} | {s['n']} | {s['usable']:.0%} | {s['good_fingers']} |")
    # label mix
    md += ["", "## Label mix (human + teacher)", "", ", ".join(f"{k} {v}" for k, v in Counter(r["label"] for r in rows).most_common()), ""]

    # labeling priority for Human: unreviewed teacher clips, most valuable first
    human_venues = Counter(r["venue"] for r in rows if r["src"] == "human")

    def value(r: dict[str, Any]) -> float:
        s = 0.0
        if r["label"] in FINGERS and r["route"] != "accept":
            s += 3.0  # teacher unsure about a finger count: the student's weakest, most valuable label
        if r["label"] in RARE:
            s += 2.0
        if r["label"] == "points_unclear":
            s += 1.5
        if r["route"] == "review":
            s += 1.0
        if r["label"] in UNUSABLE and (r["conf"] or 0) >= 0.9:
            s -= 2.5  # confidently unusable: little to learn
        s += 1.0 / (1 + human_venues[r["venue"]])  # spread labels across venues
        return s
    cand = sorted((r for r in rows if r["src"] == "teacher"), key=value, reverse=True)
    PRIORITY.write_text(json.dumps([r["burst_id"] for r in cand]))
    top = cand[:300]
    md += ["## Your next labeling queue", "",
           f"Priority list written to `{PRIORITY}` ({len(cand)} teacher-labeled clips, most valuable first).",
           (f"Top 300 mix: {dict(Counter(r['label'] for r in top).most_common())}; Neon routes {dict(Counter(r['route'] for r in top))}; "
           f"{len({r['venue'] for r in top})} venues."), ""]
    (OUT / "report.md").write_text("\n".join(md))
    (OUT / "family_stats.json").write_text(json.dumps(fam_stats, indent=1))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
