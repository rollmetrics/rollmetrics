#!/usr/bin/env python3
"""Scores a streaming-cascade run that used the student hand classifier, against its paired control and references.

The student run writes one shard per bout. With ROLLMETRICS_HAND_STUDENT_SHADOW=1 each shard also carries
`hand_student.baseline` (the same frames scored student-off), which this script expands into `shards_baseline/`
so both arms go through the identical scorers:
  * final-score Points MAE + exact matches (overall and per HUD family, best side as in cv_batch_job)
  * event level (scripts/eval_event_level.py): recall, precision, value accuracy, side consistency, lead
  * error decomposition: points lost to missed GT events vs points added by phantom events vs wrong values,
    plus a timing probe (extra matches in a wide window) to say which stage dominates the remaining error

Usage:
  .venv/bin/python scripts/score_student_run.py --run benchmarks/scoreboard_v2/cloud_runs/<run> \
      [--ref v3=benchmarks/scoreboard_v2/cloud_runs/streaming_cal254_gpu_v3/shards]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "scripts"))

import eval_event_level as EV
from rollmetrics.video.cv_batch_job import aggregate_shard_results


def load_shards(d: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))]


def best_side_mae(cv: list[int], gt: list[int]) -> tuple[float, bool]:
    d = 0.5 * (abs(cv[0] - gt[0]) + abs(cv[1] - gt[1]))
    s = 0.5 * (abs(cv[0] - gt[1]) + abs(cv[1] - gt[0]))
    m = round(min(d, s), 4)
    return m, m == 0.0


def expand_baseline(run: Path) -> Path | None:
    out = run / "shards_baseline"
    shards = load_shards(run / "shards")
    if not shards or "baseline" not in (shards[0].get("hand_student") or {}):
        return None
    out.mkdir(exist_ok=True)
    for s in shards:
        b = s["hand_student"]["baseline"]
        rec = {k: v for k, v in s.items() if k != "hand_student"}
        rec["cv_pts"] = [b["pts_right"], b["pts_left"]]
        rec["cv_adv"] = [b["adv_right"], b["adv_left"]]
        rec["cv_pen"] = [b["pen_right"], b["pen_left"]]
        rec["events"] = b["events"]
        rec["state_transitions"] = b["state_transitions"]
        if rec.get("gt_pts"):
            rec["pts_mae_best_side"], rec["exact_pts"] = best_side_mae(rec["cv_pts"], rec["gt_pts"])
        (out / f"{s['match_id']}.json").write_text(json.dumps(rec, indent=1) + "\n")
    return out


def decompose(shards_dir: Path, gt_by_match: dict[str, list[dict[str, Any]]], lo: float, hi: float) -> dict[str, Any]:
    """Splits the final-score error into deficit (CV < GT) and excess (CV > GT) points, and event-level point
    mass into missed, phantom, and wrong-value, plus how many misses a wide window would recover (timing)."""
    agg: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for b in load_shards(shards_dir):
        fam = b.get("hud_template", "unknown")
        cvp, gtp = b["cv_pts"], b.get("gt_pts")
        if not gtp:
            continue
        direct = abs(cvp[0] - gtp[0]) + abs(cvp[1] - gtp[1])
        swap = abs(cvp[0] - gtp[1]) + abs(cvp[1] - gtp[0])
        g = gtp if direct <= swap else [gtp[1], gtp[0]]
        deficit = sum(max(0, gi - ci) for gi, ci in zip(g, cvp, strict=True))
        excess = sum(max(0, ci - gi) for gi, ci in zip(g, cvp, strict=True))
        gt = gt_by_match.get(b["match_id"], [])
        cv = [{"t": float(e["t_start"]), "value": EV.POINT_KINDS[e["kind"]], "arm": e.get("arm", "none")}
              for e in b.get("events") or [] if e.get("kind") in EV.POINT_KINDS]
        matched, missed, phantom = EV.match_events(gt, cv, lo, hi)
        wide, _, _ = EV.match_events(gt, cv, -25.0, 8.0)
        for key in (fam, "ALL"):
            a = agg[key]
            a["bouts"] += 1
            a["abs_err_pts"] += min(direct, swap)
            a["deficit_pts"] += deficit
            a["excess_pts"] += excess
            a["missed_events"] += len(missed)
            a["missed_pts"] += sum(m["value"] for m in missed)
            a["phantom_events"] += len(phantom)
            a["phantom_pts"] += sum(p["value"] for p in phantom)
            a["wrong_value_events"] += sum(1 for gg, c in matched if not gg["merged"] and gg["value"] != c["value"])
            a["wrong_value_pts"] += sum(abs(gg["value"] - c["value"]) for gg, c in matched if not gg["merged"])
            a["timing_recoverable_events"] += max(0, len(wide) - len(matched))
    return {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in agg.items()}


def fmt_row(name: str, summ: dict[str, Any], ev: dict[str, Any]) -> str:
    o, e = summ["overall"], ev.get("ALL", {})
    return (f"| {name} | {o['points_mae']:.4f} | {o['exact_pts_count']} | {e.get('recall', 0):.3f} | "
            f"{e.get('precision', 0):.3f} | {e.get('value_acc_on_atomic', 0):.3f} | {e.get('side_consistency', 0):.3f} | "
            f"{e.get('cv_events', 0)} | {e.get('mean_gesture_lead_sec', 0)} |")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--ref", action="append", default=[], help="name=shards_dir (repeatable)")
    ap.add_argument("--dataset", type=Path, default=EV.DEFAULT_DATASET)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--lo", type=float, default=-12.0)
    ap.add_argument("--hi", type=float, default=3.0)
    args = ap.parse_args()
    gt = EV.load_gt_events(args.dataset, args.labels)
    arms: dict[str, Path] = {"student": args.run / "shards"}
    base = expand_baseline(args.run)
    if base is not None:
        arms["control (student off, same frames)"] = base
    for r in args.ref:
        name, _, path = r.partition("=")
        arms[name] = Path(path)
    out: dict[str, Any] = {"window": [args.lo, args.hi], "labels": str(args.labels or "dataset timeline"), "arms": {}}
    lines = ["| Run | Points MAE | Exact | Recall | Precision | Value acc | Side | CV point events | Lead (s) |",
             "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    fam_lines = ["| Run | Family | MAE | Exact | Recall | Precision | Value acc |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |"]
    for name, d in arms.items():
        shards = load_shards(d)
        summ = aggregate_shard_results(shards)
        ev = EV.evaluate(d, gt, args.lo, args.hi, False)
        dec = decompose(d, gt, args.lo, args.hi)
        out["arms"][name] = {"shards": str(d), "summary": summ, "event_level": ev, "decomposition": dec}
        lines.append(fmt_row(name, summ, ev))
        for fam in sorted(summ["by_family"]):
            s, e = summ["by_family"][fam], ev.get(fam, {})
            fam_lines.append(f"| {name} | {fam} | {s['points_mae']:.4f} | {s['exact_pts_count']} | {e.get('recall', 0):.3f} | "
                             f"{e.get('precision', 0):.3f} | {e.get('value_acc_on_atomic', 0):.3f} |")
    stats: dict[str, float] = defaultdict(float)
    for s in load_shards(arms["student"]):
        for k, v in (s.get("hand_student") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not k.endswith("threshold"):
                stats[k] += v
    out["student_stats_total"] = dict(stats)
    dec_lines = [("| Run | abs err pts | deficit (under-count) | excess (over-count) | missed events (pts) | "
                 "phantom events (pts) | wrong-value events (pts) | misses recoverable by wide window |"),
                 "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, a in out["arms"].items():
        x = a["decomposition"]["ALL"]
        dec_lines.append(f"| {name} | {x['abs_err_pts']:.0f} | {x['deficit_pts']:.0f} | {x['excess_pts']:.0f} | "
                         f"{x['missed_events']:.0f} ({x['missed_pts']:.0f}) | {x['phantom_events']:.0f} ({x['phantom_pts']:.0f}) | "
                         f"{x['wrong_value_events']:.0f} ({x['wrong_value_pts']:.0f}) | {x['timing_recoverable_events']:.0f} |")
    md = "\n".join(["## Overall", *lines, "", "## Per family", *fam_lines, "", "## Error decomposition (ALL)", *dec_lines,
                    "", "## Student activity (summed over bouts)", "```", json.dumps(dict(stats), indent=1), "```", ""])
    (args.run / "comparison.json").write_text(json.dumps(out, indent=1) + "\n")
    (args.run / "comparison.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
