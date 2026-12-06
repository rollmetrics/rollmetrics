#!/usr/bin/env python3
"""Event-level evaluation of CV referee runs against timestamped HUD ground truth.

Final-score MAE hides cancelling errors. This harness matches every detected point
event to ground-truth score changes (in-clip time = video_sec - start_sec) and reports
recall, precision, value accuracy, side consistency, and timing lead, per HUD family.

Usage:
  .venv/bin/python scripts/eval_event_level.py \
      --shards benchmarks/scoreboard_v2/cloud_runs/streaming_cal254_gpu_v3/shards \
      [--labels knowledge_base/evals/scoreboard_v2/event_labels_v1.jsonl]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl"

POINT_KINDS = {"two_fingers_vertical": 2, "three_fingers_vertical": 3, "four_fingers_vertical": 4}


def load_gt_events(dataset: Path, labels: Path | None) -> dict[str, list[dict[str, Any]]]:
    """Returns match_id -> list of {t, side, value} point events in clip time."""
    out: dict[str, list[dict[str, Any]]] = {}
    if labels is not None and labels.is_file():
        for line in labels.read_text().splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            if e.get("value", 0) > 0 and e.get("kind", "points") == "points":
                out.setdefault(e["match_id"], []).append(
                    {"t": float(e["hud_t"]), "side": e["side"], "value": int(e["value"]), "merged": bool(e.get("merged", False))}
                )
        return out
    for line in dataset.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        off = float(r.get("start_sec", 0.0))
        evs = []
        for g in r["ground_truth"].get("timeline_events") or []:
            if g.get("pts_delta", 0) > 0:
                evs.append(
                    {
                        "t": float(g["video_sec"]) - off,
                        "side": g.get("athlete") or g.get("side"),
                        "value": int(g["pts_delta"]),
                        "merged": int(g["pts_delta"]) not in (2, 3, 4),
                    }
                )
        out[r["match_id"]] = evs
    return out


def match_events(
    gt: list[dict[str, Any]],
    cv: list[dict[str, Any]],
    lo: float,
    hi: float,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Greedy one-to-one matching of CV events to GT events within [t+lo, t+hi]."""
    pairs: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gt):
        for ci, c in enumerate(cv):
            d = c["t"] - g["t"]
            if lo <= d <= hi:
                pairs.append((abs(d - (lo + hi) / 2.0), gi, ci))
    pairs.sort()
    used_g: set[int] = set()
    used_c: set[int] = set()
    matched: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for _, gi, ci in pairs:
        if gi in used_g or ci in used_c:
            continue
        used_g.add(gi)
        used_c.add(ci)
        matched.append((gt[gi], cv[ci]))
    missed = [g for i, g in enumerate(gt) if i not in used_g]
    phantom = [c for i, c in enumerate(cv) if i not in used_c]
    return matched, missed, phantom


def evaluate(shards_dir: Path, gt_by_match: dict[str, list[dict[str, Any]]], lo: float, hi: float, use_tally: bool) -> dict[str, Any]:
    agg: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for p in sorted(shards_dir.glob("*.json")):
        b = json.loads(p.read_text())
        mid = b["match_id"]
        fam = b.get("hud_template", "unknown")
        gt = gt_by_match.get(mid, [])
        src = b.get("state_transitions") if (use_tally and b.get("state_transitions") and "pts" in (b["state_transitions"][0] or {})) else b.get("events", [])
        cv = []
        for e in src or []:
            if "pts" in e:
                cv.append({"t": float(e["t_sec"]), "value": int(e["pts"]), "arm": e.get("arm", "none")})
            elif e.get("kind") in POINT_KINDS:
                cv.append({"t": float(e["t_start"]), "value": POINT_KINDS[e["kind"]], "arm": e.get("arm", "none")})
        matched, missed, phantom = match_events(gt, cv, lo, hi)
        # Side consistency: best global arm->athlete mapping per bout
        votes = {"right=A": 0, "right=B": 0}
        for g, c in matched:
            if c["arm"] in ("right", "left"):
                key_a = (c["arm"] == "right") == (g["side"] == "A")
                votes["right=A" if key_a else "right=B"] += 1
        side_ok = max(votes.values())
        side_n = sum(votes.values())
        for key in (fam, "ALL"):
            a = agg[key]
            a["bouts"] += 1
            a["gt"] += len(gt)
            a["gt_merged"] += sum(1 for g in gt if g["merged"])
            a["cv"] += len(cv)
            a["tp"] += len(matched)
            a["value_ok"] += sum(1 for g, c in matched if (not g["merged"]) and g["value"] == c["value"])
            a["value_n"] += sum(1 for g, _ in matched if not g["merged"])
            a["side_ok"] += side_ok
            a["side_n"] += side_n
            a["lead_sum"] += sum(g["t"] - c["t"] for g, c in matched)
            a["missed"] += len(missed)
            a["phantom"] += len(phantom)
    report: dict[str, Any] = {}
    for key, a in agg.items():
        tp = a["tp"]
        report[key] = {
            "bouts": int(a["bouts"]),
            "gt_events": int(a["gt"]),
            "gt_merged_hud_jumps": int(a["gt_merged"]),
            "cv_events": int(a["cv"]),
            "recall": round(tp / a["gt"], 3) if a["gt"] else None,
            "precision": round(tp / a["cv"], 3) if a["cv"] else None,
            "value_acc_on_atomic": round(a["value_ok"] / a["value_n"], 3) if a["value_n"] else None,
            "side_consistency": round(a["side_ok"] / a["side_n"], 3) if a["side_n"] else None,
            "mean_gesture_lead_sec": round(a["lead_sum"] / tp, 2) if tp else None,
        }
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--labels", type=Path, default=None, help="Optional dense atomic event labels (event_labels_v1.jsonl)")
    ap.add_argument("--lo", type=float, default=-12.0, help="Earliest CV time relative to HUD change")
    ap.add_argument("--hi", type=float, default=3.0, help="Latest CV time relative to HUD change")
    ap.add_argument("--tally", action="store_true", help="Score FSM/tally transitions instead of raw events")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    gt = load_gt_events(args.dataset, args.labels)
    rep = evaluate(args.shards, gt, args.lo, args.hi, args.tally)
    hdr = f"{'family':22s} {'bouts':>5s} {'gt':>5s} {'cv':>5s} {'recall':>7s} {'prec':>6s} {'value':>6s} {'side':>6s} {'lead_s':>6s}"
    print(hdr)
    for key in sorted(rep, key=lambda k: (k == "ALL", k)):
        r = rep[key]
        print(
            f"{key:22s} {r['bouts']:5d} {r['gt_events']:5d} {r['cv_events']:5d} "
            f"{(r['recall'] or 0):7.3f} {(r['precision'] or 0):6.3f} {(r['value_acc_on_atomic'] or 0):6.3f} "
            f"{(r['side_consistency'] or 0):6.3f} {(r['mean_gesture_lead_sec'] or 0):6.2f}"
        )
    if args.out:
        args.out.write_text(json.dumps(rep, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
