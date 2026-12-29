"""Recompute every score in the README from answers.csv. Standard library only: python3 score.py"""

import collections
import csv
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUP = {n: g["title"] for g in json.loads((HERE / "names.json").read_text())["groups"] for n in g["names"]}
ROWS = [r for r in csv.DictReader(open(HERE / "answers.csv")) if r["hydrogen"] and r["neon"]]


def right(row, model):
    return GROUP[row[model]] == row["label_group"]


def interval(rows, value):
    """95% range, resampling whole videos."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["video_id"]].append(value(r))
    videos, rng = sorted(by), random.Random(0)
    draws = sorted(
        sum(sum(by[v]) for v in s) / sum(len(by[v]) for v in s)
        for s in (rng.choices(videos, k=len(videos)) for _ in range(2000))
    )
    return draws[50], draws[1949]


for kind in ("position", "transition", "submission"):
    rows = [r for r in ROWS if r["kind"] == kind]
    n, common = len(rows), collections.Counter(r["label_group"] for r in rows).most_common(1)[0][1]
    print(f"\n{kind}: {n} clips, always guessing the commonest group {common / n:.1%}")
    for m in ("hydrogen", "neon"):
        lo, hi = interval(rows, lambda r, m=m: right(r, m))
        group, exact = sum(right(r, m) for r in rows) / n, sum(r[m] == r["label"] for r in rows) / n
        print(f"  {m:9} right group {group:.1%} ({lo:.1%} to {hi:.1%}), exact name {exact:.1%}")
    lo, hi = interval(rows, lambda r: right(r, "neon") - right(r, "hydrogen"))
    print(f"  neon minus hydrogen, 95% range {lo:+.1%} to {hi:+.1%}")

print("\ngroup: clips, hydrogen right, neon right")
for g in dict.fromkeys(GROUP.values()):
    rows = [r for r in ROWS if r["label_group"] == g]
    print(f"  {g}: {len(rows)}, {sum(right(r, 'hydrogen') for r in rows)}, {sum(right(r, 'neon') for r in rows)}")

print("\nstated confidence 0.95 or more, right group")
for m in ("hydrogen", "neon"):
    sure = [r for r in ROWS if float(r[f"{m}_confidence"]) >= 0.95]
    rest = [r for r in ROWS if float(r[f"{m}_confidence"]) < 0.95]
    print(f"  {m}: {sum(right(r, m) for r in sure)} of {len(sure)}, the rest {sum(right(r, m) for r in rest)} of {len(rest)}")
