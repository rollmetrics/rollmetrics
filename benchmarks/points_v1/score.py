"""Recompute every score in the README. Standard library only: python3 score.py"""

import csv
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOW = 15.0
SYSTEMS = ["referee_reader", "rollmetrics_visible", "rollmetrics_hidden", "improved_visible", "improved_hidden"]
NEON = ["improved_neon_visible", "improved_neon_hidden"]  # run on the locked matches only


def rows(name):
    with open(HERE / name) as f:
        return list(csv.DictReader(f))


def truth_units():
    """One unit per point. A scoreboard correction removes that athlete's latest earlier points."""
    units = defaultdict(list)
    for r in rows("truth.csv"):
        if r["kind"] != "points":
            continue
        u, value = units[int(r["match"])], int(r["value"])
        if r["correction"] == "1":
            for _ in range(-value):
                j = next((j for j in range(len(u) - 1, -1, -1) if u[j][1] == r["athlete"]), None)
                if j is not None:
                    u.pop(j)
        else:
            u += [(float(r["t_sec"]), r["athlete"])] * value
    return units


def count(true, called):
    """found, missed, invented: same athlete, within 15 s, closest pairs first."""
    near = sorted(
        (abs(t[0] - c[0]), i, j)
        for i, t in enumerate(true)
        for j, c in enumerate(called)
        if t[1] == c[1] and abs(t[0] - c[0]) <= WINDOW
    )
    used_true, used_called = set(), set()
    for _, i, j in near:
        if i not in used_true and j not in used_called:
            used_true.add(i)
            used_called.add(j)
    n = len(used_true)
    return n, len(true) - n, len(called) - n


def f1(counts):
    found, missed, invented = (sum(c[i] for c in counts) for i in range(3))
    return 2 * found / (2 * found + missed + invented) if found else 0.0


split = {int(r["match"]): r["split"] for r in rows("matches.csv")}
truth, calls = truth_units(), defaultdict(list)
for r in rows("calls.csv"):
    calls[r["system"], int(r["match"])] += [(float(r["t_sec"]), r["athlete"])] * int(r["points"])
score = {s: {n: count(truth[n], calls[s, n]) for n in split} for s in SYSTEMS + NEON}
sets = {"all": list(split), "locked": [n for n in split if split[n] == "locked"], "tune": [n for n in split if split[n] == "tune"]}

for name, ns in sets.items():
    print(f"\n{name}: {len(ns)} matches, {sum(len(truth[n]) for n in ns)} points")
    neon = name == "locked"
    for s in SYSTEMS + NEON * neon:
        c = [score[s][n] for n in ns]
        print(f"  {s:21} F1 {f1(c):.3f}  found {sum(x[0] for x in c)}  invented {sum(x[2] for x in c)}")
    for s in ["rollmetrics", "improved"] + ["improved_neon"] * neon:
        a, b, rng = score[f"{s}_visible"], score[f"{s}_hidden"], random.Random(0)
        d = sorted(f1([a[n] for n in k]) - f1([b[n] for n in k]) for k in (rng.choices(ns, k=len(ns)) for _ in range(5000)))
        print(f"  {s} visible minus hidden, 95% range {d[125]:+.2f} to {d[4874]:+.2f}")
