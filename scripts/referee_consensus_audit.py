#!/usr/bin/env python3
"""Multi-referee consensus audit CLI for `rollmetrics-clips-v1` (EXP-11)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from rollmetrics.evals.clips_v1.schema import (
    TemporalClipEntry,
    classify_consensus_status,
    compute_cohen_kappa,
    compute_fleiss_kappa,
)


def audit_clips_jsonl(labels_path: Path) -> dict[str, object]:
    entries = [
        TemporalClipEntry.model_validate_json(line)
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    reviewed = [e for e in entries if len(e.referee_votes) >= 2]
    status_counts = Counter(classify_consensus_status(e.referee_votes) for e in entries)

    fleiss_k: float | None = None
    pairwise: dict[str, float] = {}
    if reviewed:
        k_raters = min(len(e.referee_votes) for e in reviewed)
        ratings = [[f"{v.event_class}:{v.athlete}" for v in e.referee_votes[:k_raters]] for e in reviewed]
        fleiss_k = compute_fleiss_kappa(ratings)
        for i in range(k_raters):
            for j in range(i + 1, k_raters):
                a = [r[i] for r in ratings]
                b = [r[j] for r in ratings]
                pairwise[f"ref_{i}_vs_ref_{j}"] = compute_cohen_kappa(a, b)

    return {
        "total_clips": len(entries),
        "multi_referee_clips": len(reviewed),
        "consensus_breakdown": dict(status_counts),
        "fleiss_kappa": fleiss_k,
        "pairwise_cohen_kappa": pairwise,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute Fleiss' kappa and referee consensus for clips-v1.")
    parser.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(audit_clips_jsonl(args.labels), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
