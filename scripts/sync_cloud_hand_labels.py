#!/usr/bin/env python3
"""Sync multi-annotator hand-burst labels from GCS, compute agreement, and export consensus JSONL.

Usage:
  .venv/bin/python scripts/sync_cloud_hand_labels.py
  .venv/bin/python scripts/sync_cloud_hand_labels.py --adjudications path/to/adjudications.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools" / "cloud_labeler"))

from app import (
    DEFAULT_ALLOWLIST,
    DEFAULT_GCS_BUCKET,
    GcsLabelStore,
    LocalDirLabelStore,
    build_bursts,
    compute_agreement,
    parse_jsonl_records,
    sanitize_email_filename,
    serialize_jsonl_records,
    to_core_ibjjf_class,
)


def _gcloud_or_adc_token() -> str:
    """Obtain a GCS OAuth access token via ADC or gcloud CLI."""
    with contextlib.suppress(ImportError, OSError, RuntimeError, ValueError):
        import google.auth
        import google.auth.transport.requests as g_requests
        from google.auth.exceptions import GoogleAuthError

        with contextlib.suppress(GoogleAuthError):
            creds, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/devstorage.read_write"]
            )
            if not getattr(creds, "valid", False) or not creds.token:
                creds.refresh(g_requests.Request())
            if creds.token:
                return str(creds.token)

    proc = subprocess.run(
        ["gcloud", "auth", "print-access-token"],
        check=True,
        capture_output=True,
        text=True,
    )
    token = proc.stdout.strip()
    if not token:
        raise RuntimeError("Could not acquire Google Cloud access token.")
    return token


def _resolve_consensus_hand(hands: list[str]) -> str:
    """Resolve consensus hand when annotators agree on signal label."""
    if not hands:
        return "unknown"
    if len(set(hands)) == 1:
        return hands[0]
    known = [h for h in hands if h in ("armband", "no_armband", "both")]
    if not known:
        return "unknown"
    counts = Counter(known).most_common()
    if len(counts) == 1 or counts[0][1] > counts[1][1]:
        return counts[0][0]
    return "unknown"


def build_consensus_records(
    records_by_user: dict[str, list[dict[str, Any]]],
    bursts: list[dict[str, Any]],
    *,
    adjudications: dict[str, dict[str, Any]] | None = None,
    min_annotators: int = 2,
    include_single: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build clean consensus JSONL rows (unanimous + adjudicated overrides) for model retraining."""
    adj_map = adjudications or {}
    votes_by_burst: dict[str, dict[str, dict[str, Any]]] = {}
    for email, rows in sorted(records_by_user.items()):
        latest: dict[str, dict[str, Any]] = {}
        for row in rows:
            bid = str(row.get("burst_id") or "")
            if bid:
                latest[bid] = row
        for bid, rec in latest.items():
            if rec.get("label") == "skip":
                continue
            votes_by_burst.setdefault(bid, {})[email] = rec

    consensus: list[dict[str, Any]] = []
    counts = Counter[str]()

    for b in bursts:
        bid = b["burst_id"]
        votes = votes_by_burst.get(bid, {})
        base_meta = {
            "sample_id": b["sample_id"],
            "burst_id": bid,
            "match_id": b["match_id"],
            "venue": b["venue"],
            "arm": b["arm"],
            "win_type": b["win_type"],
            "hud_value": b["hud_value"],
            "rel_t_mean": b["rel_t_mean"],
            "t0": b["t0"],
            "t1": b["t1"],
            "n_frames": b["n_frames"],
            "priority_rank": b["priority_rank"],
            "frames": list(b["frames"]),
        }

        if bid in adj_map:
            adj = adj_map[bid]
            lbl = str(adj.get("label") or "")
            if not lbl or lbl == "skip":
                continue
            consensus.append(
                {
                    **base_meta,
                    "label": lbl,
                    "core_class": to_core_ibjjf_class(lbl),
                    "hand": str(adj.get("hand") or "unknown"),
                    "comment": str(adj.get("comment") or ""),
                    "consensus_source": "adjudicated",
                    "annotators": sorted(votes.keys()),
                    "labeled_at": str(
                        adj.get("labeled_at") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    ),
                }
            )
            counts["adjudicated"] += 1
            continue

        if not votes:
            counts["unlabeled"] += 1
            continue

        labels = [str(v.get("label") or "") for v in votes.values()]
        hands = [str(v.get("hand") or "unknown") for v in votes.values()]

        if len(votes) >= min_annotators and len(set(labels)) == 1:
            lbl = labels[0]
            consensus.append(
                {
                    **base_meta,
                    "label": lbl,
                    "core_class": to_core_ibjjf_class(lbl),
                    "hand": _resolve_consensus_hand(hands),
                    "comment": "; ".join(
                        f"{em.split('@')[0]}: {v['comment']}"
                        for em, v in sorted(votes.items())
                        if str(v.get("comment") or "").strip()
                    ),
                    "consensus_source": "unanimous",
                    "annotators": sorted(votes.keys()),
                    "labeled_at": max(str(v.get("labeled_at") or "") for v in votes.values()),
                }
            )
            counts["unanimous"] += 1
        elif len(votes) >= 2:
            counts["unresolved_disagreement"] += 1
        elif include_single and len(votes) == 1:
            only_email, only_rec = next(iter(votes.items()))
            lbl = str(only_rec.get("label") or "")
            consensus.append(
                {
                    **base_meta,
                    "label": lbl,
                    "core_class": to_core_ibjjf_class(lbl),
                    "hand": str(only_rec.get("hand") or "unknown"),
                    "comment": str(only_rec.get("comment") or ""),
                    "consensus_source": "single_annotator",
                    "annotators": [only_email],
                    "labeled_at": str(only_rec.get("labeled_at") or ""),
                }
            )
            counts["single_annotator"] += 1
        else:
            counts["single_annotator_held"] += 1

    return consensus, dict(counts)


def format_agreement_report(
    agreement: dict[str, Any],
    consensus_counts: dict[str, int],
    consensus_total: int,
) -> str:
    """Format a concise CLI summary of multi-annotator alignment and consensus output."""
    lines: list[str] = []
    lines.append("=== RollMetrics Hand-Burst Multi-Annotator Summary ===")
    lines.append(f"Queue size: {agreement['n_total']} clips")
    lines.append("")
    lines.append("Annotator progress:")
    for a in agreement["annotators"]:
        skip_str = f" ({a['skipped']} skipped)" if a["skipped"] else ""
        lines.append(f"  - {a['email']}: {a['done']} / {a['total']} ({a['pct']:.1f}%){skip_str}")
    lines.append("")
    n_ov = agreement["n_overlap"]
    lines.append(f"Overlapping clips (>=2 annotators): {n_ov}")
    if n_ov > 0:
        lines.append(
            f"  Exact label agreement : {agreement['exact_agree_count']}/{n_ov} "
            f"({agreement['exact_agreement_pct']:.1f}%) | Cohen's kappa = {agreement['cohens_kappa']}"
        )
        lines.append(
            f"  Core IBJJF agreement  : {agreement['core_agree_count']}/{n_ov} "
            f"({agreement['core_agreement_pct']:.1f}%) | Core kappa    = {agreement['core_cohens_kappa']}"
        )
        lines.append(
            f"  Exact hand agreement  : {agreement['hand_agree_count']}/{n_ov} "
            f"({agreement['hand_agreement_pct']:.1f}%)"
        )
        if agreement.get("pairwise"):
            lines.append("  Pairwise breakdown:")
            for p in agreement["pairwise"]:
                lines.append(
                    f"    * {p['annotator_a']} vs {p['annotator_b']} (n={p['n_overlap']}): "
                    f"exact={p['exact_agreement_pct']:.1f}% (kappa={p['cohens_kappa']}), "
                    f"core={p['core_agreement_pct']:.1f}% (kappa={p['core_cohens_kappa']}), "
                    f"hand={p['hand_agreement_pct']:.1f}%"
                )
        label_dis = [d for d in agreement["disagreements"] if not d["exact_agree"]]
        lines.append(f"  Label disagreements   : {len(label_dis)}")
        for d in label_dis[:20]:
            vote_str = ", ".join(
                f"{em.split('@')[0]}={v['label']}({v['hand']})" for em, v in d["votes"].items()
            )
            lines.append(f"    - #{d['priority_rank']:03d} {d['sample_id']}: {vote_str}")
        if len(label_dis) > 20:
            lines.append(f"    ... and {len(label_dis) - 20} more disagreements")
    lines.append("")
    lines.append(f"Consensus export total: {consensus_total} rows {consensus_counts}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bucket", default=DEFAULT_GCS_BUCKET, help="GCS bucket name")
    ap.add_argument(
        "--prefix",
        default="hand_labels/active_queue_v2",
        help="GCS object prefix (default: hand_labels/active_queue_v2)",
    )
    ap.add_argument(
        "--assets-dir",
        type=Path,
        default=REPO_ROOT / "data/runtime/hand_crops/dec10_active_queue_v2",
        help="Active queue crops directory",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data/runtime/hand_crops/dec10_active_queue_v2/cloud_labels",
        help="Local directory to mirror per-annotator JSONLs from GCS",
    )
    ap.add_argument(
        "--consensus-out",
        type=Path,
        default=REPO_ROOT / "data/runtime/hand_crops/dec10_active_queue_v2/consensus_labels_v2.jsonl",
        help="Output path for consensus JSONL ready for retraining",
    )
    ap.add_argument(
        "--adjudications",
        type=Path,
        default=None,
        help="Optional JSONL of adjudicated overrides (burst_id, label, hand, comment)",
    )
    ap.add_argument(
        "--from-local-dir",
        type=Path,
        default=None,
        help="Read annotator JSONLs from a local directory instead of downloading from GCS",
    )
    ap.add_argument(
        "--min-annotators",
        type=int,
        default=2,
        help="Minimum unanimous annotators required for consensus (default: 2)",
    )
    ap.add_argument(
        "--include-single",
        action="store_true",
        help="Also include clips labeled by only 1 annotator in the consensus export",
    )
    ap.add_argument(
        "--allowlist",
        default=DEFAULT_ALLOWLIST,
        help="Comma-separated expected annotator emails for progress reporting",
    )
    args = ap.parse_args(argv)

    bursts = build_bursts(args.assets_dir)
    if not bursts:
        print(f"ERROR: No bursts found in {args.assets_dir}", file=sys.stderr)
        return 1

    allowlist = [e.strip().lower() for e in args.allowlist.split(",") if e.strip()]
    records_by_user: dict[str, list[dict[str, Any]]] = {}

    if args.from_local_dir is not None:
        local_store = LocalDirLabelStore(args.from_local_dir)
        for email in sorted(set(allowlist) | set(local_store.list_annotators())):
            records_by_user[email] = local_store.load_user_records(email)
    else:
        gcs_store = GcsLabelStore(
            bucket=args.bucket,
            prefix=args.prefix,
            token_provider=_gcloud_or_adc_token,
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        discovered = gcs_store.list_annotators()
        for email in sorted(set(allowlist) | set(discovered)):
            rows = gcs_store.load_user_records(email)
            records_by_user[email] = rows
            if rows:
                dest = args.out_dir / f"{sanitize_email_filename(email)}.jsonl"
                dest.write_bytes(serialize_jsonl_records(rows))
                print(f"Downloaded {len(rows):3d} rows -> {dest}")

    adjudications: dict[str, dict[str, Any]] = {}
    if args.adjudications and args.adjudications.is_file():
        for rec in parse_jsonl_records(args.adjudications.read_text(encoding="utf-8")):
            adjudications[str(rec["burst_id"])] = rec

    agreement = compute_agreement(records_by_user, bursts, allowlist=allowlist)
    consensus, consensus_counts = build_consensus_records(
        records_by_user,
        bursts,
        adjudications=adjudications,
        min_annotators=args.min_annotators,
        include_single=args.include_single,
    )

    args.consensus_out.parent.mkdir(parents=True, exist_ok=True)
    args.consensus_out.write_bytes(serialize_jsonl_records(consensus))

    print(format_agreement_report(agreement, consensus_counts, len(consensus)))
    print(f"Wrote consensus JSONL -> {args.consensus_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
