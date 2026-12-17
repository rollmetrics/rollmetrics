#!/usr/bin/env python3
"""Step 1: Partition cloud hand labels and record clean Uniform-v2 baselines.

Strict invariants:
  - Uses data/runtime/score_cycles/uniform_v2/split_manifest_v2.json (Train-322, Dev-Val-87, Heldout-103 locked).
  - Asserts zero Heldout-103 overlap and zero stream overlap between Train-322 and Dev-Val-87.
  - Reports aggregate metrics ONLY on Dev-Val-87 (zero per-match inspection or error printing).
  - Evaluates uniform code paths ONLY (zero Cal-216 legacy voters, zero arb8 locks, zero narrow overrides).
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
SPLIT_MANIFEST = UNIFORM_DIR / "split_manifest_v2.json"
GOLD_PIN_JSONL = REPO_ROOT / "knowledge_base/evals/pins/Dec10_Data_Pin/matches_gold.jsonl"
CLOUD_LABELS_RAW = UNIFORM_DIR / "cloud_labels_active_v2.jsonl"
COMPLETE_410_READOUT = REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v7_traincal410_complete/complete_410_readout.json"

ADAPTIVE_ZOOM_SOURCES: tuple[tuple[str, Path], ...] = (
    ("wmrz2_ov", REPO_ROOT / "benchmarks/scoreboard_v2/overnight_sub030_goal/cache/wholematch_refzoom_2fps"),
    ("v9c", REPO_ROOT / "data/runtime/score_cycles/runs/v9/cache/v9c_wholematch_refzoom"),
    ("v10a_u60", REPO_ROOT / "data/runtime/score_cycles/runs/v10/cache/u60_wmrz2"),
    ("v10a", REPO_ROOT / "data/runtime/score_cycles/runs/v10/cache/v10a_zero_vlm_refzoom"),
    ("v12a", REPO_ROOT / "data/runtime/score_cycles/runs/v12/cache/v12a_unbroken_hijack_glare_zoom"),
)


def err_best(pa: int, pb: int, ga: int, gb: int) -> float:
    return 0.5 * float(min(abs(pa - ga) + abs(pb - gb), abs(pa - gb) + abs(pb - ga)))


def bootstrap_summary(errs: list[float], *, n_draws: int = 20000, seed: int = 2026) -> dict[str, Any]:
    arr = np.asarray(errs, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean_mae": None, "se": None, "ci95": [None, None], "exact_pct": None, "le2_pct": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_draws, n))
    means = arr[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(means, [2.5, 97.5])
    se = float(np.std(arr, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {
        "n": int(n),
        "mean_mae": round(float(arr.mean()), 4),
        "se": round(se, 4),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "exact_pct": round(float(np.mean(arr == 0.0) * 100.0), 2),
        "le2_pct": round(float(np.mean(arr <= 2.0) * 100.0), 2),
    }


def paired_bootstrap_delta(
    cand_errs: list[float],
    base_errs: list[float],
    *,
    n_draws: int = 20000,
    seed: int = 2026,
) -> dict[str, Any]:
    c = np.asarray(cand_errs, dtype=np.float64)
    b = np.asarray(base_errs, dtype=np.float64)
    assert len(c) == len(b) and len(c) > 0
    diff = c - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_draws, n))
    boot = diff[idx].mean(axis=1)
    p_one = float(np.mean(boot >= 0.0))
    p_two = float(2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0)))
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    se = float(np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {
        "n": int(n),
        "delta_mae": round(float(diff.mean()), 4),
        "delta_se": round(se, 4),
        "delta_ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_one_sided_improve": round(p_one, 5),
        "p_two_sided": round(min(1.0, p_two), 5),
        "wins": int(np.sum(diff < 0.0)),
        "ties": int(np.sum(diff == 0.0)),
        "losses": int(np.sum(diff > 0.0)),
    }


def main() -> int:
    sp = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    train_ids = list(sp["train_match_ids"])
    dev_ids = list(sp["dev_val_match_ids"])
    held_ids = set(sp["heldout_locked_match_ids"])
    dev_streams = set(sp["dev_val_streams"])
    train_set = set(train_ids)
    dev_set = set(dev_ids)

    assert len(train_set) == 322 and len(dev_set) == 87 and len(held_ids) == 103
    assert not (train_set & dev_set)
    assert not (train_set & held_ids)
    assert not (dev_set & held_ids)

    gold: dict[str, dict[str, Any]] = {}
    for line in GOLD_PIN_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[str(r["match_id"])] = r

    train_streams = {str(gold[m].get("video_id") or "") for m in train_ids}
    held_streams = {str(gold[m].get("video_id") or "") for m in held_ids}
    assert not (train_streams & dev_streams), "Train/Dev stream overlap detected"
    assert not (train_streams & held_streams), "Train/Heldout stream overlap detected"
    assert not (dev_streams & held_streams), "Dev/Heldout stream overlap detected"

    # 1. Partition REDACTED_PRIVATE's 57 cloud labels cleanly
    raw_cloud = [json.loads(ln) for ln in CLOUD_LABELS_RAW.read_text(encoding="utf-8").splitlines() if ln.strip()]
    latest_by_bid: dict[str, dict[str, Any]] = {}
    for rec in raw_cloud:
        latest_by_bid[str(rec["burst_id"])] = rec

    train_cloud: list[dict[str, Any]] = []
    dev_cloud: list[dict[str, Any]] = []
    for rec in latest_by_bid.values():
        mid = str(rec["match_id"])
        assert mid not in held_ids, f"Heldout leak in cloud labels: {mid}"
        if mid in train_set:
            train_cloud.append(rec)
        elif mid in dev_set:
            dev_cloud.append(rec)
        else:
            raise ValueError(f"Cloud label match_id not in Train-322 or Dev-Val-87: {mid}")

    train_cloud.sort(key=lambda r: (str(r["match_id"]), float(r.get("t0", 0.0))))
    dev_cloud.sort(key=lambda r: (str(r["match_id"]), float(r.get("t0", 0.0))))

    (UNIFORM_DIR / "train_cloud_labels.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in train_cloud),
        encoding="utf-8",
    )
    (UNIFORM_DIR / "dev_val_cold_hand_labels.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in dev_cloud),
        encoding="utf-8",
    )

    tr_nonskip = [r for r in train_cloud if str(r.get("label", "")).lower() != "skip"]
    dv_nonskip = [r for r in dev_cloud if str(r.get("label", "")).lower() != "skip"]

    cloud_summary = {
        "total_unique": len(latest_by_bid),
        "train_total": len(train_cloud),
        "train_non_skip": len(tr_nonskip),
        "train_labels": dict(Counter(str(r["label"]) for r in train_cloud)),
        "train_hands": dict(Counter(str(r.get("hand") or "unknown") for r in tr_nonskip)),
        "dev_val_total": len(dev_cloud),
        "dev_val_non_skip": len(dv_nonskip),
        "dev_val_labels": dict(Counter(str(r["label"]) for r in dev_cloud)),
        "dev_val_hands": dict(Counter(str(r.get("hand") or "unknown") for r in dv_nonskip)),
        "heldout_overlap": 0,
    }

    # 2. Compute Uniform-v2 baselines on Train-322 and Cold Dev-Val-87
    comp = json.loads(COMPLETE_410_READOUT.read_text(encoding="utf-8"))
    cv7_map = {str(r["match_id"]): r for r in comp["pure_cv_v7"]["per_match"]}
    hero7_map = {str(r["match_id"]): r for r in comp["v7_hybrid_tier5_dual_var"]["per_match"]}

    # Cached uniform 1-model whole-match adaptive zoom (newest clean adaptive zoom per match)
    zoom_all: dict[str, tuple[str, int, int]] = {}
    zoom_adapt_only: dict[str, tuple[str, int, int]] = {}
    for src_name, src_dir in ADAPTIVE_ZOOM_SOURCES:
        if not src_dir.is_dir():
            continue
        for fp in src_dir.glob("*.json"):
            d = json.loads(fp.read_text(encoding="utf-8"))
            mid = str(d.get("match_id") or fp.stem)
            if mid not in (train_set | dev_set):
                continue
            if d.get("points_a") is None or d.get("points_b") is None:
                continue
            pa, pb = int(d["points_a"]), int(d["points_b"])
            zoom_all[mid] = (src_name, pa, pb)
            if src_name != "wmrz2_ov":
                zoom_adapt_only[mid] = (src_name, pa, pb)

    def _eval_pred_map(pred_fn: Any) -> dict[str, Any]:
        tr_errs = [float(pred_fn(m)) for m in train_ids]
        dv_errs = [float(pred_fn(m)) for m in dev_ids]
        return {
            "train_322": bootstrap_summary(tr_errs),
            "dev_val_87": bootstrap_summary(dv_errs),
            "generalization_gap": round(float(np.mean(dv_errs) - np.mean(tr_errs)), 4),
        }

    def _zoom_err_full(mp: dict[str, tuple[str, int, int]], mid: str) -> float:
        if mid in mp:
            _, pa, pb = mp[mid]
            g = gold[mid]
            return err_best(pa, pb, int(g["final_points_a"]), int(g["final_points_b"]))
        return float(cv7_map[mid]["err_best"])

    def _zoom_cov_metrics(mp: dict[str, tuple[str, int, int]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for sname, mids in (("train_322", train_ids), ("dev_val_87", dev_ids)):
            cov = [m for m in mids if m in mp]
            errs = [
                err_best(mp[m][1], mp[m][2], int(gold[m]["final_points_a"]), int(gold[m]["final_points_b"]))
                for m in cov
            ]
            out[sname] = {
                **bootstrap_summary(errs),
                "coverage": f"{len(cov)}/{len(mids)}",
                "missing": len(mids) - len(cov),
                "sources": dict(Counter(mp[m][0] for m in cov)),
            }
        return out

    hero7_dv_errs = [float(hero7_map[m]["err_best"]) for m in dev_ids]
    zoom_all_dv_errs = [_zoom_err_full(zoom_all, m) for m in dev_ids]

    baselines = {
        "version": "uniform_v2_baselines",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split_counts": sp["counts"],
        "stream_counts": sp["stream_counts"],
        "cloud_labels_v2": cloud_summary,
        "models": {
            "uniform_pure_cv_v7": {
                "description": "Uniform Pure-CV v7 ($0 API, scaleaug 6fps temporal decoder)",
                **_eval_pred_map(lambda m: cv7_map[m]["err_best"]),
            },
            "uniform_baseline_v7_hero_t5": {
                "description": "Uniform Baseline v7 (Hero Tier 5 Hybrid)",
                **_eval_pred_map(lambda m: hero7_map[m]["err_best"]),
            },
            "uniform_1model_adaptive_zoom_cached_full": {
                "description": "Uniform 1-Model Cached Whole-Match Ref-Zoom (v12a > v10a > v9c > wmrz2, Pure-CV v7 fallback on missing)",
                **_eval_pred_map(lambda m: _zoom_err_full(zoom_all, m)),
                "covered_only": _zoom_cov_metrics(zoom_all),
                "dev_val_87_vs_hero_t5": paired_bootstrap_delta(zoom_all_dv_errs, hero7_dv_errs),
            },
            "uniform_1model_adaptive_only_cached": {
                "description": "Uniform 1-Model Adaptive Zoom Only (v12a > v10a > v9c, Pure-CV v7 fallback on missing)",
                **_eval_pred_map(lambda m: _zoom_err_full(zoom_adapt_only, m)),
                "covered_only": _zoom_cov_metrics(zoom_adapt_only),
            },
        },
        "invariants": {
            "zero_cal216_legacy_caches": True,
            "zero_v8_arb8_locks": True,
            "zero_dev_val_per_match_inspection": True,
            "heldout_103_locked": True,
        },
    }

    out_path = UNIFORM_DIR / "baselines.json"
    out_path.write_text(json.dumps(baselines, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print("Cloud labels:", json.dumps(cloud_summary))
    for k, v in baselines["models"].items():
        tr = v["train_322"]
        dv = v["dev_val_87"]
        print(
            f"  {k:42s} | Train-322: {tr['mean_mae']:.4f} +/- {tr['se']:.4f} (exact {tr['exact_pct']:.1f}%) "
            f"| Dev-Val-87: {dv['mean_mae']:.4f} +/- {dv['se']:.4f} (exact {dv['exact_pct']:.1f}%) "
            f"| gap={v['generalization_gap']:+.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
