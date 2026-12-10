#!/usr/bin/env python3
"""Clean 216 episode-level binary point-raise AUROC & p_unusable diagnostic audit.

Compares feature caches side-by-side on the exact 216 gold-HD single-camera OCR-clean v2.4
calibration matches across all 4 broadcast families (`cbjj_hud`, `ibjjf_hud`,
`smoothcomp_pbjjf`, `smoothcomp_sauevents`):
  - GT episode capture (episodes matched within +/-6.0s of a GT scoring event)
  - Binary point-raise AUROC (`auc_mean` using episode `p_points` mean; `auc_top3` using top-3 frame mean)
  - Mean `p_unusable` (`ps[:, 4]`), mean `p_points` on GT-matched vs non-GT episodes
  - Finger value accuracy (`+2/+3/+4`) on GT-matched single-award episodes
  - Mean `log_tile_px` crop scale diagnostic
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (BACKEND_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rollmetrics.video.hand_student_v2 import _binary_auroc
from rollmetrics.video.temporal_match_decoder import extract_candidate_episodes
from train_temporal_decoder import (
    fast_load_bout_features,
    load_refined_train_events,
    resolve_bout_npz_path,
)

DEFAULT_V24_DATASET = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl"
FAMILIES = ("cbjj_hud", "ibjjf_hud", "smoothcomp_pbjjf", "smoothcomp_sauevents")


def load_clean_216(dataset_path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r.get("gold_hd_singlecam_ocr_clean") is True and r.get("split") == "calibration"]


def audit_cache_on_clean216(
    rows: list[dict[str, Any]],
    cache_dir: Path,
    *,
    use_refined: bool = False,
) -> dict[str, Any]:
    """Computes Clean 216 episode capture, binary point-raise AUROC, p_unusable, and value acc."""
    fam_ep_y: dict[str, list[int]] = defaultdict(list)
    fam_ep_mean: dict[str, list[float]] = defaultdict(list)
    fam_ep_top3: dict[str, list[float]] = defaultdict(list)
    fam_ep_unusable: dict[str, list[float]] = defaultdict(list)
    fam_ep_log_px: dict[str, list[float]] = defaultdict(list)
    fam_gt_total: dict[str, int] = defaultdict(int)
    fam_gt_captured: dict[str, int] = defaultdict(int)
    fam_val_correct: dict[str, int] = defaultdict(int)
    fam_val_total: dict[str, int] = defaultdict(int)
    fam_frame_unusable: dict[str, list[float]] = defaultdict(list)

    refined_map = load_refined_train_events({str(r["match_id"]) for r in rows}) if use_refined else {}
    for row in rows:
        fam = str(row.get("hud_template") or "unknown")
        mid = str(row["match_id"])
        npz_path = resolve_bout_npz_path(row, cache_dir)
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing features.npz for {mid} in {cache_dir}")
        bf = fast_load_bout_features(npz_path)

        # Frame-level p_unusable diagnostic on valid raised hand tiles
        r_ok = bf.arrays.get("r_tile_ok")
        r_ps = bf.arrays.get("r_ps")
        if r_ok is not None and r_ps is not None and len(r_ok) > 0:
            valid = r_ok.astype(bool) & np.all(np.isfinite(r_ps), axis=1)
            if np.any(valid):
                fam_frame_unusable[fam].extend(r_ps[valid, 4].astype(float).tolist())

        eps, _sg = extract_candidate_episodes(
            bf.arrays,
            bf.frame_hw,
            fps=float(bf.meta.get("fps", 6.0)),
            merge_gap_sec=1.6,
            include_occluded_transitions=False,
        )
        off = float(row.get("start_sec", 0.0))
        gt = row.get("ground_truth") or {}
        ga, gb = int(gt.get("points_a", 0)), int(gt.get("points_b", 0))
        gt_evs = sorted(
            [
                {"t": float(g["video_sec"]) - off, "pts": int(g["pts_delta"])}
                for g in (gt.get("timeline_events") or [])
                if int(g.get("pts_delta", 0)) > 0
            ],
            key=lambda x: x["t"],
        )
        if mid in refined_map and sum(int(x["value"]) for x in refined_map[mid]) == ga + gb:
            gt_evs = [{"t": float(x["t"]), "pts": int(x["value"])} for x in refined_map[mid]]

        # Exact HUD-lag-aware greedy 1-to-1 matching [-16.0s, +3.0s] from train_temporal_decoder.py
        pairs: list[tuple[float, float, int, int]] = []
        for gi, gev in enumerate(gt_evs):
            for ei, ep in enumerate(eps):
                t_ep = float(ep.t_award) if ep.t_award > 0.0 else float(ep.t0)
                d = t_ep - gev["t"]
                if -16.0 <= d <= 3.0:
                    pairs.append((-float(ep.strength), abs(d + 3.5), gi, ei))
        pairs.sort()
        used_g: set[int] = set()
        used_ep: set[int] = set()
        ep_to_gt_pts: dict[int, int] = {}
        fam_gt_total[fam] += len(gt_evs)
        for _neg_s, _dt, gi, ei in pairs:
            if gi in used_g or ei in used_ep:
                continue
            used_g.add(gi)
            used_ep.add(ei)
            ep_to_gt_pts[ei] = gt_evs[gi]["pts"]
            fam_gt_captured[fam] += 1

        for idx, ep in enumerate(eps):
            is_pos = 1 if idx in used_ep else 0
            p_mean = float(ep.p_pts_mean) if np.isfinite(ep.p_pts_mean) else 0.0
            p_top3 = float(ep.p_pts_top3) if np.isfinite(ep.p_pts_top3) else 0.0
            p_un = float(ep.core_feats[11]) if len(ep.core_feats) > 11 and np.isfinite(ep.core_feats[11]) else 0.0
            fam_ep_y[fam].append(is_pos)
            fam_ep_mean[fam].append(p_mean)
            fam_ep_top3[fam].append(p_top3)
            fam_ep_unusable[fam].append(p_un)
            if ep.p6_feats is not None and len(ep.p6_feats) > 8 and np.isfinite(ep.p6_feats[8]):
                fam_ep_log_px[fam].append(float(ep.p6_feats[8]))
            if is_pos and ep_to_gt_pts[idx] in (2, 3, 4) and np.all(np.isfinite(ep.pv_wmean)):
                pred_pts = (2, 3, 4)[int(np.argmax(ep.pv_wmean))]
                fam_val_total[fam] += 1
                if pred_pts == ep_to_gt_pts[idx]:
                    fam_val_correct[fam] += 1

    def _summarize(fams: list[str]) -> dict[str, Any]:
        y = np.array([v for f in fams for v in fam_ep_y[f]], dtype=np.int32)
        sm = np.array([v for f in fams for v in fam_ep_mean[f]], dtype=np.float64)
        st = np.array([v for f in fams for v in fam_ep_top3[f]], dtype=np.float64)
        pu = np.array([v for f in fams for v in fam_ep_unusable[f]], dtype=np.float64)
        fr_u = np.array([v for f in fams for v in fam_frame_unusable[f]], dtype=np.float64)
        lpx = np.array([v for f in fams for v in fam_ep_log_px[f]], dtype=np.float64)
        pos = sum(fam_gt_captured[f] for f in fams)
        gt_n = sum(fam_gt_total[f] for f in fams)
        vc = sum(fam_val_correct[f] for f in fams)
        vt = sum(fam_val_total[f] for f in fams)
        return {
            "episodes": len(y),
            "pos": int(pos),
            "gt": int(gt_n),
            "capture_rate": round(pos / max(1, gt_n), 4),
            "auc_mean": round(_binary_auroc(y, sm), 4),
            "auc_top3": round(_binary_auroc(y, st), 4),
            "ep_p_unusable_mean": round(float(pu.mean()), 4) if len(pu) else None,
            "frame_p_unusable_mean": round(float(fr_u.mean()), 4) if len(fr_u) else None,
            "ep_p_points_pos_mean": round(float(sm[y == 1].mean()), 4) if np.any(y == 1) else None,
            "ep_p_points_neg_mean": round(float(sm[y == 0].mean()), 4) if np.any(y == 0) else None,
            "log_tile_px_mean": round(float(lpx.mean()), 4) if len(lpx) else None,
            "gt_ep_value_acc": round(vc / max(1, vt), 4),
            "gt_ep_value_n": int(vt),
        }

    out: dict[str, Any] = {"ALL": _summarize(list(FAMILIES))}
    for f in FAMILIES:
        out[f] = _summarize([f])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=DEFAULT_V24_DATASET)
    ap.add_argument("--cache", action="append", required=True, help="name=path pairs to audit")
    ap.add_argument("--use-refined", action="store_true", help="Use refined event labels instead of raw timeline_events")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    rows = load_clean_216(args.dataset)
    print(f"Clean 216 rows loaded: {len(rows)} (use_refined={args.use_refined})", flush=True)
    results: dict[str, Any] = {"clean_216_count": len(rows), "use_refined": args.use_refined, "caches": {}}
    for spec in args.cache:
        name, path_s = spec.split("=", 1)
        results["caches"][name] = audit_cache_on_clean216(rows, Path(path_s), use_refined=args.use_refined)
        print(f"=== {name} ({path_s}) ===")
        for fam in ("ALL", *FAMILIES):
            m = results["caches"][name][fam]
            print(
                f"  {fam:22s} pos={m['pos']:3d}/{m['gt']:3d} "
                f"auc_mean={m['auc_mean']:.4f} auc_top3={m['auc_top3']:.4f} "
                f"ep_unusable={m['ep_p_unusable_mean']:.4f} fr_unusable={m['frame_p_unusable_mean']:.4f} "
                f"val_acc={m['gt_ep_value_acc']:.4f}"
            )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
