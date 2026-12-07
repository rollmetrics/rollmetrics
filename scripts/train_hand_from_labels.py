#!/usr/bin/env python3
"""First hand-signal model trained on Kory's trusted burst labels (pure CV at inference, $0.00).

Two tasks, both scored per burst on held-out venues (GroupKFold by venue):
  A. value:  +2 / +3 / +4 among bursts labeled with a readable finger count
  B. signal: points / advantage / penalty / other gesture / unusable (for routing clips)
Inputs (compared):
  crops  - harvested hand crops (the 8 sharpest 112 px crops per burst, from the GPU harvest)
  tiles  - hand panel of the rendered 30 fps clip (raw pixels, RTMW-centred), 6 frames across the held window
Embedding: frozen DINOv2-S/14, colour and grey+CLAHE (Issue #5 anti-shortcut preprocessing), mean over frames;
linear probe (logistic regression). Optional: Neon 'accept' pre-labels on unlabeled bursts as extra training data
(never used for scoring). Baselines: class prior, and Neon's own guess on the same bursts.

Usage:
  .venv/bin/python scripts/train_hand_from_labels.py [--neon] [--out data/runtime/models/hand_from_labels_v1]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

LABELS = Path("knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl")
PRELABELS = Path("data/runtime/hand_crops/vlm_pilot_v1/prelabels_v1.jsonl")
POOLS = {"hand_harvest_v2": Path("data/runtime/hand_crops/hand_harvest_v2"),
         "venue_scan_v1": Path("data/runtime/hand_crops/venue_scan_v1")}
VALUE = {"two": 0, "three": 1, "four": 2}
SIG = ["points", "advantage", "penalty", "other", "unusable"]
SIG_OF = {"two": "points", "three": "points", "four": "points", "points_unclear": "points", "advantage": "advantage",
          "penalty": "penalty", "fist": "penalty", "open_palm": "advantage", "winner_raise": "other",
          "procedural": "other", "cancel_score": "other", "deduction": "other", "dq": "other", "not_signal": "other",
          "cant_tell": "unusable", "hand_not_visible": "unusable", "ref_not_tracked": "unusable",
          "other_mat_ref": "unusable"}
VID_PRE = 1.0  # must match render_burst_gifs.VID_PRE
CLAHE = cv2.createCLAHE(2.2, (4, 4))


def pool_of(match_id: str) -> str:
    return "hand_harvest_v2" if match_id.startswith("fac_") else "venue_scan_v1"


def safe(bid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", bid)


def load_latest(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if path.exists():
        for x in path.read_text().splitlines():
            if x.strip():
                try:
                    r = json.loads(x)
                except json.JSONDecodeError:
                    continue
                out[r["burst_id"]] = r
    return out


def crop_images(r: dict[str, Any]) -> list[np.ndarray]:
    root = POOLS[pool_of(r["match_id"])] / "raw"
    imgs = [cv2.imread(str(root / f)) for f in r.get("frames", [])]
    return [i for i in imgs if i is not None]


def tile_images(r: dict[str, Any], k: int = 6) -> list[np.ndarray]:
    p = POOLS[pool_of(r["match_id"])] / "videos" / f"{safe(r['burst_id'])}_side.mp4"
    if not p.exists():
        return []
    cap = cv2.VideoCapture(str(p))
    dur = max(0.2, float(r["t1"]) - float(r["t0"]))
    out = []
    for t in np.linspace(VID_PRE, VID_PRE + dur, k):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if ok:
            h = f.shape[0]
            out.append(f[:, -h:][6:-6, 6:-6])  # right panel (hand), drop the coloured border
    cap.release()
    return out


def prep(img: np.ndarray, gray: bool) -> np.ndarray:
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_CUBIC)
    if gray:
        img = cv2.cvtColor(CLAHE.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@torch.no_grad()
def embed_sets(sets: list[list[np.ndarray]], model: torch.nn.Module, device: str, gray: bool) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    feats = []
    for imgs in sets:
        if not imgs:
            feats.append(None)
            continue
        x = torch.from_numpy(np.stack([prep(i, gray) for i in imgs])).to(device).permute(0, 3, 1, 2).float() / 255.0
        f = model.forward_features((x - mean) / std)
        v = torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], 1).mean(0)
        feats.append(v.cpu().numpy())
    dim = next(f.shape[0] for f in feats if f is not None)
    return np.stack([f if f is not None else np.full(dim, np.nan) for f in feats])


def feats21(kp: np.ndarray, sc: np.ndarray) -> np.ndarray:
    """Finger geometry from 21 hand keypoints (same features as eval_hand_kp_classifier.py)."""
    wrist, mcp_mid = kp[0], kp[9]
    palm = float(np.linalg.norm(mcp_mid - wrist)) + 1e-6
    axis = (mcp_mid - wrist) / palm
    out = []
    for mcp, pip, _dip, tip in ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        d_tip = np.linalg.norm(kp[tip] - wrist) / palm
        d_pip = np.linalg.norm(kp[pip] - wrist) / palm
        proj = float(np.dot(kp[tip] - kp[mcp], axis)) / palm
        v1, v2 = kp[pip] - kp[mcp], kp[tip] - kp[pip]
        bend = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))
        out += [d_tip, d_tip - d_pip, proj, bend, float(sc[tip])]
    tips = kp[[8, 12, 16, 20]]
    out += [np.linalg.norm(tips[i + 1] - tips[i]) / palm for i in range(3)] + [float(np.mean(sc))]
    return np.asarray(out, dtype=np.float32)


def kp_sets(sets: list[list[np.ndarray]]) -> np.ndarray:
    """RTMPose-m hand (21 kp) on every frame; confidence-weighted mean + max of finger features per burst."""
    from rtmlib import Hand
    hand = Hand(mode="lightweight", backend="onnxruntime", device="cpu")
    out = []
    for imgs in sets:
        fs, ws = [], []
        for img in imgs:
            big = cv2.resize(img, (256, 256), interpolation=cv2.INTER_CUBIC)
            kps, scs = hand.pose_model(big, bboxes=[[0, 0, 256, 256]])
            if len(kps):
                fs.append(feats21(kps[0], scs[0]))
                ws.append(float(np.mean(scs[0])) + 1e-3)
        if not fs:
            out.append(np.full(58, np.nan, np.float32))
            continue
        F, Wt = np.stack(fs), np.asarray(ws)[:, None]
        out.append(np.concatenate([(F * Wt).sum(0) / Wt.sum(), F.max(0)]))
    return np.stack(out)


def cv_eval(X: np.ndarray, y: np.ndarray, groups: np.ndarray, test_mask: np.ndarray, w: np.ndarray,
            n_cls: int, C: float = 0.2, folds: int = 5, model: str = "lr") -> tuple[np.ndarray, np.ndarray]:
    """Venue-grouped CV. Scores only rows in test_mask (human labels); trains on all rows from other venues."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    venues = sorted(set(groups[test_mask]))
    rng = np.random.default_rng(42)
    rng.shuffle(venues)
    fold_of = {v: i % folds for i, v in enumerate(venues)}
    pred = np.full(len(y), -1)
    prob = np.zeros((len(y), n_cls))
    for k in range(folds):
        te = test_mask & np.array([fold_of.get(g, -1) == k for g in groups])
        tr = np.array([fold_of.get(g, -2) != k for g in groups]) & ~np.isnan(X).any(1)
        te &= ~np.isnan(X).any(1)
        if te.sum() == 0 or len(set(y[tr])) < 2:
            continue
        sc = StandardScaler().fit(X[tr])
        if model == "gb":
            from sklearn.ensemble import HistGradientBoostingClassifier
            clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08, max_iter=200, class_weight="balanced")
        else:
            clf = LogisticRegression(max_iter=4000, class_weight="balanced", C=C)
        clf.fit(sc.transform(X[tr]), y[tr], sample_weight=w[tr])
        p = clf.predict_proba(sc.transform(X[te]))
        full = np.zeros((te.sum(), n_cls))
        full[:, clf.classes_] = p
        prob[te] = full
        pred[te] = full.argmax(1)
    return pred, prob


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--neon", action="store_true", help="Add Neon 'accept' pre-labels on unlabeled bursts to training")
    ap.add_argument("--out", type=Path, default=Path("data/runtime/models/hand_from_labels_v1"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    human = {k: r for k, r in load_latest(LABELS).items() if r["label"] != "skip" and r["label"] in SIG_OF}
    pre = load_latest(PRELABELS)
    rows: list[dict[str, Any]] = [r | {"src": "human"} for r in human.values()]
    if args.neon:
        # pre-label records lack burst geometry; borrow it from the labeling queue file
        queue = load_latest(Path("data/runtime/hand_crops/vlm_pilot_v1/queue_next300.jsonl"))
        meta = {}
        for root in POOLS.values():
            import sys
            sys.path.insert(0, "scripts")
            import label_hand_bursts as LB
            for b in LB.build_bursts(root, 7):
                meta[b["burst_id"]] = b
        for bid, g in pre.items():
            if bid in human or g.get("route") != "accept" or bid not in meta or bid not in queue:
                continue
            b = meta[bid]
            rows.append({**b, "label": g["signal"], "hand": g.get("hand"), "src": "neon"})
    print(f"{sum(r['src'] == 'human' for r in rows)} human rows, {sum(r['src'] == 'neon' for r in rows)} Neon rows")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(device).eval()
    cache = args.out / f"feats_{len(rows)}{'_neon' if args.neon else ''}.npz"
    if cache.exists():
        d = np.load(cache)
        feats = {k: d[k] for k in d.files}
    else:
        crops = [crop_images(r) for r in rows]
        tiles = [tile_images(r) for r in rows]
        feats = {"crops_color": embed_sets(crops, model, device, False), "crops_gray": embed_sets(crops, model, device, True),
                 "tiles_color": embed_sets(tiles, model, device, False), "tiles_gray": embed_sets(tiles, model, device, True),
                 "kp_crops": kp_sets(crops), "kp_tiles": kp_sets(tiles)}
        np.savez(cache, **feats)
    if "kp_crops" not in feats:
        crops = [crop_images(r) for r in rows]
        tiles = [tile_images(r) for r in rows]
        feats["kp_crops"], feats["kp_tiles"] = kp_sets(crops), kp_sets(tiles)
        np.savez(cache, **feats)
    feats["kp_both"] = np.concatenate([feats["kp_crops"], feats["kp_tiles"]], 1)
    feats["crops_both"] = np.concatenate([feats["crops_color"], feats["crops_gray"]], 1)
    feats["tiles_both"] = np.concatenate([feats["tiles_color"], feats["tiles_gray"]], 1)
    feats["crops+tiles"] = np.concatenate([feats["crops_gray"], feats["tiles_gray"]], 1)

    groups = np.array([r["venue"] for r in rows])
    is_h = np.array([r["src"] == "human" for r in rows])
    w = np.where(is_h, 1.0, 0.5)
    lines = ["# Hand-signal model v1 (trained on Kory's labels)", "",
             f"Human-labeled bursts: {is_h.sum()} from {len(set(groups[is_h]))} venues. Neon rows added: {(~is_h).sum()}.",
             "All scores are per burst on venues held out of training (5-fold, grouped by venue).", ""]
    report: dict[str, Any] = {}
    # Task A: value
    ya = np.array([VALUE.get(r["label"], -1) for r in rows])
    ma = ya >= 0
    prior_a = Counter(ya[ma & is_h]).most_common(1)[0][1] / (ma & is_h).sum()
    neon_a = [(VALUE.get((r.get("vlm_guess") or {}).get("signal"), -1), VALUE[r["label"]]) for r in rows
              if r["src"] == "human" and r["label"] in VALUE and r.get("vlm_guess")]
    lines += ["## A. Finger count (+2 / +3 / +4)", "",
              f"{(ma & is_h).sum()} human bursts: {dict(Counter(r['label'] for r in rows if r['src'] == 'human' and r['label'] in VALUE))}",
              "", "| model | accuracy |", "| :--- | ---: |",
              f"| always +2 (prior) | {prior_a:.1%} |"]
    if neon_a:
        lines.append(f"| Neon guess (same bursts it saw, {len(neon_a)}) | {np.mean([a == b for a, b in neon_a]):.1%} |")
    for name, X in feats.items():
        for mdl in (("lr", "gb") if name.startswith("kp") else ("lr",)):
            Xa = np.nan_to_num(X[ma], nan=0.0) if mdl == "gb" else X[ma]
            pred, _ = cv_eval(Xa, ya[ma], groups[ma], is_h[ma], w[ma], 3, model=mdl)
            sel = (pred >= 0) & is_h[ma]
            acc = float((pred[sel] == ya[ma][sel]).mean()) if sel.any() else float("nan")
            report[f"A_{name}_{mdl}"] = acc
            lines.append(f"| {'keypoints' if name.startswith('kp') else 'DINOv2'} {name} {mdl} | {acc:.1%} ({sel.sum()}) |")
    # Task B: signal type
    yb = np.array([SIG.index(SIG_OF[r["label"]]) if r["label"] in SIG_OF else -1 for r in rows])
    mb = yb >= 0
    prior_b = Counter(yb[mb & is_h]).most_common(1)[0][1] / (mb & is_h).sum()
    lines += ["", "## B. Signal type (points / advantage / penalty / other / unusable)", "",
              f"{(mb & is_h).sum()} human bursts: {dict(Counter(SIG_OF[r['label']] for r in rows if r['src'] == 'human'))}",
              "", "| model | accuracy | unusable recall |", "| :--- | ---: | ---: |",
              f"| most common class (prior) | {prior_b:.1%} | n/a |"]
    best = (None, -1.0, None)
    for name, X in feats.items():
        pred, _prob = cv_eval(X[mb], yb[mb], groups[mb], is_h[mb], w[mb], len(SIG))
        sel = (pred >= 0) & is_h[mb]
        acc = float((pred[sel] == yb[mb][sel]).mean()) if sel.any() else float("nan")
        un = sel & (yb[mb] == SIG.index("unusable"))
        rec = float((pred[un] == SIG.index("unusable")).mean()) if un.any() else float("nan")
        report[f"B_{name}"] = acc
        lines.append(f"| DINOv2 {name} | {acc:.1%} ({sel.sum()}) | {rec:.0%} |")
        if acc > best[1]:
            best = (name, acc, (pred, sel))
    if best[2] is not None:
        pred, sel = best[2]
        cm = Counter((SIG[t], SIG[p]) for t, p in zip(yb[mb][sel], pred[sel], strict=False))
        lines += ["", f"Confusion for best signal model ({best[0]}), true > predicted:", "",
                  "| true | " + " | ".join(SIG) + " |", "| :--- |" + " ---: |" * len(SIG)]
        for t in SIG:
            lines.append(f"| {t} | " + " | ".join(str(cm[(t, p)]) for p in SIG) + " |")
    (args.out / f"report{'_neon' if args.neon else ''}.md").write_text("\n".join(lines) + "\n")
    (args.out / f"summary{'_neon' if args.neon else ''}.json").write_text(json.dumps(report, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
