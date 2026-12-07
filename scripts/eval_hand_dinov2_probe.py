#!/usr/bin/env python3
"""Frozen DINOv2 embeddings + linear probe for referee finger counting (small-data, pure CV, $0.00).

Same samples, venue-grouped folds, and event-level metric as train_hand_cls_v2.py.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_hand_cls_v2 as T  # noqa: E402

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/runtime/hand_crops/hand_harvest_v1")
CACHE = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/runtime/models/hand_dinov2_feats_v1.npz")


def embed(samples: list[dict], model: torch.nn.Module, device: str, gray: bool) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = []
    batch = []
    for s in samples:
        img = cv2.imread(str(ROOT / "raw" / s["match_id"] / s["file"]))
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_CUBIC)
        if gray:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.cvtColor(cv2.createCLAHE(2.2, (4, 4)).apply(g), cv2.COLOR_GRAY2BGR)
        batch.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if len(batch) == 64:
            out.append(_run(batch, model, device, mean, std))
            batch = []
    if batch:
        out.append(_run(batch, model, device, mean, std))
    return np.concatenate(out)


@torch.no_grad()
def _run(batch, model, device, mean, std) -> np.ndarray:
    x = torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2).float() / 255.0
    x = (x - mean) / std
    f = model.forward_features(x)
    cls = f["x_norm_clstoken"]
    patch = f["x_norm_patchtokens"].mean(1)
    return torch.cat([cls, patch], 1).cpu().numpy()


def main() -> int:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    meta = [json.loads(x) for x in (ROOT / "crops_meta.jsonl").read_text().splitlines() if x.strip()]
    T.RAISE_WR_UP = 0.30
    samples = T.build_samples(meta, 10, 6)
    if CACHE.exists():
        d = np.load(CACHE, allow_pickle=True)
        Xc, Xg = d["Xc"], d["Xg"]
    else:
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()
        Xc = embed(samples, model, device, gray=False)
        Xg = embed(samples, model, device, gray=True)
        np.savez(CACHE, Xc=Xc, Xg=Xg)
    y = np.asarray([T.CLASSES.index(s["label"]) for s in samples])
    ev = np.asarray([s["event_key"] for s in samples])
    grp = [s["event_id"] or s["match_id"] for s in samples]
    groups = sorted(set(grp))
    random.Random(42).shuffle(groups)
    fo = {g: i % 4 for i, g in enumerate(groups)}
    folds = np.asarray([fo[g] for g in grp])
    for name, X in (("color", Xc), ("gray+CLAHE", Xg), ("both", np.concatenate([Xc, Xg], 1))):
        for C in (0.05, 0.2, 1.0):
            ok = n = 0
            for k in range(4):
                tr, va = folds != k, folds == k
                sc = StandardScaler().fit(X[tr])
                clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=C).fit(sc.transform(X[tr]), y[tr])
                P = clf.predict_proba(sc.transform(X[va]))
                by: dict[str, list] = defaultdict(list)
                tru: dict[str, int] = {}
                for p, e, t in zip(P, ev[va], y[va], strict=False):
                    f = np.zeros(4)
                    f[clf.classes_] = p
                    by[e].append(f)
                    tru[e] = int(t)
                for e, ps in by.items():
                    if tru[e] == 3:
                        continue
                    n += 1
                    ok += int(int(np.argmax(np.mean(ps, 0)[:3])) == tru[e])
            print(f"DINOv2-S/14 {name:10s} C={C:<4}: event value acc {ok}/{n} = {ok / n:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
