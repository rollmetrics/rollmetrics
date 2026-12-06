#!/usr/bin/env python3
"""Tests dedicated RTMPose-Hand keypoints + a small learned finger classifier on harvested crops.

Runs rtmlib RTMPose-m Hand5 directly on each hand crop (whole crop as the box), builds
scale-invariant finger-geometry features, and evaluates a gradient-boosting classifier with
venue-grouped CV at the event level (same folds/metric as train_hand_cls_v2.py).
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_hand_cls_v2 as T  # noqa: E402

ROOT = Path("data/runtime/hand_crops/hand_harvest_v1")
OUT = Path("data/runtime/models/hand_kp_feats_v1.npz")


def feats21(kp: np.ndarray, sc: np.ndarray) -> np.ndarray:
    wrist = kp[0]
    mcp_mid = kp[9]
    palm = float(np.linalg.norm(mcp_mid - wrist)) + 1e-6
    axis = (mcp_mid - wrist) / palm
    out = []
    for mcp, pip, dip, tip in ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        d_tip = np.linalg.norm(kp[tip] - wrist) / palm
        d_pip = np.linalg.norm(kp[pip] - wrist) / palm
        proj = float(np.dot(kp[tip] - kp[mcp], axis)) / palm
        v1, v2 = kp[pip] - kp[mcp], kp[tip] - kp[pip]
        bend = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))
        out += [d_tip, d_tip - d_pip, proj, bend, float(sc[tip])]
    tips = kp[[8, 12, 16, 20]]
    spread = [np.linalg.norm(tips[i + 1] - tips[i]) / palm for i in range(3)]
    out += spread + [float(np.mean(sc))]
    return np.asarray(out, dtype=np.float32)


def main() -> int:
    from rtmlib import Hand

    hand = Hand(mode="lightweight", backend="onnxruntime", device="cpu")
    meta = [json.loads(x) for x in (ROOT / "crops_meta.jsonl").read_text().splitlines() if x.strip()]
    T.RAISE_WR_UP = 0.30
    samples = T.build_samples(meta, 10, 6)
    X, y, ev, grp = [], [], [], []
    for i, s in enumerate(samples):
        img = cv2.imread(str(ROOT / "raw" / s["match_id"] / s["file"]))
        if img is None:
            continue
        big = cv2.resize(img, (256, 256), interpolation=cv2.INTER_CUBIC)
        kps, scs = hand.pose_model(big, bboxes=[[0, 0, 256, 256]])
        if not len(kps):
            continue
        X.append(feats21(kps[0], scs[0]))
        y.append(T.CLASSES.index(s["label"]))
        ev.append(s["event_key"])
        grp.append(s["event_id"] or s["match_id"])
        if i % 500 == 0:
            print(f"  {i}/{len(samples)}", flush=True)
    X, y = np.stack(X), np.asarray(y)
    np.savez(OUT, X=X, y=y, ev=np.asarray(ev), grp=np.asarray(grp))
    from sklearn.ensemble import HistGradientBoostingClassifier

    groups = sorted(set(grp))
    random.Random(42).shuffle(groups)
    fold_of = {g: i % 4 for i, g in enumerate(groups)}
    folds = np.asarray([fold_of[g] for g in grp])
    ok = n = 0
    for k in range(4):
        tr, va = folds != k, folds == k
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, class_weight="balanced")
        clf.fit(X[tr], y[tr])
        P = clf.predict_proba(X[va])
        by: dict[str, list[np.ndarray]] = defaultdict(list)
        tru: dict[str, int] = {}
        for p, e, t in zip(P, np.asarray(ev)[va], y[va], strict=False):
            full = np.zeros(4)
            full[clf.classes_] = p
            by[e].append(full)
            tru[e] = int(t)
        for e, ps in by.items():
            if tru[e] == 3:
                continue
            n += 1
            ok += int(int(np.argmax(np.mean(ps, axis=0)[:3])) == tru[e])
    print(f"RTMPose-Hand + GBM: event value acc {ok}/{n} = {ok / max(1, n):.3f} (frames={len(y)}, classes={dict(Counter(y.tolist()))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
