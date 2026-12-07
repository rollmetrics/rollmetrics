#!/usr/bin/env python3
"""Student hand-signal model: fine-tuned DINOv2-S/14 on clip hand panels + harvest crops (pure CV at inference).

Training labels: Kory's human labels (weight 1.0) plus teacher labels from prelabels_v1.jsonl (Neon / agentic
escalation; weight 0.5 for confident 'accept', 0.25 otherwise). Scoring: human labels only, on venues held out of
training (GroupKFold by venue), per burst (mean of frame logits). Two heads:
  value  +2 / +3 / +4  (only bursts whose label is a finger count)
  signal points / advantage / penalty / other / unusable

Usage:
  .venv/bin/python scripts/train_hand_student.py [--teacher] [--folds 5] [--epochs 6]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_hand_from_labels as M

CACHE = Path("data/runtime/models/hand_student_v1")
SIZE = 224


def frames_for(r: dict[str, Any]) -> list[np.ndarray]:
    imgs = M.tile_images(r, k=6) + M.crop_images(r)[:6]
    return [cv2.resize(i, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC) for i in imgs]


def build_rows(use_teacher: bool) -> list[dict[str, Any]]:
    human = {k: r for k, r in M.load_latest(M.LABELS).items() if r["label"] in M.SIG_OF}
    rows = [r | {"src": "human", "w": 1.0} for r in human.values()]
    if use_teacher:
        sys.path.insert(0, "scripts")
        import label_hand_bursts as LB
        meta = {}
        for root in M.POOLS.values():
            for b in LB.build_bursts(root, 7):
                meta[b["burst_id"]] = b
        for bid, g in M.load_latest(M.PRELABELS).items():
            if bid in human or bid not in meta or g.get("signal") not in M.SIG_OF:
                continue
            w = 0.5 if g.get("route") == "accept" else 0.25
            rows.append({**meta[bid], "label": g["signal"], "src": "teacher", "w": w})
    return rows


def load_frames(rows: list[dict[str, Any]]) -> list[np.ndarray]:
    CACHE.mkdir(parents=True, exist_ok=True)
    out = []
    for r in rows:
        p = CACHE / f"{M.safe(r['burst_id'])}.npy"
        if p.exists():
            out.append(np.load(p))
            continue
        fr = frames_for(r)
        arr = np.stack(fr) if fr else np.zeros((0, SIZE, SIZE, 3), np.uint8)
        np.save(p, arr)
        out.append(arr)
    return out


class Student(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
        for p in self.backbone.parameters():
            p.requires_grad = False
        for blk in self.backbone.blocks[-4:]:  # fine-tune the last 4 transformer blocks
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.backbone.norm.parameters():
            p.requires_grad = True
        self.value = torch.nn.Linear(768, 3)
        self.signal = torch.nn.Linear(768, len(M.SIG))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.backbone.forward_features(x)
        z = torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], 1)
        return self.value(z), self.signal(z)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    h = img.shape[0]
    s = rng.uniform(0.75, 1.0)
    cw = int(h * s)
    x0, y0 = rng.randint(0, h - cw), rng.randint(0, h - cw)
    im = img[y0:y0 + cw, x0:x0 + cw]
    ang = rng.uniform(-18, 18)
    M_ = cv2.getRotationMatrix2D((cw / 2, cw / 2), ang, 1.0)
    im = cv2.warpAffine(im, M_, (cw, cw), borderMode=cv2.BORDER_REFLECT)
    if rng.random() < 0.5:  # simulate low arena resolution
        d = rng.randint(24, 64)
        im = cv2.resize(cv2.resize(im, (d, d), interpolation=cv2.INTER_AREA), (cw, cw), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.3:
        k = rng.choice([3, 5])
        im = cv2.GaussianBlur(im, (k, k), 0)
    if rng.random() < 0.5:
        im = cv2.flip(im, 1)
    im = cv2.convertScaleAbs(im, alpha=rng.uniform(0.8, 1.25), beta=rng.uniform(-20, 20))
    return cv2.resize(im, (SIZE, SIZE))


def to_tensor(batch: list[np.ndarray], device: str) -> torch.Tensor:
    x = torch.from_numpy(np.stack([cv2.cvtColor(b, cv2.COLOR_BGR2RGB) for b in batch])).permute(0, 3, 1, 2).float() / 255.0
    return ((x - MEAN) / STD).to(device)


def train_fold(rows: list[dict[str, Any]], frames: list[np.ndarray], tr_idx: list[int], epochs: int, device: str,
               seed: int) -> Student:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = Student().to(device)
    heads = list(model.value.parameters()) + list(model.signal.parameters())
    head_ids = {id(p) for p in heads}
    body = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": body, "lr": 2e-5}, {"params": heads, "lr": 1e-3}], weight_decay=0.05)
    yv = {i: M.VALUE.get(rows[i]["label"], -1) for i in tr_idx}
    ys = {i: M.SIG.index(M.SIG_OF[rows[i]["label"]]) for i in tr_idx}
    # class balance for the value head
    vc = np.bincount([yv[i] for i in tr_idx if yv[i] >= 0], minlength=3).astype(float) + 1
    vw = torch.tensor(vc.sum() / (3 * vc), dtype=torch.float32, device=device)
    sc = np.bincount([ys[i] for i in tr_idx], minlength=len(M.SIG)).astype(float) + 1
    sw = torch.tensor(sc.sum() / (len(M.SIG) * sc), dtype=torch.float32, device=device)
    model.train()
    for _ in range(epochs):
        # human bursts contribute every frame; teacher bursts contribute up to 4 random frames per epoch
        items = []
        for i in tr_idx:
            js = list(range(len(frames[i])))
            if rows[i]["src"] != "human":
                rng.shuffle(js)
                js = js[:4]
            items += [(i, j) for j in js]
        rng.shuffle(items)
        for b in range(0, len(items), 32):
            chunk = items[b:b + 32]
            x = to_tensor([augment(frames[i][j], rng) for i, j in chunk], device)
            lv, ls = model(x)
            w = torch.tensor([rows[i]["w"] for i, _ in chunk], device=device)
            tv = torch.tensor([yv[i] for i, _ in chunk], device=device)
            ts = torch.tensor([ys[i] for i, _ in chunk], device=device)
            loss_s = (F.cross_entropy(ls, ts, weight=sw, reduction="none") * w).mean()
            m = tv >= 0
            loss_v = (F.cross_entropy(lv[m], tv[m], weight=vw, reduction="none") * w[m]).mean() if m.any() else 0.0
            loss = loss_s + 1.5 * loss_v
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model: Student, frames: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    x = to_tensor(list(frames), device)
    lv, ls = model(x)
    return lv.softmax(1).mean(0).cpu().numpy(), ls.softmax(1).mean(0).cpu().numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=6)
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    rows = build_rows(args.teacher)
    frames = load_frames(rows)
    keep = [i for i, f in enumerate(frames) if len(f)]
    is_h = np.array([rows[i]["src"] == "human" for i in range(len(rows))])
    venues = sorted({rows[i]["venue"] for i in keep if is_h[i]})
    random.Random(42).shuffle(venues)
    fold_of = {v: k % args.folds for k, v in enumerate(venues)}
    print(f"{int(is_h.sum())} human, {int((~is_h).sum())} teacher rows; {len(keep)} with frames", flush=True)
    res = []
    for k in range(args.folds):
        te = [i for i in keep if is_h[i] and fold_of[rows[i]["venue"]] == k]
        tr = [i for i in keep if fold_of.get(rows[i]["venue"], -1) != k]
        model = train_fold(rows, frames, tr, args.epochs, device, seed=k)
        for i in te:
            pv, ps = predict(model, frames[i], device)
            res.append({"burst_id": rows[i]["burst_id"], "label": rows[i]["label"], "pv": pv.tolist(), "ps": ps.tolist()})
        print(f"fold {k}: train {len(tr)} test {len(te)}", flush=True)
    val = [r for r in res if r["label"] in M.VALUE]
    acc_v = float(np.mean([int(np.argmax(r["pv"])) == M.VALUE[r["label"]] for r in val])) if val else float("nan")
    acc_s = float(np.mean([int(np.argmax(r["ps"])) == M.SIG.index(M.SIG_OF[r["label"]]) for r in res]))
    conf = sorted(val, key=lambda r: -max(r["pv"]))
    top = conf[: max(1, len(conf) // 4)]
    acc_top = float(np.mean([int(np.argmax(r["pv"])) == M.VALUE[r["label"]] for r in top])) if top else float("nan")
    tag = "teacher" if args.teacher else "human"
    out = {"rows_human": int(is_h.sum()), "rows_teacher": int((~is_h).sum()), "value_acc": acc_v, "value_n": len(val),
           "value_acc_top25": acc_top, "signal_acc": acc_s, "signal_n": len(res)}
    (CACHE / f"cv_{tag}.json").write_text(json.dumps(out, indent=1))
    (CACHE / f"preds_{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
