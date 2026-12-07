#!/usr/bin/env python3
"""Student hand-signal model: fine-tuned DINOv2-S/14 on clip hand panels + harvest crops (pure CV at inference).

Training labels: Kory's human labels (weight 1.0) plus teacher labels from prelabels_v1.jsonl (Neon / agentic
escalation; weight 0.5 for confident 'accept', 0.25 otherwise). Scoring: human labels only, on venues held out of
training (GroupKFold by venue), per burst (mean of frame logits). Two heads:
  value  +2 / +3 / +4  (only bursts whose label is a finger count)
  signal points / advantage / penalty / other / unusable

Usage:
  .venv/bin/python scripts/train_hand_student.py [--teacher] [--folds 5] [--epochs 6]
  # Final model: train on every row (human + teacher, no folds), calibrate thresholds from the out-of-fold
  # predictions, save student_final.pt + student_final.onnx + student_final.json, optionally upload to GCS
  .venv/bin/python scripts/train_hand_student.py --teacher --final [--upload gs://rollmetrics-ibjjf-vault/models/hand_student_v1]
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


def calibrate_thresholds(preds: list[dict[str, Any]], target_acc: float = 0.95, min_n: int = 10,
                         max_false_suppress: float = 0.03) -> dict[str, Any]:
    """Confidence gates from out-of-fold (venue-held-out) predictions on human labels.

    value_threshold: lowest max-prob level whose calls (conf >= level) reach target_acc on +2/+3/+4.
    nonpoints_threshold: lowest signal max-prob (>= 0.5) at which a non-points call (advantage, penalty, other,
    unusable) hides a true points burst at most max_false_suppress of the time.
    """
    val = sorted((r for r in preds if r["label"] in M.VALUE), key=lambda r: -max(r["pv"]))
    value_thr, cov, acc_at = 1.0, 0, float("nan")
    hits = 0
    for i, r in enumerate(val):
        hits += int(int(np.argmax(r["pv"])) == M.VALUE[r["label"]])
        if i + 1 >= min_n and hits / (i + 1) >= target_acc:
            value_thr, cov, acc_at = float(max(r["pv"])), i + 1, hits / (i + 1)
    nonpts_thr, nonpts_n, nonpts_fs = 1.0, 0, float("nan")
    for t in np.arange(0.5, 0.96, 0.05):
        sub = [r for r in preds if int(np.argmax(r["ps"])) != 0 and max(r["ps"]) >= t]
        if len(sub) < min_n:
            continue
        fs = float(np.mean([M.SIG_OF[r["label"]] == "points" for r in sub]))
        if fs <= max_false_suppress:
            nonpts_thr, nonpts_n, nonpts_fs = round(float(t), 2), len(sub), fs
            break
    return {"value_threshold": round(value_thr, 4), "value_threshold_coverage": f"{cov}/{len(val)}",
            "value_acc_at_threshold": round(acc_at, 4), "value_target_acc": target_acc,
            "nonpoints_threshold": nonpts_thr, "nonpoints_calls_at_threshold": nonpts_n,
            "nonpoints_false_suppress_rate": round(nonpts_fs, 4) if nonpts_n else None}


def export_onnx(model: Student, path: Path) -> bool:
    """Exports the student (fixed 224 px, dynamic batch) to ONNX and checks parity against torch on CPU."""
    model = model.to("cpu").eval()
    x = torch.randn(2, 3, SIZE, SIZE)
    try:
        torch.onnx.export(model, (x,), str(path), input_names=["pixels"], output_names=["value_logits", "signal_logits"],
                          dynamic_axes={"pixels": {0: "batch"}, "value_logits": {0: "batch"}, "signal_logits": {0: "batch"}},
                          opset_version=17, dynamo=False)
        import onnxruntime as ort
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        ov, osig = sess.run(None, {"pixels": x.numpy()})
        with torch.no_grad():
            tv, ts = model(x)
        err = max(float(np.abs(ov - tv.numpy()).max()), float(np.abs(osig - ts.numpy()).max()))
        print(f"ONNX parity max abs logit diff: {err:.2e}", flush=True)
        return err < 1e-2
    except Exception as exc:  # noqa: BLE001 - keep the torch path when export is not possible
        print(f"ONNX export skipped: {exc}", flush=True)
        path.unlink(missing_ok=True)
        return False


def train_final(args: argparse.Namespace, device: str) -> int:
    rows = build_rows(True)
    frames = load_frames(rows)
    keep = [i for i, f in enumerate(frames) if len(f)]
    is_h = [rows[i]["src"] == "human" for i in keep]
    print(f"final: {sum(is_h)} human + {len(keep) - sum(is_h)} teacher rows with frames", flush=True)
    oof = [json.loads(x) for x in (CACHE / "preds_teacher.jsonl").read_text().splitlines() if x.strip()]
    cal = calibrate_thresholds(oof)
    model = train_fold(rows, frames, keep, args.epochs, device, seed=1234)
    model = model.to("cpu").eval()
    meta = {"model": "hand_student_v1", "backbone": "dinov2_vits14 (last 4 blocks fine-tuned)", "input_size": SIZE,
            "input": "RGB, ImageNet mean/std, NCHW float32; crop = RTMW-centred hand at 2.6x hand span (min 56 px), "
                     "resized to 360 px, gentle CLAHE (1.6, 3x3) on L, 6 px border trimmed, resized to 224",
            "value_classes": ["two", "three", "four"], "signal_classes": list(M.SIG),
            "rows_human": int(sum(is_h)), "rows_teacher": int(len(keep) - sum(is_h)), "epochs": args.epochs,
            "oof_source": "preds_teacher.jsonl (venue-held-out 5-fold)", **cal}
    cv = CACHE / "cv_teacher.json"
    if cv.exists():
        meta["cv"] = json.loads(cv.read_text())
    pt = CACHE / "student_final.pt"
    torch.save({"state_dict": model.state_dict(), "meta": meta}, pt)
    onnx_ok = export_onnx(model, CACHE / "student_final.onnx")
    meta["onnx"] = "student_final.onnx" if onnx_ok else None
    (CACHE / "student_final.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1), flush=True)
    if args.upload:
        import subprocess
        files = [pt, CACHE / "student_final.json"] + ([CACHE / "student_final.onnx"] if onnx_ok else [])
        subprocess.run(["gcloud", "storage", "cp", *map(str, files), args.upload.rstrip("/") + "/"], check=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--final", action="store_true", help="Train on all rows (human + teacher, no folds) and export")
    ap.add_argument("--upload", type=str, default="", help="GCS prefix for the final checkpoint (with --final)")
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if args.final:
        return train_final(args, device)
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
