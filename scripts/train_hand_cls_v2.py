#!/usr/bin/env python3
"""Builds a HUD-aligned referee hand dataset and trains a low-res hand classifier (pure CV, $0.00).

Labels:
  - positive windows: the dominant raised-arm burst in [hud_t-16s, hud_t+2s] gets the HUD value
    (two / three / four); keep the sharpest K frames per event.
  - quiet + advantage windows: raised-arm frames become `other` (non-scoring raises, waves, hair).
Preprocessing: grayscale + CLAHE (anti venue/color shortcut), 96x96.
Augmentation: offline low-res degradations (downscale to 16-36px, motion blur, JPEG).
Validation: GroupKFold by event_id (stream/venue), event-level accuracy = argmax of mean
softmax over the event's frames among {two, three, four}.

Usage:
  .venv/bin/python scripts/train_hand_cls_v2.py --crops data/runtime/hand_crops/hand_harvest_v1 \
      --out data/runtime/models/hand_cls_v2 [--folds 4] [--epochs 30]
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CLASSES = ("two", "three", "four", "other")
VAL2CLS = {2: "two", 3: "three", 4: "four"}
RAISE_WR_UP = 0.30


IMGSZ = 96


def preprocess(bgr: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(cv2.resize(bgr, (IMGSZ, IMGSZ), interpolation=cv2.INTER_AREA if bgr.shape[0] > IMGSZ else cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4)).apply(g)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def degrade(img: np.ndarray, rng: random.Random) -> list[np.ndarray]:
    out = []
    s = rng.choice([16, 20, 24, 30, 36])
    out.append(cv2.resize(cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA), (IMGSZ, IMGSZ), interpolation=cv2.INTER_LINEAR))
    k = rng.choice([5, 7, 9])
    kern = np.zeros((k, k), np.float32)
    ang = rng.random()
    if ang < 0.33:
        kern[k // 2, :] = 1.0 / k
    elif ang < 0.66:
        kern[:, k // 2] = 1.0 / k
    else:
        np.fill_diagonal(kern, 1.0 / k)
    out.append(cv2.filter2D(img, -1, kern))
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(20, 55)])
    if ok:
        out.append(cv2.imdecode(enc, cv2.IMREAD_COLOR))
    return out


def _bursts(frames: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    out: list[list[dict[str, Any]]] = []
    for arm in ("left", "right"):
        fr = sorted((f for f in frames if f["arm"] == arm and f["wr_up"] >= RAISE_WR_UP), key=lambda f: f["t"])
        cur: list[dict[str, Any]] = []
        for f in fr:
            if cur and f["t"] - cur[-1]["t"] > 0.45:
                out.append(cur)
                cur = []
            cur.append(f)
        if cur:
            out.append(cur)
    return out


def build_samples(meta: list[dict[str, Any]], k_pos: int, k_neg: int) -> list[dict[str, Any]]:
    if any(m.get("kind") == "frame" for m in meta):
        return build_samples_v3(meta, k_pos, k_neg)
    return build_samples_v1(meta, k_pos, k_neg)


def _quality_ok(f: dict[str, Any]) -> bool:
    """Frame-level rejection: scoreboard-mask overlap, face/head touches, tiny or off-axis hands."""
    if f.get("black_frac", 0.0) > 0.05 or f["crop_px"] < 24 or f["hand_conf"] < 0.45:
        return False
    if f.get("face_dist") is not None and f["face_dist"] < 0.85:
        return False
    if f.get("nose_dy") is not None and f["nose_dy"] < 0.15:
        return False
    return f["wr_up"] >= 0.40 and f.get("hand_dx_sh", 0.0) <= 1.2


def _stable_bursts(frames: list[dict[str, Any]], ref_track: int | None) -> list[list[dict[str, Any]]]:
    """Bursts of consecutive quality frames on one arm of the window's referee track with a steady hand."""
    out: list[list[dict[str, Any]]] = []
    for arm in ("left", "right"):
        fr = sorted((f for f in frames if f["arm"] == arm and _quality_ok(f)
                     and (ref_track is None or f.get("ref_track") == ref_track)), key=lambda f: f["t"])
        cur: list[dict[str, Any]] = []
        for f in fr:
            if cur:
                gap = f["t"] - cur[-1]["t"]
                move = float(np.hypot(f["hand_cx"] - cur[-1]["hand_cx"], f["hand_cy"] - cur[-1]["hand_cy"]))
                if gap > 0.30 or move > 0.6 * max(8.0, f["span_px"]) * max(1.0, gap / 0.125):
                    out.append(cur)
                    cur = []
            cur.append(f)
        if cur:
            out.append(cur)
    return [b for b in out if (b[-1]["t"] - b[0]["t"]) >= 0.60 and len(b) >= 5]


def build_samples_v3(meta: list[dict[str, Any]], k_pos: int, k_neg: int, lag_center: float = -1.5) -> list[dict[str, Any]]:
    crops = [m for m in meta if m.get("kind") == "crop"]
    frames = [m for m in meta if m.get("kind") == "frame"]
    win_track: dict[tuple[str, int], int] = {}
    tcount: dict[tuple[str, int], Counter] = defaultdict(Counter)
    for f in frames:
        if f["ref_track"] > 0:
            tcount[(f["match_id"], f["win_idx"])][f["ref_track"]] += 1
    for k, c in tcount.items():
        tid, n = c.most_common(1)[0]
        if n >= 0.5 * sum(c.values()):
            win_track[k] = tid
    by_win: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for m in crops:
        by_win[(m["match_id"], m["win_idx"])].append(m)
    samples: list[dict[str, Any]] = []
    for key, fr in by_win.items():
        wtype = fr[0]["win_type"]
        bursts = _stable_bursts(fr, win_track.get(key))
        if not bursts:
            continue
        if wtype == "pos":
            cands = [b for b in bursts if -12.0 <= float(np.mean([f["rel_t"] for f in b])) <= 2.0]
            if not cands:
                continue
            best = min(cands, key=lambda b: (abs(float(np.mean([f["rel_t"] for f in b])) - lag_center) - 0.5 * (b[-1]["t"] - b[0]["t"])))
            for f in sorted(best, key=lambda f: -f["sharp"])[:k_pos]:
                samples.append({**f, "label": VAL2CLS[int(f["win_value"])], "event_key": f"{key[0]}@{f['hud_t']}"})
        else:
            for b in bursts:
                for f in sorted(b, key=lambda f: -f["sharp"])[: max(1, k_neg // 2)]:
                    samples.append({**f, "label": "other", "event_key": f"{key[0]}@{wtype}@{key[1]}"})
    return samples


def build_samples_v1(meta: list[dict[str, Any]], k_pos: int, k_neg: int) -> list[dict[str, Any]]:
    by_win: dict[tuple[str, str, Any], list[dict[str, Any]]] = defaultdict(list)
    for m in meta:
        by_win[(m["match_id"], m["win_type"], m["hud_t"] if m["hud_t"] is not None else round(m["t"] // 6))].append(m)
    samples: list[dict[str, Any]] = []
    for (mid, wtype, key), frames in by_win.items():
        if wtype == "pos":
            bursts = [b for b in _bursts(frames) if len(b) >= 3]
            if not bursts:
                continue
            best = max(bursts, key=lambda b: (b[-1]["t"] - b[0]["t"] + 0.125) * float(np.mean([f["hand_conf"] for f in b])))
            keep = sorted([f for f in best if f["crop_px"] >= 22], key=lambda f: -f["sharp"])[:k_pos]
            for f in keep:
                samples.append({**f, "label": VAL2CLS[int(f["win_value"])], "event_key": f"{mid}@{key}"})
        else:
            raised = [f for f in frames if f["wr_up"] >= RAISE_WR_UP and f["crop_px"] >= 22]
            for f in sorted(raised, key=lambda f: -f["sharp"])[:k_neg]:
                samples.append({**f, "label": "other", "event_key": f"{mid}@{wtype}@{key}"})
    return samples


def write_split(samples: list[dict[str, Any]], crops_root: Path, dst: Path, augment: bool, rng: random.Random,
                balance: bool = False) -> None:
    for c in CLASSES:
        (dst / c).mkdir(parents=True, exist_ok=True)
    counts = Counter(s["label"] for s in samples)
    target = max(counts.values()) if counts else 0
    for s in samples:
        src = crops_root / "raw" / s["match_id"] / s["file"]
        img = cv2.imread(str(src))
        if img is None:
            continue
        base = preprocess(img)
        stem = Path(s["file"]).stem
        cv2.imwrite(str(dst / s["label"] / f"{stem}.jpg"), base)
        if augment:
            reps = max(1, round(target / counts[s["label"]])) if balance else 1
            for r in range(reps):
                for j, a in enumerate(degrade(base, rng)):
                    cv2.imwrite(str(dst / s["label"] / f"{stem}_r{r}_a{j}.jpg"), a)


def train_fold(data_dir: Path, run_dir: Path, epochs: int, device: str, base_model: str = "yolo26n-cls.pt") -> Path:
    from ultralytics import YOLO

    local = Path("data/runtime/models") / base_model
    model = YOLO(str(local) if local.exists() else base_model)
    model.train(data=str(data_dir.resolve()), epochs=epochs, imgsz=IMGSZ, batch=64, device=device, project=str(run_dir.parent.resolve()),
                name=run_dir.name, exist_ok=True, verbose=False, plots=False, fliplr=0.5, degrees=20.0,
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.3, erasing=0.2, patience=12, workers=2)
    return run_dir.resolve() / "weights" / "best.pt"


def eval_events(weights: Path, samples: list[dict[str, Any]], crops_root: Path, device: str) -> dict[str, Any]:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    names = model.names
    by_ev: dict[str, list[np.ndarray]] = defaultdict(list)
    truth: dict[str, str] = {}
    frame_ok = frame_n = 0
    for s in samples:
        img = cv2.imread(str(crops_root / "raw" / s["match_id"] / s["file"]))
        if img is None:
            continue
        r = model.predict(preprocess(img), imgsz=IMGSZ, device=device, verbose=False)[0]
        p = np.zeros(len(CLASSES))
        for i, v in enumerate(r.probs.data.cpu().numpy()):
            p[CLASSES.index(names[i])] = float(v)
        by_ev[s["event_key"]].append(p)
        truth[s["event_key"]] = s["label"]
        frame_n += 1
        frame_ok += int(CLASSES[int(np.argmax(p))] == s["label"])
    ev_ok = ev_n = 0
    conf = Counter()
    other_ok = other_n = 0
    for k, ps in by_ev.items():
        mean = np.mean(ps, axis=0)
        if truth[k] == "other":
            other_n += 1
            other_ok += int(CLASSES[int(np.argmax(mean))] == "other")
            continue
        pred = CLASSES[int(np.argmax(mean[:3]))]
        ev_n += 1
        ev_ok += int(pred == truth[k])
        conf[(truth[k], pred)] += 1
    return {"frame_acc": round(frame_ok / max(1, frame_n), 3), "event_value_acc": round(ev_ok / max(1, ev_n), 3),
            "events": ev_n, "other_reject_acc": round(other_ok / max(1, other_n), 3), "other_windows": other_n,
            "confusion": {f"{a}->{b}": v for (a, b), v in sorted(conf.items())}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--k-pos", type=int, default=10)
    ap.add_argument("--k-neg", type=int, default=6)
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--final-only", action="store_true")
    ap.add_argument("--imgsz", type=int, default=96)
    ap.add_argument("--model", type=str, default="yolo26n-cls.pt")
    ap.add_argument("--balance", action="store_true")
    ap.add_argument("--raise-thr", type=float, default=0.30)
    args = ap.parse_args()
    global IMGSZ, RAISE_WR_UP
    IMGSZ = args.imgsz
    RAISE_WR_UP = args.raise_thr
    rng = random.Random(42)
    meta = [json.loads(x) for x in (args.crops / "crops_meta.jsonl").read_text().splitlines() if x.strip()]
    samples = build_samples(meta, args.k_pos, args.k_neg)
    print(f"samples: {len(samples)} {dict(Counter(s['label'] for s in samples))} "
          f"events={len({s['event_key'] for s in samples if s['label'] != 'other'})}")
    groups = sorted({s["event_id"] or s["match_id"] for s in samples})
    rng.shuffle(groups)
    fold_of = {g: i % args.folds for i, g in enumerate(groups)}
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    if not args.final_only:
        for k in range(args.folds):
            tr = [s for s in samples if fold_of[s["event_id"] or s["match_id"]] != k]
            va = [s for s in samples if fold_of[s["event_id"] or s["match_id"]] == k]
            d = args.out / f"fold{k}_data"
            shutil.rmtree(d, ignore_errors=True)
            write_split(tr, args.crops, d / "train", True, rng, balance=args.balance)
            write_split(va, args.crops, d / "val", False, rng)
            w = train_fold(d, args.out / f"fold{k}_run", args.epochs, args.device, args.model)
            res = eval_events(w, va, args.crops, args.device)
            res["fold"] = k
            res["val_groups"] = sorted({s["event_id"] or s["match_id"] for s in va})
            results.append(res)
            print(json.dumps(res), flush=True)
        tot = sum(r["events"] for r in results)
        agg = {
            "cv_event_value_acc": round(sum(r["event_value_acc"] * r["events"] for r in results) / max(1, tot), 3),
            "cv_frame_acc": round(float(np.mean([r["frame_acc"] for r in results])), 3),
            "cv_other_reject_acc": round(float(np.mean([r["other_reject_acc"] for r in results])), 3),
            "events": tot,
            "folds": results,
        }
        (args.out / "cv_report.json").write_text(json.dumps(agg, indent=2) + "\n")
        print("CV:", json.dumps({k: v for k, v in agg.items() if k != "folds"}))
    d = args.out / "final_data"
    shutil.rmtree(d, ignore_errors=True)
    write_split(samples, args.crops, d / "train", True, rng, balance=args.balance)
    write_split(rng.sample(samples, min(300, len(samples))), args.crops, d / "val", False, rng)
    w = train_fold(d, args.out / "final_run", args.epochs, args.device, args.model)
    shutil.copy(w, args.out / "hand_cls_v2.pt")
    print(f"final weights -> {args.out / 'hand_cls_v2.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
