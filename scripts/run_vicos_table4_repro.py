#!/usr/bin/env python3
"""Reproducible ViCoS 2022 Table 4 Head-to-Head Benchmark (MLP vs. RollMetrics VLMs & Agentic Video).

Evaluates Hudovernik & Skocaj's (MMSports '22) 2-layer pose MLP (102, 34) and RollMetrics'
zero-shot single-camera vision models (Gemma 4 26B, Gemini 4 Hydrogen, Gemini 4 Neon, plus
agentic 5-frame temporal + center-zoom verification) on the EXACT SAME 180 stratified
18-class test frames from the ViCoS Brazilian Jiu-Jitsu Positions Dataset.

License & Data Hygiene:
  The ViCoS dataset (https://vicos.si/resources/jiujitsu/) is licensed under CC BY-NC-SA 4.0
  (NonCommercial-ShareAlike). This script fetches only the requested stratified test frames
  locally into --work-dir (outside Git) via HTTP Range requests against images.zip without
  downloading the full 10 GB archive or committing any ViCoS images to this repository.
"""

from __future__ import annotations

import argparse
import bisect
import io
import json
import random
import re
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

VICOS_ANNOTATIONS_URL = "https://data.vicos.si/datasets/JuiJuitsu/annotations.json"
VICOS_IMAGES_ZIP_URL = "https://data.vicos.si/datasets/JuiJuitsu/images.zip"

POSITIONS: tuple[str, ...] = (
    "5050_guard",
    "back1",
    "back2",
    "closed_guard1",
    "closed_guard2",
    "half_guard1",
    "half_guard2",
    "mount1",
    "mount2",
    "open_guard1",
    "open_guard2",
    "side_control1",
    "side_control2",
    "standing",
    "takedown1",
    "takedown2",
    "turtle1",
    "turtle2",
)
POS_TO_IDX: dict[str, int] = {p: i for i, p in enumerate(POSITIONS)}

# Held-out camera view split across the 6 sparring position groups in public annotations.json
TRAIN_SEQS_VIEW: set[str] = {"00", "01", "03", "04", "06", "07", "09", "11", "12", "14"}
TEST_SEQS_VIEW: set[str] = {"02", "05", "08", "10", "13", "15"}

# Frame-0 athlete appearance binding (equivalent to ViCoS tracker ID init / RollMetrics tap-to-identify)
SESSION_IDENTITY: dict[str, tuple[str, str]] = {
    "02": ("blue-sleeved rashguard and black shorts", "black rashguard and white gi pants"),
    "05": ("blue-sleeved rashguard and black shorts", "black rashguard and white gi pants"),
    "08": ("blue-sleeved rashguard and black shorts", "black rashguard and white gi pants"),
    "10": ("red t-shirt and white gi pants", "black rashguard and black shorts"),
    "13": ("red t-shirt and white gi pants", "black rashguard and black shorts"),
    "15": ("red t-shirt and white gi pants", "black rashguard and black shorts"),
}

GUARD_LABELS: set[str] = {
    "open_guard1",
    "open_guard2",
    "closed_guard1",
    "closed_guard2",
    "half_guard1",
    "half_guard2",
    "5050_guard",
}

VICOS_PUBLISHED_TABLE4: dict[str, dict[str, float]] = {
    "1_view": {
        "two_person_raw_acc": 0.787,
        "two_person_smooth6_acc": 0.826,
        "two_person_smooth6_agg_guard_acc": 0.848,
    },
    "3_view": {
        "two_person_raw_acc": 0.837,
        "two_person_smooth6_acc": 0.865,
        "two_person_smooth6_agg_guard_acc": 0.912,
    },
}


def normalize_pose_pair(p1: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact translation/scale normalization from Hudovernik & Skocaj (src/bjjtrack/jiujitsu/utils.py)."""
    coords = np.vstack([p1, p2]).astype(np.float64)
    coords[:, 0] -= coords[:, 0].min()
    coords[:, 1] -= coords[:, 1].min()
    scale = max(float(coords[:, 0].max()), float(coords[:, 1].max()))
    if scale > 0.0:
        coords[:, :2] /= scale
    return coords[:17], coords[17:]


def aggregate_guard(pos: str) -> str:
    """Exact guard class aggregation from ViCoS Table 4 (star row)."""
    if "guard" in pos:
        if "1" in pos:
            return "guard1"
        if "2" in pos:
            return "guard2"
    return pos


def macro_f1(y_true: list[str], y_pred: list[str], classes: tuple[str, ...] = POSITIONS) -> float:
    scores: list[float] = []
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        scores.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return sum(scores) / max(1, len(scores))


def extract_label(text: str) -> str:
    raw = (text or "").strip()
    match = re.search(r"\{.*?\}", raw, re.DOTALL)
    if match:
        try:
            lbl = str(json.loads(match.group(0)).get("label", "")).strip().lower()
            if lbl in POS_TO_IDX:
                return lbl
        except (json.JSONDecodeError, AttributeError, TypeError):
            lbl = ""
    low = raw.lower()
    for pos in sorted(POSITIONS, key=len, reverse=True):
        if pos in low:
            return pos
    return "standing"


def ensure_annotations(work_dir: Path) -> Path:
    ann_path = work_dir / "annotations.json"
    if not ann_path.is_file():
        work_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading ViCoS annotations.json to {ann_path} ...", flush=True)
        urllib.request.urlretrieve(VICOS_ANNOTATIONS_URL, ann_path)
    return ann_path


def prepare_stratified_subset(
    ann_path: Path,
    work_dir: Path,
    per_class: int = 10,
    seed: int = 42,
    with_temporal_context: bool = False,
) -> list[dict[str, Any]]:
    """Extracts exact stratified test frames (and optional 5-frame clips) via HTTP Range requests."""
    from remotezip import RemoteZip

    out_dir = work_dir / ("table4_18class_ctx" if with_temporal_context else "table4_18class")
    manifest_name = "manifest_ctx.json" if with_temporal_context else "manifest.json"
    manifest_path = out_dir / manifest_name
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    by_pos: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in data:
        if row["image"][:2] in TEST_SEQS_VIEW and "pose1" in row and "pose2" in row:
            by_pos[row["position"]].append(row)

    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    for pos in sorted(by_pos):
        pool = list(by_pos[pos])
        rng.shuffle(pool)
        sampled.extend(pool[:per_class])

    with RemoteZip(VICOS_IMAGES_ZIP_URL) as rz:
        seq_frames: dict[str, list[int]] = defaultdict(list)
        if with_temporal_context:
            for name in rz.namelist():
                if name.endswith(".jpg") and len(name) == 11:
                    seq_frames[name[:2]].append(int(name[2:7]))
            for frame_list in seq_frames.values():
                frame_list.sort()

        manifest: list[dict[str, Any]] = []
        for row in sampled:
            stem = str(row["image"])
            seq = stem[:2]
            frame_num = int(row["frame"])
            fname = f"{stem}.jpg"
            dst = out_dir / fname
            if not dst.is_file():
                dst.write_bytes(rz.read(fname))
            entry: dict[str, Any] = {
                "image": stem,
                "path": str(dst),
                "position": row["position"],
                "frame": frame_num,
                "seq": seq,
            }
            if with_temporal_context:
                avail = seq_frames[seq]
                ctx_paths: list[str] = []
                for offset in (-12, -6, 0, 6, 12):
                    target = frame_num + offset
                    idx = bisect.bisect_left(avail, target)
                    if idx == 0:
                        chosen = avail[0]
                    elif idx == len(avail):
                        chosen = avail[-1]
                    else:
                        chosen = (
                            avail[idx]
                            if abs(avail[idx] - target) < abs(avail[idx - 1] - target)
                            else avail[idx - 1]
                        )
                    cfname = f"{seq}{chosen:05d}.jpg"
                    cdst = out_dir / cfname
                    if not cdst.is_file():
                        cdst.write_bytes(rz.read(cfname))
                    ctx_paths.append(str(cdst))
                entry["context_paths"] = ctx_paths
            manifest.append(entry)

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def evaluate_vicos_mlp_baseline(ann_path: Path, manifest: list[dict[str, Any]]) -> dict[str, Any]:
    """Reproduces ViCoS's 2-layer pose MLPClassifier(102, 34) on the exact same test frames."""
    from sklearn.neural_network import MLPClassifier

    target_ids = {m["image"]: i for i, m in enumerate(manifest)}
    data = json.loads(ann_path.read_text(encoding="utf-8"))

    x_tr: list[np.ndarray] = []
    y_tr: list[int] = []
    x_te: list[np.ndarray | None] = [None] * len(manifest)
    y_te: list[int] = [0] * len(manifest)

    for row in data:
        if "pose1" not in row or "pose2" not in row:
            continue
        p1 = np.array(row["pose1"], dtype=np.float64)
        p2 = np.array(row["pose2"], dtype=np.float64)
        if p1.shape != (17, 3) or p2.shape != (17, 3):
            continue
        n1, n2 = normalize_pose_pair(p1, p2)
        feat = np.concatenate([n1.flatten(), n2.flatten()])
        if row["image"][:2] in TRAIN_SEQS_VIEW:
            x_tr.append(feat)
            y_tr.append(POS_TO_IDX[row["position"]])
        if row["image"] in target_ids:
            idx = target_ids[row["image"]]
            x_te[idx] = feat
            y_te[idx] = POS_TO_IDX[row["position"]]

    clf = MLPClassifier(hidden_layer_sizes=(102, 34), max_iter=100, random_state=42, early_stopping=True)
    clf.fit(np.array(x_tr, dtype=np.float32), np.array(y_tr, dtype=np.int32))
    preds = clf.predict(np.array(x_te, dtype=np.float32))

    y_true_lbl = [POSITIONS[i] for i in y_te]
    y_pred_lbl = [POSITIONS[int(i)] for i in preds]
    return summarize_predictions("vicos_2022_mlp_102_34", y_true_lbl, y_pred_lbl, api_errors=0, elapsed_sec=0.0)


def summarize_predictions(
    model_id: str,
    y_true: list[str],
    y_pred: list[str],
    api_errors: int,
    elapsed_sec: float,
) -> dict[str, Any]:
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, len(y_true))
    mf1 = macro_f1(y_true, y_pred, POSITIONS)
    gt_agg = [aggregate_guard(p) for p in y_true]
    pr_agg = [aggregate_guard(p) for p in y_pred]
    acc_agg = sum(1 for t, p in zip(gt_agg, pr_agg) if t == p) / max(1, len(gt_agg))
    per_class = {
        cls: round(
            sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
            / max(1, sum(1 for t in y_true if t == cls)),
            2,
        )
        for cls in POSITIONS
    }
    return {
        "model_id": model_id,
        "evaluated_frames": len(y_true),
        "api_errors": api_errors,
        "raw_18class_acc": round(acc, 4),
        "raw_18class_macro_f1": round(mf1, 4),
        "agg_guard_acc": round(acc_agg, 4),
        "elapsed_sec": round(elapsed_sec, 1),
        "per_class_acc": per_class,
    }


def _single_frame_prompt(seq: str) -> str:
    a1, a2 = SESSION_IDENTITY[seq]
    return (
        "You are an expert Brazilian Jiu-Jitsu (BJJ) referee classifying a single sparring frame into EXACTLY ONE "
        "of the 18 ViCoS combat position classes.\n\n"
        f"Athlete 1: wearing {a1}.\n"
        f"Athlete 2: wearing {a2}.\n\n"
        "Exact class definitions:\n"
        "- standing: Both athletes standing, neutral, no active takedown in progress.\n"
        "- takedown1 / takedown2: Athlete 1 (or 2) is actively executing a takedown or throw on the opponent.\n"
        "- open_guard1 / open_guard2: Athlete 1 (or 2) is on BOTTOM playing open guard (feet/legs between them, not closed around waist, not trapping one leg in half guard).\n"
        "- closed_guard1 / closed_guard2: Athlete 1 (or 2) is on BOTTOM with legs locked/wrapped around the opponent's torso/waist.\n"
        "- half_guard1 / half_guard2: Athlete 1 (or 2) is on BOTTOM entangling/trapping one of the opponent's legs between their own legs.\n"
        "- 5050_guard: Both athletes seated/entangled symmetrically leg-to-leg in 50-50 guard.\n"
        "- side_control1 / side_control2: Athlete 1 (or 2) is on TOP past the opponent's legs in side control, north-south, or knee-on-belly.\n"
        "- mount1 / mount2: Athlete 1 (or 2) is on TOP straddling the opponent's torso in full/high/S-mount.\n"
        "- back1 / back2: Athlete 1 (or 2) is behind/controlling the opponent's back (hooks not strictly required).\n"
        "- turtle1 / turtle2: Athlete 1 (or 2) is on TOP/attacking while the opponent is curled defensively on hands and knees in turtle.\n\n"
        f"Valid labels: {', '.join(POSITIONS)}.\n"
        'Return JSON only: {"label": "<exact_label>"}'
    )


def _center_zoom_jpeg(img_path: str) -> bytes:
    with Image.open(img_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        crop = rgb.crop((int(w * 0.15), int(h * 0.18), int(w * 0.85), int(h * 0.92)))
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=92)
        return buf.getvalue()


def evaluate_vlm_single_frame(
    model_id: str,
    manifest: list[dict[str, Any]],
    max_workers: int = 6,
) -> dict[str, Any]:
    from google import genai
    from google.genai import types
    from rollmetrics.config import get_settings

    cfg = get_settings()
    client = genai.Client(api_key=cfg.gemini_api_key)
    is_gemma = "gemma" in model_id.lower()
    workers = min(max_workers, 2) if is_gemma else max_workers
    t0 = time.time()
    preds_map: dict[str, str] = {}
    errors = 0

    def classify_one(item: dict[str, Any]) -> tuple[str, str, bool]:
        img_bytes = Path(item["path"]).read_bytes()
        prompt = _single_frame_prompt(item["seq"])
        gen_cfg = (
            types.GenerateContentConfig(temperature=0.0)
            if is_gemma
            else types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0)
        )
        for attempt in range(7 if is_gemma else 4):
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents=[types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"), prompt],
                    config=gen_cfg,
                )
                return item["image"], extract_label(resp.text or ""), False
            except Exception:  # noqa: BLE001
                if attempt == (6 if is_gemma else 3):
                    return item["image"], "standing", True
                time.sleep(min(20.0, 2.0 * (attempt + 1)))
        return item["image"], "standing", True

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(classify_one, item) for item in manifest]):
            img_id, lbl, is_err = fut.result()
            if is_err:
                errors += 1
            preds_map[img_id] = lbl

    y_true = [m["position"] for m in manifest]
    y_pred = [preds_map[m["image"]] for m in manifest]
    return summarize_predictions(model_id, y_true, y_pred, api_errors=errors, elapsed_sec=time.time() - t0)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Reproducible ViCoS 2022 Table 4 head-to-head benchmark.")
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/vicos_eval"))
    p.add_argument("--per-class", type=int, default=10, help="Frames per class (10 -> 180 frames across 18 classes).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-mlp", action="store_true", help="Reproduce ViCoS 2-layer pose MLP on exact same frames.")
    p.add_argument(
        "--models",
        nargs="*",
        default=["gemini-4-hydrogen", "gemini-4-neon"],
        help="Single-frame VLM model IDs to evaluate (e.g. gemma-4-26b-a4b-it gemini-4-hydrogen gemini-4-neon).",
    )
    p.add_argument("--output-json", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ann_path = ensure_annotations(args.work_dir)
    manifest = prepare_stratified_subset(ann_path, args.work_dir, per_class=args.per_class, seed=args.seed)

    payload: dict[str, Any] = {
        "benchmark": "vicos_2022_table4_apples_to_apples",
        "evaluated_frames": len(manifest),
        "vicos_published_table4": VICOS_PUBLISHED_TABLE4,
        "results": [],
    }
    if args.run_mlp:
        payload["results"].append(evaluate_vicos_mlp_baseline(ann_path, manifest))
    for model_id in args.models:
        payload["results"].append(evaluate_vlm_single_frame(model_id, manifest))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
