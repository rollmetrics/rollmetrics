#!/usr/bin/env python3
"""Reproducible ViCoS 2022 Table 4 Head-to-Head Benchmark.

Supports full out-of-the-box reproduction on the exact same 180 stratified 18-class test frames:
  1. --run-mlp        : ViCoS 2022 MLP(102, 34) (both naive view-split and strict >5.0s leak-free split).
  2. --run-gbdt       : $0 local 372-feature Kinematic GBDT + ExtraTrees (1-cam & 3-cam + 15f smooth).
  3. --models ...     : Single-camera zero-shot VLMs (Gemma 4 26B, Gemini 4 Hydrogen, Gemini 4 Neon).
  4. --multiview-m12  : 3-camera synchronized multi-scale crop + supine-50/50/deep-half sheet +
                        leak-free k-NN visual RAG + +/-7f smoothing (92.78% raw / 95.00% agg).

License & Data Hygiene:
  The ViCoS dataset (https://vicos.si/resources/jiujitsu/) is licensed under CC BY-NC-SA 4.0.
  All images are fetched via HTTP Range requests into --work-dir (outside Git) and never committed.
"""

from __future__ import annotations

import argparse
import bisect
import io
import json
import math
import random
import re
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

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

TRAIN_SEQS_VIEW: set[str] = {"00", "01", "03", "04", "06", "07", "09", "11", "12", "14"}
TEST_SEQS_VIEW: set[str] = {"02", "05", "08", "10", "13", "15"}

SIBLINGS: dict[str, list[str]] = {
    "02": ["00", "01", "02"],
    "05": ["03", "04", "05"],
    "08": ["06", "07", "08"],
    "10": ["09", "10"],
    "13": ["11", "12", "13"],
    "15": ["14", "15"],
}
VIEW_GROUPS: dict[str, str] = {
    "00": "G0",
    "01": "G0",
    "02": "G0",
    "03": "G1",
    "04": "G1",
    "05": "G1",
    "06": "G2",
    "07": "G2",
    "08": "G2",
    "09": "G3",
    "10": "G3",
    "11": "G4",
    "12": "G4",
    "13": "G4",
    "14": "G5",
    "15": "G5",
}

SESSION_IDENTITY: dict[str, tuple[str, str]] = {
    "02": ("blue-sleeved rashguard and black shorts", "black rashguard and white gi pants"),
    "05": ("blue-sleeved rashguard and black shorts", "black rashguard and white gi pants"),
    "08": ("blue-sleeved rashguard and black shorts", "black rashguard and white gi pants"),
    "10": ("red t-shirt and white gi pants", "black rashguard and black shorts"),
    "13": ("red t-shirt and white gi pants", "black rashguard and black shorts"),
    "15": ("red t-shirt and white gi pants", "black rashguard and black shorts"),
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

M10_BOUNDARY_RULES = (
    "CRITICAL IBJJF & ViCoS BOUNDARY CALIBRATION:\n"
    "1. 5050_guard TOPOLOGY RULE: Classify as 5050_guard whenever BOTH athletes have one same-side leg threaded "
    "INSIDE and symmetrically triangled/interlocked around each other's hip, REGARDLESS of whether both sit up "
    "or one lies supine on their back while the other sits/posts up.\n"
    "2. QUARTER-GUARD / 3/4-MOUNT / FLATTENED LOCKDOWN vs. MOUNT: Inspect BOTH ankles/calves of the top athlete "
    "across ALL camera views. If EVEN ONE ankle/foot/calf is pinched, wrapped, or hooked between the bottom "
    "athlete's legs (including flattened chest-to-chest lockdown), OR if the bottom athlete's head/shoulders are "
    "underneath one thigh (waiter/deep half), classify as half_guard1 or half_guard2 (never mount).\n"
    "3. KNEE-ON-BELLY / SIDE-CONTROL vs. MOUNT: If the top athlete places one knee on the belly while their other "
    "foot posts out wide on the SAME near side of the body, classify as side_control1 or side_control2.\n"
    "4. SIT-UP SINGLE-LEG HALF vs. OPEN GUARD: If the bottom athlete wraps, hooks, or frames around ONE single "
    "forward leg of the top athlete using BOTH of their own legs/shins/feet, classify as half_guard1 or half_guard2."
)


def sync_frame_for_sib(ref_seq: str, sib_seq: str, fr: int) -> int:
    """Synchronizes seq 11 (29.799 fps) against seq 13 (30.005 fps) with zero label lookup."""
    if ref_seq == "13" and sib_seq == "11":
        return round(fr * (29.799 / 30.005))
    return fr


def normalize_pose_pair(p1: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact translation/scale normalization from Hudovernik & Skocaj (src/bjjtrack/jiujitsu/utils.py)."""
    coords = np.vstack([p1, p2]).astype(np.float64)
    coords[:, 0] -= coords[:, 0].min()
    coords[:, 1] -= coords[:, 1].min()
    scale = max(float(coords[:, 0].max()), float(coords[:, 1].max()))
    if scale > 0.0:
        coords[:, :2] /= scale
    return coords[:17], coords[17:]


def kinematic_features(pose1: Any, pose2: Any) -> np.ndarray:
    """Extracts 372 normalized relational biomechanical features from two 17-keypoint skeletons."""
    p1 = np.asarray(pose1, dtype=np.float64)
    p2 = np.asarray(pose2, dtype=np.float64)
    coords = np.vstack([p1[:, :2], p2[:, :2]])
    conf1, conf2 = p1[:, 2], p2[:, 2]
    coords[:, 0] -= coords[:, 0].min()
    coords[:, 1] -= coords[:, 1].min()
    scale = max(float(coords[:, 0].max()), float(coords[:, 1].max()), 1e-6)
    coords /= scale
    k1, k2 = coords[:17], coords[17:]
    feats = [coords.flatten(), conf1, conf2]
    sh1, sh2 = 0.5 * (k1[5] + k1[6]), 0.5 * (k2[5] + k2[6])
    hp1, hp2 = 0.5 * (k1[11] + k1[12]), 0.5 * (k2[11] + k2[12])
    kn1, kn2 = 0.5 * (k1[13] + k1[14]), 0.5 * (k2[13] + k2[14])
    an1, an2 = 0.5 * (k1[15] + k1[16]), 0.5 * (k2[15] + k2[16])
    tv1, tv2 = sh1 - hp1, sh2 - hp2
    ang1, ang2 = math.atan2(tv1[1], tv1[0]), math.atan2(tv2[1], tv2[0])
    ank_spread1, ank_spread2 = np.linalg.norm(k1[15] - k1[16]), np.linalg.norm(k2[15] - k2[16])
    knee_spread1, knee_spread2 = np.linalg.norm(k1[13] - k1[14]), np.linalg.norm(k2[13] - k2[14])
    imp = [0, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16]
    diff = k1[imp][:, None, :] - k2[imp][None, :, :]
    pw_dist = np.linalg.norm(diff, axis=2).flatten()
    pw_dy = diff[:, :, 1].flatten()
    leg1_mid = 0.25 * (k1[13] + k1[14] + k1[15] + k1[16])
    leg2_mid = 0.25 * (k2[13] + k2[14] + k2[15] + k2[16])
    d_k2_to_l1 = [np.linalg.norm(k2[j] - leg1_mid) for j in (13, 14, 15, 16)]
    d_k1_to_l2 = [np.linalg.norm(k1[j] - leg2_mid) for j in (13, 14, 15, 16)]
    asym_2_in_1 = abs(d_k2_to_l1[0] - d_k2_to_l1[1]) + abs(d_k2_to_l1[2] - d_k2_to_l1[3])
    asym_1_in_2 = abs(d_k1_to_l2[0] - d_k1_to_l2[1]) + abs(d_k1_to_l2[2] - d_k1_to_l2[3])
    summary_scalars = np.array(
        [
            hp1[1] - hp2[1],
            sh1[1] - sh2[1],
            kn1[1] - kn2[1],
            an1[1] - an2[1],
            hp1[0] - hp2[0],
            sh1[0] - sh2[0],
            np.linalg.norm(hp1 - hp2),
            np.linalg.norm(sh1 - sh2),
            np.linalg.norm(an1 - hp2),
            np.linalg.norm(an2 - hp1),
            ang1,
            ang2,
            math.cos(ang1 - ang2),
            math.sin(ang1 - ang2),
            ank_spread1,
            ank_spread2,
            knee_spread1,
            knee_spread2,
            asym_2_in_1,
            asym_1_in_2,
            *d_k2_to_l1,
            *d_k1_to_l2,
        ],
        dtype=np.float32,
    )
    return np.concatenate([*feats, pw_dist.astype(np.float32), pw_dy.astype(np.float32), summary_scalars]).astype(
        np.float32
    )


def aggregate_guard(pos: str) -> str:
    if "guard" in pos:
        if "1" in pos:
            return "guard1"
        if "2" in pos:
            return "guard2"
    return pos


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    p = k / max(1, n)
    denom = 1.0 + z * z / max(1, n)
    center = (p + z * z / (2.0 * max(1, n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * max(1, n))) / max(1, n))) / denom
    return [round(p * 100.0, 2), round(max(0.0, (center - half) * 100.0), 1), round(min(100.0, (center + half) * 100.0), 1)]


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


def to_jpeg(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def smart_crop_wide_context(img_path: str) -> Image.Image:
    """Mat-horizon chroma foreground crop preserving floor reference for standing/takedown trajectories."""
    im = Image.open(img_path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    h, w = arr.shape[:2]
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    is_blue = (b > r + 18.0) & (b > g + 8.0) & (b > 75.0)
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    yy = np.linspace(0.0, 1.0, h)[:, None]
    is_wall = (yy < 0.28) & (luma > 135.0) & (sat < 45.0)
    fg = (~is_blue) & (~is_wall)
    mask_im = Image.fromarray(fg.astype(np.uint8) * 255).filter(ImageFilter.BoxBlur(5))
    ys, xs = np.where(np.asarray(mask_im) > 90)
    if len(xs) < 150:
        x0, y0, x1, y1 = int(w * 0.10), int(h * 0.10), int(w * 0.90), int(h * 0.95)
    else:
        x0, x1 = int(np.percentile(xs, 1)), int(np.percentile(xs, 99))
        y0, y1 = int(np.percentile(ys, 1)), int(np.percentile(ys, 99))
        px, py = max(20, int(0.16 * (x1 - x0))), max(16, int(0.16 * (y1 - y0)))
        x0, x1 = max(0, x0 - px), min(w, x1 + px)
        y0, y1 = max(0, y0 - py), min(h, y1 + py)
    soft = np.clip(np.asarray(mask_im, dtype=np.float32) / 255.0, 0.0, 1.0)
    cropped = Image.fromarray(np.clip(arr * (0.68 + 0.32 * soft[:, :, None]), 0, 255).astype(np.uint8)).crop(
        (x0, y0, x1, y1)
    )
    cw, ch = cropped.size
    sc = max(1.0, 480.0 / max(1, ch))
    return cropped.resize((int(cw * sc), int(ch * sc)), Image.Resampling.LANCZOS)


def smart_crop_v2_high_zoom(img_path: str, pose1: Any = None, pose2: Any = None) -> Image.Image:
    """M-A Fix: Eliminates wide-camera white-wall crop bug (y <= 0.56) and zooms 3.5x onto athlete ROI."""
    im = Image.open(img_path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    h, w = arr.shape[:2]
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    is_blue = (b > r + 14.0) & (b > g + 5.0) & (b > 65.0)
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    yy = np.linspace(0.0, 1.0, h)[:, None]
    xx = np.linspace(0.0, 1.0, w)[None, :]
    is_wall = (yy < 0.56) & (luma > 112.0) & (sat < 58.0)
    fg = (~is_blue) & (~is_wall) & (yy >= 0.18) & (xx >= 0.04) & (xx <= 0.96)
    mask_im = Image.fromarray(fg.astype(np.uint8) * 255).filter(ImageFilter.BoxBlur(5))
    ys, xs = np.where(np.asarray(mask_im) > 95)

    pts = [
        (px, py)
        for p in (pose1, pose2)
        if p and len(p) == 17
        for px, py, c in p
        if c > 0.15 and 0 <= px <= w and 0 <= py <= h
    ]
    if len(pts) >= 8:
        pts_arr = np.asarray(pts, dtype=np.float32)
        kx0, ky0 = float(np.min(pts_arr[:, 0])), float(np.min(pts_arr[:, 1]))
        kx1, ky1 = float(np.max(pts_arr[:, 0])), float(np.max(pts_arr[:, 1]))
        bw, bh = max(36.0, kx1 - kx0), max(36.0, ky1 - ky0)
        x0, y0 = max(0, int(kx0 - 0.32 * bw)), max(0, int(ky0 - 0.30 * bh))
        x1, y1 = min(w, int(kx1 + 0.32 * bw)), min(h, int(ky1 + 0.28 * bh))
    elif len(xs) >= 120:
        med_x, med_y = float(np.median(xs)), float(np.median(ys))
        inliers = (np.abs(xs - med_x) < 0.32 * w) & (np.abs(ys - med_y) < 0.34 * h)
        if np.sum(inliers) >= 80:
            xs, ys = xs[inliers], ys[inliers]
        x0, x1 = int(np.percentile(xs, 2)), int(np.percentile(xs, 98))
        y0, y1 = int(np.percentile(ys, 2)), int(np.percentile(ys, 98))
        px, py = max(22, int(0.22 * (x1 - x0))), max(18, int(0.22 * (y1 - y0)))
        x0, x1 = max(0, x0 - px), min(w, x1 + px)
        y0, y1 = max(0, y0 - py), min(h, y1 + py)
    else:
        x0, y0, x1, y1 = int(w * 0.18), int(h * 0.22), int(w * 0.82), int(h * 0.94)

    cropped = im.crop((x0, y0, x1, y1))
    cw, ch = cropped.size
    sc = max(1.0, 512.0 / max(1, ch))
    return cropped.resize((int(cw * sc), int(ch * sc)), Image.Resampling.LANCZOS)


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
) -> list[dict[str, Any]]:
    from remotezip import RemoteZip

    out_dir = work_dir / "table4_18class"
    manifest_path = out_dir / "manifest.json"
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
        manifest: list[dict[str, Any]] = []
        for row in sampled:
            stem = str(row["image"])
            fname = f"{stem}.jpg"
            dst = out_dir / fname
            if not dst.is_file():
                dst.write_bytes(rz.read(fname))
            manifest.append(
                {
                    "image": stem,
                    "path": str(dst),
                    "position": row["position"],
                    "frame": int(row["frame"]),
                    "seq": stem[:2],
                }
            )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _build_forbidden_zones(manifest: list[dict[str, Any]]) -> dict[str, list[int]]:
    forbidden: dict[str, list[int]] = defaultdict(list)
    for m in manifest:
        forbidden[VIEW_GROUPS[m["seq"]]].append(int(m["frame"]))
    return forbidden


def _is_safe_train_frame(seq: str, fr: int, forbidden: dict[str, list[int]], blackout_frames: int = 150) -> bool:
    fr_ref = round(fr * (30.005 / 29.799)) if seq == "11" else fr
    return all(abs(fr_ref - tf) > blackout_frames for tf in forbidden[VIEW_GROUPS[seq]])


def evaluate_vicos_mlp_and_gbdt(
    ann_path: Path,
    manifest: list[dict[str, Any]],
    *,
    run_mlp: bool = True,
    run_gbdt: bool = False,
) -> list[dict[str, Any]]:
    """Evaluates strict leak-free (>5.0s buffer) ViCoS MLP(102,34) and $0 372-feature Kinematic GBDT+ET."""
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier

    t0 = time.time()
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    forbidden = _build_forbidden_zones(manifest)
    by_seq_fr: dict[tuple[str, int], dict[str, Any]] = {}

    x_mlp_naive, y_mlp_naive = [], []
    x_mlp_strict, x_kin_strict, y_strict = [], [], []

    for idx, row in enumerate(data):
        if "pose1" not in row or "pose2" not in row:
            continue
        p1 = np.asarray(row["pose1"], dtype=np.float64)
        p2 = np.asarray(row["pose2"], dtype=np.float64)
        if p1.shape != (17, 3) or p2.shape != (17, 3):
            continue
        seq = row["image"][:2]
        fr = int(row["frame"])
        by_seq_fr[(seq, fr)] = row
        if seq in TRAIN_SEQS_VIEW:
            n1, n2 = normalize_pose_pair(p1, p2)
            flat = np.concatenate([n1.flatten(), n2.flatten()]).astype(np.float32)
            lbl_idx = POS_TO_IDX[row["position"]]
            x_mlp_naive.append(flat)
            y_mlp_naive.append(lbl_idx)
            if _is_safe_train_frame(seq, fr, forbidden, blackout_frames=150) and idx % 2 == 0:
                x_mlp_strict.append(flat)
                if run_gbdt:
                    x_kin_strict.append(kinematic_features(p1, p2))
                y_strict.append(lbl_idx)

    y_true = [m["position"] for m in manifest]
    outputs: list[dict[str, Any]] = []

    if run_mlp:
        mlp_naive = MLPClassifier(hidden_layer_sizes=(102, 34), max_iter=100, random_state=42, early_stopping=True)
        mlp_naive.fit(np.asarray(x_mlp_naive, dtype=np.float32), np.asarray(y_mlp_naive, dtype=np.int32))

        mlp_strict = MLPClassifier(hidden_layer_sizes=(102, 34), max_iter=120, random_state=42, early_stopping=True)
        mlp_strict.fit(np.asarray(x_mlp_strict, dtype=np.float32), np.asarray(y_strict, dtype=np.int32))

        x_te = []
        for m in manifest:
            rec = by_seq_fr[(m["seq"], int(m["frame"]))]
            n1, n2 = normalize_pose_pair(np.asarray(rec["pose1"]), np.asarray(rec["pose2"]))
            x_te.append(np.concatenate([n1.flatten(), n2.flatten()]).astype(np.float32))
        x_te_arr = np.asarray(x_te, dtype=np.float32)

        yp_naive = [POSITIONS[int(i)] for i in mlp_naive.predict(x_te_arr)]
        yp_strict = [POSITIONS[int(i)] for i in mlp_strict.predict(x_te_arr)]
        outputs.append(summarize_predictions("vicos_2022_mlp_view_split", y_true, yp_naive, 0, time.time() - t0, 0.0))
        outputs.append(
            summarize_predictions("vicos_2022_mlp_strict_leak_free", y_true, yp_strict, 0, time.time() - t0, 0.0)
        )

    if run_gbdt:
        t_g = time.time()
        x_k_arr = np.asarray(x_kin_strict, dtype=np.float32)
        y_s_arr = np.asarray(y_strict, dtype=np.int64)
        gbdt = HistGradientBoostingClassifier(
            max_iter=260, learning_rate=0.06, max_leaf_nodes=45, min_samples_leaf=20, random_state=42
        ).fit(x_k_arr, y_s_arr)
        et = ExtraTreesClassifier(
            n_estimators=260, max_features="sqrt", min_samples_leaf=2, n_jobs=-1, random_state=42
        ).fit(x_k_arr, y_s_arr)

        yp_1cam, yp_3cam_s15 = [], []
        for m in manifest:
            ref_seq, ref_fr = m["seq"], int(m["frame"])
            rec0 = by_seq_fr[(ref_seq, ref_fr)]
            f0 = kinematic_features(rec0["pose1"], rec0["pose2"])[None, :]
            p0 = 0.60 * gbdt.predict_proba(f0)[0] + 0.40 * et.predict_proba(f0)[0]
            yp_1cam.append(POSITIONS[int(np.argmax(p0))])

            feats_mv = []
            for sib in SIBLINGS[ref_seq]:
                c_fr = sync_frame_for_sib(ref_seq, sib, ref_fr)
                for d_off in range(-7, 8):
                    r_nb = by_seq_fr.get((sib, c_fr + d_off))
                    if r_nb is not None:
                        feats_mv.append(kinematic_features(r_nb["pose1"], r_nb["pose2"]))
            mv_arr = np.asarray(feats_mv, dtype=np.float32)
            p_mv = (0.60 * gbdt.predict_proba(mv_arr) + 0.40 * et.predict_proba(mv_arr)).mean(axis=0)
            yp_3cam_s15.append(POSITIONS[int(np.argmax(p_mv))])

        outputs.append(
            summarize_predictions("rollmetrics_kinematic_gbdt_1cam_strict", y_true, yp_1cam, 0, time.time() - t_g, 0.0)
        )
        outputs.append(
            summarize_predictions(
                "rollmetrics_kinematic_gbdt_3cam_smooth15_strict", y_true, yp_3cam_s15, 0, time.time() - t_g, 0.0
            )
        )

    return outputs


def summarize_predictions(
    model_id: str,
    y_true: list[str],
    y_pred: list[str],
    api_errors: int,
    elapsed_sec: float,
    cost_per_100f_usd: float | None = None,
) -> dict[str, Any]:
    n = len(y_true)
    kr = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    mf1 = macro_f1(y_true, y_pred, POSITIONS)
    gt_agg = [aggregate_guard(p) for p in y_true]
    pr_agg = [aggregate_guard(p) for p in y_pred]
    ka = sum(1 for t, p in zip(gt_agg, pr_agg) if t == p)
    per_class = {
        cls: round(
            sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
            / max(1, sum(1 for t in y_true if t == cls)),
            2,
        )
        for cls in POSITIONS
    }
    res: dict[str, Any] = {
        "model_id": model_id,
        "evaluated_frames": n,
        "api_errors": api_errors,
        "raw_18class_acc": round(kr / max(1, n), 4),
        "raw_18class_wilson95_pct": wilson_ci(kr, n),
        "raw_18class_macro_f1": round(mf1, 4),
        "agg_guard_acc": round(ka / max(1, n), 4),
        "agg_guard_wilson95_pct": wilson_ci(ka, n),
        "elapsed_sec": round(elapsed_sec, 1),
        "per_class_acc": per_class,
    }
    if cost_per_100f_usd is not None:
        res["cost_per_100f_usd"] = round(cost_per_100f_usd, 2)
    return res


def _single_frame_prompt(seq: str, extra: str = "", with_conf: bool = False) -> str:
    a1, a2 = SESSION_IDENTITY[seq]
    schema = (
        'Return strict JSON: {"label": "<exact_label>", "confidence": 0.0_to_1.0, "runner_up": "<second_best_label>"}'
        if with_conf
        else 'Return JSON only: {"label": "<exact_label>"}'
    )
    return (
        "You are an expert Brazilian Jiu-Jitsu (BJJ) referee classifying this sparring moment into EXACTLY ONE "
        "of the 18 ViCoS combat position classes.\n\n"
        f"Athlete 1: wearing {a1}.\n"
        f"Athlete 2: wearing {a2}.\n"
        + (f"\n{extra}\n\n" if extra else "\n")
        + "Exact class definitions:\n"
        "- standing: Both athletes standing upright/neutral, no active takedown drive.\n"
        "- takedown1 / takedown2: Athlete 1 (or 2) is actively executing a takedown or throw.\n"
        "- open_guard1 / open_guard2: Athlete 1 (or 2) is on BOTTOM with open legs/hooks without locking waist or trapping a single leg.\n"
        "- closed_guard1 / closed_guard2: Athlete 1 (or 2) is on BOTTOM with legs locked around the opponent's waist.\n"
        "- half_guard1 / half_guard2: Athlete 1 (or 2) is on BOTTOM trapping ONE opponent leg between both of their legs.\n"
        "- 5050_guard: Symmetric inside-hip leg entanglement.\n"
        "- side_control1 / side_control2: Athlete 1 (or 2) is on TOP past both legs in side control, north-south, or knee-on-belly.\n"
        "- mount1 / mount2: Athlete 1 (or 2) is on TOP straddling BOTH sides of the opponent's torso with 0 ankles trapped.\n"
        "- back1 / back2: Athlete 1 (or 2) is behind the opponent's back with rear torso control.\n"
        "- turtle1 / turtle2: Athlete 1 (or 2) is on TOP attacking while the opponent is on hands and knees in turtle.\n\n"
        f"Valid labels: {', '.join(POSITIONS)}.\n"
        + schema
    )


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


def evaluate_multiview_m12(ann_path: Path, work_dir: Path, manifest: list[dict[str, Any]]) -> dict[str, Any]:
    """Reproduces the 92.78% raw / 95.00% agg 3-Cam Multi-Scale + Supine-50/50/DeepHalf + k-NN synthesis (M12)."""
    from google import genai
    from google.genai import types
    from remotezip import RemoteZip
    from rollmetrics.config import get_settings

    t0 = time.time()
    mv_dir = work_dir / "next_gen_assets"
    mv_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    forbidden = _build_forbidden_zones(manifest)

    by_seq_fr: dict[tuple[str, int], dict[str, Any]] = {}
    avail_frames: dict[str, list[int]] = defaultdict(list)
    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    knn_records: list[dict[str, Any]] = []
    knn_feats: list[np.ndarray] = []

    for idx, d in enumerate(data):
        seq, fr = d["image"][:2], int(d["frame"])
        by_seq_fr[(seq, fr)] = d
        avail_frames[seq].append(fr)
        if seq in TRAIN_SEQS_VIEW and "pose1" in d and "pose2" in d and _is_safe_train_frame(seq, fr, forbidden):
            pools[d["position"]].append(d)
            if idx % 3 == 0:
                knn_records.append(d)
                knn_feats.append(kinematic_features(d["pose1"], d["pose2"]))

    for frms in avail_frames.values():
        frms.sort()

    knn_mat = np.asarray(knn_feats, dtype=np.float32)
    mu = knn_mat.mean(axis=0, keepdims=True)
    sd = np.maximum(knn_mat.std(axis=0, keepdims=True), 1e-4)
    knn_norm = (knn_mat - mu) / sd

    # Prepare synchronized sibling views + leak-free 10-tile calibration sheet + k-NN exemplars
    to_fetch: set[str] = set()
    mv_items: list[dict[str, Any]] = []
    knn_map: dict[str, list[dict[str, Any]]] = {}

    for m in manifest:
        ref_seq, ref_fr = m["seq"], int(m["frame"])
        views = []
        for sib in SIBLINGS[ref_seq]:
            t_fr = sync_frame_for_sib(ref_seq, sib, ref_fr)
            af = avail_frames[sib]
            bi = bisect.bisect_left(af, t_fr)
            cands = [af[k] for k in (bi - 1, bi) if 0 <= k < len(af)]
            if not cands:
                continue
            chosen = min(cands, key=lambda x: abs(x - t_fr))
            if abs(chosen - t_fr) > 15:
                continue
            rec = by_seq_fr[(sib, chosen)]
            fn = f"{rec['image']}.jpg"
            dst = mv_dir / fn
            if not dst.is_file():
                to_fetch.add(fn)
            views.append({"seq": sib, "path": str(dst), "pose1": rec.get("pose1"), "pose2": rec.get("pose2")})
        ref_rec = by_seq_fr[(ref_seq, ref_fr)]
        mv_items.append({**m, "pose1": ref_rec.get("pose1"), "pose2": ref_rec.get("pose2"), "views": views})

        qf = (kinematic_features(ref_rec["pose1"], ref_rec["pose2"])[None, :] - mu) / sd
        dists = np.linalg.norm(knn_norm - qf, axis=1)
        nbs: list[dict[str, Any]] = []
        for oi in np.argsort(dists):
            cand = knn_records[int(oi)]
            if any(cand["image"][:2] == p["image"][:2] and abs(int(cand["frame"]) - int(p["frame"])) < 60 for p in nbs):
                continue
            nbs.append(cand)
            fn = f"{cand['image']}.jpg"
            if not (mv_dir / fn).is_file():
                to_fetch.add(fn)
            if len(nbs) == 4:
                break
        knn_map[m["image"]] = nbs

    sheet_exemplars = [
        (pools["half_guard2"][0], "half_guard2: 3/4-mount / ankle trap"),
        (pools["half_guard2"][len(pools["half_guard2"]) // 3], "half_guard2: deep half under thigh"),
        (pools["half_guard2"][len(pools["half_guard2"]) // 2], "half_guard2: chest-to-chest lockdown"),
        (pools["5050_guard"][len(pools["5050_guard"]) // 3], "5050_guard: 1 supine + 1 seated leg lock"),
        (pools["mount1"][len(pools["mount1"]) // 4], "mount1: BOTH knees straddle, 0 foot trap"),
        (pools["half_guard1"][0], "half_guard1: 3/4-mount / ankle trap"),
        (pools["half_guard1"][len(pools["half_guard1"]) // 3], "half_guard1: deep half under thigh"),
        (pools["half_guard1"][len(pools["half_guard1"]) // 2], "half_guard1: sit-up single-leg half"),
        (pools["side_control2"][len(pools["side_control2"]) // 3], "side_control2: knee-on-belly / side"),
        (pools["open_guard2"][len(pools["open_guard2"]) // 3], "open_guard2: open legs, 0 single leg wrap"),
    ]
    for d, _ in sheet_exemplars:
        fn = f"{d['image']}.jpg"
        if not (mv_dir / fn).is_file():
            to_fetch.add(fn)

    if to_fetch:
        missing = sorted(to_fetch)
        batches = [missing[i::8] for i in range(8)]

        def _fetch_batch(batch: list[str]) -> None:
            if not batch:
                return
            with RemoteZip(VICOS_IMAGES_ZIP_URL) as rz:
                for fn in batch:
                    (mv_dir / fn).write_bytes(rz.read(fn))

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_fetch_batch, batches))

    tw, th = 270, 210
    sheet = Image.new("RGB", (tw * 5 + 24, th * 2 + 64), (15, 23, 42))
    dr = ImageDraw.Draw(sheet)
    for idx, (d, cap) in enumerate(sheet_exemplars):
        r, c = divmod(idx, 5)
        ci = smart_crop_v2_high_zoom(str(mv_dir / f"{d['image']}.jpg"), d["pose1"], d["pose2"]).resize((tw, th))
        ox, oy = 4 + c * (tw + 4), 24 + r * (th + 26)
        sheet.paste(ci, (ox, oy))
        dr.text((ox + 4, oy - 18), cap, fill=(248, 250, 252))
    sheet_bytes = to_jpeg(sheet)

    cfg = get_settings()
    client = genai.Client(api_key=cfg.gemini_api_key, http_options=types.HttpOptions(timeout=75000))

    def _call_neon(parts: list[Any]) -> tuple[str, float, int, int, bool]:
        gen_cfg = types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.0,
            thinking_config=types.ThinkingConfig(thinking_level="MEDIUM"),
        )
        for attempt in range(4):
            try:
                resp = client.models.generate_content(model="gemini-4-neon", contents=parts, config=gen_cfg)
                obj = json.loads((resp.text or "{}").strip())
                lbl = extract_label(resp.text or "")
                conf = float(obj.get("confidence", 0.85) or 0.85)
                um = resp.usage_metadata
                it = int(getattr(um, "prompt_token_count", 0) or 0)
                ot = int((getattr(um, "candidates_token_count", 0) or 0) + (getattr(um, "thoughts_token_count", 0) or 0))
                return lbl, conf, it, ot, False
            except Exception:  # noqa: BLE001
                if attempt == 3:
                    return "standing", 0.0, 0, 0, True
                time.sleep(2.5 * (attempt + 1))
        return "standing", 0.0, 0, 0, True

    def _eval_multiscale(item: dict[str, Any]) -> tuple[str, str, int, int, bool]:
        seq = item["seq"]
        # Pass A: Wide mat-context 3-cam crop (preserves horizon & standing/takedown foot elevation)
        p_wide: list[Any] = ["10-Tile ViCoS Boundary Sheet:", types.Part.from_bytes(data=sheet_bytes, mime_type="image/jpeg")]
        for idx, v in enumerate(item["views"], 1):
            p_wide.append(f"TARGET Camera {idx} (mat-context crop):")
            p_wide.append(types.Part.from_bytes(data=to_jpeg(smart_crop_wide_context(v["path"])), mime_type="image/jpeg"))
        p_wide.append(_single_frame_prompt(seq, M10_BOUNDARY_RULES, with_conf=True))
        lbl_w, conf_w, it1, ot1, err1 = _call_neon(p_wide)

        # Pass B: M-A 3.5x high-zoom keypoint crop + dynamic k-NN pose strip when uncertain
        p_zoom: list[Any] = ["10-Tile ViCoS Boundary Sheet:", types.Part.from_bytes(data=sheet_bytes, mime_type="image/jpeg")]
        if conf_w < 0.92:
            nbs = knn_map[item["image"]]
            knn_im = Image.new("RGB", (240 * 4 + 20, 215), (15, 23, 42))
            kd = ImageDraw.Draw(knn_im)
            for ni, nb in enumerate(nbs):
                nci = smart_crop_v2_high_zoom(str(mv_dir / f"{nb['image']}.jpg"), nb["pose1"], nb["pose2"]).resize((240, 185))
                knn_im.paste(nci, (4 + ni * 244, 24))
                kd.text((6 + ni * 244, 5), f"NN#{ni+1}: {nb['position'].rstrip('12')}", fill=(180, 240, 255))
            p_zoom.append("Nearest Studio Pose Neighbors (verify Athlete 1 vs 2 uniform on TARGET views):")
            p_zoom.append(types.Part.from_bytes(data=to_jpeg(knn_im), mime_type="image/jpeg"))
        for idx, v in enumerate(item["views"], 1):
            p_zoom.append(f"TARGET Camera {idx} (3.5x high-zoom crop):")
            p_zoom.append(
                types.Part.from_bytes(
                    data=to_jpeg(smart_crop_v2_high_zoom(v["path"], v.get("pose1"), v.get("pose2"))),
                    mime_type="image/jpeg",
                )
            )
        p_zoom.append(_single_frame_prompt(seq, M10_BOUNDARY_RULES, with_conf=True))
        lbl_z, conf_z, it2, ot2, err2 = _call_neon(p_zoom)

        chosen = lbl_z if (conf_z * 1.10 >= conf_w) else lbl_w
        return item["image"], chosen, it1 + it2, ot1 + ot2, (err1 and err2)

    preds_map: dict[str, str] = {}
    tot_in = tot_out = errs = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for fut in as_completed([ex.submit(_eval_multiscale, it) for it in mv_items]):
            iid, lbl, it, ot, is_err = fut.result()
            preds_map[iid] = lbl
            tot_in += it
            tot_out += ot
            if is_err:
                errs += 1

    cost_100 = (100.0 / max(1, len(mv_items))) * (tot_in * 1.50 / 1e6 + tot_out * 10.00 / 1e6)
    y_true = [m["position"] for m in manifest]
    y_pred = [preds_map[m["image"]] for m in manifest]
    return summarize_predictions(
        "gemini-4-neon-3cam-multiscale-m12",
        y_true,
        y_pred,
        api_errors=errs,
        elapsed_sec=time.time() - t0,
        cost_per_100f_usd=cost_100,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Reproducible ViCoS 2022 Table 4 head-to-head benchmark.")
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/vicos_eval"))
    p.add_argument("--per-class", type=int, default=10, help="Frames per class (10 -> 180 frames across 18 classes).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-mlp", action="store_true", help="Reproduce ViCoS MLP(102,34) (view split + strict leak-free).")
    p.add_argument("--run-gbdt", action="store_true", help="Run $0 leak-free 372-feature Kinematic GBDT+ET baselines.")
    p.add_argument("--multiview-m12", action="store_true", help="Run 3-Cam Multi-Scale + Supine-50/50 + k-NN (M12).")
    p.add_argument(
        "--models",
        nargs="*",
        default=[],
        help="Single-frame 1-cam VLM model IDs to evaluate (e.g. gemma-4-26b-a4b-it gemini-4-hydrogen gemini-4-neon).",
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
    if args.run_mlp or args.run_gbdt:
        payload["results"].extend(
            evaluate_vicos_mlp_and_gbdt(ann_path, manifest, run_mlp=args.run_mlp, run_gbdt=args.run_gbdt)
        )
    for model_id in args.models:
        payload["results"].append(evaluate_vlm_single_frame(model_id, manifest))
    if args.multiview_m12:
        payload["results"].append(evaluate_multiview_m12(ann_path, args.work_dir, manifest))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
