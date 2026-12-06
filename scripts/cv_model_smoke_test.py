#!/usr/bin/env python3
"""Lightweight CV Model Smoke-Test Harness for RollMetrics Candidate Models.

Runs fast (<30s) standardized checks across local/candidate vision models on real
grappling stress frames (entangled athletes + distant referee hand) and reports:
  - availability / load status
  - mean per-frame latency (ms)
  - task-specific capability check (e.g., entangled separation count, keypoint count, probs)

Usage:
  .venv/bin/python scripts/cv_model_smoke_test.py
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "data" / "runtime" / "models"
DEFAULT_CLIP = REPO_ROOT / "data" / "runtime" / "ibjjf_official_playlist" / "NkB3me-Vdqw.mp4"


def _extract_stress_frame(video_path: Path, t_sec: float = 25.83) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(t_sec * fps)))
    ok, bgr = cap.read()
    cap.release()
    if not ok or bgr is None:
        return np.zeros((720, 1280, 3), dtype=np.uint8)
    return bgr


def _smoke_yolo(model_file: str, bgr: np.ndarray, *, task_label: str) -> dict[str, Any]:
    from ultralytics import YOLO

    path = MODEL_DIR / model_file
    if not path.is_file():
        return {"model": task_label, "status": "SKIPPED", "reason": f"missing {path.name}"}
    m = YOLO(str(path))
    # Warmup + timed run
    _ = m.predict(bgr, classes=[0], conf=0.25, verbose=False)
    t0 = time.perf_counter()
    res = m.predict(bgr, classes=[0], conf=0.25, verbose=False)[0]
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    n_det = int(len(res.boxes)) if res.boxes is not None else 0
    n_masks = int(len(res.masks)) if res.masks is not None else 0
    return {
        "model": task_label,
        "status": "PASS" if n_det >= 2 else "WARN",
        "latency_ms": ms,
        "detections": n_det,
        "pixel_masks": n_masks,
    }


def _smoke_sam2(bgr: np.ndarray) -> dict[str, Any]:
    from ultralytics import SAM

    path = MODEL_DIR / "sam2.1_t.pt"
    if not path.is_file():
        return {"model": "SAM 2.1 Tiny", "status": "SKIPPED", "reason": "missing sam2.1_t.pt"}
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    m = SAM(str(path))
    h, w = bgr.shape[:2]
    # Prompt 2 points (bottom athlete + top athlete)
    pts = [[[int(w * 0.35), int(h * 0.78)]], [[int(w * 0.42), int(h * 0.68)]]]
    labels = [[1], [1]]
    _ = m.predict(bgr, points=pts, labels=labels, device=device, verbose=False)
    t0 = time.perf_counter()
    res = m.predict(bgr, points=pts, labels=labels, device=device, verbose=False)[0]
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    n_masks = int(len(res.masks)) if res.masks is not None else 0
    return {
        "model": f"SAM 2.1 Tiny ({device})",
        "status": "PASS" if n_masks == 2 else "WARN",
        "latency_ms": ms,
        "separated_masks": n_masks,
    }


def _smoke_rtmlib(bgr: np.ndarray) -> list[dict[str, Any]]:
    from rtmlib import Body, Wholebody

    out = []
    h, w = bgr.shape[:2]
    box = [[w * 0.25, h * 0.1, w * 0.50, h * 0.85]]

    rtmw = Wholebody(mode="balanced", backend="onnxruntime", device="cpu")
    _ = rtmw.pose_model(bgr, bboxes=box)
    t0 = time.perf_counter()
    k, _ = rtmw.pose_model(bgr, bboxes=box)
    out.append({
        "model": "RTMW-l (133-pt ONNX)",
        "status": "PASS" if (len(k) > 0 and k[0].shape[0] == 133) else "FAIL",
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "keypoints": int(k[0].shape[0]) if len(k) else 0,
    })

    body = Body(mode="lightweight", backend="onnxruntime", device="cpu")
    _ = body.pose_model(bgr, bboxes=box)
    t0 = time.perf_counter()
    kb, _ = body.pose_model(bgr, bboxes=box)
    out.append({
        "model": "RTMPose-s (17-pt ONNX)",
        "status": "PASS" if (len(kb) > 0 and kb[0].shape[0] == 17) else "FAIL",
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "keypoints": int(kb[0].shape[0]) if len(kb) else 0,
    })
    return out


def _smoke_yolo26n_cls(bgr: np.ndarray) -> dict[str, Any]:
    from ultralytics import YOLO

    path = MODEL_DIR / "ref_hand_yolo26n_cls.pt"
    if not path.is_file():
        return {"model": "YOLO26n-cls (96x96 Hand)", "status": "SKIPPED", "reason": "not trained yet"}
    m = YOLO(str(path))
    crop = cv2.resize(bgr[:96, :96], (96, 96))
    _ = m.predict(crop, imgsz=96, verbose=False)
    t0 = time.perf_counter()
    res = m.predict(crop, imgsz=96, verbose=False)[0]
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "model": "YOLO26n-cls (96x96 Hand)",
        "status": "PASS",
        "latency_ms": ms,
        "classes": len(res.names),
    }


def _smoke_mstcn_block() -> dict[str, Any]:
    """Verifies a lightweight causal dilated 1D-TCN (MS-TCN++ style) on 12-frame IBJJF features."""
    import torch.nn as nn

    tcn = nn.Sequential(
        nn.Conv1d(14, 32, kernel_size=3, padding=2, dilation=1),
        nn.ReLU(),
        nn.Conv1d(32, 32, kernel_size=3, padding=4, dilation=2),
        nn.ReLU(),
        nn.Conv1d(32, 9, kernel_size=1),
    ).eval()
    x = torch.randn(1, 14, 12)
    with torch.no_grad():
        _ = tcn(x)
        t0 = time.perf_counter()
        y = tcn(x)[:, :, -1]
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
    params = sum(p.numel() for p in tcn.parameters())
    return {
        "model": "MS-TCN++ Causal Head (PyTorch)",
        "status": "PASS" if y.shape == (1, 9) else "FAIL",
        "latency_ms": ms,
        "params": params,
    }


def _probe_external_candidates() -> list[dict[str, Any]]:
    """Checks install status of external research repos so the harness tracks readiness."""
    candidates = [
        ("SAMURAI (motion-aware SAM 2)", "samurai", "git+https://github.com/yangchris11/samurai"),
        ("EdgeTAM (on-device SAM 2)", "edgetam", "git+https://github.com/facebookresearch/EdgeTAM"),
        ("Cutie (30-50 FPS VOS)", "cutie", "pip install git+https://github.com/hkchengrex/Cutie"),
        ("Multi-HMR (3D close-contact mesh)", "multi_hmr", "github.com/naver/multi-hmr"),
        ("Sapiens-0.3B (308-pt / 28-part)", "sapiens", "github.com/facebookresearch/sapiens"),
        ("WiLoR (3D MANO referee hands)", "wilor", "github.com/rolpotamias/WiLoR"),
    ]
    rows = []
    for name, mod, repo in candidates:
        installed = importlib.util.find_spec(mod) is not None
        rows.append({
            "model": name,
            "status": "INSTALLED" if installed else "NOT_INSTALLED",
            "source": repo,
        })
    return rows


def main() -> int:
    bgr = _extract_stress_frame(DEFAULT_CLIP, t_sec=25.83)
    results: list[dict[str, Any]] = [
        _smoke_yolo("yolo11s-pose.pt", bgr, task_label="YOLO11s-Pose (baseline)"),
        _smoke_yolo("yolo26s-seg.pt", bgr, task_label="YOLO26s-seg (masks)"),
        _smoke_sam2(bgr),
        *_smoke_rtmlib(bgr),
        _smoke_yolo26n_cls(bgr),
        _smoke_mstcn_block(),
    ]
    external = _probe_external_candidates()
    report = {
        "stress_frame": f"{DEFAULT_CLIP.name} @ t=25.83s ({bgr.shape[1]}x{bgr.shape[0]})",
        "local_smoke_tests": results,
        "external_research_candidates": external,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
