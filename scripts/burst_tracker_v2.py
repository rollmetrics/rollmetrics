"""Referee + hand tracker for labeling clips, using the Issue #5 model stack (pure CV, $0.00).

Per clip (a fixed referee window over ~2-3 s of native 30 fps frames):
  - YOLO26s-seg + BoT-SORT (ultralytics) on the referee window every SEG_EVERY frames: persistent person IDs and
    instance masks. The referee ID is voted from the harvest's held-arm hand samples, then followed by ID.
  - RTMW-x-l wholebody (rtmlib, performance mode, 384x288, 133 keypoints) on the referee box every POSE_EVERY
    frames: 21 keypoints per hand, so the crop centres on the fingers instead of the wrist.
  - Sanity gates: confident hand keypoints, otherwise wrist + forearm extrapolation; reject jumps larger than
    JUMP_FRAC x referee height between samples (hold, then interpolate).
  - Out-of-frame detection: fraction of the hand box that lies outside the video frame, per frame.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SEG_MODEL = Path("data/runtime/models/yolo26s-seg.pt")
RTMW_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/"
            "rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip")
SEG_EVERY, POSE_EVERY = 2, 3
SEG_DEVICE = os.environ.get("BURST_SEG_DEVICE", "cpu")  # "mps" on Apple silicon, "cuda" on Cloud Run L4
POSE_DEVICE = os.environ.get("BURST_POSE_DEVICE", "cpu")  # "cuda" needs onnxruntime-gpu
JUMP_FRAC = 0.35
HAND_KP = {"left": (91, 112, 9, 7), "right": (112, 133, 10, 8)}  # hand kp slice, wrist, elbow (COCO-WholeBody)
MODELS_USED = {"seg_track": "yolo26s-seg + botsort", "pose": "rtmw-dw-x-l 384x288 (133 kp)"}

_SEG: Any = None
_RTMW: Any = None


def _models() -> tuple[Any, Any]:
    global _SEG, _RTMW
    if _SEG is None:
        import onnxruntime as ort
        import torch
        from rtmlib import RTMPose
        from ultralytics import YOLO
        threads = int(os.environ.get("BURST_THREADS", "2"))
        torch.set_num_threads(threads)
        if not getattr(ort, "_burst_patched", False):  # rtmlib builds sessions without thread limits
            orig = ort.InferenceSession

            def _limited(*a: Any, **k: Any) -> Any:
                so = k.get("sess_options") or ort.SessionOptions()
                so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
                k["sess_options"] = so
                return orig(*a, **k)

            ort.InferenceSession = _limited
            ort._burst_patched = True
        _SEG = YOLO(str(SEG_MODEL))
        _RTMW = RTMPose(RTMW_URL, model_input_size=(288, 384), backend="onnxruntime", device=POSE_DEVICE)
    return _SEG, _RTMW


def _reset_tracker(model: Any) -> None:
    pred = getattr(model, "predictor", None)
    for t in getattr(pred, "trackers", None) or []:
        t.reset()


def frac_outside(cx: float, cy: float, s: float, W: int, H: int) -> float:
    """Share of an s x s box centred at (cx, cy) that falls outside the W x H frame."""
    x0, y0, x1, y1 = cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2
    ix = max(0.0, min(x1, W) - max(x0, 0.0))
    iy = max(0.0, min(y1, H) - max(y0, 0.0))
    return 1.0 - (ix * iy) / max(1.0, s * s)


def crop_pad(img: np.ndarray, cx: float, cy: float, s: int) -> np.ndarray:
    """s x s crop centred at (cx, cy); parts outside the frame are black instead of sliding the crop inward."""
    H, W = img.shape[:2]
    x0, y0 = round(cx - s / 2), round(cy - s / 2)
    out = np.zeros((s, s, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + s), min(H, y0 + s)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def track_burst(bgrs: list[np.ndarray], win: tuple[int, int, int], arm: str, ref_h: float,
                samples: dict[int, tuple[float, float]], want_masks: bool = True) -> dict[str, Any]:
    """Returns hand_xy (n,2) full-frame coords, hand_side, masks (window coords or None), oof (n,), stats."""
    seg, rtmw = _models()
    x0, y0, side = win
    n = len(bgrs)
    hs, he, wi, el = HAND_KP[arm]
    held = sorted(samples)

    # 1) YOLO26s-seg + BoT-SORT over the window
    _reset_tracker(seg)
    dets: dict[int, list[tuple[int, np.ndarray, np.ndarray | None]]] = {}
    for i in range(0, n, SEG_EVERY):
        crop = bgrs[i][y0:y0 + side, x0:x0 + side]
        r = seg.track(crop, persist=True, tracker="botsort.yaml", classes=[0], imgsz=640, retina_masks=True,
                      verbose=False, device=SEG_DEVICE)[0]
        rows = []
        if r.boxes is not None and len(r.boxes):
            boxes = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else -np.arange(1, len(boxes) + 1)
            ms = r.masks.data.cpu().numpy() > 0.5 if (want_masks and r.masks is not None) else [None] * len(boxes)
            rows = [(int(t), b, m) for t, b, m in zip(ids, boxes, ms, strict=False)]
        dets[i] = rows

    def dist_box(b: np.ndarray, px: float, py: float) -> float:
        dx = max(b[0] - px, 0.0, px - b[2])
        dy = max(b[1] - py, 0.0, py - b[3])
        return float(np.hypot(dx, dy))

    # 2) vote the referee track from held-arm samples (harvest hand positions, full-frame coords)
    votes: dict[int, int] = {}
    for i, rows in dets.items():
        near = min(held, key=lambda k: abs(k - i)) if held else None
        if near is None or abs(near - i) > 6 or not rows:
            continue
        px, py = samples[near][0] - x0, samples[near][1] - y0
        tid, b, _ = min(rows, key=lambda row: dist_box(row[1], px, py))
        if dist_box(b, px, py) < 0.25 * ref_h:
            votes[tid] = votes.get(tid, 0) + 1
    ref_id = max(votes, key=votes.get) if votes else None

    ref_box: dict[int, np.ndarray] = {}
    ref_mask: dict[int, np.ndarray | None] = {}
    last_c: tuple[float, float] | None = None
    for i in sorted(dets):
        rows = dets[i]
        pick = next((row for row in rows if row[0] == ref_id), None) if ref_id is not None else None
        if pick is None and rows and last_c is not None:  # ID lost: nearest box to the last referee centre
            cand = min(rows, key=lambda row: np.hypot((row[1][0] + row[1][2]) / 2 - last_c[0], (row[1][1] + row[1][3]) / 2 - last_c[1]))
            if np.hypot((cand[1][0] + cand[1][2]) / 2 - last_c[0], (cand[1][1] + cand[1][3]) / 2 - last_c[1]) < 0.3 * ref_h:
                pick = cand
        if pick is not None:
            ref_box[i], ref_mask[i] = pick[1], pick[2]
            last_c = ((pick[1][0] + pick[1][2]) / 2, (pick[1][1] + pick[1][3]) / 2)

    # 3) RTMW wholebody on the referee box: hand keypoints of the tracked arm
    pts: dict[int, tuple[float, float]] = {}
    spans: list[float] = []
    kp_hits = 0
    prev: tuple[float, float] | None = None
    box_keys = sorted(ref_box)
    for i in range(0, n, POSE_EVERY):
        if not box_keys:
            break
        k = min(box_keys, key=lambda j: abs(j - i))
        if abs(k - i) > 2 * SEG_EVERY:
            continue
        crop = bgrs[i][y0:y0 + side, x0:x0 + side]
        kps, sc = rtmw(crop, bboxes=[ref_box[k].tolist()])
        if not len(kps):
            continue
        kp, s = kps[0], sc[0]
        hand, hsc = kp[hs:he], s[hs:he]
        good = hand[hsc > 0.3]
        if len(good) >= 5:
            cx, cy = float(good[:, 0].mean()), float(good[:, 1].mean())
            spans.append(float(max(np.ptp(good[:, 0]), np.ptp(good[:, 1]))))
            kp_hits += 1
        elif s[wi] > 0.3 and s[el] > 0.3:
            fx, fy = kp[wi] + 0.45 * (kp[wi] - kp[el])
            cx, cy = float(fx), float(fy)
        else:
            continue
        cx, cy = cx + x0, cy + y0
        if prev is not None and np.hypot(cx - prev[0], cy - prev[1]) > JUMP_FRAC * ref_h * POSE_EVERY / 3:
            continue  # implausible jump (keypoint landed on head, foot or another person)
        pts[i] = (cx, cy)
        prev = (cx, cy)

    # 4) combine: RTMW points everywhere, harvest samples fill held frames RTMW missed; interpolate + smooth
    known = dict(pts)
    for i, xy in samples.items():
        known.setdefault(i, xy)
    ks = sorted(known)
    if not ks:
        return {"hand_xy": None}
    idx = np.arange(n)
    hand_xy = np.stack([np.interp(idx, ks, [known[k][j] for k in ks]) for j in (0, 1)], 1)
    w = 5
    hand_xy = np.stack([np.convolve(np.pad(hand_xy[:, j], w // 2, mode="edge"), np.ones(w) / w, mode="valid") for j in (0, 1)], 1)

    masks: list[np.ndarray | None] = [None] * n
    if want_masks and ref_mask:
        dil = max(3, int(0.035 * ref_h))
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1, 2 * dil + 1))
        soft = {}
        for i, m in ref_mask.items():
            if m is not None:
                mm = cv2.dilate(m.astype(np.uint8) * 255, kern)
                soft[i] = cv2.GaussianBlur(mm, (0, 0), dil).astype(np.float32) / 255.0
        if soft:
            sk = sorted(soft)
            masks = [soft[min(sk, key=lambda k: abs(k - i))] for i in range(n)]
    return {"hand_xy": hand_xy, "spans": spans, "masks": masks, "ref_id": ref_id,
            "ref_cover": len(ref_box) / max(1, len(dets)), "kp_frac": kp_hits / max(1, len(range(0, n, POSE_EVERY)))}
