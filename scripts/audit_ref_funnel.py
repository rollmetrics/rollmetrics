#!/usr/bin/env python3
"""Per-stage referee funnel audit around real scoring events (pure CV, $0.00).

For each sampled atomic HUD scoring event, traces the referee stack over the gesture window
[hud_t - 7s, hud_t + 1s] on the masked HD clip and records which stage first fails:
  S1 referee found        (YOLO11s-pose + isolate_center_referee_coco17)
  S2 arm raised           (classify_ref_arm_posture == vertical_raise on RTMW-133 body)
  S3 hand resolvable      (RTMW hand span and mean hand-keypoint confidence)
  S4 hand landmarks       (MediaPipe on zoomed crop, else RTMW 21-pt fallback)
  S5 finger count correct (majority of raised frames equals GT value)
Also renders contact sheets (referee context + zoomed hand per frame) for visual ceiling checks.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from rtmlib import Wholebody
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from rollmetrics.video.cv_referee_cascade import (  # noqa: E402
    classify_hand_ibjjf,
    crop_referee_for_wholebody,
    extract_zoomed_hand_rgb,
    isolate_center_referee_coco17,
    normalize_hand_21_px,
)
from rollmetrics.video.ref_gesture_detector import classify_ref_arm_posture  # noqa: E402

MODEL_DIR = REPO_ROOT / "data/runtime/models"
DATASET = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl"
LABELS = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/event_labels_v1.jsonl"
VAL2KIND = {2: "two_fingers_vertical", 3: "three_fingers_vertical", 4: "four_fingers_vertical"}


def sample_events(n_per_family: int, seed: int) -> list[dict[str, Any]]:
    rows = {json.loads(x)["match_id"]: json.loads(x) for x in DATASET.read_text().splitlines() if x.strip()}
    evs = [json.loads(x) for x in LABELS.read_text().splitlines() if x.strip()]
    evs = [e for e in evs if e["kind"] == "points" and e["value"] in (2, 3, 4) and not e.get("merged")]
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for e in evs:
        by_fam.setdefault(e["hud_template"], []).append(e)
    for fam, lst in sorted(by_fam.items()):
        rng.shuffle(lst)
        seen: set[str] = set()
        picked = []
        for e in lst:  # at most one event per bout for diversity
            if e["match_id"] in seen:
                continue
            seen.add(e["match_id"])
            picked.append({**e, "masked_uri": rows[e["match_id"]]["gcs_masked_uri"]})
            if len(picked) >= n_per_family:
                break
        out.extend(picked)
    return out


def trace_event(ev: dict[str, Any], mp4: Path, models: dict[str, Any], fps: float = 6.0) -> dict[str, Any]:
    yolo, rtmw, mp_hand = models["yolo"], models["rtmw"], models["mp"]
    cap = cv2.VideoCapture(str(mp4))
    nfps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    t0, t1 = ev["hud_t"] - 7.0, ev["hud_t"] + 1.0
    stride = max(1, round(nfps / fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(t0 * nfps)))
    fi = max(0, round(t0 * nfps))
    prev_center = None
    frames: list[dict[str, Any]] = []
    while fi <= round(t1 * nfps):
        if not cap.grab():
            break
        if (fi % stride) != 0:
            fi += 1
            continue
        ok, bgr = cap.retrieve()
        fi += 1
        if not ok:
            break
        h, w = bgr.shape[:2]
        rec: dict[str, Any] = {"t": round(fi / nfps, 2), "ref": False, "raise": False, "arm": "none", "span": 0.0,
                               "rtmw_hand": 0.0, "mp": None, "rt21": None, "ctx": None, "hand": None, "ref_h": 0.0}
        y = yolo.predict(bgr, imgsz=1280 if w >= 1200 else 640, conf=0.30, verbose=False)[0]
        if y.boxes is not None and y.keypoints is not None and len(y.boxes) > 0:
            picked = isolate_center_referee_coco17(
                y.boxes.xyxy.cpu().numpy(), y.keypoints.xy.cpu().numpy(), y.keypoints.conf.cpu().numpy(), w, h,
                prev_center=prev_center, frame_bgr=bgr, boxes_conf=y.boxes.conf.cpu().numpy(),
            )
            if picked is not None:
                _, rbox, kp17 = picked
                rec["ref"] = True
                rec["ref_h"] = round(float(rbox[3] - rbox[1]) / h, 3)
                prev_center = (0.5 * (rbox[0] + rbox[2]), 0.5 * (rbox[1] + rbox[3]))
                rcrop, origin, lbox = crop_referee_for_wholebody(bgr, rbox, kp17=kp17)
                k_all, s_all = rtmw.pose_model(rcrop, bboxes=[lbox])
                if len(k_all):
                    kp, sc = k_all[0], s_all[0]
                    ch, cw = rcrop.shape[:2]
                    post = classify_ref_arm_posture([(float(a) / cw, float(b) / ch) for a, b in kp[:17]], layout="coco17")
                    arm = post.signaling_arm if post.signaling_arm in ("left", "right") else ("right" if sc[10] >= sc[9] else "left")
                    rec["arm"] = post.signaling_arm
                    rec["raise"] = post.posture == "vertical_raise"
                    hs, he = (112, 133) if arm == "right" else (91, 112)
                    hxy = kp[hs:he]
                    rec["span"] = round(max(float(np.ptp(hxy[:, 0])), float(np.ptp(hxy[:, 1]))), 1)
                    rec["rtmw_hand"] = round(float(np.mean(sc[hs:he])), 2)
                    hand_rgb = extract_zoomed_hand_rgb(rcrop, kp, arm)
                    if rec["raise"]:
                        rec["rt21"] = classify_hand_ibjjf(normalize_hand_21_px(hxy), hand_span_px=rec["span"])[0]
                        if hand_rgb is not None and hand_rgb.size:
                            res = mp_hand.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(hand_rgb)))
                            if res.hand_landmarks:
                                rec["mp"] = classify_hand_ibjjf(res.hand_landmarks[0], hand_span_px=rec["span"])[0]
                    vis = rcrop.copy()
                    for i in range(5, 11):
                        if sc[i] > 0.3:
                            cv2.circle(vis, (int(kp[i, 0]), int(kp[i, 1])), 4, (60, 255, 160), -1)
                    rec["ctx"] = cv2.cvtColor(cv2.resize(vis, (240, 240)), cv2.COLOR_BGR2RGB)
                    if hand_rgb is not None and hand_rgb.size:
                        rec["hand"] = cv2.resize(hand_rgb, (120, 120))
        if rec["ctx"] is None:
            rec["ctx"] = cv2.cvtColor(cv2.resize(bgr, (240, 135)), cv2.COLOR_BGR2RGB)
        frames.append(rec)
    cap.release()

    want = VAL2KIND[ev["value"]]
    n = max(1, len(frames))
    raised = [f for f in frames if f["raise"]]
    mp_ok = [f for f in raised if f["mp"]]
    calls = [f["mp"] or f["rt21"] for f in raised if (f["mp"] or f["rt21"]) and (f["mp"] or f["rt21"]) != "none"]
    maj = Counter(calls).most_common(1)[0][0] if calls else None
    stage = "OK"
    if sum(f["ref"] for f in frames) / n < 0.4:
        stage = "S1_referee_not_found"
    elif not raised:
        stage = "S2_no_arm_raise"
    elif max(f["span"] for f in raised) < 18.0 or max(f["rtmw_hand"] for f in raised) < 0.35:
        stage = "S3_hand_unresolvable"
    elif not calls:
        stage = "S4_no_hand_landmarks"
    elif maj != want:
        stage = "S5_wrong_finger_count"
    return {
        "match_id": ev["match_id"], "family": ev["hud_template"], "value": ev["value"], "hud_t": ev["hud_t"],
        "ref_frac": round(sum(f["ref"] for f in frames) / n, 2), "raised_frames": len(raised), "mp_frames": len(mp_ok),
        "max_span": max((f["span"] for f in raised), default=0.0), "ref_h": max((f["ref_h"] for f in frames), default=0.0),
        "calls": dict(Counter(calls)), "majority": maj, "first_fail": stage, "frames": frames,
    }


def render_sheet(results: list[dict[str, Any]], out: Path, title: str) -> None:
    ncols = 6
    fig, axes = plt.subplots(len(results), ncols, figsize=(2.3 * ncols, 2.45 * len(results)), facecolor="#0B0E13")
    axes = np.atleast_2d(axes)
    for r_i, r in enumerate(results):
        fr = r["frames"]
        idx = np.linspace(len(fr) * 0.25, len(fr) - 2, ncols).astype(int) if len(fr) >= ncols else list(range(len(fr)))
        for c_i in range(ncols):
            ax = axes[r_i, c_i]
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor("#11161F")
            if c_i >= len(idx):
                continue
            f = fr[idx[c_i]]
            img = f["ctx"].copy()
            if f["hand"] is not None:
                hi = f["hand"]
                img[-hi.shape[0]:, -hi.shape[1]:] = hi if img.shape[0] >= hi.shape[0] else img[-hi.shape[0]:, -hi.shape[1]:]
            ax.imshow(img)
            call = f["mp"] or f["rt21"] or "-"
            col = "#22C55E" if call == VAL2KIND[r["value"]] else ("#F59E0B" if f["raise"] else "#64748B")
            ax.set_title(f"{f['t']:.1f}s {'RAISE' if f['raise'] else ''} {call.replace('_fingers_vertical','f')}", fontsize=7, color=col)
            if c_i == 0:
                ax.set_ylabel(f"{r['family'][:12]}\n+{r['value']} @ {r['hud_t']:.0f}s\n{r['first_fail']}", fontsize=7, color="#E2E8F0")
    fig.suptitle(title, color="#F8FAFC", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=110, facecolor="#0B0E13")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    clip_dir = args.out_dir / "clips"
    clip_dir.mkdir(exist_ok=True)
    events = sample_events(args.per_family, args.seed)
    models = {
        "yolo": YOLO(str(MODEL_DIR / "yolo11s-pose.pt")),
        "rtmw": Wholebody(mode="balanced", backend="onnxruntime", device="cpu"),
        "mp": mp_vision.HandLandmarker.create_from_options(mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_DIR / "mediapipe/hand_landmarker.task")),
            num_hands=1, min_hand_detection_confidence=0.25, min_hand_presence_confidence=0.25)),
    }
    results = []
    for i, ev in enumerate(events, 1):
        mp4 = clip_dir / f"{ev['match_id']}.mp4"
        if not mp4.is_file():
            subprocess.run(["gcloud", "storage", "cp", ev["masked_uri"], str(mp4)], check=True, capture_output=True)
        r = trace_event(ev, mp4, models)
        results.append(r)
        print(f"[{i}/{len(events)}] {r['family']:20s} +{r['value']} @ {r['hud_t']:7.1f}s ref={r['ref_frac']:.2f} raised={r['raised_frames']:2d} "
              f"mp={r['mp_frames']:2d} span={r['max_span']:5.1f} calls={r['calls']} -> {r['first_fail']}", flush=True)
    funnel = Counter(r["first_fail"] for r in results)
    by_fam: dict[str, Counter] = {}
    for r in results:
        by_fam.setdefault(r["family"], Counter())[r["first_fail"]] += 1
    summary = {"n": len(results), "first_fail": dict(funnel), "by_family": {k: dict(v) for k, v in by_fam.items()},
               "events": [{k: v for k, v in r.items() if k != "frames"} for r in results]}
    (args.out_dir / "funnel_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for s in range(0, len(results), 8):
        render_sheet(results[s:s + 8], args.out_dir / f"funnel_sheet_{s // 8 + 1}.png",
                     f"Referee funnel audit: events {s + 1}-{min(len(results), s + 8)} (green = correct finger call)")
    print(json.dumps({"n": len(results), "first_fail": dict(funnel), "by_family": summary["by_family"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
