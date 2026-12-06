#!/usr/bin/env python3
"""Benchmarks Stateless CV Referee Scoring vs. Coupled Match-State Graph Scoring on NkB3me-Vdqw.mp4.

Evaluates all 6 labeled cumulative scoring clips (v09_cumul_1 .. v09_cumul_6) from
knowledge_base/evals/ibjjf_official_playlist/ground_truth_clips.jsonl and measures exact
Points MAE, Advantages MAE, and concrete errors prevented by the state graph.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from rtmlib import Body, Wholebody
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(BACKEND_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from prototype_match_state import CoupledMatchStateMachine, extract_athlete_pose_observables
from prototype_target_cascade import CausalIBJJFGestureHead, extract_ibjjf_rulebook_features
from rollmetrics.video.cv_referee_cascade import (
    classify_hand_ibjjf,
    compute_referee_attire_ratios,
    crop_referee_for_wholebody,
    extract_zoomed_hand_rgb,
)
from rollmetrics.video.ref_gesture_detector import classify_ref_arm_posture

MODEL_DIR = REPO_ROOT / "data" / "runtime" / "models"
MP_DIR = MODEL_DIR / "mediapipe"
GT_PATH = REPO_ROOT / "knowledge_base" / "evals" / "ibjjf_official_playlist" / "ground_truth_clips.jsonl"
VIDEO_PATH = REPO_ROOT / "data" / "runtime" / "ibjjf_official_playlist" / "NkB3me-Vdqw.mp4"


def run_clip(
    cap: cv2.VideoCapture,
    fps: float,
    start_sec: float,
    end_sec: float,
    yolo_seg: YOLO,
    rtmw: Wholebody,
    rtmpose_body: Body,
    mp_hand: Any,
) -> dict[str, Any]:
    stride = max(1, round(fps / 6.0))
    sf, ef = round(start_sec * fps), round(end_sec * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, sf)

    # Reset tracker state cleanly between clips
    if hasattr(yolo_seg, "predictor") and yolo_seg.predictor is not None and getattr(yolo_seg.predictor, "trackers", None):
        for trk in yolo_seg.predictor.trackers:
            if hasattr(trk, "reset"):
                trk.reset()

    track_ref_votes: dict[int, list[float]] = {}
    gesture_head = CausalIBJJFGestureHead()
    fsm = CoupledMatchStateMachine()

    # Stateless baseline: fires whenever causal head crosses conf >= 0.36 after a short 0.9s debounce
    stateless_pts = 0
    stateless_adv = 0
    stateless_events: list[str] = []
    last_stateless_t = -10.0

    # State-graph advantages counter
    graph_adv = 0
    last_adv_t = -10.0
    blocked_guards: list[str] = []

    fi = sf
    while fi < ef:
        ok, bgr = cap.read()
        if not ok:
            break
        t_sec = fi / fps
        if (fi - sf) % stride != 0:
            fi += 1
            continue
        fi += 1
        h, w = bgr.shape[:2]

        y26 = yolo_seg.track(bgr, classes=[0], conf=0.25, tracker="botsort.yaml", persist=True, verbose=False)[0]
        boxes26 = y26.boxes.xyxy.cpu().numpy() if y26.boxes is not None else np.zeros((0, 4))
        ids26 = (
            y26.boxes.id.int().cpu().numpy().tolist()
            if (y26.boxes is not None and y26.boxes.id is not None)
            else list(range(1, len(boxes26) + 1))
        )
        for bi, tid in enumerate(ids26):
            x0, y0, x1, y1 = boxes26[bi]
            bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
            upright = float(np.clip((bh / bw - 0.9) / 1.4, 0.0, 1.0))
            crop_b = bgr[max(0, int(y0)):min(h, int(y1)), max(0, int(x0)):min(w, int(x1))]
            dark_r = float(compute_referee_attire_ratios(crop_b)[0]) if crop_b.size > 0 else 0.0
            fg_gate = 1.0 if (bw * bh) / float(w * h) > 0.015 else 0.0
            track_ref_votes.setdefault(tid, []).append(fg_gate * (0.60 * dark_r + 0.40 * upright))

        ref_tid = max(ids26, key=lambda tid: float(np.mean(track_ref_votes.get(tid, [0.0])))) if ids26 else None
        non_ref = sorted(
            [(bi, tid, (boxes26[bi][2] - boxes26[bi][0]) * (boxes26[bi][3] - boxes26[bi][1])) for bi, tid in enumerate(ids26) if tid != ref_tid],
            key=lambda x: x[2],
            reverse=True,
        )
        role_map = {}
        if ref_tid is not None:
            role_map[ref_tid] = "referee"
        if len(non_ref) >= 1:
            role_map[non_ref[0][1]] = "athlete_a"
        if len(non_ref) >= 2:
            role_map[non_ref[1][1]] = "athlete_b"

        ath_boxes, ath_roles = [], []
        for bi, tid in enumerate(ids26):
            if role_map.get(tid) in ("athlete_a", "athlete_b"):
                ath_boxes.append(boxes26[bi].tolist())
                ath_roles.append(role_map[tid])
        ath_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if ath_boxes:
            ak, asc = rtmpose_body.pose_model(bgr, bboxes=ath_boxes)
            for ri, rname in enumerate(ath_roles):
                if ri < len(ak):
                    ath_poses[rname] = (ak[ri], asc[ri])
        obs = extract_athlete_pose_observables(ath_poses, h)

        ref_signal, ref_conf, ref_arm = "NONE", 0.0, "none"
        ref_bi = next((bi for bi, tid in enumerate(ids26) if tid == ref_tid), None)
        if ref_bi is not None:
            rcrop, _, lbox = crop_referee_for_wholebody(bgr, boxes26[ref_bi])
            k_all, s_all = rtmw.pose_model(rcrop, bboxes=[lbox])
            if len(k_all) > 0:
                kp133, sc133 = k_all[0], s_all[0]
                ch, cw = rcrop.shape[:2]
                post = classify_ref_arm_posture([(float(x) / cw, float(y) / ch) for x, y in kp133[:17]], layout="coco17")
                ref_arm = post.signaling_arm
                mp_kind, hand21_px = None, None
                if post.posture == "vertical_raise" and ref_arm in ("left", "right"):
                    h_rgb = extract_zoomed_hand_rgb(rcrop, kp133, ref_arm)
                    if h_rgb is not None and h_rgb.size > 0:
                        mp_res = mp_hand.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(h_rgb)))
                        if mp_res.hand_landmarks:
                            lms = mp_res.hand_landmarks[0]
                            mp_kind, _ = classify_hand_ibjjf(lms)
                            hand21_px = np.array([[lm.x * 200.0, lm.y * 200.0] for lm in lms], dtype=np.float32)
                feats = extract_ibjjf_rulebook_features(kp133, sc133, active_hand21=hand21_px)
                out = gesture_head.update(feats, mp_kind=mp_kind if mp_kind != "none" else None)
                ref_signal, ref_conf = out["top_class"], out["confidence"]

        # 1. Stateless baseline (no state graph, short 0.9s debounce)
        pts_map = {"2_PTS": 2, "3_PTS": 3, "4_PTS": 4}
        if ref_signal in pts_map and ref_conf >= 0.36 and (t_sec - last_stateless_t) >= 0.9:
            stateless_pts += pts_map[ref_signal]
            stateless_events.append(f"{ref_signal}@{t_sec:.1f}s")
            last_stateless_t = t_sec
        elif ref_signal == "ADVANTAGE" and ref_conf >= 0.40 and (t_sec - last_stateless_t) >= 0.9:
            stateless_adv += 1
            stateless_events.append(f"ADV@{t_sec:.1f}s")
            last_stateless_t = t_sec

        # 2. Coupled State Graph
        prev_locked = set(fsm.scored_states_locked)
        prev_pos = fsm.position
        fired = fsm.step(t_sec, obs, ref_signal, ref_conf, ref_arm)
        if fired is None and ref_signal in pts_map and ref_conf >= 0.36:
            if prev_pos == "STANDING" and ref_signal in ("3_PTS", "4_PTS"):
                blocked_guards.append(f"blocked_illegal_{ref_signal}_while_STANDING@{t_sec:.1f}s")
            elif prev_pos in ("MOUNT", "BACK_CONTROL", "SIDE_CONTROL") and ref_signal in ("3_PTS", "4_PTS") and prev_locked:
                blocked_guards.append(f"blocked_double_score_{ref_signal}@{t_sec:.1f}s")
        if ref_signal == "ADVANTAGE" and ref_conf >= 0.40 and (t_sec - last_adv_t) >= 2.2:
            graph_adv += 1
            last_adv_t = t_sec

    return {
        "stateless_pts": stateless_pts,
        "stateless_adv": stateless_adv,
        "stateless_events": stateless_events,
        "graph_pts": sum(fsm.scores.values()),
        "graph_adv": graph_adv,
        "graph_transitions": [f"{t['event']}(+{t['pts']})@{t['t_sec']}s" for t in fsm.transitions],
        "blocked_guards": blocked_guards[:4],
    }


def main() -> int:
    clips = [
        json.loads(line)
        for line in GT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("video_id") == "NkB3me-Vdqw"
    ]

    yolo_seg = YOLO(str(MODEL_DIR / "yolo26s-seg.pt"))
    rtmw = Wholebody(mode="balanced", backend="onnxruntime", device="cpu")
    rtmpose_body = Body(mode="lightweight", backend="onnxruntime", device="cpu")
    mp_hand = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MP_DIR / "hand_landmarker.task")),
            num_hands=1,
            min_hand_detection_confidence=0.22,
            min_hand_presence_confidence=0.22,
        )
    )

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    rows = []
    sl_pt_errs, gr_pt_errs = [], []
    sl_adv_errs, gr_adv_errs = [], []

    for c in clips:
        gt_pts = int(c["pts_right"]) + int(c["pts_left"])
        gt_adv = int(c["adv_right"]) + int(c["adv_left"])
        res = run_clip(cap, fps, c["start_sec"], c["end_sec"], yolo_seg, rtmw, rtmpose_body, mp_hand)
        sl_e = abs(res["stateless_pts"] - gt_pts)
        gr_e = abs(res["graph_pts"] - gt_pts)
        sl_ae = abs(res["stateless_adv"] - gt_adv)
        gr_ae = abs(res["graph_adv"] - gt_adv)
        sl_pt_errs.append(sl_e)
        gr_pt_errs.append(gr_e)
        sl_adv_errs.append(sl_ae)
        gr_adv_errs.append(gr_ae)
        rows.append({
            "clip_id": c["clip_id"],
            "title": c["title"],
            "gt_pts": gt_pts,
            "gt_adv": gt_adv,
            **res,
            "stateless_pt_err": sl_e,
            "graph_pt_err": gr_e,
        })

    cap.release()
    summary = {
        "clips_evaluated": len(rows),
        "stateless_pts_mae": round(float(np.mean(sl_pt_errs)), 2),
        "state_graph_pts_mae": round(float(np.mean(gr_pt_errs)), 2),
        "stateless_adv_mae": round(float(np.mean(sl_adv_errs)), 2),
        "state_graph_adv_mae": round(float(np.mean(gr_adv_errs)), 2),
        "per_clip": rows,
    }
    out_p = Path("/Users/redacted/.gemini/antigravity-cli/brain/6484d308-7f5d-433b-a17f-3baecdcb2bfd/real_demo/state_graph_mae_bench.json")
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
