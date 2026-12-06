#!/usr/bin/env python3
"""Coupled Match-State Transition Tracker prototype on real match video (NkB3me-Vdqw.mp4).

Combines:
  - Stage 1-2: YOLO26s-seg + BoT-SORT persistent IDs (athlete_a, athlete_b, referee)
  - Stage 3:   Selective RTMW-133 (referee) + RTMPose-17 (both athletes)
  - Stage 5:   Causal IBJJF PDF v6.1 gesture head (0.2 ms)
  - Stage 6:   2-Layer Coupled Match State Machine (Lifecycle + Positional/Control State)
"""

from __future__ import annotations

import json
import sys
from collections import deque
from dataclasses import dataclass, field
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
VIDEO_PATH = REPO_ROOT / "data" / "runtime" / "ibjjf_official_playlist" / "NkB3me-Vdqw.mp4"


@dataclass
class PoseObservables:
    both_upright: bool = False
    top_athlete: str = "none"  # "athlete_a" | "athlete_b" | "none"
    facing_same_dir: bool = False
    vertical_sep_norm: float = 0.0


def extract_athlete_pose_observables(
    ath_poses: dict[str, tuple[np.ndarray, np.ndarray]],
    frame_h: int,
) -> PoseObservables:
    """Computes lightweight positional geometry from two 17-pt athlete skeletons."""
    if "athlete_a" not in ath_poses or "athlete_b" not in ath_poses:
        return PoseObservables()

    def _stats(kp: np.ndarray, sc: np.ndarray) -> tuple[float, float, float, np.ndarray]:
        # Mean shoulder y, mean hip y, vertical torso ratio, shoulder vector
        sh_pts = [kp[i] for i in (5, 6) if sc[i] > 0.2]
        hip_pts = [kp[i] for i in (11, 12) if sc[i] > 0.2]
        ank_pts = [kp[i] for i in (15, 16) if sc[i] > 0.2]
        sh_y = float(np.mean([p[1] for p in sh_pts])) if sh_pts else float(np.mean(kp[:7, 1]))
        hip_y = float(np.mean([p[1] for p in hip_pts])) if hip_pts else sh_y + 40.0
        ank_y = float(np.mean([p[1] for p in ank_pts])) if ank_pts else hip_y + 40.0
        upright_h = (ank_y - sh_y) / max(1.0, float(frame_h))
        sh_vec = (kp[6] - kp[5]) if (sc[5] > 0.2 and sc[6] > 0.2) else np.array([1.0, 0.0])
        return sh_y, hip_y, upright_h, sh_vec

    sh_a, hip_a, up_a, vec_a = _stats(*ath_poses["athlete_a"])
    sh_b, hip_b, up_b, vec_b = _stats(*ath_poses["athlete_b"])

    both_upright = (up_a > 0.34) and (up_b > 0.34)
    # Smaller y = higher in image = top athlete
    vert_sep = (sh_b - sh_a) / max(1.0, float(frame_h))
    if both_upright:
        top = "none"
    elif vert_sep > 0.03:
        top = "athlete_a"
    elif vert_sep < -0.03:
        top = "athlete_b"
    else:
        top = "athlete_a" if hip_a < hip_b else "athlete_b"

    # Dot product of normalized shoulder vectors (positive = facing same direction -> back control)
    dot = float(np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b) + 1e-6))
    return PoseObservables(
        both_upright=both_upright,
        top_athlete=top,
        facing_same_dir=dot > 0.35,
        vertical_sep_norm=round(vert_sep, 3),
    )


@dataclass
class CoupledMatchStateMachine:
    """2-Layer IBJJF Match State Machine coupling athlete pose geometry + referee signals."""

    lifecycle: str = "ACTIVE"
    position: str = "GUARD"
    top_athlete: str = "none"
    scores: dict[str, int] = field(default_factory=lambda: {"athlete_a": 0, "athlete_b": 0})
    scored_states_locked: set[tuple[str, str]] = field(default_factory=set)
    transitions: list[dict[str, Any]] = field(default_factory=list)
    _last_fire_t: float = -10.0
    _cooldown_sec: float = 2.2
    _top_history: deque[str] = field(default_factory=lambda: deque(maxlen=8))

    def _smooth_top(self, obs_top: str) -> str:
        if obs_top != "none":
            self._top_history.append(obs_top)
        if not self._top_history:
            return self.top_athlete
        return max(set(self._top_history), key=self._top_history.count)

    def step(
        self,
        t_sec: float,
        obs: PoseObservables,
        ref_signal: str,
        ref_conf: float,
        ref_arm: str,
    ) -> dict[str, Any] | None:
        # 1. Lifecycle updates
        if ref_signal == "PAROU" and ref_conf > 0.55:
            self.lifecycle = "PAUSED"
            return None
        if ref_signal == "DQ_X" and ref_conf > 0.60:
            self.lifecycle = "ENDED"
            return None
        if self.lifecycle != "ACTIVE":
            return None

        # 2. Continuous positional observation update
        prev_top = self.top_athlete
        if obs.both_upright:
            if self.position != "STANDING":
                self.position = "STANDING"
                self.top_athlete = "none"
                self.scored_states_locked.clear()
        else:
            cur_top = self._smooth_top(obs.top_athlete)
            if cur_top != "none":
                self.top_athlete = cur_top
            if self.position == "STANDING" and self.top_athlete != "none":
                self.position = "GUARD"

        # 3. Referee scoring transition gate
        if ref_signal not in ("2_PTS", "3_PTS", "4_PTS", "POINT_DEDUCTION"):
            return None
        if ref_conf < 0.36 or (t_sec - self._last_fire_t) < self._cooldown_sec:
            return None

        # Cross-check beneficiary: top_athlete from pose geometry (prevents wrong-corner swaps)
        beneficiary = self.top_athlete if self.top_athlete != "none" else "athlete_b"

        # Legal-transition prior: block impossible +3 / +4 while both athletes are standing
        if self.position == "STANDING" and ref_signal in ("3_PTS", "4_PTS"):
            return None

        prev_state = f"{self.position}(top={prev_top})"
        event_name = ""
        pts = 0
        next_pos = self.position

        if ref_signal == "2_PTS":
            pts = 2
            if self.position == "STANDING":
                event_name = "TAKEDOWN"
                next_pos = "GUARD"
            elif self.position == "SIDE_CONTROL":
                event_name = "KNEE_ON_BELLY"
                next_pos = "KNEE_ON_BELLY"
            else:
                event_name = "SWEEP"
                next_pos = "GUARD"
        elif ref_signal == "3_PTS":
            pts = 3
            event_name = "GUARD_PASS"
            next_pos = "SIDE_CONTROL"
        elif ref_signal == "4_PTS":
            pts = 4
            if obs.facing_same_dir:
                event_name = "BACK_CONTROL"
                next_pos = "BACK_CONTROL"
            else:
                event_name = "MOUNT"
                next_pos = "MOUNT"
        elif ref_signal == "POINT_DEDUCTION" and self.transitions:
            last = self.transitions[-1]
            self.scores[last["beneficiary"]] = max(0, self.scores[last["beneficiary"]] - last["pts"])
            self.position = last["from_state"].split("(")[0]
            self._last_fire_t = t_sec
            return {"t_sec": round(t_sec, 2), "event": "POINT_DEDUCTION", "reverted": last["event"]}

        # IBJJF Art. 4 no-double-score guard for identical dominant position
        lock_key = (next_pos, beneficiary)
        if next_pos in ("MOUNT", "BACK_CONTROL", "SIDE_CONTROL") and lock_key in self.scored_states_locked:
            return None

        self.position = next_pos
        self.scores[beneficiary] += pts
        if next_pos in ("MOUNT", "BACK_CONTROL", "SIDE_CONTROL"):
            self.scored_states_locked.add(lock_key)
        self._last_fire_t = t_sec

        tr = {
            "t_sec": round(t_sec, 2),
            "from_state": prev_state,
            "ref_signal": ref_signal,
            "ref_conf": round(ref_conf, 3),
            "ref_arm": ref_arm,
            "event": event_name,
            "pts": pts,
            "beneficiary": beneficiary,
            "to_state": f"{self.position}(top={beneficiary})",
            "score_after": dict(self.scores),
        }
        self.transitions.append(tr)
        return tr


def main() -> int:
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
    stride = max(1, round(fps / 8.0))
    sf, ef = round(17.0 * fps), round(29.0 * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, sf)

    track_ref_votes: dict[int, list[float]] = {}
    gesture_head = CausalIBJJFGestureHead()
    fsm = CoupledMatchStateMachine()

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

        # Athlete skeletons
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

        # Referee gesture head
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

        fired = fsm.step(t_sec, obs, ref_signal, ref_conf, ref_arm)
        if fired:
            print(f"[TRANSITION @ t={t_sec:.2f}s] {json.dumps(fired)}")

    cap.release()
    summary = {
        "clip": "NkB3me-Vdqw.mp4 [17.0s .. 29.0s] (GT: Sweep +2 -> Mount +4 = 6 pts)",
        "final_position": f"{fsm.position}(top={fsm.top_athlete})",
        "final_scores": fsm.scores,
        "transitions": fsm.transitions,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
