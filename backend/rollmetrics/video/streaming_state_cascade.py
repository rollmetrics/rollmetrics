"""Unified 5-Stage Streaming CV Referee + Coupled Match-State Cascade.

Designed for both local low-latency streaming and massively parallel Cloud Run GPU Jobs:
  Stage 1: YOLO26s-seg pixel instance segmentation (GPU / MPS / CPU).
  Stage 2: BoT-SORT persistent multi-person tracking + track-level referee role voting.
  Stage 3: Selective pose (RTMW-133 on referee + RTMPose-17 on both athletes).
  Stage 4: Zoomed referee hand landmarks (MediaPipe primary + RTMW-21 fallback).
  Stage 5: Causal 12-frame IBJJF Rulebook PDF v6.1 gesture head (0.2 ms) +
           2-layer Coupled Match State Machine (Lifecycle + Positional/Control State).
"""

from __future__ import annotations

import math
import queue
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rollmetrics.video.cv_referee_cascade import (
    CascadedMatchTally,
    CascadedRefEvent,
    classify_hand_ibjjf,
    compute_referee_attire_ratios,
    crop_referee_for_wholebody,
    extract_zoomed_hand_rgb,
)
from rollmetrics.video.ref_gesture_detector import classify_ref_arm_posture

IBJJF_GESTURE_CLASSES: tuple[str, ...] = (
    "NONE",
    "2_PTS",
    "3_PTS",
    "4_PTS",
    "ADVANTAGE",
    "PENALTY_FIST",
    "POINT_DEDUCTION",
    "PAROU",
    "DQ_X",
)


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-6
    cos_v = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(math.degrees(math.acos(cos_v)))


def _finger_ext_ratios(hand21: np.ndarray | None) -> dict[str, float]:
    """Extracts 5 per-finger extension ratios + fist compactness from 21 hand landmarks."""
    if hand21 is None or len(hand21) < 21:
        return {
            "thumb_ext": 0.0,
            "index_ext": 0.0,
            "middle_ext": 0.0,
            "ring_ext": 0.0,
            "pinky_ext": 0.0,
            "fist_compactness": 0.0,
            "hand_valid": 0.0,
        }
    wrist = hand21[0, :2]
    mid_mcp = hand21[9, :2]
    palm_scale = float(np.linalg.norm(mid_mcp - wrist)) + 1e-6

    def _ratio(mcp_i: int, pip_i: int, tip_i: int) -> float:
        d_tip = float(np.linalg.norm(hand21[tip_i, :2] - wrist))
        d_pip = float(np.linalg.norm(hand21[pip_i, :2] - wrist))
        d_mcp = float(np.linalg.norm(hand21[mcp_i, :2] - wrist))
        raw = (d_tip - d_pip) / (0.45 * palm_scale)
        span = (d_tip - d_mcp) / (0.85 * palm_scale)
        return float(np.clip(0.55 * raw + 0.45 * span, 0.0, 1.0))

    idx_e = _ratio(5, 6, 8)
    mid_e = _ratio(9, 10, 12)
    rng_e = _ratio(13, 14, 16)
    pnk_e = _ratio(17, 18, 20)
    th_tip_d = float(np.linalg.norm(hand21[4, :2] - hand21[5, :2])) / palm_scale
    th_e = float(np.clip((th_tip_d - 0.35) / 0.65, 0.0, 1.0))

    mean_tip_r = float(
        np.mean([np.linalg.norm(hand21[i, :2] - wrist) / palm_scale for i in (8, 12, 16, 20)])
    )
    fist_comp = float(np.clip((1.55 - mean_tip_r) / 0.70, 0.0, 1.0))
    return {
        "thumb_ext": round(th_e, 3),
        "index_ext": round(idx_e, 3),
        "middle_ext": round(mid_e, 3),
        "ring_ext": round(rng_e, 3),
        "pinky_ext": round(pnk_e, 3),
        "fist_compactness": round(fist_comp, 3),
        "hand_valid": 1.0,
    }


def extract_ibjjf_rulebook_features(
    kp133: np.ndarray,
    sc133: np.ndarray,
    active_hand21: np.ndarray | None = None,
) -> dict[str, float]:
    """Scale-invariant IBJJF Rulebook v6.1 (Art. 1.4, pp. 8-14) referee gesture features."""
    sh_l, sh_r = kp133[5, :2], kp133[6, :2]
    el_l, el_r = kp133[7, :2], kp133[8, :2]
    wr_l, wr_r = kp133[9, :2], kp133[10, :2]
    hip_l, hip_r = kp133[11, :2], kp133[12, :2]
    nose = kp133[0, :2]

    sh_w = float(np.linalg.norm(sh_r - sh_l)) + 1e-6
    torso_h = float(np.linalg.norm(0.5 * (hip_l + hip_r) - 0.5 * (sh_l + sh_r))) + 1e-6

    r_elbow = _angle_deg(sh_r, el_r, wr_r)
    l_elbow = _angle_deg(sh_l, el_l, wr_l)
    r_wr_above = float((sh_r[1] - wr_r[1]) / torso_h)
    l_wr_above = float((sh_l[1] - wr_l[1]) / torso_h)
    r_horiz = float(abs(wr_r[0] - sh_r[0]) / sh_w)
    l_horiz = float(abs(wr_l[0] - sh_l[0]) / sh_w)

    wr_dist_sh = float(np.linalg.norm(wr_r - wr_l) / sh_w)
    both_above_head = float((wr_r[1] < nose[1]) and (wr_l[1] < nose[1]))
    dq_cross = float(both_above_head * np.clip(1.2 - wr_dist_sh, 0.0, 1.0))

    parou_score = float(
        np.clip((min(r_horiz, l_horiz) - 0.85) / 0.65, 0.0, 1.0)
        * np.clip(1.0 - max(abs(r_wr_above), abs(l_wr_above)) / 0.45, 0.0, 1.0)
    )

    right_active = (r_wr_above + 0.35 * r_horiz) >= (l_wr_above + 0.35 * l_horiz)
    sig_elbow = r_elbow if right_active else l_elbow
    sig_wr_above = r_wr_above if right_active else l_wr_above
    sig_horiz = r_horiz if right_active else l_horiz
    other_horiz = l_horiz if right_active else r_horiz

    if active_hand21 is None:
        h_slice = kp133[112:133, :2] if right_active else kp133[91:112, :2]
        h_sc = sc133[112:133] if right_active else sc133[91:112]
        if float(np.mean(h_sc)) > 0.25:
            active_hand21 = h_slice

    return {
        "sig_arm_is_right": 1.0 if right_active else 0.0,
        "sig_elbow_deg": round(sig_elbow, 1),
        "sig_wr_above_sh": round(sig_wr_above, 3),
        "sig_horiz_ext": round(sig_horiz, 3),
        "other_horiz_ext": round(other_horiz, 3),
        "parou_geom": round(parou_score, 3),
        "dq_cross_geom": round(dq_cross, 3),
        **_finger_ext_ratios(active_hand21),
    }


@dataclass
class CausalIBJJFGestureHead:
    """Causal 12-frame IBJJF Rulebook PDF v6.1 gesture classifier (0.2 ms, zero lookahead)."""

    ema_alpha: float = 0.38
    ema_probs: np.ndarray = field(
        default_factory=lambda: np.array([1.0] + [0.0] * (len(IBJJF_GESTURE_CLASSES) - 1), dtype=np.float32)
    )

    def _frame_logits(self, f: dict[str, float], mp_kind: str | None = None) -> np.ndarray:
        logits = np.full(len(IBJJF_GESTURE_CLASSES), -2.5, dtype=np.float32)
        wr_up = f["sig_wr_above_sh"]
        horiz = f["sig_horiz_ext"]
        elbow = f["sig_elbow_deg"]
        idx_e, mid_e, rng_e, pnk_e = f["index_ext"], f["middle_ext"], f["ring_ext"], f["pinky_ext"]
        fist = f["fist_compactness"]

        if wr_up < 0.05 and horiz < 0.85 and f["parou_geom"] < 0.4:
            logits[0] = 3.2
        else:
            logits[0] = -0.8

        logits[7] = -2.0 + 6.5 * f["parou_geom"]
        logits[8] = -2.0 + 6.5 * f["dq_cross_geom"]

        adv_geom = (
            float(np.clip((horiz - 0.85) / 0.55, 0.0, 1.0))
            * float(np.clip((elbow - 125.0) / 45.0, 0.0, 1.0))
            * float(np.clip(1.0 - abs(wr_up) / 0.45, 0.0, 1.0))
            * float(1.0 - f["parou_geom"])
        )
        logits[4] = -1.5 + 5.8 * adv_geom

        if wr_up > 0.10:
            raise_gate = float(np.clip((wr_up - 0.08) / 0.42, 0.25, 1.0))
            if f["hand_valid"] > 0.5:
                s2 = (idx_e + mid_e + (1.0 - rng_e) + (1.0 - pnk_e)) / 4.0
                s3 = (idx_e + mid_e + rng_e + (1.0 - pnk_e)) / 4.0
                s4 = (idx_e + mid_e + rng_e + pnk_e) / 4.0
                logits[1] = -2.2 + 6.6 * raise_gate * s2
                logits[2] = -2.2 + 6.6 * raise_gate * s3
                logits[3] = -2.2 + 6.6 * raise_gate * s4
                logits[5] = -2.0 + 5.8 * raise_gate * fist
                logits[6] = -2.4 + 4.2 * raise_gate * (s4 * float(abs(wr_up) < 0.30))

            boost = {
                "two_fingers_vertical": 1,
                "three_fingers_vertical": 2,
                "four_fingers_vertical": 3,
                "penalty_fist": 5,
                "point_deduction": 6,
            }
            if mp_kind in boost:
                logits[boost[mp_kind]] += 2.6

        return logits

    def update(self, feats: dict[str, float], mp_kind: str | None = None) -> dict[str, Any]:
        logits = self._frame_logits(feats, mp_kind=mp_kind)
        ex = np.exp(logits - float(np.max(logits)))
        probs = ex / float(np.sum(ex))
        self.ema_probs = (1.0 - self.ema_alpha) * self.ema_probs + self.ema_alpha * probs
        top_i = int(np.argmax(self.ema_probs))
        return {
            "top_class": IBJJF_GESTURE_CLASSES[top_i],
            "confidence": round(float(self.ema_probs[top_i]), 3),
        }


@dataclass
class PoseObservables:
    both_upright: bool = False
    top_athlete: str = "none"
    facing_same_dir: bool = False


def extract_athlete_pose_observables(
    ath_poses: dict[str, tuple[np.ndarray, np.ndarray]],
    frame_h: int,
) -> PoseObservables:
    if "athlete_a" not in ath_poses or "athlete_b" not in ath_poses:
        return PoseObservables()

    def _stats(kp: np.ndarray, sc: np.ndarray) -> tuple[float, float, float, np.ndarray]:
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
    vert_sep = (sh_b - sh_a) / max(1.0, float(frame_h))
    if both_upright:
        top = "none"
    elif vert_sep > 0.03:
        top = "athlete_a"
    elif vert_sep < -0.03:
        top = "athlete_b"
    else:
        top = "athlete_a" if hip_a < hip_b else "athlete_b"

    dot = float(np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b) + 1e-6))
    return PoseObservables(both_upright=both_upright, top_athlete=top, facing_same_dir=dot > 0.35)


@dataclass
class CoupledMatchStateMachine:
    """2-Layer IBJJF v6.1 Match State Machine coupling pose geometry and referee signals."""

    lifecycle: str = "ACTIVE"
    position: str = "STANDING"
    top_athlete: str = "none"
    pts_right: int = 0
    pts_left: int = 0
    adv_right: int = 0
    adv_left: int = 0
    pen_right: int = 0
    pen_left: int = 0
    dq: bool = False
    parou_count: int = 0
    deduction_count: int = 0
    scored_states_locked: set[tuple[str, str]] = field(default_factory=set)
    transitions: list[dict[str, Any]] = field(default_factory=list)
    events: list[CascadedRefEvent] = field(default_factory=list)
    _last_score_t: float = -10.0
    _last_adv_t: float = -10.0
    _last_pen_t: float = -10.0
    _last_parou_t: float = -10.0
    _cooldown_sec: float = 3.5
    _top_history: deque[str] = field(default_factory=lambda: deque(maxlen=8))
    _pt_streak_sig: str = "NONE"
    _pt_streak_cnt: int = 0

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
        if ref_signal == "PAROU" and ref_conf >= 0.55 and (t_sec - self._last_parou_t) >= 3.0:
            self.parou_count += 1
            self._last_parou_t = t_sec
            return None
        if ref_signal == "DQ_X" and ref_conf >= 0.65:
            self.dq = True
            self.lifecycle = "ENDED"
            return None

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

        arm = "left" if ref_arm == "left" else "right"

        if ref_signal == "ADVANTAGE" and ref_conf >= 0.48 and (t_sec - self._last_adv_t) >= self._cooldown_sec:
            if arm == "left":
                self.adv_left += 1
            else:
                self.adv_right += 1
            self._last_adv_t = t_sec
            self.events.append(
                CascadedRefEvent(
                    t_start=round(t_sec, 2),
                    t_end=round(t_sec, 2),
                    duration_sec=0.0,
                    kind="arm_horizontal_advantage",
                    arm=arm,
                    confidence=ref_conf,
                )
            )
            return None

        if ref_signal == "PENALTY_FIST" and ref_conf >= 0.55 and (t_sec - self._last_pen_t) >= 4.0:
            if arm == "left":
                self.pen_left += 1
            else:
                self.pen_right += 1
            self._last_pen_t = t_sec
            return None

        if ref_signal not in ("2_PTS", "3_PTS", "4_PTS", "POINT_DEDUCTION"):
            self._pt_streak_sig = "NONE"
            self._pt_streak_cnt = 0
            return None
        if ref_conf < 0.48:
            self._pt_streak_sig = "NONE"
            self._pt_streak_cnt = 0
            return None
        if ref_signal == self._pt_streak_sig:
            self._pt_streak_cnt += 1
        else:
            self._pt_streak_sig = ref_signal
            self._pt_streak_cnt = 1
        # Require 2 consecutive causal frames (~0.33s at 6 fps) to suppress 1-frame spikes
        if ref_signal in ("2_PTS", "3_PTS", "4_PTS") and self._pt_streak_cnt < 2:
            return None
        if (t_sec - self._last_score_t) < self._cooldown_sec:
            return None

        # Legal-transition prior: block impossible +3 / +4 while standing
        if self.position == "STANDING" and ref_signal in ("3_PTS", "4_PTS"):
            return None

        if ref_signal == "POINT_DEDUCTION":
            if self.transitions and ref_conf >= 0.58:
                last = self.transitions[-1]
                if last["arm"] == "left":
                    self.pts_left = max(0, self.pts_left - last["pts"])
                else:
                    self.pts_right = max(0, self.pts_right - last["pts"])
                self.deduction_count += 1
                self._last_score_t = t_sec
            return None

        pts_map = {"2_PTS": 2, "3_PTS": 3, "4_PTS": 4}
        kind_map = {
            "2_PTS": "two_fingers_vertical",
            "3_PTS": "three_fingers_vertical",
            "4_PTS": "four_fingers_vertical",
        }
        pts = pts_map[ref_signal]
        if ref_signal == "2_PTS":
            next_pos = "KNEE_ON_BELLY" if self.position == "SIDE_CONTROL" else "GUARD"
            ev_name = "TAKEDOWN" if self.position == "STANDING" else ("KNEE_ON_BELLY" if next_pos == "KNEE_ON_BELLY" else "SWEEP")
        elif ref_signal == "3_PTS":
            next_pos, ev_name = "SIDE_CONTROL", "GUARD_PASS"
        else:
            next_pos = "BACK_CONTROL" if obs.facing_same_dir else "MOUNT"
            ev_name = next_pos

        lock_key = (next_pos, arm)
        if next_pos in ("MOUNT", "BACK_CONTROL", "SIDE_CONTROL") and lock_key in self.scored_states_locked:
            return None

        prev_pos = self.position
        self.position = next_pos
        if arm == "left":
            self.pts_left += pts
        else:
            self.pts_right += pts
        if next_pos in ("MOUNT", "BACK_CONTROL", "SIDE_CONTROL"):
            self.scored_states_locked.add(lock_key)
        self._last_score_t = t_sec

        tr = {
            "t_sec": round(t_sec, 2),
            "from_state": prev_pos,
            "to_state": next_pos,
            "event": ev_name,
            "pts": pts,
            "arm": arm,
            "confidence": ref_conf,
        }
        self.transitions.append(tr)
        self.events.append(
            CascadedRefEvent(
                t_start=round(t_sec, 2),
                t_end=round(t_sec, 2),
                duration_sec=0.0,
                kind=kind_map[ref_signal],
                arm=arm,
                confidence=ref_conf,
            )
        )
        return tr


def _iter_prefetched_strided_frames(
    video_path: Path,
    start_sec: float,
    end_sec: float | None,
    target_fps: float,
    max_prefetch: int = 16,
) -> Any:
    """Decodes strided frames on a background thread to overlap CPU H.264 decode with L4 GPU."""
    q: queue.Queue[tuple[float, np.ndarray] | BaseException | None] = queue.Queue(maxsize=max_prefetch)
    stop_ev = threading.Event()

    def _producer() -> None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            q.put(None)
            return
        try:
            native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            stride = max(1, round(native_fps / max(1.0, target_fps)))
            sf = max(0, round(start_sec * native_fps))
            ef = total_frames if end_sec is None else min(total_frames, round(end_sec * native_fps))
            if sf > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, sf)
            fi = sf
            while fi < ef and not stop_ev.is_set():
                if not cap.grab():
                    break
                if (fi - sf) % stride != 0:
                    fi += 1
                    continue
                ok, bgr = cap.retrieve()
                if not ok:
                    break
                q.put((fi / native_fps, bgr))
                fi += 1
        except BaseException as exc:  # noqa: BLE001
            q.put(exc)
        finally:
            cap.release()
            q.put(None)

    worker = threading.Thread(target=_producer, daemon=True)
    worker.start()
    try:
        while True:
            item = q.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop_ev.set()
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        worker.join(timeout=2.0)


def run_streaming_state_cascade_on_clip(
    video_path: Path,
    *,
    yolo_seg: Any,
    rtmw_wholebody: Any,
    rtmpose_body: Any,
    mp_hand: Any,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    target_fps: float = 6.0,
    yolo_imgsz: int = 960,
    device: str = "cpu",
) -> CascadedMatchTally:
    """Runs the unified 5-stage streaming + coupled state-graph cascade on a video clip."""
    # Reset BoT-SORT tracker cleanly per bout so IDs never leak across shards/bouts
    if hasattr(yolo_seg, "predictor") and yolo_seg.predictor is not None and getattr(yolo_seg.predictor, "trackers", None):
        for trk in yolo_seg.predictor.trackers:
            if hasattr(trk, "reset"):
                trk.reset()

    track_ref_votes: dict[int, list[float]] = {}
    gesture_head = CausalIBJJFGestureHead()
    fsm = CoupledMatchStateMachine()
    frames_processed = 0
    ref_visible = 0
    rtmw_calls = 0
    cached_obs = PoseObservables()
    ref_arm_active_until = -99.0
    use_half = str(device).startswith("cuda")

    for t_sec, bgr in _iter_prefetched_strided_frames(video_path, start_sec, end_sec, target_fps):
        frames_processed += 1
        h, w = bgr.shape[:2]

        y26 = yolo_seg.track(
            bgr,
            classes=[0],
            conf=0.25,
            imgsz=yolo_imgsz,
            device=device,
            half=use_half,
            tracker="botsort.yaml",
            persist=True,
            verbose=False,
        )[0]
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
            fg_gate = 1.0 if (bw * bh) / float(w * h) > 0.012 else 0.0
            track_ref_votes.setdefault(tid, []).append(fg_gate * (0.60 * dark_r + 0.40 * upright))

        ref_tid = max(ids26, key=lambda tid: float(np.mean(track_ref_votes.get(tid, [0.0])))) if ids26 else None
        ref_score = float(np.mean(track_ref_votes.get(ref_tid, [0.0]))) if ref_tid is not None else 0.0
        if ref_score < 0.25:
            ref_tid = None

        non_ref = sorted(
            [(bi, tid, (boxes26[bi][2] - boxes26[bi][0]) * (boxes26[bi][3] - boxes26[bi][1])) for bi, tid in enumerate(ids26) if tid != ref_tid],
            key=lambda x: x[2],
            reverse=True,
        )
        role_map: dict[int, str] = {}
        if ref_tid is not None:
            role_map[ref_tid] = "referee"
            ref_visible += 1
        if len(non_ref) >= 1:
            role_map[non_ref[0][1]] = "athlete_a"
        if len(non_ref) >= 2:
            role_map[non_ref[1][1]] = "athlete_b"

        if frames_processed == 1 or (frames_processed % 3 == 0):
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
            cached_obs = extract_athlete_pose_observables(ath_poses, h)
        obs = cached_obs

        ref_signal, ref_conf, ref_arm = "NONE", 0.0, "none"
        ref_bi = next((bi for bi, tid in enumerate(ids26) if tid == ref_tid), None)
        run_rtmw_now = ref_bi is not None and (
            t_sec <= ref_arm_active_until or frames_processed == 1 or (frames_processed % 3 == 0)
        )
        if run_rtmw_now and ref_bi is not None:
            rcrop, _, lbox = crop_referee_for_wholebody(bgr, boxes26[ref_bi])
            k_all, s_all = rtmw_wholebody.pose_model(rcrop, bboxes=[lbox])
            rtmw_calls += 1
            if len(k_all) > 0:
                kp133, sc133 = k_all[0], s_all[0]
                ch, cw = rcrop.shape[:2]
                post = classify_ref_arm_posture([(float(x) / cw, float(y) / ch) for x, y in kp133[:17]], layout="coco17")
                ref_arm = post.signaling_arm
                mp_kind, hand21_px = None, None
                if post.posture == "vertical_raise" and ref_arm in ("left", "right"):
                    h_rgb = extract_zoomed_hand_rgb(rcrop, kp133, ref_arm)
                    if h_rgb is not None and h_rgb.size > 0 and mp_hand is not None:
                        import mediapipe as mp

                        mp_res = mp_hand.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(h_rgb)))
                        if mp_res.hand_landmarks:
                            lms = mp_res.hand_landmarks[0]
                            mp_kind, _ = classify_hand_ibjjf(lms)
                            hand21_px = np.array([[lm.x * 200.0, lm.y * 200.0] for lm in lms], dtype=np.float32)
                feats = extract_ibjjf_rulebook_features(kp133, sc133, active_hand21=hand21_px)
                out = gesture_head.update(feats, mp_kind=mp_kind if mp_kind != "none" else None)
                ref_signal, ref_conf = out["top_class"], out["confidence"]
                if (
                    post.posture != "neutral"
                    or feats["sig_wr_above_sh"] > 0.0
                    or feats["sig_horiz_ext"] > 0.70
                    or ref_signal != "NONE"
                ):
                    ref_arm_active_until = t_sec + 2.5

        fsm.step(t_sec, obs, ref_signal, ref_conf, ref_arm)

    return CascadedMatchTally(
        pts_right=fsm.pts_right,
        pts_left=fsm.pts_left,
        adv_right=fsm.adv_right,
        adv_left=fsm.adv_left,
        pen_right=fsm.pen_right,
        pen_left=fsm.pen_left,
        dq=fsm.dq,
        parou_count=fsm.parou_count,
        deduction_count=fsm.deduction_count,
        ref_visible_pct=round(100.0 * ref_visible / max(1, frames_processed), 1),
        frames_processed=frames_processed,
        rtmw_calls=rtmw_calls,
        events=fsm.events,
        state_transitions=fsm.transitions,
    )
