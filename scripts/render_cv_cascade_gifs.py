#!/usr/bin/env python3
"""Renders multi-panel animated GIFs illustrating all 6 stages of the CV Referee Cascade."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image
from rtmlib import Wholebody
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.video.cv_referee_cascade import (
    CascadedRefEvent,
    classify_hand_ibjjf,
    compute_referee_attire_ratios,
    crop_referee_for_wholebody,
    extract_zoomed_hand_rgb,
    filter_and_tally_ibjjf_events,
    is_graphic_slide_frame,
    is_referee_arm_active,
    isolate_center_referee_coco17,
    normalize_hand_21_px,
)
from rollmetrics.video.ref_gesture_detector import classify_ref_arm_posture, count_extended_fingers

MODEL_DIR = REPO_ROOT / "data" / "runtime" / "models"
MP_DIR = MODEL_DIR / "mediapipe"

HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]
BODY_EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (12, 14)]


def _put(img: np.ndarray, txt: str, xy: tuple[int, int], scale: float = 0.46, col: tuple[int, int, int] = (240, 244, 248), thick: int = 1) -> None:
    cv2.putText(img, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def render_cascade_gif(
    video_path: Path,
    out_gif: Path,
    *,
    title: str,
    start_sec: float,
    end_sec: float,
    yolo: YOLO,
    rtmw: Wholebody,
    mp_hand: Any,
    gif_fps: float = 10.0,
    mask_hud_box: tuple[float, float, float, float] | None = None,
) -> None:
    """Renders a 960x540 animated GIF showing all 6 CV cascade stages live frame-by-frame."""
    cap = cv2.VideoCapture(str(video_path))
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    stride = max(1, round(native_fps / gif_fps))
    start_f = max(0, round(start_sec * native_fps))
    end_f = round(end_sec * native_fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    raw_frames: list[tuple[float, np.ndarray]] = []
    fi = start_f
    while fi < end_f:
        if not cap.grab():
            break
        if (fi - start_f) % stride == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            if mask_hud_box is not None:
                fh, fw = f.shape[:2]
                mx1, my1, mx2, my2 = mask_hud_box
                f[int(my1 * fh) : int(my2 * fh), int(mx1 * fw) : int(mx2 * fw)] = 0
            raw_frames.append((fi / native_fps, f))
        fi += 1
    cap.release()

    yolo_res: list[Any] = []
    imgs = [f for _, f in raw_frames]
    for b0 in range(0, len(imgs), 16):
        yolo_res.extend(yolo.predict(imgs[b0 : b0 + 16], device="mps", imgsz=640, conf=0.30, verbose=False))

    prev_center: tuple[float, float] | None = None
    active_posture: str | None = None
    active_arm: str = "none"
    burst_start = 0.0
    burst_end = 0.0
    burst_votes: Counter[str] = Counter()
    completed_events: list[CascadedRefEvent] = []
    gif_frames_rgb: list[Image.Image] = []

    def _flush() -> None:
        nonlocal active_posture, active_arm, burst_start, burst_end, burst_votes
        if active_posture is None:
            return
        dur = burst_end - burst_start
        if dur >= 0.30:
            if active_posture.startswith("vertical_"):
                kind = burst_votes.most_common(1)[0][0] if burst_votes else "vertical_arm_uncounted"
            elif active_posture == "horizontal_both":
                kind = "parou_stop"
            elif active_posture.startswith("horizontal_"):
                kind = "arm_horizontal_advantage"
            elif active_posture == "crossed_overhead_x":
                kind = "match_end_x_arms"
            else:
                kind = active_posture
            completed_events.append(
                CascadedRefEvent(
                    t_start=round(burst_start, 2),
                    t_end=round(burst_end, 2),
                    duration_sec=round(dur, 2),
                    kind=kind,
                    arm=active_arm,
                    votes=dict(burst_votes),
                )
            )
        active_posture = None
        burst_votes = Counter()

    for (ts, f_bgr), yres in zip(raw_frames, yolo_res, strict=False):
        canvas = np.full((540, 960, 3), (19, 14, 11), dtype=np.uint8)  # BGR #0B0E13
        h, w = f_bgr.shape[:2]

        stage_active = [True, False, False, False, False, False]
        vis_mat = f_bgr.copy()
        ref_crop_vis = np.full((228, 228, 3), (28, 22, 18), dtype=np.uint8)
        hand_crop_vis = np.full((228, 228, 3), (28, 22, 18), dtype=np.uint8)
        posture_txt = "IDLE / NO REF"
        arm_txt = "none"
        attire_txt = "n/a"
        hand_txt = "sleeping (prefilter)"
        ext_fingers_txt = "-"

        thumb = cv2.resize(f_bgr, (160, 90))
        is_slide = is_graphic_slide_frame(thumb)

        picked = None
        if not is_slide and yres.boxes is not None and yres.keypoints is not None and len(yres.boxes) > 0:
            bxy = yres.boxes.xyxy.cpu().numpy()
            kxy = yres.keypoints.xy.cpu().numpy()
            kcf = yres.keypoints.conf.cpu().numpy()
            bcf = yres.boxes.conf.cpu().numpy() if yres.boxes.conf is not None else None

            picked = isolate_center_referee_coco17(
                bxy, kxy, kcf, w, h, prev_center=prev_center, frame_bgr=f_bgr, boxes_conf=bcf
            )
            ref_idx = picked[0] if picked is not None else -1

            # Draw non-selected people (athletes / corner judges) in muted slate
            for i, b in enumerate(bxy):
                if i == ref_idx:
                    continue
                x1, y1, x2, y2 = [int(v) for v in b]
                cv2.rectangle(vis_mat, (x1, y1), (x2, y2), (115, 100, 90), 2)
                cv2.putText(vis_mat, "ATHLETE / REJECTED", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 150, 140), 2)

        if picked is not None:
            stage_active[1] = True
            stage_active[2] = True
            _, rbox, kp17 = picked
            rx1, ry1, rx2, ry2 = [int(v) for v in rbox]
            rcx, rcy = 0.5 * (rbox[0] + rbox[2]), 0.5 * (rbox[1] + rbox[3])
            prev_center = (rcx, rcy) if prev_center is None else (0.7 * prev_center[0] + 0.3 * rcx, 0.7 * prev_center[1] + 0.3 * rcy)

            # Keypoint torso swatch stats
            tx1 = max(0, int(min(kp17[5][0], kp17[6][0], kp17[11][0], kp17[12][0])))
            tx2 = min(w, int(max(kp17[5][0], kp17[6][0], kp17[11][0], kp17[12][0])))
            ty1 = max(0, int(min(kp17[5][1], kp17[6][1]) + 8))
            ty2 = min(h, int(max(kp17[11][1], kp17[12][1])))
            dr, wr, br = compute_referee_attire_ratios(f_bgr[ty1:ty2, tx1:tx2])
            attire_txt = f"dark={dr:.2f} w={wr:.2f} b={br:.2f}"

            cv2.rectangle(vis_mat, (rx1, ry1), (rx2, ry2), (129, 185, 16), 4)
            cv2.rectangle(vis_mat, (tx1, ty1), (tx2, ty2), (0, 215, 255), 2)
            cv2.putText(vis_mat, "CENTER REF LOCKED", (rx1, max(24, ry1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (129, 235, 60), 2)

            rcrop, _, lb = crop_referee_for_wholebody(f_bgr, rbox)
            arm_active = (active_posture is not None) or is_referee_arm_active(kp17)

            if arm_active:
                stage_active[3] = True
                stage_active[4] = True
                k_all, s_all = rtmw.pose_model(rcrop, bboxes=[lb])
                if len(k_all) > 0:
                    kp133, sc133 = k_all[0], s_all[0]
                    rc_draw = rcrop.copy()
                    ch, cw = rc_draw.shape[:2]
                    for a, b_idx in BODY_EDGES:
                        pa = (int(kp133[a, 0]), int(kp133[a, 1]))
                        pb = (int(kp133[b_idx, 0]), int(kp133[b_idx, 1]))
                        cv2.line(rc_draw, pa, pb, (255, 210, 40), 2)
                    ref_crop_vis = cv2.resize(rc_draw, (228, 228), interpolation=cv2.INTER_AREA)

                    post = classify_ref_arm_posture([(float(x) / cw, float(y) / ch) for x, y in kp133[:17]], layout="coco17")
                    posture_txt = post.posture.upper()
                    arm_txt = post.signaling_arm

                    if post.posture in ("neutral", "occluded"):
                        if active_posture is not None and (ts - burst_end) > 0.35:
                            _flush()
                        hand_txt = "neutral posture"
                    else:
                        p_key = (
                            f"vertical_{post.signaling_arm}"
                            if post.posture == "vertical_raise"
                            else (f"horizontal_{post.signaling_arm}" if post.posture == "horizontal_extend" else post.posture)
                        )
                        if p_key == active_posture and (ts - burst_end) <= 0.45:
                            burst_end = ts
                        else:
                            _flush()
                            active_posture = p_key
                            active_arm = post.signaling_arm
                            burst_start = burst_end = ts

                        if post.posture == "vertical_raise" and post.signaling_arm in ("left", "right"):
                            stage_active[5] = True
                            hcrop_rgb = extract_zoomed_hand_rgb(rcrop, kp133, post.signaling_arm)
                            if hcrop_rgb is not None:
                                hc_bgr = cv2.resize(hcrop_rgb[:, :, ::-1], (228, 228))
                                mp_res = mp_hand.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=hcrop_rgb))
                                lms_draw = None
                                if mp_res.hand_landmarks:
                                    lms = mp_res.hand_landmarks[0]
                                    g_kind, _ = classify_hand_ibjjf(lms)
                                    fc = count_extended_fingers(lms)
                                    ext_fingers_txt = ",".join(fc.extended_fingers) or "closed_fist"
                                    hand_txt = f"MP: {g_kind}"
                                    if g_kind != "none":
                                        burst_votes[g_kind] += 1
                                    lms_draw = [(float(p.x) * 228, float(p.y) * 228) for p in lms]
                                else:
                                    hs, he = (112, 133) if post.signaling_arm == "right" else (91, 112)
                                    if float(np.mean(sc133[hs:he])) >= 0.42:
                                        n21 = normalize_hand_21_px(kp133[hs:he])
                                        g_kind, _ = classify_hand_ibjjf(n21)
                                        fc = count_extended_fingers(n21)
                                        ext_fingers_txt = ",".join(fc.extended_fingers) or "closed_fist"
                                        hand_txt = f"RTMW: {g_kind}"
                                        if g_kind != "none":
                                            burst_votes[g_kind] += 1
                                        lms_draw = [(x * 180 + 24, y * 180 + 24) for x, y in n21]
                                if lms_draw is not None:
                                    for ea, eb in HAND_EDGES:
                                        cv2.line(hc_bgr, (int(lms_draw[ea][0]), int(lms_draw[ea][1])), (int(lms_draw[eb][0]), int(lms_draw[eb][1])), (255, 220, 0), 2)
                                    for ki, (kx, ky) in enumerate(lms_draw):
                                        col = (60, 80, 255) if ki in (4, 8, 12, 16, 20) else (120, 255, 80)
                                        cv2.circle(hc_bgr, (int(kx), int(ky)), 4, col, -1)
                                hand_crop_vis = hc_bgr
                        else:
                            hand_txt = f"body rule: {post.gesture_hint.value}"
            else:
                ref_crop_vis = cv2.resize(rcrop, (228, 228), interpolation=cv2.INTER_AREA)
                cv2.rectangle(ref_crop_vis, (0, 92), (228, 136), (22, 18, 15), -1)
                _put(ref_crop_vis, "STAGE 4 PREFILTER SKIP", (14, 112), 0.48, (150, 165, 180), 1)
                _put(ref_crop_vis, "Arms at rest (0.0 ms)", (24, 130), 0.44, (120, 135, 150), 1)
                posture_txt = "ARMS AT REST (SKIP)"
        else:
            if active_posture is not None and (ts - burst_end) > 0.35:
                _flush()
            _put(ref_crop_vis, "NO STANDING REF", (42, 118), 0.52, (130, 140, 155), 1)

        if not stage_active[5]:
            _put(hand_crop_vis, "STAGE 6 IDLE", (58, 110), 0.52, (120, 130, 145), 1)
            _put(hand_crop_vis, hand_txt[:26], (20, 134), 0.42, (150, 160, 175), 1)

        # --- Compose 960x540 Dashboard ---
        # Top bar (clean 0.45 font so title + timestamp never touch stage pills)
        cv2.rectangle(canvas, (0, 0), (960, 44), (28, 21, 17), -1)
        _put(canvas, f"{title[:40]} | t={ts:5.1f}s", (12, 27), 0.45, (248, 250, 252), 1)
        stage_names = ["1:YOLO11", "2:RefLock", "3:RefCrop", "4:RTMW133", "5:Posture", "6:Hand21"]
        for si, sname in enumerate(stage_names):
            sx = 468 + si * 80
            bg = (85, 160, 20) if stage_active[si] else (48, 42, 38)
            cv2.rectangle(canvas, (sx, 9), (sx + 75, 35), bg, -1)
            _put(canvas, sname, (sx + 5, 26), 0.37, (250, 252, 255) if stage_active[si] else (145, 150, 160), 1)

        # Left Panel: Full Mat (444x250) + Live IBJJF Scoreboard
        mat_resized = cv2.resize(vis_mat, (444, 250), interpolation=cv2.INTER_AREA)
        canvas[54 : 54 + 250, 14 : 14 + 444] = mat_resized
        _put(canvas, "STAGES 1-2: FULL-MAT DETECTION & REFEREE ISOLATION", (14, 324), 0.44, (160, 200, 255), 1)
        _put(canvas, f"Keypoint Torso Attire: {attire_txt}", (14, 344), 0.42, (190, 200, 215), 1)

        live_tally = filter_and_tally_ibjjf_events(completed_events)
        cv2.rectangle(canvas, (14, 356), (458, 526), (28, 23, 19), -1)
        cv2.rectangle(canvas, (14, 356), (458, 526), (65, 58, 52), 1)
        _put(canvas, "LIVE DETERMINISTIC IBJJF TALLY ($0 LOCAL CV)", (24, 376), 0.44, (129, 230, 140), 1)
        _put(canvas, f"RIGHT ARM (WB):   {live_tally.pts_right} PTS   {live_tally.adv_right} ADV   {live_tally.pen_right} PEN", (24, 404), 0.52, (248, 250, 252), 2)
        _put(canvas, f"LEFT ARM (BARE):  {live_tally.pts_left} PTS   {live_tally.adv_left} ADV   {live_tally.pen_left} PEN", (24, 430), 0.52, (248, 250, 252), 2)
        if live_tally.dq:
            _put(canvas, "MATCH ENDED: DISQUALIFICATION (X-ARMS)", (24, 454), 0.48, (80, 90, 255), 2)
        for ei, ev in enumerate(completed_events[-3:]):
            _put(canvas, f"+ [{ev.t_start:.1f}-{ev.t_end:.1f}s] {ev.kind} ({ev.arm})", (24, 474 + ei * 18), 0.40, (170, 225, 190), 1)

        # Middle Panel: Stage 3-5 Ref Crop + RTMW-l 133
        canvas[54 : 54 + 228, 476 : 476 + 228] = ref_crop_vis
        cv2.rectangle(canvas, (476, 54), (476 + 228, 54 + 228), (90, 80, 70), 1)
        _put(canvas, "STAGES 3-5: RTMW-l 133", (476, 304), 0.46, (160, 200, 255), 1)
        _put(canvas, f"Posture: {posture_txt[:22]}", (476, 330), 0.43, (240, 244, 248), 1)
        _put(canvas, f"Signaling Arm: {arm_txt}", (476, 352), 0.43, (240, 244, 248), 1)
        if active_posture is not None:
            _put(canvas, f"Active Burst: {ts - burst_start:.2f}s", (476, 376), 0.43, (120, 235, 150), 1)

        # Right Panel: Stage 6 Hand 21 + Burst Vote Bars
        canvas[54 : 54 + 228, 718 : 718 + 228] = hand_crop_vis
        cv2.rectangle(canvas, (718, 54), (718 + 228, 54 + 228), (90, 80, 70), 1)
        _put(canvas, "STAGE 6: 21-PT HAND POSE", (718, 304), 0.46, (160, 200, 255), 1)
        _put(canvas, f"Fingers: {ext_fingers_txt[:22]}", (718, 330), 0.41, (240, 244, 248), 1)
        _put(canvas, "Burst Vote Accumulator:", (718, 358), 0.42, (190, 200, 215), 1)
        vote_keys = [
            ("+2 pts", "two_fingers_vertical"),
            ("+3 pts", "three_fingers_vertical"),
            ("+4 pts", "four_fingers_vertical"),
            ("Deduct", "point_deduction"),
            ("Fist", "penalty_fist"),
        ]
        for vi, (vlbl, vk) in enumerate(vote_keys):
            cnt = burst_votes.get(vk, 0)
            vy = 382 + vi * 26
            _put(canvas, f"{vlbl:6s}: {cnt:2d}", (718, vy), 0.41, (235, 240, 245), 1)
            bar_w = min(110, cnt * 16)
            if bar_w > 0:
                cv2.rectangle(canvas, (808, vy - 11), (808 + bar_w, vy + 2), (110, 220, 120), -1)

        rgb_pil = Image.fromarray(canvas[:, :, ::-1]).quantize(colors=128, method=Image.Quantize.FASTOCTREE)
        gif_frames_rgb.append(rgb_pil)

    _flush()
    if gif_frames_rgb:
        # Hold final frame for 1.5s so the viewer can read the completed scoreboard
        for _ in range(int(gif_fps * 1.5)):
            gif_frames_rgb.append(gif_frames_rgb[-1])
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        gif_frames_rgb[0].save(
            out_gif,
            save_all=True,
            append_images=gif_frames_rgb[1:],
            duration=int(1000 / gif_fps),
            loop=0,
            optimize=True,
        )
        print(f"Saved GIF ({len(gif_frames_rgb)} frames, {out_gif.stat().st_size / 1e6:.2f} MB) -> {out_gif}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 6-stage CV process animated GIFs.")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    yolo = YOLO(str(MODEL_DIR / "yolo11s-pose.pt"))
    rtmw = Wholebody(mode="balanced", backend="onnxruntime", device="cpu")
    mp_hand = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MP_DIR / "hand_landmarker.task")),
            num_hands=1,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
        )
    )

    pdir = REPO_ROOT / "data" / "runtime" / "ibjjf_official_playlist"
    udir = REPO_ROOT / "data" / "runtime" / "ibjjf_unseen_heldout"
    specs = [
        (
            pdir / "NkB3me-Vdqw.mp4",
            args.out_dir / "cv_stage_demo_1_cumulative_6pts.gif",
            "Cumulative: Sweep (+2) -> Mount (+4)",
            20.5,
            28.2,
        ),
        (
            pdir / "1iJWvTMAr3Y.mp4",
            args.out_dir / "cv_stage_demo_2_points_and_deduction.gif",
            "Gestures: +2 -> +3 -> +4 -> Deduct",
            220.5,
            241.5,
        ),
        (
            pdir / "1iJWvTMAr3Y.mp4",
            args.out_dir / "cv_stage_demo_3_penalty_pointing_suppression.gif",
            "FALTA!: Point Suppressed -> Fist",
            42.5,
            49.5,
        ),
        (
            udir / "ULftHMZ48VY.mp4",
            args.out_dir / "cv_stage_demo_4_unseen_2026_open.gif",
            "Unseen 2026 Open: Ref Lock & PAROU!",
            169.5,
            176.0,
        ),
    ]
    for vid, out_g, ttl, s, e in specs:
        if vid.is_file():
            render_cascade_gif(vid, out_g, title=ttl, start_sec=s, end_sec=e, yolo=yolo, rtmw=rtmw, mp_hand=mp_hand, gif_fps=8.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
