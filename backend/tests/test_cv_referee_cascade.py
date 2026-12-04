"""Unit tests for the 6-stage cascaded local CV referee scorer (`cv_referee_cascade.py`)."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import numpy as np
from rollmetrics.video.cv_referee_cascade import (
    CascadedRefEvent,
    classify_hand_ibjjf,
    compute_referee_attire_ratios,
    crop_referee_for_wholebody,
    extract_wristband_patch_rgb,
    extract_zoomed_hand_rgb,
    filter_and_tally_ibjjf_events,
    is_graphic_slide_frame,
    is_referee_arm_active,
    isolate_center_referee_coco17,
    mask_instructional_overlays,
    normalize_hand_21_px,
    run_cascaded_cv_on_clip,
)


class _Pt:
    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y


def _make_hand_21(extended: set[str], *, tight_spread: bool = False, as_obj: bool = False) -> list[Any]:
    pts: list[tuple[float, float]] = [(0.50, 0.85)] * 21
    pts[0] = (0.50, 0.85)
    pts[1], pts[2], pts[3] = (0.44, 0.80), (0.40, 0.74), (0.37, 0.68)
    pts[4] = (0.20, 0.60) if "thumb" in extended else (0.44, 0.68)
    xs = (0.47, 0.49, 0.51, 0.53) if tight_spread else (0.36, 0.46, 0.56, 0.66)
    defs = [
        ("index", 5, 6, 7, 8, xs[0]),
        ("middle", 9, 10, 11, 12, xs[1]),
        ("ring", 13, 14, 15, 16, xs[2]),
        ("pinky", 17, 18, 19, 20, xs[3]),
    ]
    for name, mcp, pip, dip, tip, x in defs:
        pts[mcp] = (x, 0.64)
        pts[pip] = (x, 0.54)
        if name in extended:
            pts[dip] = (x, 0.43)
            pts[tip] = (x, 0.30)
        else:
            pts[dip] = (x, 0.62)
            pts[tip] = (x, 0.68)
    return [_Pt(x, y) for x, y in pts] if as_obj else pts


def test_slide_and_conditional_overlay_masking() -> None:
    assert is_graphic_slide_frame(np.zeros((0, 0, 3), dtype=np.uint8)) is True

    # Solid deep blue slide -> True
    slide = np.zeros((90, 160, 3), dtype=np.uint8)
    slide[:, :] = (180, 60, 15)  # BGR deep royal blue
    assert is_graphic_slide_frame(slide) is True

    # Mat room with yellow border -> False
    mat = slide.copy()
    mat[70:, :] = (30, 210, 235)  # BGR yellow mat border
    assert is_graphic_slide_frame(mat) is False

    # Conditional overlay masking only masks bright white badges
    frame = np.full((100, 200, 3), 80, dtype=np.uint8)
    unmasked = mask_instructional_overlays(frame)
    assert int(unmasked[5, 10, 0]) == 80  # untouched when no white badge

    badged = frame.copy()
    badged[0:12, 0:50] = 245
    masked = mask_instructional_overlays(badged)
    assert int(masked[5, 10, 0]) == 0
    assert int(masked[50, 100, 0]) == 80


def test_attire_and_center_referee_isolation() -> None:
    assert compute_referee_attire_ratios(np.zeros((2, 2, 3), dtype=np.uint8)) == (0.0, 0.0, 0.0)
    assert isolate_center_referee_coco17(np.zeros((0, 4)), np.zeros((0, 17, 2)), np.zeros((0, 17)), 640, 360) is None

    h, w = 360, 640
    frame = np.full((h, w, 3), 120, dtype=np.uint8)
    # Candidate 0: low conf (skipped)
    # Candidate 1: white-gi standing athlete on left
    # Candidate 2: dark-suit standing center referee (selected!)
    # Candidate 3: seated corner judge near edge
    boxes = np.array(
        [
            [50.0, 100.0, 120.0, 300.0],
            [120.0, 90.0, 200.0, 310.0],
            [280.0, 80.0, 360.0, 315.0],
            [20.0, 120.0, 85.0, 290.0],
        ],
        dtype=np.float32,
    )
    confs = np.array([0.20, 0.90, 0.95, 0.88], dtype=np.float32)

    # Paint white gi on cand 1, dark suit on cand 2 & 3
    frame[90:310, 120:200] = 240
    frame[80:315, 280:360] = 25
    frame[120:290, 20:85] = 25

    kpts = np.zeros((4, 17, 2), dtype=np.float32)
    kconf = np.ones((4, 17), dtype=np.float32) * 0.9
    for idx, (x1, y1, x2, y2) in enumerate(boxes):
        cx = 0.5 * (x1 + x2)
        kpts[idx, 5] = [cx + 15, y1 + 40]
        kpts[idx, 6] = [cx - 15, y1 + 40]
        kpts[idx, 11] = [cx + 12, y1 + 110]
        kpts[idx, 12] = [cx - 12, y1 + 110]
        # Extended ankles for cand 1 & 2, bent/seated ankles for cand 3
        ank_y = (y1 + 145) if idx == 3 else (y2 - 10)
        kpts[idx, 15] = [cx + 10, ank_y]
        kpts[idx, 16] = [cx - 10, ank_y]

    picked = isolate_center_referee_coco17(
        boxes,
        kpts,
        kconf,
        w,
        h,
        prev_center=(315.0, 200.0),
        frame_bgr=frame,
        boxes_conf=confs,
    )
    assert picked is not None
    assert picked[0] == 2

    # Crop & active-arm prefilter checks
    crop, origin, lb = crop_referee_for_wholebody(frame, picked[1])
    assert crop.shape[0] >= 200 and len(origin) == 4 and len(lb) == 4
    assert is_referee_arm_active(np.zeros((5, 2))) is True

    kp_rest = kpts[2].copy()
    kp_rest[9] = [335.0, 205.0]
    kp_rest[10] = [305.0, 205.0]
    assert is_referee_arm_active(kp_rest) is False

    kp_up = kp_rest.copy()
    kp_up[10] = [305.0, 95.0]
    assert is_referee_arm_active(kp_up) is True


def test_hand_classification_and_crops() -> None:
    norm = normalize_hand_21_px(np.array([[10.0 + i, 20.0 + i * 2] for i in range(21)], dtype=np.float32))
    assert len(norm) == 21

    assert classify_hand_ibjjf(_make_hand_21({"thumb", "index", "middle", "ring", "pinky"}))[0] == "point_deduction"
    assert classify_hand_ibjjf(_make_hand_21({"index", "middle", "ring", "pinky"}, tight_spread=True))[0] == "point_deduction"
    assert classify_hand_ibjjf(_make_hand_21({"index", "middle", "ring", "pinky"}, tight_spread=False, as_obj=True))[0] == "four_fingers_vertical"
    assert classify_hand_ibjjf(_make_hand_21({"index"}))[0] == "none"

    rcrop = np.full((240, 240, 3), 50, dtype=np.uint8)
    kp133 = np.zeros((133, 2), dtype=np.float32)
    kp133[8] = [90.0, 110.0]
    kp133[10] = [90.0, 60.0]
    for i in range(112, 133):
        kp133[i] = [80.0 + (i - 112), 45.0 + (i - 112)]
    h_rgb = extract_zoomed_hand_rgb(rcrop, kp133, "right")
    assert h_rgb is not None and min(h_rgb.shape[:2]) >= 224
    wb_rgb = extract_wristband_patch_rgb(rcrop, kp133, "right")
    assert wb_rgb is not None


def test_filter_and_tally_ibjjf_events_rules() -> None:
    evs = [
        # Ignored uncounted & short advantage
        CascadedRefEvent(t_start=1.0, t_end=1.4, duration_sec=0.4, kind="vertical_arm_uncounted", arm="right"),
        CascadedRefEvent(t_start=2.0, t_end=2.3, duration_sec=0.3, kind="arm_horizontal_advantage", arm="right"),
        # Valid +4 followed by flat-palm point deduction -> 0 pts!
        CascadedRefEvent(t_start=5.0, t_end=6.5, duration_sec=1.5, kind="four_fingers_vertical", arm="right"),
        CascadedRefEvent(t_start=5.5, t_end=6.8, duration_sec=1.3, kind="four_fingers_vertical", arm="right"),  # dedup
        CascadedRefEvent(t_start=9.0, t_end=10.2, duration_sec=1.2, kind="point_deduction", arm="right"),
        # Valid +2 on right + real advantage on left
        CascadedRefEvent(t_start=15.0, t_end=16.2, duration_sec=1.2, kind="two_fingers_vertical", arm="right"),
        CascadedRefEvent(t_start=20.0, t_end=21.0, duration_sec=1.0, kind="arm_horizontal_advantage", arm="left"),
        CascadedRefEvent(t_start=21.5, t_end=22.5, duration_sec=1.0, kind="arm_horizontal_advantage", arm="left"),  # dedup
        # Rulebook p.9 pointing suppressed right before 3 penalties on left (2nd -> +1 adv R, 3rd -> +2 pts R)
        CascadedRefEvent(t_start=29.0, t_end=29.8, duration_sec=0.8, kind="arm_horizontal_advantage", arm="left"),
        CascadedRefEvent(t_start=30.2, t_end=31.2, duration_sec=1.0, kind="penalty_fist", arm="left"),
        CascadedRefEvent(t_start=40.0, t_end=41.0, duration_sec=1.0, kind="penalty_fist", arm="left"),
        CascadedRefEvent(t_start=50.0, t_end=51.0, duration_sec=1.0, kind="penalty_fist", arm="left"),
        # PAROU! + DQ X terminates match, ignoring post-match events at t=70s!
        CascadedRefEvent(t_start=55.0, t_end=56.0, duration_sec=1.0, kind="parou_stop", arm="both"),
        CascadedRefEvent(t_start=60.0, t_end=61.0, duration_sec=1.0, kind="match_end_x_arms", arm="both"),
        CascadedRefEvent(t_start=70.0, t_end=71.5, duration_sec=1.5, kind="three_fingers_vertical", arm="left"),
    ]
    tally = filter_and_tally_ibjjf_events(evs, frames_processed=100, rtmw_calls=12)
    assert tally.pts_right == 4  # +4 deducted -> 0, +2, +2 from 3rd left penalty = 4
    assert tally.pts_left == 0  # post-DQ +3 ignored!
    assert tally.adv_right == 1  # from 2nd left penalty
    assert tally.adv_left == 1  # t=20s valid, t=29s pointing suppressed!
    assert tally.pen_left == 3
    assert tally.dq is True
    assert tally.parou_count == 1
    assert tally.deduction_count == 1


def test_run_cascaded_cv_on_clip_end_to_end(tmp_path: Path) -> None:
    empty = run_cascaded_cv_on_clip(
        tmp_path / "missing.mp4",
        yolo_pose=None,
        rtmw_wholebody=None,
        mp_hand_landmarker=None,
        mp_image_cls=lambda **kw: kw,
        mp_srgb_format="srgb",
        frame_iterator=lambda: iter([]),
    )
    assert empty.frames_processed == 0

    synth_frames: list[tuple[float, np.ndarray]] = []
    for i in range(12):
        f = np.full((240, 320, 3), 90 + (i % 5) * 4, dtype=np.uint8)
        f[40:210, 130:190] = 20
        synth_frames.append((i * 0.1, f))

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeBoxes:
        def __init__(self, xyxy: Any, conf: Any) -> None:
            self.xyxy = xyxy
            self.conf = conf

        def __len__(self) -> int:
            return 1

    class _FakeYolo:
        def predict(self, imgs: list[np.ndarray], **kw: Any) -> list[Any]:
            out = []
            for _ in imgs:
                boxes = _FakeBoxes(
                    xyxy=_FakeTensor(np.array([[130.0, 40.0, 190.0, 210.0]], dtype=np.float32)),
                    conf=_FakeTensor(np.array([0.92], dtype=np.float32)),
                )
                kp = np.zeros((1, 17, 2), dtype=np.float32)
                kp[0, 5], kp[0, 6] = [172.0, 70.0], [148.0, 70.0]
                kp[0, 7], kp[0, 8] = [176.0, 100.0], [132.0, 70.0]
                kp[0, 9], kp[0, 10] = [176.0, 130.0], [132.0, 45.0]  # right wrist raised!
                kp[0, 11], kp[0, 12] = [170.0, 130.0], [150.0, 130.0]
                kp[0, 15], kp[0, 16] = [170.0, 200.0], [150.0, 200.0]
                kpts = types.SimpleNamespace(
                    xy=_FakeTensor(kp),
                    conf=_FakeTensor(np.ones((1, 17), dtype=np.float32) * 0.9),
                )
                out.append(types.SimpleNamespace(boxes=boxes, keypoints=kpts))
            return out

    class _FakeRtmw:
        def __init__(self) -> None:
            self.pose_model = self._pose

        def _pose(self, rcrop: np.ndarray, bboxes: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
            ch, cw = rcrop.shape[:2]
            kp = np.zeros((1, 133, 2), dtype=np.float32)
            sc = np.ones((1, 133), dtype=np.float32) * 0.85
            kp[0, 5], kp[0, 6] = [cw * 0.56, ch * 0.40], [cw * 0.44, ch * 0.40]
            kp[0, 7], kp[0, 8] = [cw * 0.58, ch * 0.54], [cw * 0.30, ch * 0.40]
            kp[0, 9], kp[0, 10] = [cw * 0.58, ch * 0.65], [cw * 0.30, ch * 0.22]
            for i in range(112, 133):
                kp[0, i] = [cw * 0.28 + (i - 112) * 1.2, ch * 0.18 + (i - 112) * 1.2]
            return kp, sc

    class _FakeMpHand:
        def detect(self, _img: Any) -> Any:
            return types.SimpleNamespace(hand_landmarks=[_make_hand_21({"index", "middle"}, as_obj=True)])

    tally = run_cascaded_cv_on_clip(
        tmp_path / "demo.mp4",
        yolo_pose=_FakeYolo(),
        rtmw_wholebody=_FakeRtmw(),
        mp_hand_landmarker=_FakeMpHand(),
        mp_image_cls=lambda **kw: kw,
        mp_srgb_format="srgb",
        target_fps=10.0,
        batch_size=4,
        frame_iterator=lambda: iter(synth_frames),
    )
    assert tally.pts_right == 2
    assert tally.pts_left == 0
    assert tally.frames_processed == 12


def test_run_cascaded_cv_edge_and_posture_branches(tmp_path: Path) -> None:
    """Covers RTMW fist fallback, wristband HSV, horizontal/T-pose/X postures, scene cuts & slides."""
    from rollmetrics.video.cv_referee_cascade import _laplacian_var_bgr

    assert _laplacian_var_bgr(np.zeros((2, 2, 3), dtype=np.uint8)) == 0.0
    assert mask_instructional_overlays(np.zeros((0, 0, 3), dtype=np.uint8)).size == 0
    assert extract_zoomed_hand_rgb(np.zeros((10, 10, 3), dtype=np.uint8), np.zeros((133, 2), dtype=np.float32), "right") is None
    assert extract_wristband_patch_rgb(np.zeros((4, 4, 3), dtype=np.uint8), np.zeros((133, 2), dtype=np.float32), "right") is None

    # 4th penalty triggers DQ; duplicate penalty within 4.5s skipped; arm='none' skipped
    t4 = filter_and_tally_ibjjf_events(
        [
            CascadedRefEvent(t_start=1.0, t_end=2.0, duration_sec=1.0, kind="two_fingers_vertical", arm="none"),
            CascadedRefEvent(t_start=5.0, t_end=6.0, duration_sec=1.0, kind="penalty_fist", arm="right"),
            CascadedRefEvent(t_start=6.5, t_end=7.5, duration_sec=1.0, kind="penalty_fist", arm="right"),
            CascadedRefEvent(t_start=12.0, t_end=13.0, duration_sec=1.0, kind="penalty_fist", arm="right"),
            CascadedRefEvent(t_start=20.0, t_end=21.0, duration_sec=1.0, kind="penalty_fist", arm="right"),
            CascadedRefEvent(t_start=30.0, t_end=31.0, duration_sec=1.0, kind="penalty_fist", arm="right"),
        ]
    )
    assert t4.dq is True and t4.pen_right == 4

    class _FT:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self) -> _FT:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FB:
        def __init__(self, xyxy: Any, conf: Any) -> None:
            self.xyxy = xyxy
            self.conf = conf

        def __len__(self) -> int:
            return len(self.xyxy._arr)

    # Sequence of 14 frames exercising: short burst, RTMW fallback + wristband, T-pose, single-horiz,
    # crossed-X, neutral flush, no-ref flush, empty-boxes flush, scene cut, and slide frame!
    frames: list[tuple[float, np.ndarray]] = []
    for idx in range(16):
        f = np.full((240, 320, 3), 100, dtype=np.uint8)
        f[40:210, 130:190] = 20
        # Paint green/yellow wristband across wrist area
        f[40:95, 100:160] = (20, 220, 30)
        f[95:140, 100:160] = (20, 225, 245)
        if idx == 13:
            f[:, :] = 250  # scene cut + white gi (no ref)
        elif idx == 15:
            f[:, :] = (180, 60, 15)  # blue slide
        frames.append((idx * 0.25, f))

    state = {"i": 0}

    class _MultiYolo:
        def predict(self, imgs: list[np.ndarray], **kw: Any) -> list[Any]:
            out = []
            for _ in imgs:
                k = state["i"]
                state["i"] += 1
                if k == 14:
                    out.append(types.SimpleNamespace(boxes=None, keypoints=None))
                    continue
                kp = np.zeros((1, 17, 2), dtype=np.float32)
                kp[0, 5], kp[0, 6] = [172.0, 70.0], [148.0, 70.0]
                kp[0, 7], kp[0, 8] = [176.0, 100.0], [132.0, 70.0]
                kp[0, 9], kp[0, 10] = [176.0, 130.0], [132.0, 45.0]
                kp[0, 11], kp[0, 12] = [170.0, 130.0], [150.0, 130.0]
                kp[0, 15], kp[0, 16] = [170.0, 200.0], [150.0, 200.0]
                if k == 12:
                    kp[0, 10] = [150.0, 125.0]  # inactive arm -> prefilter skip
                boxes = _FB(_FT(np.array([[130.0, 40.0, 190.0, 210.0]], dtype=np.float32)), _FT(np.array([0.92], dtype=np.float32)))
                kpts = types.SimpleNamespace(xy=_FT(kp), conf=_FT(np.ones((1, 17), dtype=np.float32) * 0.9))
                out.append(types.SimpleNamespace(boxes=boxes, keypoints=kpts))
            return out

    r_state = {"j": 0}

    class _MultiRtmw:
        def __init__(self) -> None:
            self.pose_model = self._pose

        def _pose(self, rcrop: np.ndarray, bboxes: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
            ch, cw = rcrop.shape[:2]
            j = r_state["j"]
            r_state["j"] += 1
            if j == 0:
                return np.zeros((0, 133, 2), dtype=np.float32), np.zeros((0, 133), dtype=np.float32)
            kp = np.zeros((1, 133, 2), dtype=np.float32)
            sc = np.ones((1, 133), dtype=np.float32) * 0.9
            kp[0, 5], kp[0, 6] = [cw * 0.58, ch * 0.40], [cw * 0.42, ch * 0.40]
            kp[0, 7], kp[0, 8] = [cw * 0.60, ch * 0.55], [cw * 0.40, ch * 0.55]
            kp[0, 9], kp[0, 10] = [cw * 0.60, ch * 0.68], [cw * 0.40, ch * 0.68]
            if j in (1, 2, 3):  # vertical right (RTMW fist fallback!)
                kp[0, 8], kp[0, 10] = [cw * 0.30, ch * 0.40], [cw * 0.30, ch * 0.20]
                for i in range(112, 133):
                    kp[0, i] = [cw * 0.30, ch * 0.20]  # closed fist
            elif j in (4, 5, 6):  # T-pose PAROU!
                kp[0, 7], kp[0, 9] = [cw * 0.72, ch * 0.40], [cw * 0.88, ch * 0.40]
                kp[0, 8], kp[0, 10] = [cw * 0.28, ch * 0.40], [cw * 0.12, ch * 0.40]
            elif j in (7, 8, 9):  # single horizontal right advantage
                kp[0, 8], kp[0, 10] = [cw * 0.28, ch * 0.40], [cw * 0.12, ch * 0.40]
            elif j in (10, 11):  # crossed X
                kp[0, 7], kp[0, 9] = [cw * 0.55, ch * 0.42], [cw * 0.44, ch * 0.25]
                kp[0, 8], kp[0, 10] = [cw * 0.45, ch * 0.42], [cw * 0.56, ch * 0.25]
            return kp, sc

    class _EmptyMpHand:
        def detect(self, _img: Any) -> Any:
            return types.SimpleNamespace(hand_landmarks=[])

    res = run_cascaded_cv_on_clip(
        tmp_path / "multi.mp4",
        yolo_pose=_MultiYolo(),
        rtmw_wholebody=_MultiRtmw(),
        mp_hand_landmarker=_EmptyMpHand(),
        mp_image_cls=lambda **kw: kw,
        mp_srgb_format="srgb",
        min_burst_sec=0.20,
        mask_overlays=True,
        frame_iterator=lambda: iter(frames),
    )
    assert res.pen_right >= 1
    assert res.parou_count >= 1
    assert res.dq is True


def test_coarse_to_fine_window_scouting_and_merging(tmp_path: Path) -> None:
    """Verifies merge_time_windows, Pass-1 GPU scouting, and early-exit when no active arm is seen."""
    from rollmetrics.video.cv_referee_cascade import merge_time_windows

    assert merge_time_windows([]) == []
    assert merge_time_windows([(5.0, 2.0)]) == []
    assert merge_time_windows([(1.0, 2.0), (2.5, 4.0), (10.0, 12.0)], merge_gap_sec=0.75) == [
        (1.0, 4.0),
        (10.0, 12.0),
    ]

    f_ref = np.full((240, 320, 3), 220, dtype=np.uint8)
    f_ref[40:210, 130:190] = (18, 18, 18)
    scout_frames = [(t * 0.5, f_ref.copy()) for t in range(4)]

    class _FT:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self) -> _FT:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _Box:
        def __init__(self) -> None:
            self.xyxy = _FT(np.array([[130.0, 40.0, 190.0, 210.0]], dtype=np.float32))
            self.conf = _FT(np.array([0.92], dtype=np.float32))

        def __len__(self) -> int:
            return 1

    class _NeutralYolo:
        def predict(self, imgs: list[np.ndarray], **kw: Any) -> list[Any]:
            out = []
            for _ in imgs:
                kp = np.zeros((1, 17, 2), dtype=np.float32)
                kp[0, 5], kp[0, 6] = [172.0, 70.0], [148.0, 70.0]
                kp[0, 7], kp[0, 8] = [176.0, 105.0], [144.0, 105.0]
                kp[0, 9], kp[0, 10] = [176.0, 135.0], [144.0, 135.0]  # both arms down
                kp[0, 11], kp[0, 12] = [170.0, 130.0], [150.0, 130.0]
                kp[0, 15], kp[0, 16] = [170.0, 200.0], [150.0, 200.0]
                kpts = types.SimpleNamespace(xy=_FT(kp), conf=_FT(np.ones((1, 17), dtype=np.float32) * 0.9))
                out.append(types.SimpleNamespace(boxes=_Box(), keypoints=kpts))
            return out

    class _ActiveYolo:
        def predict(self, imgs: list[np.ndarray], **kw: Any) -> list[Any]:
            out = []
            for _ in imgs:
                kp = np.zeros((1, 17, 2), dtype=np.float32)
                kp[0, 5], kp[0, 6] = [172.0, 70.0], [148.0, 70.0]
                kp[0, 7], kp[0, 8] = [176.0, 100.0], [132.0, 70.0]
                kp[0, 9], kp[0, 10] = [176.0, 130.0], [132.0, 45.0]  # right wrist raised
                kp[0, 11], kp[0, 12] = [170.0, 130.0], [150.0, 130.0]
                kp[0, 15], kp[0, 16] = [170.0, 200.0], [150.0, 200.0]
                kpts = types.SimpleNamespace(xy=_FT(kp), conf=_FT(np.ones((1, 17), dtype=np.float32) * 0.9))
                out.append(types.SimpleNamespace(boxes=_Box(), keypoints=kpts))
            return out

    class _FakeRtmw:
        def __init__(self) -> None:
            self.pose_model = self._pose

        def _pose(self, rcrop: np.ndarray, bboxes: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
            ch, cw = rcrop.shape[:2]
            kp = np.zeros((1, 133, 2), dtype=np.float32)
            sc = np.ones((1, 133), dtype=np.float32) * 0.85
            kp[0, 5], kp[0, 6] = [cw * 0.56, ch * 0.40], [cw * 0.44, ch * 0.40]
            kp[0, 7], kp[0, 8] = [cw * 0.58, ch * 0.54], [cw * 0.30, ch * 0.40]
            kp[0, 9], kp[0, 10] = [cw * 0.58, ch * 0.65], [cw * 0.30, ch * 0.22]
            for i in range(112, 133):
                kp[0, i] = [cw * 0.28 + (i - 112) * 1.2, ch * 0.18 + (i - 112) * 1.2]
            return kp, sc

    class _FakeMpHand:
        def detect(self, _img: Any) -> Any:
            return types.SimpleNamespace(hand_landmarks=[_make_hand_21({"index", "middle"}, as_obj=True)])

    # 1. Zero active arm frames -> early return with 0 RTMW calls and 100% ref visibility
    empty_tally = run_cascaded_cv_on_clip(
        tmp_path / "neutral.mp4",
        yolo_pose=_NeutralYolo(),
        rtmw_wholebody=_FakeRtmw(),
        mp_hand_landmarker=_FakeMpHand(),
        mp_image_cls=lambda **kw: kw,
        mp_srgb_format="srgb",
        coarse_to_fine=True,
        scout_frame_iterator=lambda: iter(scout_frames),
        frame_iterator=lambda: iter(scout_frames),
    )
    assert empty_tally.pts_right == 0 and empty_tally.rtmw_calls == 0 and empty_tally.ref_visible_pct == 100.0

    # 2. Active arm frames -> Pass 1 scouts window, Pass 2 scores +2 points cleanly
    dense_frames = [(t * 0.1, f_ref.copy()) for t in range(12)]
    active_tally = run_cascaded_cv_on_clip(
        tmp_path / "active.mp4",
        yolo_pose=_ActiveYolo(),
        rtmw_wholebody=_FakeRtmw(),
        mp_hand_landmarker=_FakeMpHand(),
        mp_image_cls=lambda **kw: kw,
        mp_srgb_format="srgb",
        end_sec=2.0,
        coarse_to_fine=True,
        scout_frame_iterator=lambda: iter(scout_frames),
        frame_iterator=lambda: iter(dense_frames),
    )
    assert active_tally.pts_right == 2
    assert active_tally.frames_processed == len(scout_frames) + len(dense_frames)
