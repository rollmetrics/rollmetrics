"""Offline unit tests for IBJJF v6.1 Referee Body and Hand Gesture Recognition."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from rollmetrics.rules.schema import AthleteId, EventKind, MatchDivisionConfig, RawObservedEvent
from rollmetrics.video import ref_gesture_detector as rgd
from rollmetrics.video.global_var_scorer import IdentityAnchorCard
from rollmetrics.video.ref_gesture_detector import (
    IBJJF_REF_GESTURE_DICTIONARY,
    REF_GESTURE_VAR_SCHEMA,
    REF_WRISTBAND_GROUNDING_SCHEMA,
    RefGestureKind,
    RefGestureSignal,
    RefWristbandAnchor,
    build_ref_gesture_var_prompt,
    classify_ref_arm_posture,
    count_extended_fingers,
    create_mediapipe_ref_detectors,
    detect_green_yellow_wristband_hsv,
    format_ibjjf_ref_gesture_prompt_block,
    ground_referee_wristband_mapping,
    is_mediapipe_available,
    parse_ref_gesture_signal,
    reconcile_gesture_and_biomechanics,
    scan_video_for_ref_gestures,
)


class _Lm:
    """Simple object-style landmark mimicking MediaPipe NormalizedLandmark."""

    def __init__(self, x: float, y: float, z: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.z = z


def _make_hand_landmarks(
    extended: set[str],
    *,
    as_dicts: bool = False,
    as_tuples: bool = False,
) -> list[Any]:
    """Builds a synthetic 21-point upright hand landmark list."""
    coords: list[tuple[float, float]] = [(0.50, 0.80)] * 21
    # Wrist
    coords[0] = (0.50, 0.85)
    # Thumb: CMC(1), MCP(2), IP(3), TIP(4)
    coords[1] = (0.44, 0.80)
    coords[2] = (0.40, 0.74)
    coords[3] = (0.37, 0.68)
    coords[4] = (0.24, 0.62) if "thumb" in extended else (0.43, 0.68)

    # Finger MCPs and PIPs/TIPs (y decreases upward)
    finger_defs = [
        ("index", 5, 6, 7, 8, 0.44),
        ("middle", 9, 10, 11, 12, 0.50),
        ("ring", 13, 14, 15, 16, 0.56),
        ("pinky", 17, 18, 19, 20, 0.62),
    ]
    for name, mcp, pip, dip, tip, x in finger_defs:
        coords[mcp] = (x, 0.65)
        coords[pip] = (x, 0.55)
        if name in extended:
            coords[dip] = (x, 0.45)
            coords[tip] = (x, 0.34)
        else:
            coords[dip] = (x, 0.62)
            coords[tip] = (x, 0.68)

    if as_dicts:
        return [{"x": x, "y": y} for x, y in coords]
    if as_tuples:
        return coords
    return [_Lm(x, y) for x, y in coords]


def _make_pose_landmarks(
    *,
    left_wrist: tuple[float, float] = (0.60, 0.62),
    right_wrist: tuple[float, float] = (0.40, 0.62),
    left_shoulder: tuple[float, float] = (0.58, 0.40),
    right_shoulder: tuple[float, float] = (0.42, 0.40),
) -> list[_Lm]:
    """Builds a synthetic 33-point MediaPipe Pose landmark list."""
    lms = [_Lm(0.50, 0.50) for _ in range(33)]
    lms[11] = _Lm(*left_shoulder)
    lms[12] = _Lm(*right_shoulder)
    lms[15] = _Lm(*left_wrist)
    lms[16] = _Lm(*right_wrist)
    return lms


def _make_event(
    *,
    actor: AthleteId = AthleteId.ATHLETE_A,
    kind: EventKind = EventKind.GUARD_PASS,
    ts: float = 42.0,
    hold: float = 3.2,
    conf: float = 0.82,
    summary: str = "",
    position_after: str = "",
) -> RawObservedEvent:
    return RawObservedEvent(
        timestamp_sec=ts,
        actor=actor,
        kind=kind,
        hold_duration_sec=hold,
        in_bounds=True,
        confidence=conf,
        summary=summary,
        position_after=position_after,
    )


class _DummyInteractions:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class _DummyClient:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.interactions = _DummyInteractions(response=response, error=error)


def test_gesture_dictionary_and_signal_properties() -> None:
    assert set(IBJJF_REF_GESTURE_DICTIONARY.keys()) == set(RefGestureKind)
    assert IBJJF_REF_GESTURE_DICTIONARY[RefGestureKind.TWO_FINGERS_VERTICAL].points == 2
    assert IBJJF_REF_GESTURE_DICTIONARY[RefGestureKind.THREE_FINGERS_VERTICAL].points == 3
    assert IBJJF_REF_GESTURE_DICTIONARY[RefGestureKind.FOUR_FINGERS_VERTICAL].points == 4
    assert IBJJF_REF_GESTURE_DICTIONARY[RefGestureKind.ARM_HORIZONTAL_ADVANTAGE].advantages == 1
    assert "gesture_kind" in REF_GESTURE_VAR_SCHEMA["properties"]
    assert "wristband_arm" in REF_WRISTBAND_GROUNDING_SCHEMA["properties"]

    sig = RefGestureSignal(
        kind=RefGestureKind.THREE_FINGERS_VERTICAL,
        finger_count=3,
        referee_visible=True,
        confidence=0.9,
    )
    assert sig.is_actionable is True
    assert sig.has_consistent_finger_count is True
    assert sig.spec.points == 3

    bad_fingers = RefGestureSignal(
        kind=RefGestureKind.THREE_FINGERS_VERTICAL,
        finger_count=2,
        referee_visible=True,
        confidence=0.9,
    )
    assert bad_fingers.has_consistent_finger_count is False

    occluded = RefGestureSignal(kind=RefGestureKind.REF_OCCLUDED, referee_visible=False)
    assert occluded.is_actionable is False
    assert occluded.has_consistent_finger_count is True


def test_wristband_anchor_resolve_actor() -> None:
    locked = RefWristbandAnchor(
        wristband_arm="right",
        wristband_athlete="A",
        bare_arm="left",
        bare_arm_athlete="B",
        confidence=0.95,
        source="metadata",
    )
    assert locked.is_locked is True
    assert locked.resolve_actor_for_arm("wristband") == AthleteId.ATHLETE_A
    assert locked.resolve_actor_for_arm("bare") == AthleteId.ATHLETE_B
    assert locked.resolve_actor_for_arm("right") == AthleteId.ATHLETE_A
    assert locked.resolve_actor_for_arm("left") == AthleteId.ATHLETE_B
    assert locked.resolve_actor_for_arm("both") is None

    left_wb = RefWristbandAnchor(
        wristband_arm="left",
        wristband_athlete="B",
        bare_arm="right",
        bare_arm_athlete="A",
    )
    assert left_wb.resolve_actor_for_arm("left") == AthleteId.ATHLETE_B
    assert left_wb.resolve_actor_for_arm("right") == AthleteId.ATHLETE_A

    unknown_arm = RefWristbandAnchor(
        wristband_arm="unknown",
        wristband_athlete="A",
        bare_arm="unknown",
        bare_arm_athlete="B",
    )
    assert unknown_arm.resolve_actor_for_arm("right") is None

    unlocked = RefWristbandAnchor()
    assert unlocked.is_locked is False
    assert unlocked.resolve_actor_for_arm("wristband") is None


def test_count_extended_fingers_all_ibjjf_counts() -> None:
    occluded = count_extended_fingers([_Lm(0.5, 0.5)] * 5)
    assert occluded.gesture_kind == RefGestureKind.REF_OCCLUDED
    assert occluded.finger_count == 0

    fist = count_extended_fingers(_make_hand_landmarks(set(), as_dicts=True))
    assert fist.finger_count == 0
    assert fist.gesture_kind == RefGestureKind.PENALTY_FIST

    one = count_extended_fingers(_make_hand_landmarks({"index"}, as_tuples=True))
    assert one.finger_count == 1
    assert one.gesture_kind == RefGestureKind.NONE

    two = count_extended_fingers(_make_hand_landmarks({"index", "middle"}))
    assert two.finger_count == 2
    assert two.gesture_kind == RefGestureKind.TWO_FINGERS_VERTICAL

    three = count_extended_fingers(_make_hand_landmarks({"index", "middle", "ring"}))
    assert three.finger_count == 3
    assert three.gesture_kind == RefGestureKind.THREE_FINGERS_VERTICAL

    four = count_extended_fingers(_make_hand_landmarks({"index", "middle", "ring", "pinky"}))
    assert four.finger_count == 4
    assert four.gesture_kind == RefGestureKind.FOUR_FINGERS_VERTICAL

    five = count_extended_fingers(_make_hand_landmarks({"thumb", "index", "middle", "ring", "pinky"}))
    assert five.finger_count == 5
    assert five.gesture_kind == RefGestureKind.NONE
    assert "thumb" in five.extended_fingers


def test_classify_ref_arm_posture_all_states() -> None:
    occ = classify_ref_arm_posture([_Lm(0.5, 0.5)] * 10)
    assert occ.posture == "occluded"
    assert occ.gesture_hint == RefGestureKind.REF_OCCLUDED

    neutral = classify_ref_arm_posture(_make_pose_landmarks())
    assert neutral.posture == "neutral"
    assert neutral.signaling_arm == "none"

    # Crossed arms overhead X
    crossed = classify_ref_arm_posture(
        _make_pose_landmarks(left_wrist=(0.45, 0.18), right_wrist=(0.55, 0.18))
    )
    assert crossed.posture == "crossed_overhead_x"
    assert crossed.gesture_hint == RefGestureKind.MATCH_END_X_ARMS
    assert crossed.signaling_arm == "both"

    # Vertical raise: right only, left only, both uncrossed
    v_right = classify_ref_arm_posture(_make_pose_landmarks(right_wrist=(0.40, 0.15)))
    assert v_right.posture == "vertical_raise"
    assert v_right.signaling_arm == "right"
    assert v_right.wrist_box_norm is not None

    v_left = classify_ref_arm_posture(_make_pose_landmarks(left_wrist=(0.60, 0.15)))
    assert v_left.posture == "vertical_raise"
    assert v_left.signaling_arm == "left"

    v_both = classify_ref_arm_posture(
        _make_pose_landmarks(left_wrist=(0.64, 0.14), right_wrist=(0.36, 0.15))
    )
    assert v_both.posture == "vertical_raise"
    assert v_both.signaling_arm == "both"

    # Horizontal extend: right only, left only, both
    h_right = classify_ref_arm_posture(_make_pose_landmarks(right_wrist=(0.20, 0.40)))
    assert h_right.posture == "horizontal_extend"
    assert h_right.signaling_arm == "right"
    assert h_right.gesture_hint == RefGestureKind.ARM_HORIZONTAL_ADVANTAGE

    h_left = classify_ref_arm_posture(_make_pose_landmarks(left_wrist=(0.80, 0.40)))
    assert h_left.posture == "horizontal_extend"
    assert h_left.signaling_arm == "left"

    h_both = classify_ref_arm_posture(
        _make_pose_landmarks(left_wrist=(0.80, 0.40), right_wrist=(0.20, 0.40))
    )
    assert h_both.posture == "horizontal_extend"
    assert h_both.signaling_arm == "both"
    assert h_both.gesture_hint == RefGestureKind.PAROU_STOP

    # IBJJF Rulebook pp.10-11: 90-degree bent-elbow scoring raise (COCO-17 layout)
    coco_bent_right = [_Lm(0.50, 0.50) for _ in range(17)]
    coco_bent_right[5] = _Lm(0.58, 0.40)  # left shoulder
    coco_bent_right[6] = _Lm(0.42, 0.40)  # right shoulder
    coco_bent_right[7] = _Lm(0.60, 0.54)  # left elbow relaxed
    coco_bent_right[8] = _Lm(0.28, 0.41)  # right elbow out at shoulder height
    coco_bent_right[9] = _Lm(0.60, 0.65)  # left wrist relaxed
    coco_bent_right[10] = _Lm(0.29, 0.28)  # right wrist vertical above elbow (90-deg bend)
    bent_res = classify_ref_arm_posture(coco_bent_right, layout="coco17")
    assert bent_res.posture == "vertical_raise"
    assert bent_res.signaling_arm == "right"
    assert bent_res.wrist_box_norm is not None


def test_detect_green_yellow_wristband_hsv() -> None:
    # Empty / invalid
    assert detect_green_yellow_wristband_hsv(np.zeros((0, 0, 3), dtype=np.uint8)).has_green_yellow_wristband is False
    assert detect_green_yellow_wristband_hsv(np.zeros((10, 10), dtype=np.uint8)).has_green_yellow_wristband is False

    # Pure green + yellow split band (IBJJF wristband)
    crop = np.zeros((20, 20, 3), dtype=np.uint8)
    crop[:10, :, :] = [20, 220, 40]  # vivid green
    crop[10:, :, :] = [245, 225, 20]  # vivid yellow
    res = detect_green_yellow_wristband_hsv(crop)
    assert res.has_green_yellow_wristband is True
    assert res.green_ratio > 0.4
    assert res.yellow_ratio > 0.4
    assert res.confidence > 0.5

    # Normalized float [0, 1] + PIL Image input + blue channel max branch
    blue_crop = np.zeros((16, 16, 3), dtype=np.float32)
    blue_crop[:, :, 2] = 0.9
    res_blue = detect_green_yellow_wristband_hsv(blue_crop)
    assert res_blue.has_green_yellow_wristband is False

    pil_img = Image.fromarray(crop)
    assert detect_green_yellow_wristband_hsv(pil_img).has_green_yellow_wristband is True


def test_mediapipe_optional_wrapper_absent_and_mocked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # When mediapipe is absent
    monkeypatch.setattr(rgd, "is_mediapipe_available", lambda: False)
    assert create_mediapipe_ref_detectors() == (None, None)

    # Exercise real is_mediapipe_available()
    monkeypatch.undo()
    assert isinstance(is_mediapipe_available(), bool)

    # Mock mediapipe module tree to verify wrapper execution end-to-end
    pose_file = tmp_path / "pose.task"
    hand_file = tmp_path / "hand.task"
    pose_file.write_bytes(b"fake")
    hand_file.write_bytes(b"fake")

    fake_mp = types.ModuleType("mediapipe")
    fake_mp.ImageFormat = types.SimpleNamespace(SRGB="SRGB")
    fake_mp.Image = lambda image_format, data: (image_format, data)

    fake_tasks = types.ModuleType("mediapipe.tasks")
    fake_python = types.ModuleType("mediapipe.tasks.python")
    fake_python.BaseOptions = lambda model_asset_path: {"path": model_asset_path}

    class _FakePoseLandmarker:
        @classmethod
        def create_from_options(cls, opts: Any) -> _FakePoseLandmarker:
            return cls()

        def detect(self, mp_img: Any) -> Any:
            return types.SimpleNamespace(pose_landmarks=[_make_pose_landmarks()])

    class _FakeHandLandmarker:
        @classmethod
        def create_from_options(cls, opts: Any) -> _FakeHandLandmarker:
            return cls()

        def detect(self, mp_img: Any) -> Any:
            return types.SimpleNamespace(hand_landmarks=[_make_hand_landmarks({"index", "middle"})])

    fake_vision = types.ModuleType("mediapipe.tasks.python.vision")
    fake_vision.PoseLandmarkerOptions = lambda **kw: kw
    fake_vision.HandLandmarkerOptions = lambda **kw: kw
    fake_vision.PoseLandmarker = _FakePoseLandmarker
    fake_vision.HandLandmarker = _FakeHandLandmarker

    fake_tasks.python = fake_python
    fake_python.vision = fake_vision
    fake_mp.tasks = fake_tasks

    monkeypatch.setattr(rgd, "is_mediapipe_available", lambda: True)
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", fake_tasks)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", fake_python)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python.vision", fake_vision)

    # With missing files -> (None, None)
    assert create_mediapipe_ref_detectors(
        pose_model_path=tmp_path / "missing_pose.task",
        hand_model_path=tmp_path / "missing_hand.task",
    ) == (None, None)
    # Auto-discovery helper returns (Path|None, Path|None)
    dp, dh = rgd._default_mediapipe_model_paths()
    assert dp is None or dp.is_file()
    assert dh is None or dh.is_file()
    # Multi-person referee selector picks upright standing person over horizontal grounded athlete
    assert rgd._select_standing_referee_pose([]) is None
    grounded = _make_pose_landmarks()
    for i in (11, 12, 23, 24):
        grounded[i] = types.SimpleNamespace(x=0.5, y=0.75, visibility=0.9)
    standing = _make_pose_landmarks()
    short_lms = [types.SimpleNamespace(x=0.5, y=0.5, visibility=0.9)]
    picked = rgd._select_standing_referee_pose([short_lms, grounded, standing])
    assert picked is standing
    assert rgd._select_standing_referee_pose([grounded]) is grounded

    pose_fn, hand_fn = create_mediapipe_ref_detectors(
        pose_model_path=pose_file,
        hand_model_path=hand_file,
    )
    assert pose_fn is not None and hand_fn is not None
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    assert pose_fn(frame) is not None
    assert hand_fn(frame) is not None


def test_sample_video_frames_rgb_and_scan_video_for_ref_gestures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    vid = tmp_path / "match.mp4"
    vid.write_bytes(b"fake_mp4")

    # Disabled mode must NEVER run
    assert scan_video_for_ref_gestures(vid, allow_referee_signals=False) == []

    # No pose detector when mediapipe absent -> []
    monkeypatch.setattr(rgd, "is_mediapipe_available", lambda: False)
    assert scan_video_for_ref_gestures(vid, allow_referee_signals=True) == []

    # _sample_video_frames_rgb: missing ffmpeg or non-zero exit or success
    monkeypatch.setattr(rgd, "find_media_binary", lambda name: None)
    assert rgd._sample_video_frames_rgb(vid, 1.0, 0.0, 5.0) == []

    monkeypatch.setattr(rgd, "find_media_binary", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        rgd.subprocess,
        "run",
        lambda *a, **kw: types.SimpleNamespace(returncode=1),
    )
    assert rgd._sample_video_frames_rgb(vid, 1.0, 0.0, 5.0) == []

    def _fake_ffmpeg_run(cmd: list[str], **kw: Any) -> Any:
        out_dir = Path(cmd[-1]).parent
        Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(out_dir / "frame_00001.jpg")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(rgd.subprocess, "run", _fake_ffmpeg_run)
    sampled = rgd._sample_video_frames_rgb(vid, 1.0, 5.0, 10.0)
    assert len(sampled) == 1 and sampled[0][0] == 5.0

    # End-to-end scan_video_for_ref_gestures with synthetic frames + detectors
    wb_anchor = RefWristbandAnchor(
        wristband_arm="right",
        wristband_athlete="A",
        bare_arm="left",
        bare_arm_athlete="B",
        confidence=0.95,
        source="metadata",
    )
    green_frame = np.full((64, 64, 3), [30, 220, 40], dtype=np.uint8)
    dark_frame = np.full((64, 64, 3), [25, 25, 30], dtype=np.uint8)

    # Empty sampler -> []
    assert (
        scan_video_for_ref_gestures(
            vid,
            wristband_anchor=wb_anchor,
            pose_detector=lambda f: None,
            frame_sampler=lambda *a: [],
        )
        == []
    )

    # Frame timeline covering: None pose, neutral, vertical 3-finger (twice for dedup),
    # vertical bare arm 2-finger, vertical with hand_detector returning None,
    # vertical with open 5-finger (NONE), horizontal advantage, crossed X-arms
    pose_seq: list[Any] = [
        None,
        _make_pose_landmarks(),  # neutral
        _make_pose_landmarks(right_wrist=(0.40, 0.15)),  # vertical right (wristband HSV)
        _make_pose_landmarks(right_wrist=(0.40, 0.15)),  # duplicate within 3s
        _make_pose_landmarks(left_wrist=(0.60, 0.15)),  # vertical left (bare)
        _make_pose_landmarks(left_wrist=(0.60, 0.15)),  # hand detector returns None
        _make_pose_landmarks(left_wrist=(0.60, 0.15)),  # 5 fingers -> NONE
        _make_pose_landmarks(right_wrist=(0.20, 0.40)),  # horizontal advantage
        _make_pose_landmarks(left_wrist=(0.45, 0.18), right_wrist=(0.55, 0.18)),  # X arms
    ]
    hand_seq: list[Any] = [
        _make_hand_landmarks({"index", "middle", "ring"}),  # 3 fingers
        _make_hand_landmarks({"index", "middle", "ring"}),  # 3 fingers (dedup)
        _make_hand_landmarks({"index", "middle"}),  # 2 fingers
        None,
        _make_hand_landmarks({"thumb", "index", "middle", "ring", "pinky"}),  # 5 -> NONE
    ]
    p_idx = {"i": 0}
    h_idx = {"i": 0}

    def _pose_det(_f: np.ndarray) -> Any:
        val = pose_seq[p_idx["i"]]
        p_idx["i"] += 1
        return val

    def _hand_det(_c: np.ndarray) -> Any:
        val = hand_seq[h_idx["i"]]
        h_idx["i"] += 1
        return val

    frames = [
        (1.0, dark_frame),
        (2.0, dark_frame),
        (10.0, green_frame),
        (11.0, green_frame),
        (20.0, dark_frame),
        (25.0, dark_frame),
        (30.0, dark_frame),
        (40.0, green_frame),
        (50.0, dark_frame),
    ]
    signals = scan_video_for_ref_gestures(
        vid,
        wristband_anchor=wb_anchor,
        pose_detector=_pose_det,
        hand_detector=_hand_det,
        frame_sampler=lambda *a: frames,
        dedup_window_sec=3.0,
    )
    assert [s.kind for s in signals] == [
        RefGestureKind.THREE_FINGERS_VERTICAL,
        RefGestureKind.TWO_FINGERS_VERTICAL,
        RefGestureKind.ARM_HORIZONTAL_ADVANTAGE,
        RefGestureKind.MATCH_END_X_ARMS,
    ]
    assert signals[0].assigned_actor == AthleteId.ATHLETE_A
    assert signals[0].signaling_arm == "wristband"
    assert signals[1].assigned_actor == AthleteId.ATHLETE_B
    assert signals[1].signaling_arm == "bare"
    assert signals[2].assigned_actor == AthleteId.ATHLETE_A

    # Also test vertical raise when hand_detector is None + dedup peak confidence replacement
    no_hand_signals = scan_video_for_ref_gestures(
        vid,
        pose_detector=lambda f: _make_pose_landmarks(right_wrist=(0.40, 0.15)),
        hand_detector=None,
        frame_sampler=lambda *a: [(1.0, dark_frame)],
    )
    assert no_hand_signals == []

    # Test dedup replacing lower confidence with higher confidence + posture without wrist_box_norm
    monkeypatch.setattr(
        rgd,
        "classify_ref_arm_posture",
        lambda _p: rgd.RefArmPostureResult(
            posture="horizontal_extend",
            signaling_arm="right",
            gesture_hint=RefGestureKind.ARM_HORIZONTAL_ADVANTAGE,
            wrist_box_norm=None,
            confidence=0.95 if _p[0].x > 0.5 else 0.70,
        ),
    )
    dedup_peak = scan_video_for_ref_gestures(
        vid,
        wristband_anchor=wb_anchor,
        pose_detector=lambda f: [_Lm(0.9 if f[0, 0, 0] > 0 else 0.1, 0.5)],
        frame_sampler=lambda *a: [(10.0, np.zeros((8, 8, 3), dtype=np.uint8)), (11.0, np.ones((8, 8, 3), dtype=np.uint8))],
    )
    assert len(dedup_peak) == 1
    assert dedup_peak[0].confidence == 0.95


def test_ground_referee_wristband_mapping_all_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    div_plain = MatchDivisionConfig(athlete_a_appearance="White Gi", athlete_b_appearance="Blue Gi")
    div_gy = MatchDivisionConfig(
        athlete_a_appearance="White Gi with Green/Yellow belt",
        athlete_b_appearance="White Gi",
    )

    # Disabled mode
    disabled = ground_referee_wristband_mapping(div_gy, allow_referee_signals=False)
    assert disabled.source == "disabled"
    assert disabled.is_locked is False

    # From identity_anchor
    id_card = IdentityAnchorCard(
        athlete_a_markers="White Gi",
        athlete_b_markers="White Gi (Green/Yellow)",
        green_yellow_athlete="B",
    )
    from_id = ground_referee_wristband_mapping(div_plain, identity_anchor=id_card)
    assert from_id.source == "identity_card"
    assert from_id.wristband_athlete == "B"
    assert from_id.bare_arm_athlete == "A"

    # From division metadata
    from_meta = ground_referee_wristband_mapping(div_gy)
    assert from_meta.source == "metadata"
    assert from_meta.wristband_athlete == "A"
    assert from_meta.bare_arm_athlete == "B"

    # Fallback without client
    no_client = ground_referee_wristband_mapping(div_plain)
    assert no_client.source == "fallback"
    assert no_client.is_locked is False

    # Vision fallback when frame extraction fails
    monkeypatch.setattr(rgd, "_extract_cropped_frame", lambda *a, **kw: None)
    no_frame = ground_referee_wristband_mapping(
        div_plain,
        video_path=tmp_path / "m.mp4",
        total_dur=120.0,
        model_id="gemini-4-neon",
        client=_DummyClient(),
        tmp_dir=tmp_path,
    )
    assert no_frame.source == "fallback"

    # Vision success (left wristband arm)
    monkeypatch.setattr(rgd, "_extract_cropped_frame", lambda *a, **kw: b"fake_jpeg")
    resp = {
        "outputs": [
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "wristband_arm": "left",
                        "wristband_athlete": "B",
                        "referee_attire": "black polo",
                        "confidence": 0.91,
                    }
                ),
            }
        ],
        "usage": {"total_input_tokens": 100, "total_output_tokens": 20, "total_thought_tokens": 5},
    }
    client = _DummyClient(response=resp)
    from_vision = ground_referee_wristband_mapping(
        div_plain,
        video_path=tmp_path / "m.mp4",
        total_dur=120.0,
        model_id="gemini-4-neon",
        client=client,
        tmp_dir=tmp_path,
    )
    assert from_vision.source == "vision"
    assert from_vision.wristband_arm == "left"
    assert from_vision.bare_arm == "right"
    assert from_vision.wristband_athlete == "B"
    assert from_vision.bare_arm_athlete == "A"
    assert from_vision.referee_attire == "black polo"
    assert from_vision.input_tokens == 100

    # Vision with unknown arm & gemma model (no thinking_level)
    resp_unknown = {
        "outputs": [
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "wristband_arm": "unknown",
                        "wristband_athlete": "unknown",
                        "referee_attire": "",
                        "confidence": 0.2,
                    }
                ),
            }
        ]
    }
    gemma_client = _DummyClient(response=resp_unknown)
    res_gemma = ground_referee_wristband_mapping(
        div_plain,
        video_path=tmp_path / "m.mp4",
        total_dur=120.0,
        model_id="gemma-4-26b",
        client=gemma_client,
        tmp_dir=tmp_path,
    )
    assert res_gemma.bare_arm == "unknown"
    assert res_gemma.confidence == 0.0
    assert "generation_config" not in gemma_client.interactions.calls[0]
    assert rgd._opposite_arm("right") == "left"

    # Vision exception fallback
    err_client = _DummyClient(error=RuntimeError("boom"))
    res_err = ground_referee_wristband_mapping(
        div_plain,
        video_path=tmp_path / "m.mp4",
        total_dur=120.0,
        model_id="gemini-4-neon",
        client=err_client,
        tmp_dir=tmp_path,
    )
    assert res_err.source == "fallback"


def test_prompt_builders_and_parse_ref_gesture_signal() -> None:
    locked = RefWristbandAnchor(
        wristband_arm="right",
        wristband_athlete="A",
        bare_arm="left",
        bare_arm_athlete="B",
        referee_attire="black suit",
    )
    div = MatchDivisionConfig()

    # Disabled mode returns empty strings and disabled signal
    assert format_ibjjf_ref_gesture_prompt_block(locked, allow_referee_signals=False) == ""
    assert (
        build_ref_gesture_var_prompt(
            start_sec=10.0,
            end_sec=30.0,
            candidate_actor=AthleteId.ATHLETE_A,
            candidate_kind=EventKind.GUARD_PASS,
            wristband_anchor=locked,
            allow_referee_signals=False,
        )
        == ""
    )
    dis_sig = parse_ref_gesture_signal({"gesture_kind": "three_fingers_vertical"}, allow_referee_signals=False)
    assert dis_sig.kind == RefGestureKind.NONE
    assert dis_sig.referee_visible is False

    # Enabled mode: locked vs unlocked
    locked_block = format_ibjjf_ref_gesture_prompt_block(locked, allow_referee_signals=True)
    assert "RIGHT arm (Green/Yellow wristband) = Athlete A" in locked_block
    assert "black suit" in locked_block
    assert "\u2014" not in locked_block

    unlocked_block = format_ibjjf_ref_gesture_prompt_block(None, allow_referee_signals=True)
    assert "UNLOCKED" in unlocked_block

    var_prompt = build_ref_gesture_var_prompt(
        start_sec=32.0,
        end_sec=52.0,
        candidate_actor=AthleteId.ATHLETE_B,
        candidate_kind=EventKind.MOUNT,
        wristband_anchor=locked,
        candidate_timestamp_sec=42.0,
        division=div,
        allow_referee_signals=True,
    )
    assert "[32.0s, 52.0s]" in var_prompt
    assert "Athlete B -> `mount` around global t=42.0s" in var_prompt
    assert "\u2014" not in var_prompt

    # Parse JSON string with wristband override
    parsed = parse_ref_gesture_signal(
        json.dumps(
            {
                "referee_visible": True,
                "gesture_kind": "four_fingers_vertical",
                "signaling_arm": "wristband",
                "assigned_actor": "B",  # overridden by locked wristband -> A
                "finger_count": 4,
                "gesture_timestamp_sec": 43.2,
                "confidence": 0.91,
                "notes": "clear 4 fingers",
            }
        ),
        wristband_anchor=locked,
    )
    assert parsed.kind == RefGestureKind.FOUR_FINGERS_VERTICAL
    assert parsed.assigned_actor == AthleteId.ATHLETE_A
    assert parsed.finger_count == 4

    # Parse invalid kind + referee not visible + actor fallback
    parsed_occ = parse_ref_gesture_signal(
        {
            "referee_visible": False,
            "gesture_kind": "not_a_real_gesture",
            "signaling_arm": "invalid_arm",
            "assigned_actor": "B",
            "finger_count": 99,
            "confidence": 0.5,
        }
    )
    assert parsed_occ.kind == RefGestureKind.REF_OCCLUDED
    assert parsed_occ.signaling_arm == "none"
    assert parsed_occ.assigned_actor == AthleteId.ATHLETE_B
    assert parsed_occ.finger_count is None


def test_reconcile_gesture_and_biomechanics_all_branches() -> None:
    locked = RefWristbandAnchor(
        wristband_arm="right",
        wristband_athlete="A",
        bare_arm="left",
        bare_arm_athlete="B",
        confidence=0.95,
        source="metadata",
    )
    gp = _make_event(actor=AthleteId.ATHLETE_A, kind=EventKind.GUARD_PASS, ts=40.0, hold=2.8, conf=0.80)
    sig_3 = RefGestureSignal(
        kind=RefGestureKind.THREE_FINGERS_VERTICAL,
        timestamp_sec=41.5,
        signaling_arm="wristband",
        finger_count=3,
        confidence=0.92,
    )

    # 1. Disabled mode NEVER fires
    r_dis = reconcile_gesture_and_biomechanics(gp, sig_3, wristband_anchor=locked, allow_referee_signals=False)
    assert r_dis.status == "referee_disabled"
    assert r_dis.used_referee_signal is False
    assert r_dis.event == gp

    # 2. Occluded / None / low-conf / inconsistent fingers / temporal mismatch fallbacks
    assert reconcile_gesture_and_biomechanics(gp, None).status == "biomechanics_fallback"
    assert (
        reconcile_gesture_and_biomechanics(
            gp, RefGestureSignal(kind=RefGestureKind.REF_OCCLUDED, referee_visible=False)
        ).status
        == "biomechanics_fallback"
    )
    assert (
        reconcile_gesture_and_biomechanics(
            gp, sig_3.model_copy(update={"confidence": 0.40})
        ).status
        == "biomechanics_fallback"
    )
    assert (
        reconcile_gesture_and_biomechanics(
            gp, sig_3.model_copy(update={"finger_count": 2})
        ).status
        == "biomechanics_fallback"
    )
    assert (
        reconcile_gesture_and_biomechanics(
            gp, sig_3.model_copy(update={"timestamp_sec": 70.0})
        ).status
        == "biomechanics_fallback"
    )

    # 3. Hand raise winner (resolved & unresolved)
    r_win = reconcile_gesture_and_biomechanics(
        None,
        RefGestureSignal(kind=RefGestureKind.HAND_RAISE_WINNER, signaling_arm="bare", confidence=0.9),
        wristband_anchor=locked,
    )
    assert r_win.status == "winner_declared"
    assert r_win.declared_winner == AthleteId.ATHLETE_B
    r_win_unk = reconcile_gesture_and_biomechanics(
        None,
        RefGestureSignal(kind=RefGestureKind.HAND_RAISE_WINNER, signaling_arm="none", confidence=0.9),
    )
    assert r_win_unk.declared_winner is None and r_win_unk.used_referee_signal is False

    # 4. Match end X-arms: corroborate sub, promote sub, fallback on non-terminal
    sub_ev = _make_event(kind=EventKind.SUBMISSION, ts=100.0, hold=0.0)
    x_sig = RefGestureSignal(
        kind=RefGestureKind.MATCH_END_X_ARMS,
        timestamp_sec=101.0,
        signaling_arm="wristband",
        confidence=0.94,
    )
    assert reconcile_gesture_and_biomechanics(sub_ev, x_sig, wristband_anchor=locked).status == "terminal_confirmed"
    r_x_prom = reconcile_gesture_and_biomechanics(None, x_sig, wristband_anchor=locked)
    assert r_x_prom.status == "terminal_confirmed"
    assert r_x_prom.event is not None and r_x_prom.event.kind == EventKind.SUBMISSION
    assert reconcile_gesture_and_biomechanics(gp, x_sig.model_copy(update={"timestamp_sec": 41.0})).status == "biomechanics_fallback"

    # 5. Horizontal advantage: downgrade points, corroborate, actor-correct, promote, fallback
    adv_sig = RefGestureSignal(
        kind=RefGestureKind.ARM_HORIZONTAL_ADVANTAGE,
        timestamp_sec=41.0,
        signaling_arm="bare",
        confidence=0.88,
    )
    r_down = reconcile_gesture_and_biomechanics(gp, adv_sig, wristband_anchor=locked)
    assert r_down.status == "downgraded_to_advantage"
    assert r_down.event is not None and r_down.event.kind == EventKind.ADVANTAGE
    assert r_down.event.actor == AthleteId.ATHLETE_B

    adv_ev = _make_event(actor=AthleteId.ATHLETE_A, kind=EventKind.ADVANTAGE, ts=40.0, hold=2.0)
    assert reconcile_gesture_and_biomechanics(adv_ev, adv_sig, wristband_anchor=locked).status == "actor_corrected"
    assert (
        reconcile_gesture_and_biomechanics(
            adv_ev, adv_sig.model_copy(update={"signaling_arm": "wristband"}), wristband_anchor=locked
        ).status
        == "corroborated"
    )
    r_adv_prom = reconcile_gesture_and_biomechanics(None, adv_sig, wristband_anchor=locked)
    assert r_adv_prom.status == "gesture_promoted" and r_adv_prom.event is not None
    assert reconcile_gesture_and_biomechanics(None, adv_sig.model_copy(update={"confidence": 0.70})).status == "biomechanics_fallback"
    assert reconcile_gesture_and_biomechanics(sub_ev.model_copy(update={"timestamp_sec": 40.0}), adv_sig).status == "biomechanics_fallback"

    # 6. Penalties: PENALTY_FIST & DOUBLE_STALLING
    pen_sig = RefGestureSignal(
        kind=RefGestureKind.PENALTY_FIST,
        timestamp_sec=41.0,
        signaling_arm="bare",
        confidence=0.86,
    )
    foul_ev = _make_event(actor=AthleteId.ATHLETE_A, kind=EventKind.MINOR_FOUL, ts=40.0, hold=0.0)
    assert reconcile_gesture_and_biomechanics(foul_ev, pen_sig, wristband_anchor=locked).status == "actor_corrected"
    assert (
        reconcile_gesture_and_biomechanics(
            foul_ev, pen_sig.model_copy(update={"signaling_arm": "wristband"}), wristband_anchor=locked
        ).status
        == "corroborated"
    )
    r_pen_prom = reconcile_gesture_and_biomechanics(None, pen_sig, wristband_anchor=locked)
    assert r_pen_prom.status == "gesture_promoted" and r_pen_prom.event.kind == EventKind.MINOR_FOUL
    assert reconcile_gesture_and_biomechanics(None, pen_sig.model_copy(update={"confidence": 0.70})).status == "biomechanics_fallback"
    assert reconcile_gesture_and_biomechanics(gp, pen_sig).status == "biomechanics_fallback"

    ds_sig = RefGestureSignal(kind=RefGestureKind.DOUBLE_STALLING, timestamp_sec=50.0, confidence=0.85)
    r_ds = reconcile_gesture_and_biomechanics(None, ds_sig)
    assert r_ds.status == "gesture_promoted" and r_ds.event.kind == EventKind.DOUBLE_STALLING

    # 7. Point gestures: corroborate, actor-correct, upgrade advantage, reconcile tier, promote, fallback
    r_corr = reconcile_gesture_and_biomechanics(gp, sig_3, wristband_anchor=locked)
    assert r_corr.status == "corroborated"
    assert r_corr.event is not None and r_corr.event.hold_duration_sec == 3.0

    r_act = reconcile_gesture_and_biomechanics(
        gp, sig_3.model_copy(update={"signaling_arm": "bare"}), wristband_anchor=locked
    )
    assert r_act.status == "actor_corrected"
    assert r_act.event is not None and r_act.event.actor == AthleteId.ATHLETE_B

    # Upgrade advantage -> back_control (4), mount (4), knee_on_belly (2), sweep (2), takedown (2)
    sig_4 = RefGestureSignal(
        kind=RefGestureKind.FOUR_FINGERS_VERTICAL,
        timestamp_sec=41.0,
        signaling_arm="wristband",
        finger_count=4,
        confidence=0.90,
    )
    r_up_back = reconcile_gesture_and_biomechanics(
        adv_ev.model_copy(update={"summary": "both hooks on back"}), sig_4, wristband_anchor=locked
    )
    assert r_up_back.status == "points_upgraded" and r_up_back.event.kind == EventKind.BACK_CONTROL
    r_up_mnt = reconcile_gesture_and_biomechanics(adv_ev, sig_4, wristband_anchor=locked)
    assert r_up_mnt.status == "points_upgraded" and r_up_mnt.event.kind == EventKind.MOUNT

    sig_2 = RefGestureSignal(
        kind=RefGestureKind.TWO_FINGERS_VERTICAL,
        timestamp_sec=41.0,
        signaling_arm="wristband",
        finger_count=2,
        confidence=0.90,
    )
    assert (
        reconcile_gesture_and_biomechanics(
            adv_ev.model_copy(update={"summary": "knee on belly"}), sig_2, wristband_anchor=locked
        ).event.kind
        == EventKind.KNEE_ON_BELLY
    )
    assert (
        reconcile_gesture_and_biomechanics(
            adv_ev.model_copy(update={"summary": "scissor sweep"}), sig_2, wristband_anchor=locked
        ).event.kind
        == EventKind.SWEEP
    )
    assert (
        reconcile_gesture_and_biomechanics(adv_ev, sig_2, wristband_anchor=locked).event.kind
        == EventKind.TAKEDOWN
    )

    # Reconcile different point tier (guard_pass 3 -> mount 4)
    r_tier = reconcile_gesture_and_biomechanics(gp, sig_4, wristband_anchor=locked)
    assert r_tier.status == "points_reconciled" and r_tier.event.kind == EventKind.MOUNT

    # Promote point event from None, and fallback when below promote_confidence
    r_pt_prom = reconcile_gesture_and_biomechanics(None, sig_3, wristband_anchor=locked)
    assert r_pt_prom.status == "gesture_promoted" and r_pt_prom.event.kind == EventKind.GUARD_PASS
    assert (
        reconcile_gesture_and_biomechanics(None, sig_3.model_copy(update={"confidence": 0.70})).status
        == "biomechanics_fallback"
    )
    assert (
        reconcile_gesture_and_biomechanics(gp, sig_4.model_copy(update={"confidence": 0.70})).status
        == "biomechanics_fallback"
    )
