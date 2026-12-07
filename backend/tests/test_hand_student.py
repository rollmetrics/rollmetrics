"""Tests for the pure-CV student hand-signal classifier and its wiring into the streaming cascade."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from rollmetrics.video.hand_student import (
    STUDENT_ADVANTAGE_KIND,
    HandStudentClassifier,
    StudentHandVote,
    build_student_hand_crop,
    calibrated_thresholds_ok,
    hand_center_and_span,
    load_hand_student_from_env,
    preprocess_batch,
)
from rollmetrics.video.streaming_state_cascade import (
    IBJJF_GESTURE_CLASSES,
    CausalIBJJFGestureHead,
    extract_ibjjf_rulebook_features,
    run_streaming_state_cascade_on_clip,
)

TWO, THREE, FOUR = [0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]
SIG_POINTS = [0.9, 0.03, 0.02, 0.03, 0.02]
SIG_ADV = [0.05, 0.85, 0.02, 0.05, 0.03]
SIG_OTHER = [0.05, 0.05, 0.02, 0.85, 0.03]
SIG_UNSURE = [0.4, 0.3, 0.1, 0.1, 0.1]


def _ref_kp133(*, hand_conf: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
    """Referee with the right forearm raised vertically; 5 confident right-hand keypoints around the wrist."""
    kp = np.zeros((133, 2), dtype=np.float32)
    sc = np.ones(133, dtype=np.float32) * 0.9
    kp[0] = [100.0, 50.0]
    kp[5], kp[6] = [80.0, 80.0], [120.0, 80.0]
    kp[11], kp[12] = [85.0, 150.0], [115.0, 150.0]
    kp[7], kp[9] = [75.0, 115.0], [75.0, 145.0]
    kp[8], kp[10] = [145.0, 75.0], [145.0, 25.0]
    sc[91:133] = 0.0
    for j, (dx, dy) in enumerate([(-6, -2), (-3, -10), (0, -12), (3, -10), (6, -4)]):
        kp[112 + j] = [145.0 + dx, 20.0 + dy]
        sc[112 + j] = hand_conf
    return kp, sc


def test_hand_center_and_span_and_wrist_fallback() -> None:
    kp, sc = _ref_kp133()
    c, span = hand_center_and_span(kp, sc, "right")
    assert c is not None and span == pytest.approx(12.0)
    assert c[0] == pytest.approx(145.0)
    kp2, sc2 = _ref_kp133(hand_conf=0.1)
    c2, span2 = hand_center_and_span(kp2, sc2, "right")
    assert span2 is None and c2 is not None
    assert c2[1] < kp2[10, 1]  # extrapolated past the wrist, away from the elbow
    sc2[[8, 10]] = 0.0
    assert hand_center_and_span(kp2, sc2, "right") == (None, None)


def test_build_student_hand_crop_matches_training_tile_geometry() -> None:
    frame = np.full((480, 640, 3), 40, np.uint8)
    cv2.rectangle(frame, (310, 230), (330, 250), (255, 255, 255), -1)  # 20 px bright hand at (320, 240)
    tile = build_student_hand_crop(frame, (320.0, 240.0), 2.6 * 20)
    assert tile.shape == (224, 224, 3) and tile.dtype == np.uint8
    assert tile[112, 112].mean() > 200 and tile[5, 5].mean() < 120
    edge = build_student_hand_crop(frame, (2.0, 2.0), 30)  # min side 56, padded with black off-frame
    assert edge.shape == (224, 224, 3) and edge[:60, :60].mean() < 5
    x = preprocess_batch([tile, edge])
    assert x.shape == (2, 3, 224, 224) and x.dtype == np.float32


def test_student_vote_points_override_and_warmup() -> None:
    v = StudentHandVote(value_threshold=0.8, nonpoints_threshold=0.6)
    v._maybe_reset(10.0, "right")
    d1 = v.update(np.array(THREE), np.array(SIG_POINTS), "penalty_fist")
    assert d1.reason == "warmup" and d1.mp_kind == "penalty_fist" and not d1.applied
    d2 = v.update(np.array(THREE), np.array(SIG_POINTS), "penalty_fist")
    assert d2.applied and d2.mp_kind == "three_fingers_vertical" and not d2.suppress_points
    v._maybe_reset(10.5, "right")
    d3 = v.update(np.array(FOUR), np.array(SIG_POINTS), None)  # running mean of 3 frames: 0.633 < 0.8
    assert d3.reason == "abstain" and d3.mp_kind is None
    assert v.stats["points_override"] == 1


def test_student_vote_suppresses_non_points_and_resets_on_gap() -> None:
    v = StudentHandVote(value_threshold=0.8, nonpoints_threshold=0.6, min_frames=1)
    v._maybe_reset(1.0, "right")
    d = v.update(np.array(TWO), np.array(SIG_ADV), "two_fingers_vertical")
    assert d.suppress_points and d.mp_kind == STUDENT_ADVANTAGE_KIND
    v._maybe_reset(3.0, "right")  # > gap_sec: new raise episode, old frames dropped
    d = v.update(np.array(TWO), np.array(SIG_OTHER), "two_fingers_vertical")
    assert d.suppress_points and d.mp_kind is None and d.n_frames == 1
    v._maybe_reset(5.0, "right")
    assert v.stats["episodes"] == 3
    d = v.update(np.array([0.5, 0.3, 0.2]), np.array(SIG_UNSURE), "two_fingers_vertical")
    assert d.reason == "abstain" and d.mp_kind == "two_fingers_vertical" and not d.suppress_points
    v._maybe_reset(5.2, "left")  # arm switch also starts a new episode
    assert v.stats["episodes"] == 4
    d = v.update(np.array([0.5, 0.3, 0.2]), np.array(SIG_POINTS), "point_deduction")
    assert d.reason == "drop_mp_nonpoints" and d.mp_kind is None


def test_student_vote_unusable_abstains_by_default() -> None:
    sig_unusable = np.array([0.05, 0.02, 0.01, 0.02, 0.9])
    v = StudentHandVote(min_frames=1)
    v._maybe_reset(1.0, "right")
    d = v.update(np.array(TWO), sig_unusable, "two_fingers_vertical")
    assert d.reason == "abstain" and d.mp_kind == "two_fingers_vertical" and not d.suppress_points
    strict = StudentHandVote(min_frames=1, abstain_signals=frozenset())
    strict._maybe_reset(1.0, "right")
    d = strict.update(np.array(TWO), sig_unusable, "two_fingers_vertical")
    assert d.suppress_points and d.reason == "suppress_unusable"


def test_gesture_head_student_kinds_and_suppression() -> None:
    kp, sc = _ref_kp133(hand_conf=0.1)
    feats = extract_ibjjf_rulebook_features(kp, sc)
    base = CausalIBJJFGestureHead()._frame_logits(feats)
    three = CausalIBJJFGestureHead()._frame_logits(feats, mp_kind="three_fingers_vertical")
    assert int(np.argmax(three)) == IBJJF_GESTURE_CLASSES.index("3_PTS")
    sup = CausalIBJJFGestureHead()._frame_logits(feats, mp_kind=STUDENT_ADVANTAGE_KIND, suppress_points=True)
    assert np.all(sup[1:4] < base[1:4] - 3.9)
    assert int(np.argmax(sup)) == IBJJF_GESTURE_CLASSES.index("ADVANTAGE")


# ---- end-to-end cascade with stubbed models -------------------------------------------------------------


class _Arr:
    def __init__(self, a: np.ndarray) -> None:
        self.a = a

    def cpu(self) -> _Arr:
        return self

    def int(self) -> _Arr:
        return _Arr(self.a.astype(int))

    def numpy(self) -> np.ndarray:
        return self.a


class _Boxes:
    def __init__(self, xyxy: np.ndarray, ids: list[int]) -> None:
        self.xyxy = _Arr(xyxy)
        self.id = _Arr(np.array(ids))


class _Res:
    def __init__(self) -> None:
        # referee (tall) + two athletes (wide)
        self.boxes = _Boxes(np.array([[150, 20, 190, 180], [20, 160, 120, 220], [200, 160, 300, 220]], float), [1, 2, 3])
        self.masks = None


class _Yolo:
    predictor = None

    def track(self, bgr: np.ndarray, **kw: Any) -> list[_Res]:
        return [_Res()]


class _Rtmw:
    def pose_model(self, img: np.ndarray, bboxes: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
        kp, sc = _ref_kp133()
        return kp[None], sc[None]


class _Body:
    def pose_model(self, img: np.ndarray, bboxes: list[list[float]]) -> tuple[list[Any], list[Any]]:
        return [], []


class _StubStudent:
    value_threshold = 0.8
    nonpoints_threshold = 0.6
    backend = "stub"

    def __init__(self, pv: list[float], ps: list[float]) -> None:
        self.pv, self.ps = np.array([pv], np.float32), np.array([ps], np.float32)
        self.tiles: list[np.ndarray] = []
        self.last_clip_stats: dict[str, Any] = {}

    def predict(self, tiles: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        self.tiles.extend(tiles)
        return self.pv, self.ps


def _clip(tmp_path: Path, n: int = 60) -> Path:
    p = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 240))
    for _ in range(n):
        w.write(np.full((240, 320, 3), 128, np.uint8))
    w.release()
    return p


def _run(clip: Path, student: Any | None) -> Any:
    return run_streaming_state_cascade_on_clip(
        clip, yolo_seg=_Yolo(), rtmw_wholebody=_Rtmw(), rtmpose_body=_Body(), mp_hand=None, target_fps=6.0,
        hand_student=student,
    )


def test_cascade_student_off_reproduces_and_suppression_blocks_points(tmp_path: Path) -> None:
    clip = _clip(tmp_path)
    base = _run(clip, None)
    assert base.pts_right + base.pts_left == 2  # rule head alone reads the raised arm as +2
    assert [e.kind for e in base.events] == ["two_fingers_vertical"]
    again = _run(clip, None)
    assert (again.pts_right, again.pts_left, len(again.events)) == (base.pts_right, base.pts_left, len(base.events))

    adv = _StubStudent(TWO, SIG_ADV)
    tal = _run(clip, adv)
    assert tal.pts_right + tal.pts_left == 0
    assert tal.adv_right + tal.adv_left >= 1
    assert adv.tiles and all(t.shape == (224, 224, 3) for t in adv.tiles)
    assert adv.last_clip_stats["suppress"] >= 1 and adv.last_clip_stats["crops"] == len(adv.tiles)

    pts = _StubStudent(TWO, SIG_POINTS)
    tal2 = _run(clip, pts)
    assert tal2.pts_right + tal2.pts_left == 2 and pts.last_clip_stats["points_override"] >= 1
    assert "baseline" not in pts.last_clip_stats

    shadow = _StubStudent(TWO, SIG_ADV)
    shadow.shadow_baseline = True
    tal3 = _run(clip, shadow)
    b = shadow.last_clip_stats["baseline"]
    assert tal3.pts_right + tal3.pts_left == 0
    assert (b["pts_right"], b["pts_left"]) == (base.pts_right, base.pts_left)
    assert [e["kind"] for e in b["events"]] == ["two_fingers_vertical"]


def test_load_hand_student_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ROLLMETRICS_HAND_STUDENT", raising=False)
    assert load_hand_student_from_env(tmp_path) is None
    monkeypatch.setenv("ROLLMETRICS_HAND_STUDENT", "1")
    with pytest.raises(FileNotFoundError):
        load_hand_student_from_env(tmp_path)


def test_calibrated_thresholds_ok() -> None:
    assert calibrated_thresholds_ok({"value_threshold": 0.8, "nonpoints_threshold": 0.55})
    assert not calibrated_thresholds_ok({"value_threshold": 1.0, "nonpoints_threshold": 0.55})
    assert not calibrated_thresholds_ok({})


def test_classifier_dump_and_onnx_like_session(tmp_path: Path) -> None:
    clf = HandStudentClassifier.__new__(HandStudentClassifier)

    class _Sess:
        def run(self, _names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            n = feed["pixels"].shape[0]
            return [np.tile([[0.0, 3.0, 0.0]], (n, 1)), np.tile([[4.0, 0.0, 0.0, 0.0, 0.0]], (n, 1))]

    clf._sess, clf.dump_dir = _Sess(), None
    tile = np.zeros((224, 224, 3), np.uint8)
    pv, ps = clf.predict([tile, tile])
    assert pv.shape == (2, 3) and int(pv[0].argmax()) == 1 and ps[1].sum() == pytest.approx(1.0)
    v = StudentHandVote(min_frames=1)
    dec = v.update(pv[0], ps[0], None)
    clf.dump(tile, 12.5, "right", pv[0], ps[0], dec)  # no-op without a dump dir
    clf.dump_dir = tmp_path / "dump"
    clf.dump(tile, 12.5, "right", pv[0], ps[0], dec)
    rec = (clf.dump_dir / "student.jsonl").read_text().strip()
    assert '"reason": "points_value"' in rec and (clf.dump_dir / "00012.50_right.jpg").is_file()
