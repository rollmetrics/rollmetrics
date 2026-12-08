"""Unit and integration tests for the ONNX YOLOX-Nano athlete pair tracker."""

from __future__ import annotations

import builtins
import math
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image
from rollmetrics.video import athlete_tracker as at


def _make_solid_rgb(
    w: int,
    h: int,
    bg: tuple[int, int, int] = (40, 95, 190),
) -> np.ndarray:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :] = bg
    return arr


def _paint_box(
    arr: np.ndarray,
    box: tuple[float, float, float, float],
    color: tuple[int, int, int],
) -> None:
    h, w = arr.shape[:2]
    x0 = max(0, min(w - 1, round(box[0] * w)))
    y0 = max(0, min(h - 1, round(box[1] * h)))
    x1 = max(x0 + 1, min(w, round(box[2] * w)))
    y1 = max(y0 + 1, min(h, round(box[3] * h)))
    arr[y0:y1, x0:x1] = color


def _encode_yolox_cell(
    out: np.ndarray,
    *,
    cx_416: float,
    cy_416: float,
    bw_416: float,
    bh_416: float,
    obj: float,
    cls_id: int,
    cls_score: float,
    stride: int = 32,
) -> None:
    """Writes a single decoded-equivalent box into a raw (1, 3549, 85) YOLOX grid tensor."""
    offset_map = {8: 0, 16: 52 * 52, 32: 52 * 52 + 26 * 26}
    gs = 416 // stride
    gx = max(0, min(gs - 1, int(cx_416 // stride)))
    gy = max(0, min(gs - 1, int(cy_416 // stride)))
    row = offset_map[stride] + gy * gs + gx
    out[0, row, 0] = (cx_416 / float(stride)) - gx
    out[0, row, 1] = (cy_416 / float(stride)) - gy
    out[0, row, 2] = math.log(max(1.0, bw_416) / float(stride))
    out[0, row, 3] = math.log(max(1.0, bh_416) / float(stride))
    out[0, row, 4] = obj
    out[0, row, 5 + cls_id] = cls_score


def test_is_onnx_tracker_available_bundled_model() -> None:
    assert at.YOLOX_NANO_PATH.is_file()
    assert at.YOLOX_NANO_PATH.stat().st_size > 1_000_000
    assert at.is_onnx_tracker_available() is True


def test_is_onnx_tracker_available_missing_model_and_import_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(at, "YOLOX_NANO_PATH", tmp_path / "missing.onnx")
    assert at.is_onnx_tracker_available() is False

    dummy = tmp_path / "dummy.onnx"
    dummy.write_bytes(b"onnx")
    monkeypatch.setattr(at, "YOLOX_NANO_PATH", dummy)

    real_import = builtins.__import__

    def _fail_ort(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "onnxruntime":
            raise ImportError("no onnxruntime")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    monkeypatch.setattr(builtins, "__import__", _fail_ort)
    assert at.is_onnx_tracker_available() is False


def test_get_onnx_session_missing_file_and_thread_safe_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(at, "YOLOX_NANO_PATH", tmp_path / "absent.onnx")
    with pytest.raises(FileNotFoundError):
        at._get_onnx_session()

    fake_model = tmp_path / "fake.onnx"
    fake_model.write_bytes(b"fake")
    monkeypatch.setattr(at, "YOLOX_NANO_PATH", fake_model)
    monkeypatch.setattr(at, "_SESSION_CACHE", {})

    created: list[object] = []

    class _FakeOptions:
        intra_op_num_threads = 0
        inter_op_num_threads = 0
        log_severity_level = 0

    class _FakeSession:
        def __init__(self, path: str, *, sess_options: Any, providers: list[str]) -> None:
            self.path = path
            self.sess_options = sess_options
            self.providers = providers
            created.append(self)

    fake_ort = MagicMock()
    fake_ort.SessionOptions = _FakeOptions
    fake_ort.InferenceSession = _FakeSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    results: list[Any] = []
    barrier = threading.Barrier(4)

    def _worker() -> None:
        barrier.wait()
        results.append(at._get_onnx_session())

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(created) == 1
    assert all(r is created[0] for r in results)
    assert created[0].providers == ["CPUExecutionProvider"]  # type: ignore[attr-defined]
    assert created[0].sess_options.intra_op_num_threads == 2  # type: ignore[attr-defined]


def test_nms_boxes_empty_single_and_overlap() -> None:
    assert at._nms_boxes(np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), 0.45) == []

    one_box = np.array([[0.1, 0.2, 0.4, 0.6]], dtype=np.float32)
    one_sc = np.array([0.9], dtype=np.float32)
    assert at._nms_boxes(one_box, one_sc, 0.45) == [0]

    boxes = np.array(
        [
            [0.10, 0.20, 0.40, 0.60],
            [0.11, 0.21, 0.41, 0.61],  # high IoU duplicate
            [0.60, 0.20, 0.85, 0.60],  # distinct person
        ],
        dtype=np.float32,
    )
    scores = np.array([0.85, 0.70, 0.78], dtype=np.float32)
    assert at._nms_boxes(boxes, scores, 0.45) == [0, 2]


def test_detect_persons_onnx_grid_decoding_nms_and_class_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = np.zeros((1, 3549, 85), dtype=np.float32)
    # 640x360 image -> letterbox ratio = 416 / 640 = 0.65 (resized 416x234)
    # Person 1 centered at (0.50, 0.50), w=0.20, h=0.40 -> in 416-space: cx=208, cy=117, bw=83.2, bh=93.6
    _encode_yolox_cell(raw, cx_416=208.0, cy_416=117.0, bw_416=83.2, bh_416=93.6, obj=0.90, cls_id=0, cls_score=0.90, stride=32)
    # Overlapping lower-score duplicate at stride 16 (should be suppressed by NMS)
    _encode_yolox_cell(raw, cx_416=210.0, cy_416=118.0, bw_416=82.0, bh_416=92.0, obj=0.75, cls_id=0, cls_score=0.80, stride=16)
    # Non-person class (class 2 = car) with high confidence (must be ignored)
    _encode_yolox_cell(raw, cx_416=80.0, cy_416=100.0, bw_416=60.0, bh_416=60.0, obj=0.95, cls_id=2, cls_score=0.95, stride=32)
    # Second distinct person on right
    _encode_yolox_cell(raw, cx_416=350.0, cy_416=130.0, bw_416=40.0, bh_416=80.0, obj=0.80, cls_id=0, cls_score=0.75, stride=32)
    # Below threshold person (0.4 * 0.4 = 0.16 < 0.25)
    _encode_yolox_cell(raw, cx_416=50.0, cy_416=180.0, bw_416=40.0, bh_416=60.0, obj=0.40, cls_id=0, cls_score=0.40, stride=32)

    fake_sess = MagicMock()
    inp_mock = MagicMock()
    inp_mock.name = "images"
    fake_sess.get_inputs.return_value = [inp_mock]
    fake_sess.run.return_value = [raw]
    monkeypatch.setattr(at, "_get_onnx_session", lambda: fake_sess)

    arr = _make_solid_rgb(640, 360)
    dets_arr = at.detect_persons_onnx(arr, score_thr=0.25, iou_thr=0.45)
    dets_pil = at.detect_persons_onnx(Image.fromarray(arr), score_thr=0.25, iou_thr=0.45)
    assert dets_arr == dets_pil
    assert len(dets_arr) == 2

    x0, y0, x1, y1, sc = dets_arr[0]
    assert abs(0.5 * (x0 + x1) - 0.50) < 0.015
    assert abs(0.5 * (y0 + y1) - 0.50) < 0.015
    assert abs((x1 - x0) - 0.20) < 0.015
    assert abs((y1 - y0) - 0.40) < 0.015
    assert abs(sc - 0.81) < 1e-4


def test_detect_persons_onnx_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    # Invalid / tiny inputs return empty without running session
    assert at.detect_persons_onnx(np.zeros((2, 2, 3), dtype=np.uint8)) == []
    assert at.detect_persons_onnx(np.zeros((10, 10), dtype=np.uint8)) == []
    assert at.detect_persons_onnx(Image.new("RGB", (3, 3))) == []

    fake_sess = MagicMock()
    inp_mock = MagicMock()
    inp_mock.name = "images"
    fake_sess.get_inputs.return_value = [inp_mock]
    monkeypatch.setattr(at, "_get_onnx_session", lambda: fake_sess)

    img = Image.new("RGB", (320, 180))

    # Empty output list
    fake_sess.run.return_value = []
    assert at.detect_persons_onnx(img) == []

    # Malformed 1D output
    fake_sess.run.return_value = [np.zeros((10,), dtype=np.float32)]
    assert at.detect_persons_onnx(img) == []

    # 6-column pre-decoded output with one valid box and one degenerate zero-area box
    out_6 = np.array(
        [
            [208.0, 117.0, 80.0, 80.0, 0.9, 0.9],
            [5.0, 5.0, 0.0, 0.0, 0.9, 0.9],
        ],
        dtype=np.float32,
    )
    fake_sess.run.return_value = [out_6]
    dets = at.detect_persons_onnx(img, score_thr=0.5)
    assert len(dets) == 1

    # All below threshold
    assert at.detect_persons_onnx(img, score_thr=0.95) == []

    # Only degenerate box passes threshold
    fake_sess.run.return_value = [np.array([[0.0, 0.0, 0.0, 0.0, 0.9, 0.9]], dtype=np.float32)]
    assert at.detect_persons_onnx(img, score_thr=0.5) == []


def test_detect_persons_onnx_real_model_smoke() -> None:
    arr = _make_solid_rgb(320, 180, bg=(120, 120, 120))
    dets = at.detect_persons_onnx(arr, score_thr=0.25, iou_thr=0.45)
    assert isinstance(dets, list)
    for x0, y0, x1, y1, sc in dets:
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0
        assert sc >= 0.25


def test_occluder_background_hist_and_gi_helpers() -> None:
    # Bottom-edge spectator head occluder
    assert at._is_edge_occluder((0.67, 0.42, 1.00, 0.99)) is True
    # Edge-touching large occluder
    assert at._is_edge_occluder((0.00, 0.10, 0.40, 0.80)) is True
    # Massive centered lens blocker
    assert at._is_edge_occluder((0.10, 0.10, 0.90, 0.80)) is True
    # Side-edge tall lens crosser
    assert at._is_edge_occluder((0.00, 0.15, 0.25, 0.85)) is True
    # Full vertical lens crosser
    assert at._is_edge_occluder((0.30, 0.01, 0.55, 0.96)) is True
    # Zoomed broadcast grappling pair NOT touching edges is kept
    assert at._is_edge_occluder((0.25, 0.24, 0.85, 0.78)) is False
    # Close-up gym mat athletes near bottom center (not corner) are kept
    assert at._is_edge_occluder((0.22, 0.45, 0.68, 0.98)) is False
    # Top-edge huge camera blocker is rejected
    assert at._is_edge_occluder((0.20, 0.00, 0.80, 0.50)) is True

    # Background crowd filters (16:9)
    ar_16_9 = 16.0 / 9.0
    assert at._is_background_crowd((0.20, 0.10, 0.30, 0.30), ar_16_9, strict=True) is True
    assert at._is_background_crowd((0.20, 0.35, 0.23, 0.52), ar_16_9, strict=True) is True
    assert at._is_background_crowd((0.40, 0.35, 0.55, 0.65), ar_16_9, strict=True) is False
    # Relaxed mode keeps flat-on-mat grappling pair (bh=0.12, bw=0.09, px_ar=0.75)
    assert at._is_background_crowd((0.48, 0.40, 0.57, 0.52), ar_16_9, strict=False) is False
    assert at._is_background_crowd((0.20, 0.10, 0.30, 0.28), ar_16_9, strict=False) is True
    assert at._is_background_crowd((0.20, 0.38, 0.24, 0.50), ar_16_9, strict=False) is True
    assert at._is_background_crowd((0.20, 0.34, 0.23, 0.52), ar_16_9, strict=False) is True

    # Color histograms
    img = _make_solid_rgb(160, 90, bg=(20, 40, 220))
    _paint_box(img, (0.30, 0.30, 0.70, 0.70), (245, 245, 245))
    h_white = at._compute_box_color_hist(img, (0.30, 0.30, 0.70, 0.70), inset=0.15)
    h_blue = at._compute_box_color_hist(img, (0.00, 0.00, 0.25, 0.25), inset=0.15)
    assert h_white.shape == (64,)
    assert abs(float(np.sum(h_white)) - 1.0) < 1e-5
    assert at._bhattacharyya(h_white, h_white) > 0.999
    assert at._bhattacharyya(h_white, h_blue) < 0.05

    # Tiny patch fallback to uniform histogram
    tiny = np.zeros((2, 2, 3), dtype=np.uint8)
    h_tiny = at._compute_box_color_hist(tiny, (0.4, 0.4, 0.45, 0.45), inset=0.15)
    assert abs(float(np.sum(h_tiny)) - 1.0) < 1e-5

    # Gi hint compatibility
    img_gi = _make_solid_rgb(160, 90, bg=(20, 20, 20))
    _paint_box(img_gi, (0.1, 0.1, 0.3, 0.5), (240, 240, 240))  # white
    _paint_box(img_gi, (0.4, 0.1, 0.6, 0.5), (30, 65, 210))    # blue
    _paint_box(img_gi, (0.7, 0.1, 0.9, 0.5), (25, 25, 25))     # black
    assert at._gi_hint_compatibility(img_gi, [(0.1, 0.1, 0.3, 0.5)], ("white", "")) > 0.9
    assert at._gi_hint_compatibility(img_gi, [(0.4, 0.1, 0.6, 0.5)], ("blue", "")) > 0.9
    assert at._gi_hint_compatibility(img_gi, [(0.7, 0.1, 0.9, 0.5)], ("black", "")) > 0.9
    assert at._gi_hint_compatibility(img_gi, [(0.1, 0.1, 0.3, 0.5)], ("purple", "")) == 0.5
    assert at._gi_hint_compatibility(img_gi, [], ("white", "blue")) == 0.5
    assert at._gi_hint_compatibility(tiny, [(0.4, 0.4, 0.45, 0.45)], ("white", "")) == 0.5


def test_build_match_athlete_profile_learns_athletes_and_referee(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(at, "is_onnx_tracker_available", lambda: True)

    def _fake_ffmpeg(cmd: list[str], **_kwargs: Any) -> Any:
        out_path = Path(cmd[-3])
        arr = _make_solid_rgb(320, 180, bg=(45, 95, 195))
        # Entangled white-gi athletes in center
        _paint_box(arr, (0.40, 0.40, 0.60, 0.65), (240, 240, 240))
        # Tall standing dark-suit referee on left
        _paint_box(arr, (0.18, 0.20, 0.25, 0.65), (22, 22, 25))
        # Bottom-right seated spectator occluder
        _paint_box(arr, (0.70, 0.45, 1.00, 0.99), (120, 110, 100))
        Image.fromarray(arr).save(out_path, format="JPEG")
        res = MagicMock()
        res.returncode = 0
        return res

    monkeypatch.setattr(subprocess, "run", _fake_ffmpeg)
    monkeypatch.setattr(
        at,
        "detect_persons_onnx",
        lambda _arr, **_kw: [
            (0.70, 0.45, 1.00, 0.99, 0.92),  # edge occluder
            (0.40, 0.40, 0.60, 0.65, 0.78),  # squat entangled athletes (px_ar=0.70)
            (0.18, 0.20, 0.25, 0.65, 0.88),  # isolated tall referee (px_ar=3.62)
            (0.85, 0.22, 0.88, 0.31, 0.50),  # tiny background crowd
        ],
    )

    prof = at.build_match_athlete_profile(
        tmp_path / "match.mp4",
        duration_sec=120.0,
        ffmpeg_bin="ffmpeg",
        tmp_dir=tmp_path,
        athlete_gi_colors=("White", "Blue"),
        n_samples=6,
    )
    assert prof is not None
    assert prof.gi_hints == ("white", "blue")
    assert prof.referee_hist is not None
    assert abs(float(np.sum(prof.athlete_hist)) - 1.0) < 1e-5
    assert abs(float(np.sum(prof.referee_hist)) - 1.0) < 1e-5
    # Athlete histogram is bright white while referee histogram is dark suit
    assert at._bhattacharyya(prof.athlete_hist, prof.referee_hist) < 0.35


def test_build_match_athlete_profile_pair_fallback_and_failure_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(at, "is_onnx_tracker_available", lambda: False)
    assert (
        at.build_match_athlete_profile(
            tmp_path / "m.mp4",
            duration_sec=60.0,
            ffmpeg_bin="ffmpeg",
            tmp_dir=tmp_path,
        )
        is None
    )

    monkeypatch.setattr(at, "is_onnx_tracker_available", lambda: True)
    assert (
        at.build_match_athlete_profile(
            tmp_path / "m.mp4",
            duration_sec=0.5,
            ffmpeg_bin="ffmpeg",
            tmp_dir=tmp_path,
        )
        is None
    )

    # Test closely-adjacent pair branch + identical-color referee rejection + ffmpeg fail on one sample
    call_idx = {"n": 0}

    def _fake_ffmpeg_pair(cmd: list[str], **_kwargs: Any) -> Any:
        call_idx["n"] += 1
        res = MagicMock()
        if call_idx["n"] == 1:
            res.returncode = 1
            return res
        out_path = Path(cmd[-3])
        arr = _make_solid_rgb(320, 180, bg=(240, 240, 240))
        Image.fromarray(arr).save(out_path, format="JPEG")
        res.returncode = 0
        return res

    monkeypatch.setattr(subprocess, "run", _fake_ffmpeg_pair)
    monkeypatch.setattr(
        at,
        "detect_persons_onnx",
        lambda _arr, **_kw: [
            (0.40, 0.25, 0.48, 0.70, 0.85),  # tall athlete A
            (0.50, 0.26, 0.58, 0.70, 0.84),  # tall athlete B (gap=0.02 < 0.08)
            (0.15, 0.20, 0.22, 0.68, 0.82),  # isolated tall figure with identical white color
            (0.80, 0.25, 0.88, 0.70, 0.70),  # far right wide-span pair rejected by uw > 0.55
        ],
    )
    prof = at.build_match_athlete_profile(
        tmp_path / "m.mp4",
        duration_sec=60.0,
        ffmpeg_bin="ffmpeg",
        tmp_dir=tmp_path,
        n_samples=4,
    )
    assert prof is not None
    # Identical white color referee is rejected by bhatt >= 0.985
    assert prof.referee_hist is None

    # Fallback path: no grapple or close pair, only isolated single standing person -> uses fallback_hists
    monkeypatch.setattr(
        at,
        "detect_persons_onnx",
        lambda _arr, **_kw: [(0.45, 0.22, 0.53, 0.68, 0.85)],
    )
    prof_fb = at.build_match_athlete_profile(
        tmp_path / "m.mp4",
        duration_sec=60.0,
        ffmpeg_bin="ffmpeg",
        tmp_dir=tmp_path,
        n_samples=3,
    )
    assert prof_fb is not None

    # Zero detections returns None
    monkeypatch.setattr(at, "detect_persons_onnx", lambda _arr, **_kw: [])
    assert (
        at.build_match_athlete_profile(
            tmp_path / "m.mp4",
            duration_sec=60.0,
            ffmpeg_bin="ffmpeg",
            tmp_dir=tmp_path,
            n_samples=3,
        )
        is None
    )


def test_candidate_scoring_rejects_referee_and_merges_grappling_pair() -> None:
    arr = _make_solid_rgb(320, 180, bg=(40, 90, 195))
    # Two overlapping grapplers: white gi on left, blue gi on right
    box_a = (0.32, 0.36, 0.50, 0.72)
    box_b = (0.46, 0.34, 0.64, 0.70)
    # Standing dark-suit referee nearby
    box_ref = (0.68, 0.18, 0.75, 0.70)
    # Top-edge clipped dark-suit referee
    box_top_ref = (0.10, 0.00, 0.18, 0.55)
    _paint_box(arr, box_a, (242, 242, 242))
    _paint_box(arr, box_b, (28, 70, 215))
    _paint_box(arr, box_ref, (20, 20, 22))
    _paint_box(arr, box_top_ref, (20, 20, 22))

    ha = at._compute_box_color_hist(arr, box_a)
    hb = at._compute_box_color_hist(arr, box_b)
    ath_hist = 0.5 * (ha + hb)
    ath_hist /= float(np.sum(ath_hist))
    ref_hist = at._compute_box_color_hist(arr, box_ref)
    profile = at.AthleteAppearanceProfile(
        athlete_hist=ath_hist,
        referee_hist=ref_hist,
        gi_hints=("white", "blue"),
    )

    dets = [
        (*box_ref, 0.94),
        (*box_top_ref, 0.90),
        (*box_a, 0.72),
        (*box_b, 0.74),
    ]
    cands = at._build_frame_candidates(arr, dets, profile)
    assert cands
    top = cands[0]
    assert top.kind == "pair"
    # Top candidate must be the union of box_a and box_b, excluding box_ref!
    assert abs(top.box[0] - box_a[0]) < 1e-4
    assert abs(top.box[2] - box_b[2]) < 1e-4

    # Also test profile=None branch and empty detections
    cands_noprof = at._build_frame_candidates(arr, dets, None)
    assert cands_noprof
    assert at._build_frame_candidates(arr, [], profile) == []


def test_viterbi_occlusion_bridging_opening_middle_and_trailing() -> None:
    assert at._solve_viterbi_track([]) is None
    assert at._solve_viterbi_track([[], []]) is None

    ath_0 = at._FrameCandidate(box=(0.40, 0.35, 0.60, 0.65), unary=5.5, kind="entangled")
    ath_1 = at._FrameCandidate(box=(0.42, 0.35, 0.62, 0.65), unary=5.5, kind="entangled")
    ath_4 = at._FrameCandidate(box=(0.48, 0.35, 0.68, 0.65), unary=5.5, kind="entangled")
    bystander = at._FrameCandidate(box=(0.86, 0.25, 0.93, 0.55), unary=1.2, kind="single")

    # Frame 0 has only a far-right weak bystander; frames 2-3 are occluded (empty); frame 5 is occluded
    seq = at._solve_viterbi_track(
        [
            [bystander],  # t=0: lookahead bridge should lock onto athlete instead of bystander!
            [ath_0],      # t=1: real
            [],           # t=2: occluded -> linearly interpolated
            [bystander],  # t=3: distracted by far-right bystander -> bridged!
            [ath_4],      # t=4: real
            [],           # t=5: trailing occlusion -> carried forward from t=4
        ]
    )
    assert seq is not None
    assert len(seq) == 6
    # Frame 0 stayed near athletes (~0.50), never jumped to bystander (~0.895)
    assert 0.45 <= 0.5 * (seq[0][0] + seq[0][2]) <= 0.55
    # Frame 2 interpolated between t=1 (cx=0.50) and t=4 (cx=0.58)
    cx2 = 0.5 * (seq[2][0] + seq[2][2])
    cx3 = 0.5 * (seq[3][0] + seq[3][2])
    assert 0.50 <= cx2 <= cx3 <= 0.58
    # Trailing frame 5 carried from t=4
    assert abs(seq[5][0] - ath_4.box[0]) < 1e-5

    # Also test frame 0 completely empty
    seq_empty0 = at._solve_viterbi_track([[], [ath_1]])
    assert seq_empty0 is not None
    assert abs(seq_empty0[0][0] - ath_1.box[0]) < 1e-5


def test_smart_crop_dims_full_height_vs_distant_zoom_and_aspects() -> None:
    # Medium-to-close on 1280x720 -> 9:16 defaults to FULL height 404x720
    med_boxes = [(0.35, 0.30, 0.63, 0.72)] * 5  # width=0.28 >= 0.24
    cw, ch = at._compute_smart_crop_dims(med_boxes, src_w=1280, src_h=720, fg_w=720, fg_h=1280)
    assert (cw, ch) == (404, 720)

    # Distant wide-angle tripod on 1280x720 -> 9:16 allows gentle zoom down to ch_norm >= 0.72
    dist_boxes = [(0.42, 0.38, 0.58, 0.60)] * 5  # width=0.16 < 0.24 and height=0.22 < 0.48
    cw_d, ch_d = at._compute_smart_crop_dims(dist_boxes, src_w=1280, src_h=720, fg_w=720, fg_h=1280)
    assert cw_d % 2 == 0 and ch_d % 2 == 0
    assert ch_d >= int(720 * 0.72) - 2
    assert ch_d < 720

    # Close-up wide-span grapple on 1280x720 -> 9:16 widens beyond 404x720 for ambient wide-fit
    wide_boxes = [(0.18, 0.42, 0.74, 0.94)] * 5  # width=0.56 > 0.42
    cw_w, ch_w = at._compute_smart_crop_dims(wide_boxes, src_w=1280, src_h=720, fg_w=720, fg_h=1280)
    assert cw_w > 404 and cw_w <= int(1280 * 0.84) + 2 and ch_w == 720

    # Landscape 16:9 output crop
    cw_16, ch_16 = at._compute_smart_crop_dims(med_boxes, src_w=1280, src_h=720, fg_w=1280, fg_h=720)
    assert cw_16 % 2 == 0 and ch_16 % 2 == 0
    assert 400 <= cw_16 <= 1280 and 220 <= ch_16 <= 720

    # Landscape wide tall box triggering ch_norm > 1.0 clamp
    tall_boxes = [(0.10, 0.05, 0.95, 0.98)] * 5
    cw_t, ch_t = at._compute_smart_crop_dims(tall_boxes, src_w=1280, src_h=720, fg_w=1280, fg_h=720)
    assert ch_t <= 720 and cw_t <= 1280

    # Portrait source to 9:16
    cw_p, ch_p = at._compute_smart_crop_dims(med_boxes, src_w=720, src_h=1280, fg_w=720, fg_h=1280)
    assert cw_p % 2 == 0 and ch_p % 2 == 0
    assert ch_p >= int(1280 * 0.72) - 2


def test_build_smooth_gimbal_path_deadband_smoothness_and_containment() -> None:
    assert at.build_smooth_gimbal_path([], [], cw_norm=0.316, ch_norm=1.0, dur_sec=8.0) == []

    # 1) Deadband steadiness under tiny detector jitter
    times = [0.4 * (i + 0.5) for i in range(16)]
    jitter_boxes = [
        (0.42 + (0.01 if i % 2 == 0 else -0.01), 0.35, 0.58 + (0.01 if i % 2 == 0 else -0.01), 0.65)
        for i in range(16)
    ]
    steady = at.build_smooth_gimbal_path(
        times,
        jitter_boxes,
        cw_norm=0.316,
        ch_norm=1.0,
        dur_sec=6.4,
    )
    assert steady[0][0] == 0.0
    assert abs(steady[-1][0] - 6.4) < 1e-3
    xs = [p[1] for p in steady]
    assert max(xs) - min(xs) < 0.015

    # 2) Smooth pan across the mat: verify velocity & strict containment
    pan_times = [0.4 * i for i in range(20)]
    pan_boxes = [
        (0.20 + 0.025 * i, 0.35, 0.36 + 0.025 * i, 0.62)
        for i in range(20)
    ]
    path = at.build_smooth_gimbal_path(
        pan_times,
        pan_boxes,
        cw_norm=0.316,
        ch_norm=0.76,
        dur_sec=7.6,
        max_pan_speed=0.16,
    )
    assert path[0][0] == 0.0
    assert abs(path[-1][0] - 7.6) < 1e-3
    # Every frame keeps the padded box inside crop bounds
    # Internal knot indices correspond to pan_times (anchor 0.0 coincides with pan_times[0]=0.0)
    for i, box in enumerate(pan_boxes):
        _t, cx, cy = path[i]
        assert cx - 0.158 <= box[0] + 1e-3
        assert cx + 0.158 >= box[2] - 1e-3
        assert cy - 0.38 <= box[1] + 1e-3
        assert cy + 0.38 >= box[3] - 1e-3
        # Zoomed crop stays grounded on athletes rather than pushing top edge into empty ceiling
        assert cy - 0.38 >= 0.08

    # 3) Athletes wider than crop box -> gracefully centers on box midpoint
    wide_boxes = [(0.15, 0.10, 0.85, 0.90)] * 4
    wide_path = at.build_smooth_gimbal_path(
        [0.5, 1.5, 2.5, 3.5],
        wide_boxes,
        cw_norm=0.316,
        ch_norm=0.72,
        dur_sec=4.0,
    )
    assert all(abs(p[1] - 0.50) < 0.02 for p in wide_path)

    # Edge helper coverage: single-element smooth and velocity limit
    one = np.array([0.5], dtype=np.float64)
    assert at._gaussian_smooth_1d(one, sigma=1.6).tolist() == [0.5]
    assert at._velocity_limit_symmetric([0.0], one, max_speed=0.16).tolist() == [0.5]

    # Sharp step up then step down exercises both positive and negative velocity clamping
    step_times = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0]
    step_vals = np.array([0.20, 0.20, 0.80, 0.80, 0.20, 0.20], dtype=np.float64)
    limited = at._velocity_limit_symmetric(step_times, step_vals, max_speed=0.15)
    for i in range(len(step_times) - 1):
        speed = abs(float(limited[i + 1] - limited[i])) / 0.4
        assert speed <= 0.15 + 1e-6

    # Vertical movement outside deadband on zoomed crop exercises hold_cy pan branch
    v_boxes = [
        (0.42, 0.20, 0.58, 0.40),
        (0.42, 0.48, 0.58, 0.72),
        (0.42, 0.22, 0.58, 0.44),
    ]
    v_path = at.build_smooth_gimbal_path(
        [0.4, 0.8, 1.2],
        v_boxes,
        cw_norm=0.316,
        ch_norm=0.72,
        dur_sec=1.6,
        deadband=0.02,
    )
    assert len(v_path) >= 4


def test_additional_edge_branches_profile_candidates_and_crop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 16:9 crop on 4:3 source where cw_norm * src_ar / fg_ar > 1.0 triggers ch_norm=1.0 clamp
    boxes = [(0.10, 0.10, 0.90, 0.90)] * 4
    cw, ch = at._compute_smart_crop_dims(boxes, src_w=800, src_h=600, fg_w=600, fg_h=500)
    assert ch == 600 and cw <= 800

    # Candidate pruning: tall pair with wide span (>0.62), depth mismatch (>0.16), top-clipped member,
    # and mid-aspect entangled box matching referee color (px_ar in [1.65, 1.90])
    arr = _make_solid_rgb(320, 180, bg=(40, 90, 195))
    _paint_box(arr, (0.05, 0.35, 0.35, 0.75), (25, 25, 25))
    _paint_box(arr, (0.38, 0.35, 0.72, 0.75), (240, 240, 240))
    _paint_box(arr, (0.45, 0.30, 0.57, 0.68), (25, 25, 25))  # px_ar = 1.78
    _paint_box(arr, (0.50, 0.00, 0.58, 0.55), (25, 25, 25))  # top-clipped tall
    _paint_box(arr, (0.60, 0.55, 0.70, 0.90), (240, 240, 240))  # depth mismatch with 0.68
    h_ref = at._compute_box_color_hist(arr, (0.05, 0.35, 0.35, 0.75))
    h_ath = at._compute_box_color_hist(arr, (0.38, 0.35, 0.72, 0.75))
    prof = at.AthleteAppearanceProfile(athlete_hist=h_ath, referee_hist=h_ref)
    dets = [
        (0.05, 0.35, 0.35, 0.75, 0.8),
        (0.38, 0.35, 0.72, 0.75, 0.8),
        (0.45, 0.30, 0.57, 0.68, 0.7),
        (0.50, 0.00, 0.58, 0.55, 0.7),
        (0.60, 0.55, 0.70, 0.90, 0.7),
    ]
    cands = at._build_frame_candidates(arr, dets, prof)
    assert cands

    # Profile with very short duration (~1.2s) and overlapping tall standing boxes (non-isolated ref)
    monkeypatch.setattr(at, "is_onnx_tracker_available", lambda: True)

    def _fake_short_ffmpeg(cmd: list[str], **_kwargs: Any) -> Any:
        out_path = Path(cmd[-3])
        if out_path.name.endswith("00.jpg"):
            out_path.write_bytes(b"corrupted-not-jpeg")
        else:
            Image.fromarray(arr).save(out_path, format="JPEG")
        res = MagicMock()
        res.returncode = 0
        return res

    monkeypatch.setattr(subprocess, "run", _fake_short_ffmpeg)
    monkeypatch.setattr(
        at,
        "detect_persons_onnx",
        lambda _a, **_k: [
            (0.05, 0.25, 0.38, 0.70, 0.8),  # overlaps next; wide union > 0.55 with right box
            (0.41, 0.25, 0.65, 0.70, 0.8),  # gap=0.03 < 0.08, union width=0.60 > 0.55
            (0.18, 0.20, 0.24, 0.65, 0.8),  # tall but overlaps first box (not isolated!)
            (0.80, 0.25, 0.88, 0.62, 0.8),  # tall (px_ar=2.60) isolated without grapple
        ],
    )
    short_prof = at.build_match_athlete_profile(
        tmp_path / "short.mp4",
        duration_sec=1.2,
        ffmpeg_bin="ffmpeg",
        tmp_dir=tmp_path,
        n_samples=3,
    )
    assert short_prof is not None

    # Corrupted JPEG in track_athletes_onnx is skipped gracefully while remaining frames track
    def _corrupt_one_ffmpeg(cmd: list[str], **_kwargs: Any) -> Any:
        pattern_str = cmd[-3]
        Path(pattern_str.replace("%03d", "001")).write_bytes(b"not-a-jpeg")
        Image.fromarray(arr).save(Path(pattern_str.replace("%03d", "002")), format="JPEG")
        Image.fromarray(arr).save(Path(pattern_str.replace("%03d", "003")), format="JPEG")
        res = MagicMock()
        res.returncode = 0
        return res

    monkeypatch.setattr(subprocess, "run", _corrupt_one_ffmpeg)
    monkeypatch.setattr(
        at,
        "detect_persons_onnx",
        lambda _a, **_k: [(0.35, 0.35, 0.60, 0.65, 0.85)],
    )
    trk = at.track_athletes_onnx(
        tmp_path / "short.mp4",
        start_sec=0.0,
        dur_sec=2.0,
        ffmpeg_bin="ffmpeg",
        tmp_dir=tmp_path,
        clip_idx=9,
        profile=short_prof,
        src_w=1280,
        src_h=720,
        fg_w=720,
        fg_h=1280,
    )
    assert trk is not None


def test_track_athletes_onnx_end_to_end_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Synthesize a real 3.0s 1280x720 MP4 via ffmpeg so ffmpeg extraction runs end-to-end
    clip_mp4 = tmp_path / "synthetic_match.mp4"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x2B59C3:s=1280x720:r=15:d=3.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(clip_mp4),
            "-loglevel",
            "error",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and clip_mp4.is_file()

    # Mock detections with moving white-gi athletes, a standing dark referee, and a 1-frame occlusion
    call_count = {"n": 0}

    def _mock_detect(_arr: Any, **_kw: Any) -> list[tuple[float, float, float, float, float]]:
        idx = call_count["n"]
        call_count["n"] += 1
        if idx == 3:
            # Brief 1-frame occlusion: only bottom-edge spectator head visible
            return [(0.68, 0.42, 1.00, 0.99, 0.90)]
        shift = 0.015 * idx
        return [
            (0.35 + shift, 0.35, 0.55 + shift, 0.65, 0.78),  # entangled athletes
            (0.15, 0.18, 0.22, 0.65, 0.88),                  # standing referee
        ]

    monkeypatch.setattr(at, "detect_persons_onnx", _mock_detect)
    profile = at.AthleteAppearanceProfile(
        athlete_hist=np.full(64, 1.0 / 64.0, dtype=np.float32),
        referee_hist=None,
        gi_hints=("white", "blue"),
    )

    result = at.track_athletes_onnx(
        clip_mp4,
        start_sec=0.0,
        dur_sec=3.0,
        ffmpeg_bin="ffmpeg",
        tmp_dir=tmp_path,
        clip_idx=1,
        profile=profile,
        src_w=1280,
        src_h=720,
        fg_w=720,
        fg_h=1280,
    )
    assert result is not None
    (cw, ch, cx_px, cy_px), traj = result
    assert (cw, ch) == (404, 720)
    assert 0 <= cx_px <= 1280 - cw
    assert 0 <= cy_px <= 720 - ch
    assert traj[0][0] == 0.0
    assert abs(traj[-1][0] - 3.0) < 1e-3

    # Fallback: zero valid detections across clip returns None
    monkeypatch.setattr(at, "detect_persons_onnx", lambda _arr, **_kw: [])
    assert (
        at.track_athletes_onnx(
            clip_mp4,
            start_sec=0.0,
            dur_sec=3.0,
            ffmpeg_bin="ffmpeg",
            tmp_dir=tmp_path,
            clip_idx=2,
            profile=None,
            src_w=1280,
            src_h=720,
            fg_w=720,
            fg_h=1280,
        )
        is None
    )

    # Fallback: invalid dur/dims
    assert (
        at.track_athletes_onnx(
            clip_mp4,
            start_sec=0.0,
            dur_sec=0.1,
            ffmpeg_bin="ffmpeg",
            tmp_dir=tmp_path,
            clip_idx=3,
            profile=None,
            src_w=1280,
            src_h=720,
            fg_w=720,
            fg_h=1280,
        )
        is None
    )

    # Fallback: ffmpeg fails
    assert (
        at.track_athletes_onnx(
            tmp_path / "does_not_exist.mp4",
            start_sec=0.0,
            dur_sec=3.0,
            ffmpeg_bin="ffmpeg",
            tmp_dir=tmp_path,
            clip_idx=4,
            profile=None,
            src_w=1280,
            src_h=720,
            fg_w=720,
            fg_h=1280,
        )
        is None
    )

    # Fallback: fewer than 2 extracted frames
    def _one_frame_ffmpeg(cmd: list[str], **_kwargs: Any) -> Any:
        pattern_str = cmd[-3]
        out1 = Path(pattern_str.replace("%03d", "001"))
        Image.new("RGB", (320, 180)).save(out1, format="JPEG")
        res = MagicMock()
        res.returncode = 0
        return res

    monkeypatch.setattr(subprocess, "run", _one_frame_ffmpeg)
    assert (
        at.track_athletes_onnx(
            clip_mp4,
            start_sec=0.0,
            dur_sec=3.0,
            ffmpeg_bin="ffmpeg",
            tmp_dir=tmp_path,
            clip_idx=5,
            profile=None,
            src_w=1280,
            src_h=720,
            fg_w=720,
            fg_h=1280,
        )
        is None
    )

    # Fallback: ONNX unavailable
    monkeypatch.setattr(at, "is_onnx_tracker_available", lambda: False)
    assert (
        at.track_athletes_onnx(
            clip_mp4,
            start_sec=0.0,
            dur_sec=3.0,
            ffmpeg_bin="ffmpeg",
            tmp_dir=tmp_path,
            clip_idx=6,
            profile=None,
            src_w=1280,
            src_h=720,
            fg_w=720,
            fg_h=1280,
        )
        is None
    )
