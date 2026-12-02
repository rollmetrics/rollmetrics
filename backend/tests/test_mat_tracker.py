"""Offline unit and synthetic-video tests for dynamic mat tracking, dimming, and referee modes."""

from __future__ import annotations

import json
import subprocess
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw
from rollmetrics.video import mat_tracker as mt
from rollmetrics.video.ingest import resolve_binary


def _write_synthetic_match_mp4(
    out_path: Path,
    *,
    width: int = 640,
    height: int = 360,
    fps: int = 8,
    duration_sec: float = 2.0,
    static: bool = False,
    ref_on_far_left: bool = True,
) -> Path:
    """Generates a deterministic synthetic grappling MP4 with moving athletes and standing ref."""
    ffmpeg = resolve_binary("ffmpeg")
    total_frames = round(fps * duration_sec)
    proc = subprocess.Popen(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    for idx in range(total_frames):
        # Blue tatami mat background with bright outer spectator strips
        img = Image.new("RGB", (width, height), (55, 115, 200))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, width, 32], fill=(210, 210, 210))
        draw.rectangle([0, height - 28, width, height], fill=(200, 200, 200))

        # Standing black-shirt referee
        if ref_on_far_left:
            draw.rectangle([22, 48, 76, 250], fill=(14, 15, 18))
        else:
            draw.rectangle([280, 40, 336, 240], fill=(14, 15, 18))

        # Two interacting foreground grapplers drifting smoothly right across the mat
        shift = 0 if static else int(idx * 5)
        ax0 = 260 + shift
        ay0 = 155
        draw.rectangle([ax0, ay0, ax0 + 95, ay0 + 95], fill=(242, 242, 242))
        draw.rectangle([ax0 + 70, ay0 + 15, ax0 + 165, ay0 + 105], fill=(35, 90, 235))

        proc.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    assert rc == 0, f"ffmpeg synthetic clip creation failed: {stderr}"
    return out_path


def _probe_codec_and_size(video_path: Path) -> dict[str, Any]:
    ffprobe = resolve_binary("ffprobe")
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,codec_name,pix_fmt",
            "-of",
            "json",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)["streams"][0]


def test_box_math_expansion_aspect_and_ema_smoothing() -> None:
    assert mt._even_int(719) == 720
    assert mt._even_int(720) == 720
    assert mt.smooth_box_sequence([]) == []

    # +35% margin and min clamp
    expanded = mt.expand_and_clamp_box(
        (0.45, 0.45, 0.55, 0.55),
        margin_ratio=0.35,
        min_width=0.40,
        min_height=0.40,
        source_aspect=16.0 / 9.0,
        target_aspect=16.0 / 9.0,
    )
    assert expanded[2] - expanded[0] == pytest.approx(0.40, abs=0.01)
    assert expanded[3] - expanded[1] == pytest.approx(0.40, abs=0.01)

    # Wide box triggers height expansion to match target aspect
    wide = mt.expand_and_clamp_box(
        (0.10, 0.45, 0.85, 0.55),
        margin_ratio=0.35,
        source_aspect=1.0,
        target_aspect=16.0 / 9.0,
    )
    assert 0.0 <= wide[0] < wide[2] <= 1.0
    assert 0.0 <= wide[1] < wide[3] <= 1.0

    # Tall box triggers width expansion to match target aspect
    tall = mt.expand_and_clamp_box(
        (0.45, 0.10, 0.55, 0.90),
        margin_ratio=0.10,
        source_aspect=1.0,
        target_aspect=16.0 / 9.0,
    )
    assert (tall[2] - tall[0]) >= (tall[3] - tall[1])

    # EMA smoothing damps sudden single-frame jump
    raw_seq = [
        (0.20, 0.20, 0.60, 0.60),
        (0.50, 0.20, 0.90, 0.60),
        (0.20, 0.20, 0.60, 0.60),
    ]
    smoothed = mt.smooth_box_sequence(raw_seq, alpha=0.22)
    assert len(smoothed) == 3
    assert smoothed[0] == raw_seq[0]
    assert smoothed[1][0] == pytest.approx(0.22 * 0.50 + 0.78 * 0.20, abs=1e-4)
    assert smoothed[1][0] < 0.30


def test_parse_fps_and_probe_error_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert mt._parse_fps("") == 30.0
    assert mt._parse_fps("0/0") == 30.0
    assert mt._parse_fps("30/0") == 30.0
    assert mt._parse_fps("25") == 25.0
    assert mt._parse_fps("30000/1001") == pytest.approx(29.97, abs=0.01)

    # Empty stream list raises ValueError
    fake_proc = types.SimpleNamespace(stdout=json.dumps({"streams": []}))
    monkeypatch.setattr(mt.subprocess, "run", lambda *a, **k: fake_proc)
    with pytest.raises(ValueError, match="No video stream"):
        mt._probe_video(tmp_path / "missing.mp4")

    # Fallback to r_frame_rate when avg_frame_rate is absurdly high
    fake_proc2 = types.SimpleNamespace(
        stdout=json.dumps(
            {
                "streams": [
                    {
                        "width": 640,
                        "height": 360,
                        "avg_frame_rate": "999/1",
                        "r_frame_rate": "24/1",
                        "duration": "3.5",
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(mt.subprocess, "run", lambda *a, **k: fake_proc2)
    assert mt._probe_video(tmp_path / "ok.mp4") == (640, 360, 24.0, 3.5)

    # Empty stdout from ffmpeg sampling returns []
    empty_proc = types.SimpleNamespace(stdout=b"")
    monkeypatch.setattr(mt.subprocess, "run", lambda *a, **k: empty_proc)
    assert mt._sample_video_frames(tmp_path / "ok.mp4", src_width=640, src_height=360) == []


def test_select_grappling_pair_and_referee_logic() -> None:
    assert mt._select_grappling_pair_and_referee([], (0.5, 0.5)) == (None, None, 0)

    # Tiny / ceiling-band boxes are ignored
    tiny = [(0.1, 0.02, 0.14, 0.10, 0.9), (0.8, 0.01, 0.85, 0.12, 0.9)]
    assert mt._select_grappling_pair_and_referee(tiny, (0.5, 0.5)) == (None, None, 0)

    # Single valid athlete
    single = [(0.3, 0.3, 0.6, 0.7, 0.9)]
    box, ref, cnt = mt._select_grappling_pair_and_referee(single, (0.5, 0.5))
    assert box == (0.3, 0.3, 0.6, 0.7)
    assert ref is None
    assert cnt == 1

    # Two interacting overlapping foreground grapplers + standing tall referee + distant spectator
    dets = [
        (0.35, 0.42, 0.58, 0.78, 0.95),  # grappler A
        (0.48, 0.45, 0.70, 0.80, 0.92),  # grappler B (overlaps A)
        (0.06, 0.14, 0.16, 0.68, 0.90),  # standing tall referee
        (0.86, 0.20, 0.95, 0.35, 0.50),  # distant seated spectator (not tall)
    ]
    union_b, ref_b, cnt2 = mt._select_grappling_pair_and_referee(dets, (0.52, 0.60))
    assert cnt2 == 2
    assert union_b == (0.35, 0.42, 0.70, 0.80)
    assert ref_b == (0.06, 0.14, 0.16, 0.68)


def test_ultralytics_loader_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Missing ultralytics
    def _raise_import(name: str) -> Any:
        raise ImportError(name)

    monkeypatch.setattr(mt.importlib, "import_module", _raise_import)
    assert mt._try_load_ultralytics_detector() is None

    # 2. Module without YOLO attribute
    monkeypatch.setattr(mt.importlib, "import_module", lambda _n: types.SimpleNamespace())
    assert mt._try_load_ultralytics_detector() is None

    # 3. YOLO constructor raises runtime error
    class _BrokenYOLO:
        def __init__(self, _name: str) -> None:
            raise RuntimeError("weights missing")

    monkeypatch.setattr(mt.importlib, "import_module", lambda _n: types.SimpleNamespace(YOLO=_BrokenYOLO))
    assert mt._try_load_ultralytics_detector() is None

    # 4. Working mocked YOLO returning tensor-like .cpu().numpy() boxes
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeYOLO:
        def __init__(self, _name: str) -> None:
            pass

        def predict(self, _frame: np.ndarray, classes: list[int], verbose: bool) -> list[Any]:
            assert classes == [0]
            assert verbose is False
            r_none = types.SimpleNamespace(boxes=None)
            r_no_xyxy = types.SimpleNamespace(boxes=types.SimpleNamespace(xyxy=None, conf=None))
            r_valid = types.SimpleNamespace(
                boxes=types.SimpleNamespace(
                    xyxy=_FakeTensor(np.array([[20.0, 30.0, 100.0, 150.0], [10.0, 10.0, 10.5, 10.5]])),
                    conf=_FakeTensor(np.array([0.88, 0.5])),
                )
            )
            r_short_row = types.SimpleNamespace(
                boxes=types.SimpleNamespace(
                    xyxy=[[10.0, 20.0]],
                    conf=None,
                )
            )
            return [r_none, r_no_xyxy, r_valid, r_short_row]

    monkeypatch.setattr(mt.importlib, "import_module", lambda _n: types.SimpleNamespace(YOLO=_FakeYOLO))
    detector = mt._try_load_ultralytics_detector("yolo11n-pose.pt")
    assert detector is not None
    assert detector(np.zeros((0, 0, 3), dtype=np.uint8)) == []
    out = detector(np.zeros((200, 200, 3), dtype=np.uint8))
    assert len(out) == 1
    assert out[0][:4] == pytest.approx((0.1, 0.15, 0.5, 0.75), abs=1e-4)
    assert out[0][4] == pytest.approx(0.88, abs=1e-4)


def test_opencv_and_numpy_motion_fallbacks() -> None:
    # Pure NumPy fallback: static frames return None
    f0 = np.full((120, 160, 3), 80, dtype=np.uint8)
    assert mt._detect_motion_box_numpy(f0, f0.copy(), (0.5, 0.5)) == (None, 0)

    # Pure NumPy fallback: tiny motion (<20 px) returns None
    f_tiny = f0.copy()
    f_tiny[50:52, 50:52] = 250
    assert mt._detect_motion_box_numpy(f0, f_tiny, (0.5, 0.5)) == (None, 0)

    # Pure NumPy fallback: narrow 1-pixel strip returns None
    f_strip = f0.copy()
    f_strip[10:90, 80:81] = 255
    assert mt._detect_motion_box_numpy(f0, f_strip, (0.5, 0.5)) == (None, 0)

    # Pure NumPy fallback: realistic foreground motion + distant edge noise
    f_move = f0.copy()
    f_move[40:95, 55:115] = 240
    f_move[2:6, 2:6] = 255  # minor corner noise
    box, cnt = mt._detect_motion_box_numpy(f0, f_move, (0.5, 0.55))
    assert cnt == 2
    assert box is not None
    assert 0.25 <= box[0] <= 0.45
    assert 0.60 <= box[2] <= 0.80

    # Mocked OpenCV fallback (both 2-tuple and 3-tuple findContours signatures)
    class _FakeCV2:
        COLOR_RGB2GRAY = 7
        THRESH_BINARY = 0
        RETR_EXTERNAL = 0
        CHAIN_APPROX_SIMPLE = 2

        def __init__(self, contours: list[Any], three_tuple: bool = False) -> None:
            self._contours = contours
            self._three_tuple = three_tuple

        def cvtColor(self, arr: np.ndarray, _code: int) -> np.ndarray:
            return arr[:, :, 0]

        def absdiff(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.abs(a.astype(np.int16) - b.astype(np.int16)).astype(np.uint8)

        def GaussianBlur(self, arr: np.ndarray, _k: tuple[int, int], _s: float) -> np.ndarray:
            return arr

        def threshold(self, arr: np.ndarray, _t: int, _m: int, _ty: int) -> tuple[float, np.ndarray]:
            return 18.0, arr

        def dilate(self, arr: np.ndarray, _k: np.ndarray, iterations: int = 1) -> np.ndarray:
            return arr

        def findContours(self, _arr: np.ndarray, _r: int, _c: int) -> tuple[Any, ...]:
            if self._three_tuple:
                return (None, self._contours, None)
            return (self._contours, None)

        def contourArea(self, cnt: tuple[float, int, int, int, int]) -> float:
            return cnt[0]

        def boundingRect(self, cnt: tuple[float, int, int, int, int]) -> tuple[int, int, int, int]:
            return cnt[1], cnt[2], cnt[3], cnt[4]

    fake_cv_empty = _FakeCV2([(10.0, 0, 0, 3, 3)], three_tuple=True)
    assert mt._detect_motion_box_opencv(f0, f_move, (0.5, 0.5), fake_cv_empty) == (None, 0)

    fake_cv = _FakeCV2([(500.0, 40, 30, 50, 60), (420.0, 80, 35, 45, 55)])
    cv_box, cv_cnt = mt._detect_motion_box_opencv(f0, f_move, (0.5, 0.5), fake_cv)
    assert cv_cnt == 2
    assert cv_box is not None
    assert cv_box[0] == pytest.approx(40 / 160, abs=1e-3)
    assert cv_box[2] == pytest.approx(125 / 160, abs=1e-3)


def test_referee_fallback_blur_dimming_and_inset() -> None:
    # Blue mat with dark standing referee on the left
    img = Image.new("RGB", (320, 180), (60, 120, 210))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 22, 62, 138], fill=(14, 15, 18))
    frame = np.asarray(img, dtype=np.uint8)

    ref = mt._detect_referee_fallback(frame, (0.45, 0.40, 0.85, 0.85))
    assert ref is not None
    assert ref[0] < 0.15

    # Suppressed if dark silhouette is inside grappler union box
    assert mt._detect_referee_fallback(frame, (0.0, 0.0, 0.40, 0.90)) is None

    # No referee on blank blue mat
    blank = np.full((180, 320, 3), (60, 120, 210), dtype=np.uint8)
    assert mt._detect_referee_fallback(blank, None) is None

    # Blur standing referee upper band without touching grounded athletes below
    pattern = np.full((180, 320, 3), 200, dtype=np.uint8)
    pattern[20:140, 100:140] = 20
    pattern[20:140:4, 100:140] = 240  # high-frequency stripes to verify blur effect
    blurred, did_blur = mt._blur_standing_referee_upper_band(
        pattern,
        ref_box=(100 / 320, 20 / 180, 140 / 320, 140 / 180),
        active_roi=(90 / 320, 95 / 180, 210 / 320, 170 / 180),
    )
    assert did_blur is True
    # Grounded athlete band (y >= 95) remains completely untouched
    assert np.array_equal(blurred[100:140, 100:140], pattern[100:140, 100:140])
    # Upper standing band (y < 95) was blurred cleanly
    assert not np.array_equal(blurred[30:80, 105:135], pattern[30:80, 105:135])

    # Tiny/invalid blur height returns False
    _, did_blur_tiny = mt._blur_standing_referee_upper_band(
        pattern,
        ref_box=(0.3, 0.5, 0.4, 0.51),
        active_roi=(0.2, 0.505, 0.6, 0.9),
    )
    assert did_blur_tiny is False

    # Outer-perimeter dimming
    white = np.full((180, 320, 3), 200, dtype=np.uint8)
    assert np.array_equal(
        mt._apply_outer_perimeter_dimming(white, (0.0, 0.0, 1.0, 1.0), (0.2, 0.2, 0.8, 0.8), bg_brightness=1.0),
        white,
    )
    dimmed = mt._apply_outer_perimeter_dimming(
        white,
        crop_box=(0.0, 0.0, 1.0, 1.0),
        active_roi=(0.25, 0.25, 0.75, 0.75),
        bg_brightness=0.30,
    )
    # Corner pixel dimmed to ~30% (200 * 0.30 = 60), center pixel stays 200
    assert 55 <= int(dimmed[2, 2, 0]) <= 65
    assert int(dimmed[90, 160, 0]) == 200

    # Referee inset: skipped when referee is already >= 50% inside crop
    base = np.full((360, 640, 3), 100, dtype=np.uint8)
    _, did_inset_visible = mt._composite_referee_inset(
        base, frame, crop_box=(0.0, 0.0, 0.6, 0.9), ref_box=(0.05, 0.12, 0.20, 0.75)
    )
    assert did_inset_visible is False

    # Referee inset: pasted into upper-right when crop pushes referee out
    with_inset, did_inset = mt._composite_referee_inset(
        base, frame, crop_box=(0.45, 0.25, 0.98, 0.95), ref_box=(0.05, 0.12, 0.20, 0.75)
    )
    assert did_inset is True
    # Check crisp #F8FAFC border near top-right corner
    assert np.any(
        (with_inset[0:30, 500:640, 0] == 248)
        & (with_inset[0:30, 500:640, 1] == 250)
        & (with_inset[0:30, 500:640, 2] == 252)
    )


def test_lookup_trajectory_interpolation() -> None:
    empty = mt.MatTrajectory(
        video_path="v.mp4",
        backend="numpy",
        source_width=640,
        source_height=360,
        duration_sec=2.0,
        frames=[],
    )
    assert mt._lookup_trajectory_at(empty, 0.5) == (mt.DEFAULT_FALLBACK_BOX, mt.DEFAULT_FALLBACK_BOX, None)

    traj = mt.MatTrajectory(
        video_path="v.mp4",
        backend="numpy",
        source_width=640,
        source_height=360,
        duration_sec=2.0,
        frames=[
            mt.TrajectoryFrame(
                timestamp_sec=0.0,
                raw_box=(0.2, 0.2, 0.6, 0.6),
                smooth_box=(0.2, 0.2, 0.6, 0.6),
                active_roi=(0.25, 0.25, 0.55, 0.55),
                referee_box=(0.05, 0.1, 0.15, 0.7),
            ),
            mt.TrajectoryFrame(
                timestamp_sec=0.5,
                raw_box=(0.3, 0.2, 0.7, 0.6),
                smooth_box=(0.3, 0.2, 0.7, 0.6),
                active_roi=(0.35, 0.25, 0.65, 0.55),
                referee_box=None,
            ),
            mt.TrajectoryFrame(
                timestamp_sec=1.0,
                raw_box=(0.4, 0.2, 0.8, 0.6),
                smooth_box=(0.4, 0.2, 0.8, 0.6),
                active_roi=(0.45, 0.25, 0.75, 0.55),
                referee_box=(0.06, 0.1, 0.16, 0.7),
            ),
        ],
    )
    assert mt._lookup_trajectory_at(traj, -1.0)[0] == (0.2, 0.2, 0.6, 0.6)
    assert mt._lookup_trajectory_at(traj, 5.0)[0] == (0.4, 0.2, 0.8, 0.6)
    mid_box, _mid_roi, mid_ref = mt._lookup_trajectory_at(traj, 0.75)
    assert mid_box[0] == pytest.approx(0.35, abs=1e-4)
    assert mid_ref == (0.06, 0.1, 0.16, 0.7)
    _, _, fallback_ref = mt._lookup_trajectory_at(traj, 0.35)
    assert fallback_ref == (0.05, 0.1, 0.15, 0.7)


def test_compute_trajectory_and_render_visible_and_masked_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = _write_synthetic_match_mp4(tmp_path / "match.mp4", duration_sec=2.0, ref_on_far_left=True)

    # 1. Pure NumPy fallback trajectory (ultralytics & cv2 absent)
    traj = mt.compute_smooth_athlete_trajectory(clip, sample_fps=2.0, ema_alpha=0.22, prefer_ultralytics=False)
    assert traj.backend in ("numpy", "opencv")
    assert len(traj.frames) >= 3
    assert traj.sample_fps == 2.0
    assert traj.ema_alpha == 0.22
    # Athletes move right, so smooth_box x0 shifts right smoothly over time
    assert traj.frames[-1].smooth_box[0] >= traj.frames[0].smooth_box[0]

    # 2. Custom person_detector path (ultralytics mode) + ref_mode="visible" 720p render
    def _fake_detector(_frame: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        return [
            (0.46, 0.42, 0.64, 0.76, 0.95),
            (0.58, 0.44, 0.76, 0.78, 0.93),
            (0.03, 0.12, 0.13, 0.70, 0.91),
        ]

    out_visible = tmp_path / "tracked_visible.mp4"
    res_vis = mt.render_tracked_mat_video(
        clip,
        out_visible,
        ref_mode="visible",
        bg_brightness=0.30,
        output_width=1280,
        output_height=720,
        person_detector=_fake_detector,
    )
    assert res_vis.backend == "ultralytics"
    assert res_vis.ref_mode == "visible"
    assert res_vis.output_width == 1280
    assert res_vis.output_height == 720
    assert res_vis.frames_rendered >= 12
    assert res_vis.ref_inset_frames > 0
    assert res_vis.ref_masked_frames == 0

    meta_vis = _probe_codec_and_size(out_visible)
    assert meta_vis["width"] == 1280
    assert meta_vis["height"] == 720
    assert meta_vis["codec_name"] == "h264"
    assert meta_vis["pix_fmt"] == "yuv420p"

    # 3. ref_mode="masked" with aspect-matched width (output_width=None) and ref inside crop
    def _fake_detector_ref_inside(_frame: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        return [
            (0.35, 0.48, 0.55, 0.80, 0.95),
            (0.50, 0.48, 0.70, 0.80, 0.94),
            (0.42, 0.10, 0.54, 0.62, 0.90),
        ]

    out_masked = tmp_path / "tracked_masked.mp4"
    res_mask = mt.render_tracked_mat_video(
        clip,
        out_masked,
        ref_mode="masked",
        output_width=None,
        output_height=360,
        start_sec=0.25,
        end_sec=1.5,
        person_detector=_fake_detector_ref_inside,
    )
    assert res_mask.ref_mode == "masked"
    assert res_mask.output_height == 360
    assert res_mask.output_width == 640
    assert res_mask.ref_masked_frames > 0
    assert res_mask.ref_inset_frames == 0

    # 4. Pre-computed trajectory + static clip fallback + mocked ultralytics/cv2 branches
    static_clip = _write_synthetic_match_mp4(tmp_path / "static.mp4", duration_sec=1.0, static=True)
    static_traj = mt.compute_smooth_athlete_trajectory(static_clip, prefer_ultralytics=True)
    assert static_traj.frames[0].raw_box == mt.DEFAULT_FALLBACK_BOX

    out_pre = tmp_path / "tracked_pre.mp4"
    res_pre = mt.render_tracked_mat_video(
        static_clip,
        out_pre,
        trajectory=static_traj,
        output_width=320,
        output_height=180,
    )
    assert res_pre.frames_rendered >= 6

    # Mock auto-loaded ultralytics detector branch (2 athletes only -> triggers ref fallback)
    monkeypatch.setattr(
        mt,
        "_try_load_ultralytics_detector",
        lambda _m: lambda _f: [(0.46, 0.42, 0.64, 0.76, 0.95), (0.58, 0.44, 0.76, 0.78, 0.93)],
    )
    traj_ultra = mt.compute_smooth_athlete_trajectory(static_clip, prefer_ultralytics=True)
    assert traj_ultra.backend == "ultralytics"

    # Mock OpenCV backend branch when ultralytics is unavailable
    monkeypatch.setattr(mt, "_try_load_ultralytics_detector", lambda _m: None)
    monkeypatch.setattr(mt, "_try_import_cv2", lambda: object())
    monkeypatch.setattr(mt, "_detect_motion_box_opencv", lambda *_a: ((0.3, 0.3, 0.7, 0.7), 2))
    traj_cv = mt.compute_smooth_athlete_trajectory(static_clip, prefer_ultralytics=True)
    assert traj_cv.backend == "opencv"
    assert traj_cv.frames[0].raw_box == (0.3, 0.3, 0.7, 0.7)


def test_render_validation_and_subprocess_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = _write_synthetic_match_mp4(tmp_path / "err.mp4", duration_sec=0.5)
    with pytest.raises(ValueError, match="Unsupported ref_mode"):
        mt.render_tracked_mat_video(clip, tmp_path / "bad.mp4", ref_mode="invalid")  # type: ignore[arg-type]

    traj = mt.compute_smooth_athlete_trajectory(clip, prefer_ultralytics=False)

    class _FakePipe:
        def __init__(self, data: bytes = b"") -> None:
            self._data = data
            self._pos = 0

        def read(self, n: int = -1) -> bytes:
            if n < 0:
                rem = self._data[self._pos :]
                self._pos = len(self._data)
                return rem
            chunk = self._data[self._pos : self._pos + n]
            self._pos += len(chunk)
            return chunk

        def write(self, _b: bytes) -> int:
            return len(_b)

        def close(self) -> None:
            pass

    class _FakeProc:
        def __init__(self, rc: int, err: bytes = b"boom") -> None:
            self.stdout = _FakePipe(b"")
            self.stdin = _FakePipe(b"")
            self.stderr = _FakePipe(err)
            self._rc = rc

        def wait(self) -> int:
            return self._rc

    # Decoder failure
    monkeypatch.setattr(mt, "_probe_video", lambda _p: (640, 360, 8.0, 0.5))
    procs_dec = iter([_FakeProc(1, b"decode err"), _FakeProc(0, b"")])
    monkeypatch.setattr(mt.subprocess, "Popen", lambda *a, **k: next(procs_dec))
    with pytest.raises(RuntimeError, match="ffmpeg decode failed"):
        mt.render_tracked_mat_video(clip, tmp_path / "d.mp4", trajectory=traj)

    # Encoder failure
    procs_enc = iter([_FakeProc(0, b""), _FakeProc(2, b"encode err")])
    monkeypatch.setattr(mt.subprocess, "Popen", lambda *a, **k: next(procs_enc))
    with pytest.raises(RuntimeError, match="ffmpeg encode failed"):
        mt.render_tracked_mat_video(clip, tmp_path / "e.mp4", trajectory=traj)
