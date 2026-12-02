"""Offline unit tests for SAM 2 + Set-of-Mark ([A] Cyan / [B] Amber) replay overlay."""

from __future__ import annotations

import subprocess
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from rollmetrics.video import som_overlay as som
from rollmetrics.video.ingest import resolve_binary


def _make_two_athlete_frames(
    count: int = 8,
    height: int = 180,
    width: int = 320,
    *,
    swap_colors_at: int | None = None,
) -> list[np.ndarray]:
    """Creates synthetic mat frames with two moving athletes on a matte tatami background."""
    frames: list[np.ndarray] = []
    for idx in range(count):
        frame = np.full((height, width, 3), (24, 30, 38), dtype=np.uint8)
        shift = idx * 6
        color_a = (225, 225, 230)
        color_b = (40, 110, 210)
        if swap_colors_at is not None and idx >= swap_colors_at:
            color_a, color_b = color_b, color_a
        # Athlete A on left moving slightly right
        ax0 = 40 + shift
        ax1 = min(width - 10, ax0 + 64)
        frame[44:146, ax0:ax1] = color_a
        # Athlete B on right moving slightly left
        bx1 = width - 40 - shift
        bx0 = max(10, bx1 - 64)
        frame[44:146, bx0:bx1] = color_b
        frames.append(frame)
    return frames


def _write_synthetic_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 8) -> Path:
    """Encodes synthetic RGB frames to an MP4 test clip in tmp_path."""
    ffmpeg_bin = resolve_binary("ffmpeg")
    h, w = frames[0].shape[:2]
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ],
        input=b"".join(f.tobytes() for f in frames),
        check=True,
        capture_output=True,
    )
    assert proc.returncode == 0
    return out_path


class _FakeCv2:
    """Minimal pure-NumPy stand-in for cv2 to exercise the OpenCV fallback deterministically."""

    THRESH_BINARY = 0
    MORPH_OPEN = 2
    MORPH_CLOSE = 3

    @staticmethod
    def absdiff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.abs(a.astype(np.int16) - b.astype(np.int16)).astype(np.uint8)

    @staticmethod
    def threshold(src: np.ndarray, thresh: float, maxval: int, _flag: int) -> tuple[float, np.ndarray]:
        out = np.where(src >= thresh, maxval, 0).astype(np.uint8)
        return float(thresh), out

    @staticmethod
    def morphologyEx(src: np.ndarray, _op: int, _kernel: np.ndarray) -> np.ndarray:
        return src


class _FakeSam2Predictor:
    """Deterministic fake SAM 2 video predictor for offline unit testing."""

    def __init__(self, height: int, width: int, frame_count: int, *, fail_on_propagate: bool = False) -> None:
        self.height = height
        self.width = width
        self.frame_count = frame_count
        self.fail_on_propagate = fail_on_propagate
        self.boxes: dict[int, np.ndarray] = {}

    def init_state(self, video_path: str) -> dict[str, Any]:
        return {"video_path": video_path}

    def add_new_points_or_box(
        self,
        *,
        inference_state: dict[str, Any],
        frame_idx: int,
        obj_id: int,
        box: np.ndarray,
    ) -> None:
        assert inference_state["video_path"]
        assert frame_idx == 0
        self.boxes[int(obj_id)] = box

    def propagate_in_video(self, _state: dict[str, Any]) -> Any:
        if self.fail_on_propagate:
            raise RuntimeError("simulated sam2 failure")
        for idx in range(self.frame_count):
            logits_a = np.full((1, self.height, self.width), -2.0, dtype=np.float32)
            logits_b = np.full((self.height, self.width), -2.0, dtype=np.float32)
            logits_a[0, 40:130, 40:120] = 3.0
            logits_b[40:130, 190:270] = 3.0
            # Include an extra ignored obj_id to verify only 1 and 2 are consumed.
            logits_extra = np.full((self.height, self.width), 1.0, dtype=np.float32)
            yield idx, [1, 2, 3], [logits_a, logits_b, logits_extra]


def test_needs_som_overlay_color_and_disputed_logic() -> None:
    assert som.needs_som_overlay("white gi", "white gi") is True
    assert som.needs_som_overlay("black rashguard", "black shorts and top") is True
    assert som.needs_som_overlay("royal blue gi", "navy blue gi") is True
    assert som.needs_som_overlay("black gi", "gray rashguard") is True
    assert som.needs_som_overlay("white gi", "silver rashguard") is True
    assert som.needs_som_overlay("", "blue gi") is True
    assert som.needs_som_overlay("unknown kit", "mystery kit") is True

    assert som.needs_som_overlay("white gi", "blue gi") is False
    assert som.needs_som_overlay("black gi", "white gi") is False
    assert som.needs_som_overlay("red rashguard", "blue shorts") is False

    # Disputed 20s VAR replay windows always trigger Set-of-Mark.
    assert som.needs_som_overlay("white gi", "blue gi", is_disputed=True) is True


def test_select_sam2_device_and_optional_cv2(monkeypatch: pytest.MonkeyPatch) -> None:
    # Default environment without sam2/torch returns None.
    assert som._select_sam2_device() is None

    # Mock CUDA available
    fake_torch_cuda = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    fake_sam2 = types.SimpleNamespace()

    def _import_cuda(name: str) -> Any:
        if name == "torch":
            return fake_torch_cuda
        if name == "sam2":
            return fake_sam2
        raise ImportError(name)

    monkeypatch.setattr(som.importlib, "import_module", _import_cuda)
    assert som._select_sam2_device() == "cuda"

    # Mock MPS available
    fake_torch_mps = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setattr(
        som.importlib,
        "import_module",
        lambda name: fake_torch_mps if name == "torch" else fake_sam2,
    )
    assert som._select_sam2_device() == "mps"

    # Mock CPU-only torch
    fake_torch_cpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(
        som.importlib,
        "import_module",
        lambda name: fake_torch_cpu if name == "torch" else fake_sam2,
    )
    assert som._select_sam2_device() is None

    # Optional cv2 loader returns module when importable and None on ImportError
    monkeypatch.setattr(som.importlib, "import_module", lambda name: _FakeCv2 if name == "cv2" else None)
    assert som._load_optional_cv2() is _FakeCv2

    def _fail_import(name: str) -> Any:
        raise ImportError(name)

    monkeypatch.setattr(som.importlib, "import_module", _fail_import)
    assert som._load_optional_cv2() is None


def test_propagate_masks_sam2_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    frames = _make_two_athlete_frames(count=4)
    assert som._propagate_masks_sam2([], tmp_path, som.DEFAULT_ANCHOR_A_BOX, som.DEFAULT_ANCHOR_B_BOX) is None

    # No GPU device and no injected predictor -> None
    monkeypatch.setattr(som, "_select_sam2_device", lambda: None)
    assert (
        som._propagate_masks_sam2(frames, tmp_path, som.DEFAULT_ANCHOR_A_BOX, som.DEFAULT_ANCHOR_B_BOX)
        is None
    )

    # Dynamic build_sam2_video_predictor failure -> None
    monkeypatch.setattr(som, "_select_sam2_device", lambda: "mps")
    monkeypatch.setattr(
        som.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(ImportError("no sam2.build_sam")),
    )
    assert (
        som._propagate_masks_sam2(frames, tmp_path, som.DEFAULT_ANCHOR_A_BOX, som.DEFAULT_ANCHOR_B_BOX)
        is None
    )

    # Dynamic build_sam2_video_predictor success
    fake_pred = _FakeSam2Predictor(180, 320, len(frames))
    fake_build_mod = types.SimpleNamespace(build_sam2_video_predictor=lambda *args, **kwargs: fake_pred)
    monkeypatch.setattr(som.importlib, "import_module", lambda _name: fake_build_mod)
    out = som._propagate_masks_sam2(frames, tmp_path, som.DEFAULT_ANCHOR_A_BOX, som.DEFAULT_ANCHOR_B_BOX)
    assert out is not None
    assert len(out) == len(frames)
    assert int(out[0].mask_a.sum()) > 100
    assert int(out[0].mask_b.sum()) > 100
    assert not np.any(out[0].mask_a & out[0].mask_b)

    # Predictor runtime exception -> returns None gracefully
    failing_pred = _FakeSam2Predictor(180, 320, len(frames), fail_on_propagate=True)
    assert (
        som._propagate_masks_sam2(
            frames,
            tmp_path,
            som.DEFAULT_ANCHOR_A_BOX,
            som.DEFAULT_ANCHOR_B_BOX,
            sam2_predictor=failing_pred,
        )
        is None
    )


def test_fallback_tracker_numpy_and_opencv_and_edge_cases() -> None:
    assert som.propagate_masks_fallback([]) == ([], "numpy_fallback")
    assert som.propagate_masks_fallback([], cv2_mod=_FakeCv2) == ([], "opencv_fallback")

    # Tiny mask edge cases
    tiny = np.ones((2, 2), dtype=bool)
    assert np.array_equal(som._smooth_binary_mask_numpy(tiny), tiny)
    assert not np.any(som._mask_contour_ring(tiny))
    cent, box = som._mask_geometry(np.zeros((20, 20), dtype=bool), som.DEFAULT_ANCHOR_A_BOX)
    assert box == som.DEFAULT_ANCHOR_A_BOX
    assert 0.0 < cent[0] < 1.0

    # Moving two-athlete sequence with NumPy fallback and no explicit anchors
    frames = _make_two_athlete_frames(count=6)
    masks_np, backend_np = som.propagate_masks_fallback(frames)
    assert backend_np == "numpy_fallback"
    assert len(masks_np) == 6
    assert masks_np[0].centroid_a[0] < masks_np[0].centroid_b[0]

    # Moving two-athlete sequence with OpenCV fallback and explicit anchors
    masks_cv, backend_cv = som.propagate_masks_fallback(
        frames,
        anchor_a_box=(0.10, 0.20, 0.40, 0.85),
        anchor_b_box=(0.60, 0.20, 0.90, 0.85),
        cv2_mod=_FakeCv2,
    )
    assert backend_cv == "opencv_fallback"
    assert len(masks_cv) == 6
    assert all(int(m.mask_a.sum()) > 0 and int(m.mask_b.sum()) > 0 for m in masks_cv)

    # Static frames (zero foreground motion) still produce clean elliptical fallback masks
    static_frames = [np.full((120, 160, 3), 50, dtype=np.uint8) for _ in range(3)]
    static_masks, _ = som.propagate_masks_fallback(static_frames)
    assert len(static_masks) == 3
    assert int(static_masks[0].mask_a.sum()) > 50
    assert int(static_masks[0].mask_b.sum()) > 50

    # Explicit anchors on static frames hit the anchor ellipse fallback branches
    anchored_static, _ = som.propagate_masks_fallback(
        static_frames,
        anchor_a_box=(0.10, 0.20, 0.40, 0.80),
        anchor_b_box=(0.60, 0.20, 0.90, 0.80),
    )
    assert int(anchored_static[0].mask_a.sum()) > 50
    assert int(anchored_static[0].mask_b.sum()) > 50

    # Foreground concentrated on one half triggers single-side fallback in _split_initial_foreground
    one_side_fg = np.zeros((100, 160), dtype=bool)
    one_side_fg[20:80, 10:12] = True  # only 120 pixels, median leaves right side tiny
    ma, mb, _, _ = som._split_initial_foreground(one_side_fg, None, None)
    assert int(ma.sum()) >= 24 and int(mb.sum()) >= 24

    # Trigger swap-correction branch when colors invert abruptly between frames
    swap_frames = _make_two_athlete_frames(count=4, swap_colors_at=2)
    swap_masks, _ = som.propagate_masks_fallback(swap_frames)
    assert len(swap_masks) == 4

    # Single small foreground cluster on frame 1 exercises partial-occlusion carry-forward
    occ_frames = _make_two_athlete_frames(count=3)
    occ_frames[2] = np.full((180, 320, 3), (24, 30, 38), dtype=np.uint8)
    occ_frames[2][50:120, 50:110] = (230, 230, 235)
    occ_masks, _ = som.propagate_masks_fallback(occ_frames)
    assert int(occ_masks[2].mask_a.sum()) > 0
    assert int(occ_masks[2].mask_b.sum()) > 0


def test_render_som_frame_draws_contours_badges_and_legend() -> None:
    frame = _make_two_athlete_frames(count=1)[0]
    mask_a = som._box_to_ellipse_mask(180, 320, (0.12, 0.24, 0.38, 0.80))
    mask_b = som._box_to_ellipse_mask(180, 320, (0.62, 0.24, 0.88, 0.80))
    frame_masks = som.SomFrameMasks(
        frame_index=0,
        mask_a=mask_a,
        mask_b=mask_b,
        centroid_a=(0.25, 0.52),
        centroid_b=(0.75, 0.52),
        box_a=(0.12, 0.24, 0.38, 0.80),
        box_b=(0.62, 0.24, 0.88, 0.80),
    )
    rendered = som.render_som_frame(frame, frame_masks)
    assert rendered.shape == frame.shape
    assert rendered.dtype == np.uint8

    # Top-left legend bar should alter pixels inside (10..200, 10..36)
    legend_diff = np.abs(rendered[10:36, 10:200].astype(np.int16) - frame[10:36, 10:200].astype(np.int16))
    assert float(np.mean(legend_diff)) > 10.0

    # Cyan contour pixels (high B, high G, low R) and Amber contour pixels (high R, med G, low B) exist
    cyan_pixels = (rendered[:, :, 2] > 180) & (rendered[:, :, 1] > 140) & (rendered[:, :, 0] < 120)
    amber_pixels = (rendered[:, :, 0] > 180) & (rendered[:, :, 1] > 110) & (rendered[:, :, 2] < 80)
    assert int(cyan_pixels.sum()) > 100
    assert int(amber_pixels.sum()) > 100


def test_render_som_replay_clip_end_to_end_and_error_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = _make_two_athlete_frames(count=12)
    src_mp4 = _write_synthetic_mp4(frames, tmp_path / "bout.mp4", fps=6)
    out_mp4 = tmp_path / "out" / "som_replay.mp4"

    # 1. End-to-end fallback render on synthetic clip
    result = som.render_som_replay_clip(
        video_path=src_mp4,
        out_path=out_mp4,
        start_sec=0.0,
        end_sec=1.5,
        fps=6,
    )
    assert result.output_path == out_mp4
    assert out_mp4.is_file()
    assert out_mp4.stat().st_size > 1000
    assert result.backend in {"numpy_fallback", "opencv_fallback"}
    assert result.frames_rendered >= 6
    assert result.width == 320
    assert result.height == 180
    assert result.legend_text == som.LEGEND_TEXT

    # Decode first frame of rendered MP4 to verify it is a valid playable video
    ffmpeg_bin = resolve_binary("ffmpeg")
    probe_jpg = tmp_path / "decoded_0.jpg"
    subprocess.run(
        [ffmpeg_bin, "-y", "-i", str(out_mp4), "-frames:v", "1", str(probe_jpg)],
        check=True,
        capture_output=True,
    )
    with Image.open(probe_jpg) as decoded_im:
        assert decoded_im.size == (320, 180)

    # 2. End-to-end render using injected SAM 2 predictor
    out_sam2 = tmp_path / "som_sam2.mp4"
    fake_pred = _FakeSam2Predictor(180, 320, frame_count=result.frames_rendered)
    result_sam2 = som.render_som_replay_clip(
        video_path=src_mp4,
        out_path=out_sam2,
        start_sec=0.0,
        end_sec=1.5,
        anchor_a_box=(0.12, 0.24, 0.40, 0.82),
        anchor_b_box=(0.60, 0.24, 0.88, 0.82),
        fps=6,
        use_sam2=True,
        sam2_predictor=fake_pred,
    )
    assert result_sam2.backend == "sam2"
    assert out_sam2.is_file()

    # 3. Validation errors
    with pytest.raises(FileNotFoundError):
        som.render_som_replay_clip(tmp_path / "missing.mp4", out_mp4, 0.0, 2.0)

    with pytest.raises(ValueError):
        som.render_som_replay_clip(src_mp4, out_mp4, 5.0, 5.0)

    # 4. Empty extracted frames error
    with monkeypatch.context() as mp:
        mp.setattr(som, "_extract_clip_frames", lambda **_kwargs: [])
        with pytest.raises(RuntimeError, match="No video frames extracted"):
            som.render_som_replay_clip(src_mp4, out_mp4, 0.0, 1.0)

    # 5. ffmpeg extraction & encoding subprocess error handling
    failed_proc = subprocess.CompletedProcess(args=["ffmpeg"], returncode=1, stdout=b"", stderr=b"boom")
    monkeypatch.setattr(som.subprocess, "run", lambda *args, **kwargs: failed_proc)
    with pytest.raises(RuntimeError, match="ffmpeg frame extraction failed"):
        som._extract_clip_frames(src_mp4, 0.0, 1.0, 6, tmp_path, ffmpeg_bin)
    with pytest.raises(RuntimeError, match="ffmpeg MP4 encoding failed"):
        som._encode_frames_to_mp4(frames[:2], tmp_path / "fail.mp4", 6, ffmpeg_bin)
