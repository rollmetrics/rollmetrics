"""GPU feature extractor for the per-bout CV feature cache (Cloud Run L4 jobs or local).

One pass per bout runs every vision model the streaming scorer needs and writes features.npz (schema in
rollmetrics.video.feature_cache). Throughput design:
  - CPU decode thread (cv2, same grab / retrieve stride as the live cascade) pipelined with GPU inference
  - YOLO26s-seg + BoT-SORT on frame batches (one tracker, frames in order, so tracking matches per-frame calls)
  - RTMPose-17 (athletes, opponent-masked) and RTMW-133 (referee) crops batched across the frame batch in single
    onnxruntime CUDA calls, padded to a few fixed batch buckets so cuDNN does not re-tune per shape
  - student hand tiles batched per frame batch (value / signal probabilities plus the 768-d embedding)
  - several worker processes per GPU (one bout each) so one bout's CPU stages overlap another's GPU work
  - a GPU utilisation sampler (pynvml, else nvidia-smi) logged per task and per bout window
  - resumable: bouts whose meta.json already exists under the cache prefix are skipped

Job entry: python -m rollmetrics.video.feature_extractor --dataset ... --output gs://.../feature_cache
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rollmetrics.video.cv_referee_cascade import crop_referee_for_wholebody, extract_zoomed_hand_rgb
from rollmetrics.video.feature_cache import (
    ATHLETE_ROLES,
    DEFAULT_CACHE_ROOT,
    ActiveMatRoleTracker,
    BoutFeatureBuilder,
    cache_prefix,
    wide_foreground_gate,
)
from rollmetrics.video.hand_student import (
    MIN_HAND_SIDE,
    StudentHandVote,
    build_student_hand_crop,
    crop_pad,
    preprocess_batch,
)
from rollmetrics.video.ref_gesture_detector import classify_ref_arm_posture
from rollmetrics.video.streaming_state_cascade import mask_opponent_pixels

EXTRACTOR_CODE_VERSION = "fx2"
EXTRACTOR_VERSION = "fx2-wide-prox-raise-6fps"
RTMW_URLS = {
    "balanced": ("https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip", (192, 256)),
    "performance": ("https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip", (288, 384)),
}
BODY_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip", (192, 256))
BATCH_BUCKETS = (1, 2, 4, 8, 16, 32, 48, 64)


def extractor_version_name(*, rtmw_mode: str = "performance", sam2: bool = True, fps: float = 6.0, student: bool = True) -> str:
    if rtmw_mode == "performance" and sam2 and student and abs(fps - 6.0) < 1e-6:
        return EXTRACTOR_VERSION
    rt = "rtmwperf" if rtmw_mode == "performance" else "rtmwbal"
    return f"{EXTRACTOR_CODE_VERSION}-wide-prox-raise-{rt}-{'sam2' if sam2 else 'nosam'}-{'st1' if student else 'nost'}-{fps:g}fps"


def candidate_raise_arms(kp133: np.ndarray, sc133: np.ndarray, cw: int, ch: int) -> list[tuple[str, bool]]:
    """Returns `(arm, is_strict_vertical)` entries for all raised referee arms on this frame.

    Covers single-arm vertical raises, simultaneous dual-arm raises (`signaling_arm == 'both'` or overhead X),
    and angled or bent-elbow shoulder-to-chest IBJJF scoring poses that fall just shy of the strict 48-degree
    vertical gate.
    """
    if cw <= 0 or ch <= 0:
        return []
    pts = [(float(x) / cw, float(y) / ch) for x, y in kp133[:17]]
    post = classify_ref_arm_posture(pts, layout="coco17")
    strict_arms: set[str] = set()
    if post.posture == "vertical_raise":
        if post.signaling_arm in ("left", "right"):
            strict_arms.add(post.signaling_arm)
        elif post.signaling_arm == "both":
            strict_arms.update(("left", "right"))

    cand_arms: set[str] = set(strict_arms)
    if post.posture == "crossed_overhead_x":
        cand_arms.update(("left", "right"))

    ls, rs = pts[5], pts[6]
    le, re = pts[7], pts[8]
    lw, rw = pts[9], pts[10]
    lh, rh = pts[11], pts[12]
    sw = max(0.04, math.hypot(ls[0] - rs[0], ls[1] - rs[1]))
    th = max(
        0.05,
        math.hypot(0.5 * (lh[0] + rh[0]) - 0.5 * (ls[0] + rs[0]), 0.5 * (lh[1] + rh[1]) - 0.5 * (ls[1] + rs[1])),
    )

    for arm_name, sh, el, wr, idxs in (
        ("left", ls, le, lw, (5, 7, 9)),
        ("right", rs, re, rw, (6, 8, 10)),
    ):
        if arm_name in cand_arms:
            continue
        if float(sc133[idxs[0]]) < 0.22 or float(sc133[idxs[2]]) < 0.22:
            continue
        dx = abs(wr[0] - sh[0])
        dy = sh[1] - wr[1]
        ang = math.degrees(math.atan2(dy, max(dx, 1e-6)))
        f_dx = abs(wr[0] - el[0])
        f_dy = el[1] - wr[1]
        f_ang = math.degrees(math.atan2(f_dy, max(f_dx, 1e-6)))
        el_ok = (
            math.hypot(el[0] - sh[0], el[1] - sh[1]) >= sw * 0.18
            and math.hypot(el[0] - wr[0], el[1] - wr[1]) >= sw * 0.18
        )
        angled_overhead = ang >= 20.0 and dy >= 0.10 * th
        bent_forearm_up = el_ok and f_ang >= 32.0 and f_dy >= 0.16 * th and dy >= -0.10 * th
        if angled_overhead or bent_forearm_up:
            cand_arms.add(arm_name)

    return [(arm_name, arm_name in strict_arms) for arm_name in ("left", "right") if arm_name in cand_arms]


def mask_version_for_uri(uri: str) -> str:
    """Cache mask key from the clip file name, so bouts whose mask did not change between snapshots are reused."""
    stem = Path(uri).stem
    if stem == "masked":
        return "hudmask_v1"
    if stem.startswith("masked_"):
        return "hudmask_" + stem[len("masked_"):]  # masked_v2 -> hudmask_v2
    return stem or "unknown"


# -------------------------------------------------------------------------------------- exact fast dark-suit ratio
_DARK_LUT: np.ndarray | None = None


def _dark_lut() -> np.ndarray:
    """dark-suit flag as a function of (max channel, min channel), built with the reference HSV conversion.

    compute_referee_attire_ratios' dark_suit depends only on V = max(b, g, r) and S = round(255 * (max - min) / max),
    so evaluating the reference _bgr_to_opencv_hsv on every (max, min) pair gives a bit-exact 256 x 256 lookup.
    """
    global _DARK_LUT
    if _DARK_LUT is None:
        from rollmetrics.video.cv_referee_cascade import _bgr_to_opencv_hsv

        mx, mn = np.meshgrid(np.arange(256, dtype=np.uint8), np.arange(256, dtype=np.uint8), indexing="ij")
        lo = np.minimum(mn, mx)  # pairs with min > max never occur
        hsv = _bgr_to_opencv_hsv(np.stack([mx, lo, lo], axis=-1))
        s, v = hsv[..., 1], hsv[..., 2]
        _DARK_LUT = ((v < 58) & (s < 175)) | ((v < 95) & (s < 120))
    return _DARK_LUT


_DARK_LUT_FLAT: np.ndarray | None = None


def fast_dark_suit_ratio(crop_bgr: np.ndarray) -> float:
    """Bit-exact equivalent of compute_referee_attire_ratios(crop)[0], about 20x faster."""
    global _DARK_LUT_FLAT
    if crop_bgr.size == 0 or crop_bgr.shape[0] < 4 or crop_bgr.shape[1] < 4:
        return 0.0
    if _DARK_LUT_FLAT is None:
        _DARK_LUT_FLAT = _dark_lut().reshape(-1).astype(np.uint8)
    c = np.ascontiguousarray(crop_bgr)
    b, g, r = cv2.split(c)
    mx = cv2.max(cv2.max(b, g), r)
    mn = cv2.min(cv2.min(b, g), r)
    idx = (mx.astype(np.uint16) << 8) | mn
    return float(np.count_nonzero(_DARK_LUT_FLAT[idx]) / idx.size)


# ----------------------------------------------------------------------------------------- batched top-down pose
def _ort_providers(device: str) -> list[Any]:
    import onnxruntime as ort

    if device.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
        dev_id = int(device.split(":")[-1]) if ":" in device else 0
        if os.environ.get("ROLLMETRICS_FX_LIVE_NUMERICS", "").strip() == "1":  # parity probe: rtmlib's default session
            return [("CUDAExecutionProvider", {"device_id": dev_id})]
        return [("CUDAExecutionProvider", {"device_id": dev_id, "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _bucket(n: int) -> int:
    for b in BATCH_BUCKETS:
        if n <= b:
            return b
    return n


class BatchedTopDownPose:
    """rtmlib RTMPose pre / post-processing with one batched onnxruntime call for many (image, bbox) crops."""

    def __init__(self, onnx_path: str, input_size: tuple[int, int], device: str = "cpu",
                 mean: tuple[float, float, float] = (123.675, 116.28, 103.53),
                 std: tuple[float, float, float] = (58.395, 57.12, 57.375), pad_buckets: bool = True) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(onnx_path, providers=_ort_providers(device))
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.model_input_size = input_size  # (w, h) like rtmlib
        self.mean = np.array(mean)
        self.std = np.array(std)
        self.pad_buckets = pad_buckets and device.startswith("cuda")
        self.single = os.environ.get("ROLLMETRICS_FX_LIVE_NUMERICS", "").strip() == "1"  # one crop per call, like rtmlib
        self.provider = self.session.get_providers()[0]

    def preprocess(self, img: np.ndarray, bbox: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from rtmlib.tools.pose_estimation.pre_processings import bbox_xyxy2cs, top_down_affine

        center, scale = bbox_xyxy2cs(np.array(bbox), padding=1.25)
        resized, scale = top_down_affine(self.model_input_size, scale, center, img)
        resized = (resized - self.mean) / self.std
        return np.ascontiguousarray(resized.transpose(2, 0, 1), dtype=np.float32), center, scale

    def run_prepared(self, prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> list[tuple[np.ndarray, np.ndarray]]:
        from rtmlib.tools.pose_estimation.post_processings import get_simcc_maximum

        if not prepared:
            return []
        x = np.stack([p[0] for p in prepared])
        n = len(prepared)
        if self.single:
            outs = [self.session.run(self.output_names, {self.input_name: x[i:i + 1]}) for i in range(n)]
            sx, sy = np.concatenate([o[0] for o in outs]), np.concatenate([o[1] for o in outs])
        else:
            if self.pad_buckets and _bucket(n) > n:
                x = np.concatenate([x, np.zeros((_bucket(n) - n, *x.shape[1:]), np.float32)])
            sx, sy = self.session.run(self.output_names, {self.input_name: x})
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for i, (_, center, scale) in enumerate(prepared):
            locs, scores = get_simcc_maximum(sx[i:i + 1], sy[i:i + 1])
            kp = locs / 2.0
            kp = kp / self.model_input_size * scale
            kp = kp + center - scale / 2
            out.append((kp[0], scores[0]))
        return out


# ------------------------------------------------------------------------------------------------- models
def prepare_model_files(model_dir: Path, *, rtmw_mode: str = "performance", use_sam2: bool = True) -> dict[str, str]:
    """Resolves (downloading once if needed) every checkpoint before worker processes start.

    Workers then load from absolute paths, so parallel workers never race on rtmlib / ultralytics downloads.
    """
    from rtmlib.tools.file import download_checkpoint

    try:  # ultralytics auto-installs the BoT-SORT assignment solver on first use; do it once here
        from ultralytics.utils.checks import check_requirements

        check_requirements("lap>=0.5.12")
    except Exception as exc:  # noqa: BLE001 - optional, workers will retry
        print(f"[fx] lap check failed: {exc}", flush=True)
    model_dir = Path(model_dir)
    paths: dict[str, str] = {}
    for key, fname in (("yolo", "yolo26s-seg.pt"), ("sam2", "sam2.1_t.pt")):
        if key == "sam2" and not use_sam2:
            continue
        p = model_dir / fname
        if not p.is_file():
            from ultralytics.utils.downloads import attempt_download_asset

            p = Path(attempt_download_asset(fname)).resolve()
        paths[key] = str(p)
    paths["rtmw"] = download_checkpoint(RTMW_URLS[rtmw_mode][0])
    paths["body"] = download_checkpoint(BODY_URL[0])
    return paths


class ExtractorModels:
    """All models for one worker process (YOLO26s-seg + tracker, SAM 2.1, RTMW, RTMPose, MediaPipe, student)."""

    def __init__(self, model_dir: Path, device: str, *, rtmw_mode: str = "performance", use_sam2: bool = True,
                 student: bool = True, yolo_imgsz: int = 960, half: bool = False,
                 paths: dict[str, str] | None = None) -> None:
        from ultralytics import YOLO

        self.model_dir = Path(model_dir)
        self.device = device
        self.yolo_imgsz = yolo_imgsz
        self.half = half
        paths = paths or prepare_model_files(self.model_dir, rtmw_mode=rtmw_mode, use_sam2=use_sam2)
        self._yolo_path = paths["yolo"]
        self.yolo = YOLO(self._yolo_path)
        self.sam2 = None
        if use_sam2:
            from ultralytics import SAM

            self.sam2 = SAM(paths["sam2"])
        _url, size = RTMW_URLS[rtmw_mode]
        self.rtmw_mode = rtmw_mode
        self.rtmw = BatchedTopDownPose(paths["rtmw"], size, device)
        self.body = BatchedTopDownPose(paths["body"], BODY_URL[1], device)
        self.mp_hand = _load_mp_hand(self.model_dir)
        self.student = None
        self.student_meta: dict[str, Any] = {}
        if student:
            import onnxruntime as ort

            sdir = self.model_dir / "hand_student_v1"
            sp = sdir / "student_final_emb.onnx"
            if not sp.is_file():
                raise FileNotFoundError(f"student embedding ONNX missing: {sp}")
            self.student = ort.InferenceSession(str(sp), providers=_ort_providers(device))
            mp = sdir / "student_final.json"
            self.student_meta = json.loads(mp.read_text()) if mp.is_file() else {}

    def reset_tracker(self) -> None:
        from ultralytics import YOLO

        self.yolo = YOLO(self._yolo_path)  # fresh predictor + BoT-SORT state per bout

    def student_predict(self, tiles: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from rollmetrics.video.hand_student import _softmax

        x = preprocess_batch(tiles)
        n = len(tiles)
        if self.device.startswith("cuda") and _bucket(n) > n:
            x = np.concatenate([x, np.zeros((_bucket(n) - n, *x.shape[1:]), np.float32)])
        lv, ls, emb = self.student.run(None, {"pixels": x})
        return _softmax(lv[:n].astype(np.float32)), _softmax(ls[:n].astype(np.float32)), emb[:n]

    def describe(self) -> dict[str, Any]:
        import onnxruntime as ort
        import ultralytics

        return {
            "yolo": "yolo26s-seg", "tracker": "botsort.yaml", "yolo_imgsz": self.yolo_imgsz, "yolo_conf": 0.25,
            "yolo_half": self.half, "sam2": "sam2.1_t" if self.sam2 is not None else None,
            "rtmw": f"rtmw-dw-x-l {self.rtmw.model_input_size[1]}x{self.rtmw.model_input_size[0]} ({self.rtmw_mode})",
            "body": "rtmpose-s body7 256x192 (opponent-masked)", "mediapipe": "hand_landmarker float16",
            "student": "hand_student_v1 student_final_emb.onnx" if self.student is not None else None,
            "student_thresholds": {k: self.student_meta.get(k) for k in ("value_threshold", "nonpoints_threshold")},
            "ort_provider": self.rtmw.provider, "ultralytics": ultralytics.__version__, "onnxruntime": ort.__version__,
            "device": self.device,
        }


def _load_mp_hand(model_dir: Path) -> Any:
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    return mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(Path(model_dir) / "mediapipe" / "hand_landmarker.task")),
            num_hands=1,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
        )
    )


# ------------------------------------------------------------------------------------------------- decode
class FrameReader(threading.Thread):
    """Decodes sampled frames on a CPU thread (same stride rule as the live cascade) into a bounded queue."""

    def __init__(self, video_path: Path, target_fps: float, start_sec: float = 0.0, end_sec: float | None = None,
                 maxsize: int = 48) -> None:
        super().__init__(daemon=True)
        self.q: queue.Queue = queue.Queue(maxsize=maxsize)
        self.cap = cv2.VideoCapture(str(video_path))
        self.ok = self.cap.isOpened()
        self.native_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0) if self.ok else 30.0
        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if self.ok else 0
        self.stride = max(1, round(self.native_fps / max(1.0, target_fps)))
        self.sf = max(0, round(start_sec * self.native_fps))
        self.ef = total if end_sec is None else min(total, round(end_sec * self.native_fps))
        self.decode_sec = 0.0

    def run(self) -> None:
        try:
            if not self.ok:
                return
            if self.sf > 0:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.sf)
            fi = self.sf
            prev = None
            while fi < self.ef:
                t0 = time.perf_counter()
                if not self.cap.grab():
                    break
                if (fi - self.sf) % self.stride != 0:
                    fi += 1
                    self.decode_sec += time.perf_counter() - t0
                    continue
                ok, bgr = self.cap.retrieve()
                if not ok:
                    break
                thumb = cv2.resize(bgr, (32, 18), interpolation=cv2.INTER_AREA)
                cut = 0.0 if prev is None else float(np.abs(thumb.astype(np.int16) - prev).mean() / 255.0)
                prev = thumb.astype(np.int16)
                self.decode_sec += time.perf_counter() - t0
                self.q.put((fi, fi / self.native_fps, bgr, thumb, cut))
                fi += 1
        finally:
            self.cap.release()
            self.q.put(None)


# ---------------------------------------------------------------------------------------------- extraction
def _encode_jpeg(img: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def extract_bout_features(
    video_path: Path,
    models: ExtractorModels,
    *,
    match_id: str,
    mask_version: str,
    target_fps: float = 6.0,
    batch_frames: int = 16,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    mask_opponent_for_pose: bool = True,
    dense_stride: int = 0,
) -> tuple[Any, dict[str, Any]]:
    """Runs all vision stages on one bout and returns (BoutFeatures, timing dict).

    dense_stride > 0 adds a second pass over every raise episode at native-frame stride `dense_stride`
    (dr_* arrays), so future hand heads can vote over more frames per raise without re-reading video.
    """
    mp = None
    if getattr(models, "mp_hand", None) is not None:
        import mediapipe as mp

    t_wall0 = time.perf_counter()
    models.reset_tracker()
    reader = FrameReader(video_path, target_fps, start_sec, end_sec, maxsize=3 * batch_frames)
    reader.start()
    builder = BoutFeatureBuilder()
    role_tracker = ActiveMatRoleTracker()
    last_ath_centers: dict[str, tuple[int, int]] = {}
    crop_votes = {"left": StudentHandVote(), "right": StudentHandVote()}
    timers = {"yolo": 0.0, "roles": 0.0, "sam2": 0.0, "pose_prep": 0.0, "pose_gpu": 0.0, "hands": 0.0, "student": 0.0, "wait_decode": 0.0}
    n_sam = 0
    frame_hw: tuple[int, int] | None = None
    done = False
    while not done:
        batch: list[tuple[int, float, np.ndarray, np.ndarray, float]] = []
        t0 = time.perf_counter()
        while len(batch) < batch_frames:
            item = reader.q.get()
            if item is None:
                done = True
                break
            batch.append(item)
        timers["wait_decode"] += time.perf_counter() - t0
        if not batch:
            break
        frames = [b[2] for b in batch]
        h, w = frames[0].shape[:2]
        frame_hw = (h, w)

        t0 = time.perf_counter()
        yolo_kw: dict[str, Any] = {"half": True} if models.half else {}
        results = models.yolo.track(frames, classes=[0], conf=0.25, imgsz=models.yolo_imgsz, device=models.device,
                                    tracker="botsort.yaml", persist=True, verbose=False, **yolo_kw)
        timers["yolo"] += time.perf_counter() - t0

        recs: list[dict[str, Any]] = []
        body_jobs: list[tuple[int, str]] = []
        body_prep: list[Any] = []
        ref_jobs: list[int] = []
        ref_prep: list[Any] = []
        ref_crops: list[tuple[np.ndarray, tuple[int, int, int, int], list[float]]] = []
        for j, (fi, t_sec, bgr, thumb, cut) in enumerate(batch):
            t0 = time.perf_counter()
            y26 = results[j]
            boxes26 = y26.boxes.xyxy.cpu().numpy() if y26.boxes is not None else np.zeros((0, 4))
            confs = y26.boxes.conf.cpu().numpy() if y26.boxes is not None else np.zeros(0)
            ids26 = (
                y26.boxes.id.int().cpu().numpy().tolist()
                if (y26.boxes is not None and y26.boxes.id is not None)
                else list(range(1, len(boxes26) + 1))
            )
            polys26 = y26.masks.xy if y26.masks is not None else [None] * len(boxes26)
            dark: list[float] = []
            for bi in range(len(ids26)):
                x0, y0, x1, y1 = boxes26[bi]
                if not wide_foreground_gate(boxes26[bi], w, h):
                    dark.append(-1.0)  # tiny distant bleacher box: gated to 0, dark ratio not needed
                    continue
                crop_b = bgr[max(0, int(y0)):min(h, int(y1)), max(0, int(x0)):min(w, int(x1))]
                dark.append(fast_dark_suit_ratio(crop_b) if crop_b.size > 0 else 0.0)
            ref_tid, role_map = role_tracker.step(ids26, boxes26, dark, w, h)
            dets = [
                {"xyxy": boxes26[bi], "tid": tid, "conf": float(confs[bi]) if bi < len(confs) else 0.0, "dark": dark[bi],
                 "poly": polys26[bi] if bi < len(polys26) else None}
                for bi, tid in enumerate(ids26)
            ]
            ath: dict[str, dict[str, Any]] = {}
            for bi, tid in enumerate(ids26):
                rname = role_map.get(tid)
                if rname in ATHLETE_ROLES:
                    b = boxes26[bi].tolist()
                    ath[rname] = {"tid": tid, "box": b, "poly": polys26[bi] if bi < len(polys26) else None, "src": 1}
                    last_ath_centers[rname] = (int(0.5 * (b[0] + b[2])), int(0.5 * (b[1] + b[3])))
            timers["roles"] += time.perf_counter() - t0
            sam_used = False
            if models.sam2 is not None and len(ath) < 2 and len(last_ath_centers) == 2:
                run_sam = True
                if len(ath) == 1:
                    only_box = next(iter(ath.values()))["box"]
                    ocx = 0.5 * (only_box[0] + only_box[2])
                    ocy = 0.5 * (only_box[1] + only_box[3])
                    rad = 1.65 * max(only_box[2] - only_box[0], only_box[3] - only_box[1], 0.12 * max(w, h))
                    run_sam = all(math.hypot(cx_l - ocx, cy_l - ocy) <= rad for cx_l, cy_l in last_ath_centers.values())
                if run_sam:
                    t0 = time.perf_counter()
                    pts = [[list(last_ath_centers["athlete_a"])], [list(last_ath_centers["athlete_b"])]]
                    sres = models.sam2.predict(bgr, points=pts, labels=[[1], [1]], device=models.device, verbose=False)[0]
                    if sres.masks is not None and len(sres.masks.xy) >= 2:
                        for idx_s, rname in enumerate(ATHLETE_ROLES):
                            poly = sres.masks.xy[idx_s]
                            if len(poly) >= 3:
                                prev_tid = ath.get(rname, {}).get("tid")
                                ath[rname] = {"tid": prev_tid, "poly": poly, "src": 2, "box": [
                                    float(poly[:, 0].min()), float(poly[:, 1].min()), float(poly[:, 0].max()), float(poly[:, 1].max())]}
                                sam_used = True
                    n_sam += 1
                    timers["sam2"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            for rname, opp in (("athlete_a", "athlete_b"), ("athlete_b", "athlete_a")):
                if rname not in ath:
                    continue
                opp_poly = ath.get(opp, {}).get("poly")
                pose_img = mask_opponent_pixels(bgr, opp_poly) if mask_opponent_for_pose else bgr
                body_jobs.append((j, rname))
                body_prep.append(models.body.preprocess(pose_img, ath[rname]["box"]))
            ref = None
            ref_bi = next((bi for bi, tid in enumerate(ids26) if tid == ref_tid), None)
            if ref_bi is not None:
                rcrop, roff, lbox = crop_referee_for_wholebody(bgr, boxes26[ref_bi])
                ref = {"box": boxes26[ref_bi], "crop": roff, "lbox": lbox, "kp": None, "sc": None}
                ref_jobs.append(j)
                ref_prep.append(models.rtmw.preprocess(rcrop, lbox))
                ref_crops.append((rcrop, roff, lbox))
            timers["pose_prep"] += time.perf_counter() - t0
            recs.append({"t": t_sec, "fi": fi, "thumb": thumb, "cut_score": cut, "dets": dets, "ref_tid": ref_tid,
                         "ath": ath, "sam_used": sam_used, "ref": ref, "raises": []})

        t0 = time.perf_counter()
        body_out = models.body.run_prepared(body_prep)
        ref_out = models.rtmw.run_prepared(ref_prep)
        timers["pose_gpu"] += time.perf_counter() - t0
        for (j, rname), (kp, sc) in zip(body_jobs, body_out, strict=True):
            recs[j]["ath"][rname]["pose"] = (kp, sc)

        # Referee hands: posture from float32 keypoints (what the cache stores), MediaPipe + student tiles
        t0 = time.perf_counter()
        tiles: list[np.ndarray] = []
        tile_slots: list[dict[str, Any]] = []
        for j, (kp, sc), (rcrop, roff, _lbox) in zip(ref_jobs, ref_out, ref_crops, strict=True):
            kp133 = np.asarray(kp, np.float32)
            sc133 = np.asarray(sc, np.float32)
            rec = recs[j]
            rec["ref"]["kp"], rec["ref"]["sc"] = kp133, sc133
            ch, cw = rcrop.shape[:2]
            kp_frame = kp133[:, :2] + np.array(roff[:2], dtype=np.float32)
            for arm, is_strict in candidate_raise_arms(kp133, sc133, cw, ch):
                r: dict[str, Any] = {"arm": arm, "strict": is_strict, "zoom_ok": False, "mp_lms": None, "tile_ok": False}
                h_rgb = extract_zoomed_hand_rgb(rcrop, kp133, arm)
                if h_rgb is not None and h_rgb.size > 0 and models.mp_hand is not None:
                    r["zoom_ok"] = True
                    mp_res = models.mp_hand.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(h_rgb)))
                    if mp_res.hand_landmarks:
                        r["mp_lms"] = np.array([[lm.x, lm.y, lm.z] for lm in mp_res.hand_landmarks[0]], dtype=np.float32)
                geom = crop_votes[arm].hand_tile_geometry(kp_frame, sc133, arm, rec["t"])
                if geom is not None:
                    (cx, cy), side = geom
                    bgr = batch[j][2]
                    r.update({"tile_ok": True, "tile_center": (cx, cy), "tile_side": side})
                    side_i = int(max(MIN_HAND_SIDE, round(side)))
                    r["crop_jpeg"] = _encode_jpeg(crop_pad(bgr, cx, cy, side_i))
                    if models.student is not None:
                        tiles.append(build_student_hand_crop(bgr, (cx, cy), side))
                        tile_slots.append(r)
                rec["raises"].append(r)
        timers["hands"] += time.perf_counter() - t0
        if tiles:
            t0 = time.perf_counter()
            pv, ps, emb = models.student_predict(tiles)
            for i, r in enumerate(tile_slots):
                r["pv"], r["ps"], r["emb"] = pv[i], ps[i], emb[i]
            timers["student"] += time.perf_counter() - t0
        for rec in recs:
            builder.add_frame(rec)

    reader.join(timeout=5)
    n_dense = 0
    if dense_stride > 0 and builder.raises:
        t0 = time.perf_counter()
        n_dense = _dense_raise_pass(video_path, models, builder, reader.native_fps, reader.stride, dense_stride, mp)
        timers["dense"] = time.perf_counter() - t0
    wall = time.perf_counter() - t_wall0
    n = len(builder.t)
    timing = {
        "wall_sec": round(wall, 2),
        "frames": n,
        "fps_processed": round(n / max(wall, 1e-6), 2),
        "decode_sec": round(reader.decode_sec, 2),
        "sam2_calls": n_sam,
        "dense_frames": n_dense,
        **{f"{k}_sec": round(v, 2) for k, v in timers.items()},
    }
    meta = {
        "match_id": match_id,
        "mask_version": mask_version,
        "fps": target_fps,
        "native_fps": reader.native_fps,
        "stride": reader.stride,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "frame_hw": list(frame_hw or (0, 0)),
        "mask_opponent_for_pose": mask_opponent_for_pose,
        "dense_stride": dense_stride,
        "models": models.describe(),
        "timing": timing,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return builder.build(meta), timing


# ------------------------------------------------------------------------------------------- dense raise pass
def _raise_episodes(builder: BoutFeatureBuilder, gap_sec: float = 1.0) -> list[list[dict[str, Any]]]:
    eps: list[list[dict[str, Any]]] = []
    last_ep_by_arm: dict[str, int] = {}
    for r in builder.raises:
        t = builder.t[r["frame"]]
        arm = str(r["arm"])
        prev_ei = last_ep_by_arm.get(arm)
        if prev_ei is not None and t - builder.t[eps[prev_ei][-1]["frame"]] <= gap_sec:
            eps[prev_ei].append(r)
        else:
            last_ep_by_arm[arm] = len(eps)
            eps.append([r])
    return eps


def _dense_raise_pass(video_path: Path, models: Any, builder: BoutFeatureBuilder, native_fps: float, stride: int,
                      dense_stride: int, mp: Any, chunk: int = 16) -> int:
    """Referee RTMW + MediaPipe + student on the extra native frames inside each raise episode."""
    from rollmetrics.video.hand_student import HAND_KP, HAND_SPAN_SCALE, hand_center_and_span

    fi_to_frame = {fi: k for k, fi in enumerate(builder.fi)}
    sampled = set(builder.fi)
    wanted: list[tuple[int, int, str]] = []  # (fi, episode, arm)
    for ei, ep in enumerate(_raise_episodes(builder)):
        f0, f1 = builder.fi[ep[0]["frame"]], builder.fi[ep[-1]["frame"]]
        for fi in range(max(0, f0 - stride + dense_stride), f1 + stride, dense_stride):
            if fi not in sampled:
                wanted.append((fi, ei, ep[0]["arm"]))
    if not wanted:
        return 0
    wanted.sort()
    sampled_sorted = np.asarray(builder.fi)
    cap = cv2.VideoCapture(str(video_path))
    pending: list[tuple[int, int, str, np.ndarray]] = []
    ep_spans: dict[int, list[float]] = {}

    def _flush() -> None:
        jobs: list[dict[str, Any]] = []
        prep: list[Any] = []
        crops: list[np.ndarray] = []
        for fi, ei, arm, bgr in pending:
            k = int(np.argmin(np.abs(sampled_sorted - fi)))
            box = builder.ref_box[fi_to_frame[int(sampled_sorted[k])]]
            if not np.all(np.isfinite(box)):
                continue
            rcrop, roff, lbox = crop_referee_for_wholebody(bgr, box)
            jobs.append({"t": fi / native_fps, "fi": fi, "episode": ei, "arm": arm, "crop": roff, "_bgr": bgr})
            prep.append(models.rtmw.preprocess(rcrop, lbox))
            crops.append(rcrop)
        tiles: list[np.ndarray] = []
        slots: list[dict[str, Any]] = []
        for d, (kp, sc), rcrop in zip(jobs, models.rtmw.run_prepared(prep), crops, strict=True):
            kp133, sc133 = np.asarray(kp, np.float32), np.asarray(sc, np.float32)
            d["kp"], d["sc"] = kp133, sc133
            arm = d["arm"]
            h_rgb = extract_zoomed_hand_rgb(rcrop, kp133, arm)
            if h_rgb is not None and h_rgb.size > 0 and models.mp_hand is not None:
                res = models.mp_hand.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(h_rgb)))
                if res.hand_landmarks:
                    d["mp_lms"] = np.array([[lm.x, lm.y, lm.z] for lm in res.hand_landmarks[0]], dtype=np.float32)
            kp_frame = kp133 + np.array(d["crop"][:2], dtype=np.float32)
            center, span = hand_center_and_span(kp_frame, sc133, arm)
            if center is not None:
                spans = ep_spans.setdefault(d["episode"], [])
                if span is not None and span > 1.0:
                    spans.append(span)
                if spans:
                    side = HAND_SPAN_SCALE * float(np.median(spans))
                else:
                    _hs, _he, wi, el = HAND_KP[arm]
                    side = HAND_SPAN_SCALE * 0.7 * float(np.linalg.norm(kp_frame[wi] - kp_frame[el]))
                bgr = d["_bgr"]
                d.update({"tile_ok": True, "tile_center": center, "tile_side": side})
                d["crop_jpeg"] = _encode_jpeg(crop_pad(bgr, center[0], center[1], int(max(MIN_HAND_SIDE, round(side)))))
                if models.student is not None:
                    tiles.append(build_student_hand_crop(bgr, center, side))
                    slots.append(d)
        if tiles:
            pv, ps, emb = models.student_predict(tiles)
            for i, d in enumerate(slots):
                d["pv"], d["ps"], d["emb"] = pv[i], ps[i], emb[i]
        for d in jobs:
            d.pop("_bgr", None)
            builder.dense.append(d)
        pending.clear()

    try:
        pos = -1
        for fi, ei, arm in wanted:
            if pos < 0 or fi < pos or fi - pos > 4 * stride:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                pos = fi
            while pos < fi:
                if not cap.grab():
                    break
                pos += 1
            ok, bgr = cap.read()
            pos += 1
            if not ok:
                continue
            pending.append((fi, ei, arm, bgr))
            if len(pending) >= chunk:
                _flush()
        if pending:
            _flush()
    finally:
        cap.release()
    return len(builder.dense)


# ------------------------------------------------------------------------------------------- GPU monitoring
class GpuSampler(threading.Thread):
    """Samples GPU utilisation and memory once a second (pynvml, else nvidia-smi); keeps (t, util, mem_mib)."""

    def __init__(self, period: float = 1.0) -> None:
        super().__init__(daemon=True)
        self.period = period
        self.samples: list[tuple[float, float, float]] = []
        self.cpu_samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._nvml = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(0))
        except Exception:  # noqa: BLE001 - optional dependency or no GPU
            self._nvml = None
        self.available = self._nvml is not None or shutil.which("nvidia-smi") is not None

    def _read(self) -> tuple[float, float] | None:
        if self._nvml is not None:
            nv, hd = self._nvml
            u = nv.nvmlDeviceGetUtilizationRates(hd)
            m = nv.nvmlDeviceGetMemoryInfo(hd)
            return float(u.gpu), float(m.used) / 2**20
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5, check=False).stdout.strip().splitlines()
            u, m = out[0].split(",")
            return float(u), float(m)
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _cpu_times() -> tuple[float, float] | None:
        try:
            vals = [float(v) for v in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        except (OSError, ValueError, IndexError):
            return None
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0.0)
        return sum(vals), idle

    def run(self) -> None:
        prev = self._cpu_times()
        while not self._stop.is_set():
            self._stop.wait(self.period)
            cur = self._cpu_times()
            if prev is not None and cur is not None and cur[0] > prev[0]:
                self.cpu_samples.append((time.time(), 100.0 * (1.0 - (cur[1] - prev[1]) / (cur[0] - prev[0]))))
            prev = cur
            r = self._read() if self.available else None
            if r is not None:
                self.samples.append((time.time(), r[0], r[1]))

    def stop(self) -> None:
        self._stop.set()

    def window(self, t0: float, t1: float) -> dict[str, float | None]:
        xs = [(u, m) for t, u, m in self.samples if t0 <= t <= t1]
        cs = [c for t, c in self.cpu_samples if t0 <= t <= t1]
        cpu = round(float(np.mean(cs)), 1) if cs else None
        if not xs:
            return {"gpu_util_mean": None, "gpu_mem_max_mib": None, "cpu_util_mean": cpu}
        return {"gpu_util_mean": round(float(np.mean([u for u, _ in xs])), 1), "gpu_mem_max_mib": round(max(m for _, m in xs), 0),
                "cpu_util_mean": cpu}


# ------------------------------------------------------------------------------------------------- storage
def _gcs(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["gcloud", "storage", *args], capture_output=True, text=True, check=False)


def list_done(prefix: str) -> set[str]:
    """match_ids whose meta.json exists under prefix (local dir or gs://)."""
    if prefix.startswith("gs://"):
        p = _gcs("ls", f"{prefix.rstrip('/')}/*/meta.json")
        return {line.rstrip("/").split("/")[-2] for line in p.stdout.splitlines() if line.endswith("meta.json")}
    root = Path(prefix)
    return {d.name for d in root.iterdir() if (d / "meta.json").is_file()} if root.is_dir() else set()


def write_bout(prefix: str, match_id: str, bf: Any, tmp_dir: Path) -> dict[str, Any]:
    import hashlib

    data = bf.to_bytes()
    meta = dict(bf.meta)
    meta["features_bytes"] = len(data)
    meta["features_sha256"] = hashlib.sha256(data).hexdigest()
    dst = f"{prefix.rstrip('/')}/{match_id}"
    if dst.startswith("gs://"):
        lf = tmp_dir / f"{match_id}.features.npz"
        lm = tmp_dir / f"{match_id}.meta.json"
        lf.write_bytes(data)
        lm.write_text(json.dumps(meta, indent=1, sort_keys=True))
        p1 = _gcs("cp", str(lf), f"{dst}/features.npz")
        p2 = _gcs("cp", str(lm), f"{dst}/meta.json") if p1.returncode == 0 else p1
        lf.unlink(missing_ok=True)
        lm.unlink(missing_ok=True)
        if p2.returncode != 0:
            raise RuntimeError(f"upload failed for {match_id}: {p2.stderr[-400:]}")
    else:
        Path(dst).mkdir(parents=True, exist_ok=True)
        (Path(dst) / "features.npz").write_bytes(data)
        (Path(dst) / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    return meta


# --------------------------------------------------------------------------------------------- job runner
def _worker_main(wid: int, cfg: dict[str, Any], in_q: Any, out_q: Any) -> None:  # pragma: no cover - GPU job
    os.environ.setdefault("OMP_NUM_THREADS", str(cfg.get("omp_threads", 2)))
    cv2.setNumThreads(int(cfg.get("cv2_threads", 2)))
    try:
        import torch

        torch.set_num_threads(int(cfg.get("torch_threads", 2)))
    except ImportError:
        pass
    models = ExtractorModels(Path(cfg["model_dir"]), cfg["device"], rtmw_mode=cfg["rtmw_mode"], use_sam2=cfg["sam2"],
                             student=cfg["student"], yolo_imgsz=cfg["yolo_imgsz"], half=cfg.get("half", False),
                             paths=cfg.get("paths"))
    out_q.put({"worker": wid, "ready": True, "models": models.describe()})
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"fx_w{wid}_"))
    while True:
        job = in_q.get()
        if job is None:
            break
        mid, local_mp4 = job["match_id"], Path(job["local_mp4"])
        t0 = time.time()
        try:
            for attempt in range(3):  # transient CUDA OOM when several workers peak together: back off and retry
                try:
                    bf, timing = extract_bout_features(local_mp4, models, match_id=mid, mask_version=job["mask_version"],
                                                       target_fps=cfg["fps"], batch_frames=cfg["batch_frames"],
                                                       end_sec=cfg.get("end_sec"), dense_stride=cfg.get("dense_stride", 0))
                    break
                except Exception as exc:
                    if attempt == 2 or "memory" not in str(exc).lower():
                        raise
                    print(f"[fx] w{wid} {mid}: GPU memory error, retry {attempt + 1}", flush=True)
                    try:
                        import torch

                        torch.cuda.empty_cache()
                    except ImportError:
                        pass
                    time.sleep(20 + 20 * wid)
            bf.meta["extractor_version"] = cfg["extractor_version"]
            bf.meta["video_uri"] = job.get("video_uri")
            meta = write_bout(job["prefix"], mid, bf, tmp_dir)
            out_q.put({"worker": wid, "match_id": mid, "ok": True, "t0": t0, "t1": time.time(), "timing": timing,
                       "bytes": meta["features_bytes"], "n_raise_frames": meta["n_raise_frames"],
                       "duration_sec": job.get("duration_sec")})
        except Exception as exc:  # noqa: BLE001 - report and continue with the next bout
            import traceback

            out_q.put({"worker": wid, "match_id": mid, "ok": False, "error": f"{exc}", "tb": traceback.format_exc()[-2000:],
                       "t0": t0, "t1": time.time()})
        finally:
            if job.get("cleanup"):
                local_mp4.unlink(missing_ok=True)


def run_extraction_task(args: argparse.Namespace) -> dict[str, Any]:  # pragma: no cover - GPU job
    import multiprocessing as mproc

    from rollmetrics.video.cv_batch_job import load_split_bouts, select_shard_items

    ev = args.extractor_version or extractor_version_name(rtmw_mode=args.rtmw_mode, sam2=args.sam2, fps=args.fps,
                                                          student=args.student)
    prefix = cache_prefix(args.output, ev, "")
    fams = {f for f in args.families.replace(";", ",").split(",") if f} or None
    bouts = load_split_bouts(args.dataset, splits_path=args.splits, split_name=args.split, max_bouts=args.max_bouts,
                             hud_templates=fams)
    if args.only:
        keep = {m for m in args.only.replace(";", ",").split(",") if m}
        bouts = [b for b in bouts if str(b["match_id"]) in keep]
    for b in bouts:
        b["_mask_version"] = (mask_version_for_uri(str(b.get(args.video_field) or b.get("gcs_masked_uri") or ""))
                              if args.mask_version == "auto" else args.mask_version)
    bouts.sort(key=lambda r: -float(r.get("duration_sec") or 0.0))  # longest first, round-robin balances tasks
    mine = select_shard_items(bouts, args.task_index, args.task_count)
    done: set[tuple[str, str]] = set()
    if args.resume:
        for mv in sorted({b["_mask_version"] for b in mine}):
            done |= {(mv, m) for m in list_done(cache_prefix(args.output, ev, mv))}
    todo = [b for b in mine if (b["_mask_version"], str(b["match_id"])) not in done]
    print(f"[fx] task {args.task_index}/{args.task_count} {ev} {args.mask_version}: {len(todo)} to extract "
          f"({len(mine) - len(todo)} cached) -> {prefix}", flush=True)
    summary: dict[str, Any] = {"task_index": args.task_index, "task_count": args.task_count, "extractor_version": ev,
                               "mask_version": args.mask_version, "bouts": [], "workers": args.workers}
    if not todo:
        return summary
    cfg = {"model_dir": str(args.model_dir), "device": args.device, "rtmw_mode": args.rtmw_mode, "sam2": args.sam2,
           "student": args.student, "yolo_imgsz": args.yolo_imgsz, "fps": args.fps, "batch_frames": args.batch_frames,
           "extractor_version": ev, "end_sec": args.end_sec,
           "half": args.half, "cv2_threads": args.cv2_threads, "dense_stride": args.dense_stride}
    sampler = GpuSampler()
    sampler.start()
    cfg["paths"] = prepare_model_files(Path(args.model_dir), rtmw_mode=args.rtmw_mode, use_sam2=args.sam2)
    print(f"[fx] model files: {json.dumps(cfg['paths'])}", flush=True)
    t_task0 = time.time()
    ctx = mproc.get_context("spawn")
    in_q, out_q = ctx.Queue(), ctx.Queue()
    n_workers = max(1, min(args.workers, len(todo)))
    procs = [ctx.Process(target=_worker_main, args=(i, cfg, in_q, out_q), daemon=True) for i in range(n_workers)]
    for p in procs:
        p.start()
    dl_dir = Path(tempfile.mkdtemp(prefix="fx_dl_"))

    def _download(row: dict[str, Any]) -> dict[str, Any] | None:
        uri = str(row.get(args.video_field) or row.get("gcs_masked_uri") or row.get("gcs_video_uri") or "")
        mid = str(row["match_id"])
        if uri.startswith("gs://"):
            dst = dl_dir / f"{mid}.mp4"
            if _gcs("cp", uri, str(dst)).returncode != 0:
                print(f"[fx] skip {mid}: download failed {uri}", flush=True)
                return None
            return {"match_id": mid, "local_mp4": str(dst), "cleanup": True, "video_uri": uri,
                    "duration_sec": row.get("duration_sec")}
        if uri and Path(uri).is_file():
            return {"match_id": mid, "local_mp4": uri, "cleanup": False, "video_uri": uri, "duration_sec": row.get("duration_sec")}
        print(f"[fx] skip {mid}: no video ({uri})", flush=True)
        return None

    # Downloader thread keeps at most n_workers + 2 bouts staged ahead of the workers
    slots = threading.Semaphore(n_workers + 2)
    state = {"queued": 0, "dispatch_done": False}

    def _dispatch() -> None:
        for row in todo:
            slots.acquire()
            job = _download(row)
            if job is None:
                slots.release()
                continue
            mv = job["mask_version"] = row["_mask_version"]
            job["prefix"] = cache_prefix(args.output, ev, mv)
            in_q.put(job)
            state["queued"] += 1
        state["dispatch_done"] = True

    disp = threading.Thread(target=_dispatch, daemon=True)
    disp.start()
    results: list[dict[str, Any]] = []
    while not (state["dispatch_done"] and len(results) >= state["queued"]):
        try:
            msg = out_q.get(timeout=1.0)
        except queue.Empty:
            if not any(p.is_alive() for p in procs):
                print("[fx] all workers exited", flush=True)
                break
            continue
        if msg.get("ready"):
            print(f"[fx] worker {msg['worker']} ready: {json.dumps(msg['models'])}", flush=True)
            continue
        msg.update(sampler.window(msg["t0"], msg["t1"]))
        results.append(msg)
        if msg.get("ok"):
            tm = msg["timing"]
            print(f"[fx] {msg['match_id']:34s} w{msg['worker']} {tm['frames']}f {tm['wall_sec']}s "
                  f"({tm['fps_processed']} fps) gpu={msg.get('gpu_util_mean')}% cpu={msg.get('cpu_util_mean')}% raises={msg['n_raise_frames']} "
                  f"{msg['bytes'] / 1e6:.1f}MB | yolo={tm['yolo_sec']} pose={tm['pose_gpu_sec']} prep={tm['pose_prep_sec']} "
                  f"hands={tm['hands_sec']} st={tm['student_sec']} sam={tm['sam2_sec']} wait={tm['wait_decode_sec']}", flush=True)
        else:
            print(f"[fx] FAILED {msg['match_id']}: {msg.get('error')}\n{msg.get('tb')}", flush=True)
        slots.release()
    for _ in procs:
        in_q.put(None)
    for p in procs:
        p.join(timeout=60)
    sampler.stop()
    t_task1 = time.time()
    summary["bouts"] = results
    summary["task_wall_sec"] = round(t_task1 - t_task0, 1)
    summary.update({f"task_{k}": v for k, v in sampler.window(t_task0, t_task1).items()})
    summary["gpu_samples"] = [(round(t - t_task0, 1), u, m) for t, u, m in sampler.samples]
    ok = [r for r in results if r.get("ok")]
    summary["ok"] = len(ok)
    summary["failed"] = len(results) - len(ok)
    print(f"[fx] task done: {len(ok)} ok, {summary['failed']} failed in {summary['task_wall_sec']}s, "
          f"GPU util mean {summary.get('task_gpu_util_mean')}%, CPU {summary.get('task_cpu_util_mean')}%", flush=True)
    tmp = dl_dir / f"_task_{args.task_index:03d}.json"
    tmp.write_text(json.dumps(summary, indent=1))
    dst = f"{prefix.rstrip('/')}/_tasks/task_{args.task_index:03d}_{int(t_task0)}.json"
    if dst.startswith("gs://"):
        _gcs("cp", str(tmp), dst)
    else:
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(tmp, dst)
    shutil.rmtree(dl_dir, ignore_errors=True)
    return summary


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser(description="RollMetrics per-bout CV feature cache extractor")
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=None)
    ap.add_argument("--split", default="calibration")
    ap.add_argument("--output", default=DEFAULT_CACHE_ROOT, help="cache root (gs:// or local dir)")
    ap.add_argument("--mask-version", default="auto",
                    help="auto (from the video file name: masked.mp4 -> hudmask_v1, masked_v2.mp4 -> hudmask_v2) or a fixed tag")
    ap.add_argument("--video-field", default="gcs_masked_uri")
    ap.add_argument("--extractor-version", default="")
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get("ROLLMETRICS_MODEL_DIR", "data/runtime/models")))
    ap.add_argument("--device", default=os.environ.get("ROLLMETRICS_CV_DEVICE", "cpu"))
    ap.add_argument("--rtmw-mode", choices=sorted(RTMW_URLS), default="performance")
    ap.add_argument("--sam2", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--student", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--half", action="store_true", help="YOLO fp16 (changes features; off for parity)")
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--yolo-imgsz", type=int, default=960)
    ap.add_argument("--batch-frames", type=int, default=16)
    ap.add_argument("--dense-stride", type=int, default=2, help="native-frame stride of the dense raise pass (0 = off)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("ROLLMETRICS_FX_WORKERS", "3")))
    ap.add_argument("--cv2-threads", type=int, default=2)
    ap.add_argument("--task-index", type=int, default=int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0")))
    ap.add_argument("--task-count", type=int, default=int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1")))
    ap.add_argument("--max-bouts", type=int, default=None)
    ap.add_argument("--only", default="", help="match_ids separated by ',' or ';'")
    ap.add_argument("--families", default="", help="HUD families separated by ',' or ';' (default all)")
    ap.add_argument("--end-sec", type=float, default=None, help="debug: stop each bout at this second")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args(argv)
    summary = run_extraction_task(args)
    return 0 if summary.get("failed", 0) == 0 else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
