"""Pure-CV student hand-signal classifier for the streaming referee cascade ($0 API cost at match time).

The student (scripts/train_hand_student.py) is DINOv2-S/14 with its last 4 blocks fine-tuned on referee hand
panels, with two heads:
  value  : +2 / +3 / +4
  signal : points / advantage / penalty / other / unusable
It was trained on RTMW-centred raw-pixel hand tiles at about 2.6x the hand span. `build_student_hand_crop`
rebuilds that distribution from the native frame, and `StudentHandVote` turns per-frame probabilities into a
causal per-raise decision (running mean over the current vertical raise, never looking ahead).

Off by default. Enable with ROLLMETRICS_HAND_STUDENT=1 (optional ROLLMETRICS_HAND_STUDENT_PATH, defaults to
<model_dir>/hand_student_v1/student_final.onnx, then .pt).
"""

from __future__ import annotations

import json
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

STUDENT_SIZE = 224
TILE_SIZE = 360  # render_burst_gifs.VID_TILE
TILE_BORDER = 6  # train_hand_from_labels.tile_images trims the coloured clip border
HAND_SPAN_SCALE = 2.6  # render_burst_gifs: hand_side = max(56, 2.6 * median RTMW hand span)
MIN_HAND_SIDE = 56
VALUE_KINDS: tuple[str, ...] = ("two_fingers_vertical", "three_fingers_vertical", "four_fingers_vertical")
SIGNAL_CLASSES: tuple[str, ...] = ("points", "advantage", "penalty", "other", "unusable")
NON_POINT_MP_KINDS = frozenset({"penalty_fist", "point_deduction"})
STUDENT_ADVANTAGE_KIND = "student_open_palm_advantage"
HAND_KP = {"left": (91, 112, 9, 7), "right": (112, 133, 10, 8)}  # hand slice, wrist, elbow (COCO-WholeBody)

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
_CLAHE = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(3, 3))


def crop_pad(img: np.ndarray, cx: float, cy: float, s: int) -> np.ndarray:
    """s x s crop centred at (cx, cy); parts outside the frame are black (matches burst_tracker_v2.crop_pad)."""
    h, w = img.shape[:2]
    x0, y0 = round(cx - s / 2), round(cy - s / 2)
    out = np.zeros((s, s, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + s), min(h, y0 + s)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def hand_center_and_span(
    kp133: np.ndarray, sc133: np.ndarray, arm: str, *, kp_thr: float = 0.3
) -> tuple[tuple[float, float] | None, float | None]:
    """RTMW hand centre (mean of confident hand keypoints) and span, else a wrist-extrapolated centre.

    Same rule as burst_tracker_v2.track_burst: >= 5 hand keypoints above kp_thr give the centre and span;
    otherwise the centre is wrist + 0.45 * (wrist - elbow) and the span is unknown.
    When stray hand keypoints inflate span beyond physical forearm bounds (> 1.30x forearm or > 90 px
    without a valid forearm), trims radial outliers and caps span at 1.30x forearm while leaving normal
    hand detections bit-exact.
    """
    hs, he, wi, el = HAND_KP["left" if arm == "left" else "right"]
    hand, hsc = np.asarray(kp133[hs:he, :2], dtype=np.float32), np.asarray(sc133[hs:he], dtype=np.float32)
    wrist = np.asarray(kp133[wi, :2], dtype=np.float32)
    elbow = np.asarray(kp133[el, :2], dtype=np.float32)
    forearm = float(np.linalg.norm(wrist - elbow)) if (float(sc133[wi]) > 0.2 and float(sc133[el]) > 0.2) else 0.0
    good = hand[hsc > kp_thr]
    if len(good) >= 5:
        span = float(max(np.ptp(good[:, 0]), np.ptp(good[:, 1])))
        if (forearm > 5.0 and span > 1.30 * forearm) or (forearm <= 5.0 and span > 90.0):
            if forearm > 5.0:
                d_w = np.linalg.norm(good - wrist[None, :], axis=1)
                inliers = good[d_w <= max(28.0, 1.65 * forearm)]
                if len(inliers) >= 5:
                    good = inliers
            med = np.median(good, axis=0)
            dists = np.linalg.norm(good - med[None, :], axis=1)
            med_d = float(np.median(dists))
            if len(good) >= 7 and med_d > 1.0:
                inliers2 = good[dists <= max(20.0, 3.2 * med_d)]
                if len(inliers2) >= 5:
                    good = inliers2
            span = float(max(np.ptp(good[:, 0]), np.ptp(good[:, 1])))
            if forearm > 5.0:
                span = min(span, 1.30 * forearm)
        return (float(good[:, 0].mean()), float(good[:, 1].mean())), span
    if float(sc133[wi]) > kp_thr and float(sc133[el]) > kp_thr:
        f = wrist + 0.45 * (wrist - elbow)
        return (float(f[0]), float(f[1])), None
    return None, None


def build_student_hand_crop(frame_bgr: np.ndarray, center: tuple[float, float], hand_side: float) -> np.ndarray:
    """Native-frame hand tile matching the student's training clips (224 x 224 BGR uint8)."""
    side = int(max(MIN_HAND_SIDE, round(hand_side)))
    raw = crop_pad(frame_bgr, center[0], center[1], side)
    tile = cv2.resize(raw, (TILE_SIZE, TILE_SIZE), interpolation=cv2.INTER_CUBIC if side < TILE_SIZE else cv2.INTER_AREA)
    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _CLAHE.apply(lab[..., 0])
    tile = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    b = TILE_BORDER
    tile = tile[b:-b, b:-b]
    return cv2.resize(tile, (STUDENT_SIZE, STUDENT_SIZE), interpolation=cv2.INTER_CUBIC)


def calibrated_thresholds_ok(meta: dict[str, Any]) -> bool:
    """True when the checkpoint carries usable OOF-calibrated gates (a 1.0 gate means calibration found none)."""
    try:
        v, n = float(meta["value_threshold"]), float(meta["nonpoints_threshold"])
    except (KeyError, TypeError, ValueError):
        return False
    return 0.0 < v < 1.0 and 0.0 < n < 1.0


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def preprocess_batch(tiles_bgr: list[np.ndarray]) -> np.ndarray:
    x = np.stack([cv2.cvtColor(t, cv2.COLOR_BGR2RGB) for t in tiles_bgr]).astype(np.float32) / 255.0
    return ((x.transpose(0, 3, 1, 2) - _MEAN) / _STD).astype(np.float32)


class HandStudentClassifier:
    """Loads student_final.onnx (onnxruntime, CUDA when available) or student_final.pt (torch, offline hub repo)."""

    def __init__(self, path: Path, *, device: str = "cpu", meta: dict[str, Any] | None = None) -> None:
        self.path = Path(path)
        meta_path = self.path.with_suffix(".json")
        self.meta: dict[str, Any] = meta if meta is not None else (
            json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        )
        self.value_threshold = float(os.environ.get("ROLLMETRICS_HAND_STUDENT_VALUE_THR", self.meta.get("value_threshold", 0.8)))
        self.nonpoints_threshold = float(
            os.environ.get("ROLLMETRICS_HAND_STUDENT_NONPOINTS_THR", self.meta.get("nonpoints_threshold", 0.6))
        )
        if not calibrated_thresholds_ok(self.meta):
            print(f"[hand_student] warning: no calibrated thresholds in {meta_path}; using defaults", flush=True)
        self.last_clip_stats: dict[str, Any] = {}
        # Paired control: also run a student-off gesture head + FSM on the same frames (no extra model calls)
        self.shadow_baseline = os.environ.get("ROLLMETRICS_HAND_STUDENT_SHADOW", "").strip().lower() in ("1", "true", "yes")
        # Signal classes that abstain instead of suppressing points (default: unusable)
        sup_unusable = os.environ.get("ROLLMETRICS_HAND_STUDENT_SUPPRESS_UNUSABLE", "").strip().lower() in ("1", "true", "yes")
        self.abstain_signals: frozenset[int] = frozenset() if sup_unusable else frozenset({4})
        # Optional debug dump of every student tile + probabilities (smoke tests); set per clip by the caller
        self.dump_dir: Path | None = None
        self._sess: Any = None
        self._torch: Any = None
        if self.path.suffix == ".onnx":
            import onnxruntime as ort

            providers = ["CPUExecutionProvider"]
            if device.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self._sess = ort.InferenceSession(str(self.path), providers=providers)
            self.backend = f"onnxruntime:{self._sess.get_providers()[0]}"
        else:
            self._torch, self._device = _load_torch_student(self.path, device)
            self.backend = f"torch:{self._device}"

    def dump(self, tile: np.ndarray, t_sec: float, arm: str, pv: np.ndarray, ps: np.ndarray, dec: Any) -> None:
        if self.dump_dir is None:
            return
        self.dump_dir.mkdir(parents=True, exist_ok=True)
        name = f"{t_sec:08.2f}_{arm}.jpg"
        cv2.imwrite(str(self.dump_dir / name), tile, [cv2.IMWRITE_JPEG_QUALITY, 85])
        rec = {"t": round(t_sec, 2), "arm": arm, "tile": name, "pv": [round(float(x), 4) for x in pv],
               "ps": [round(float(x), 4) for x in ps], "reason": dec.reason, "mp_kind": dec.mp_kind,
               "suppress": dec.suppress_points, "value_conf": round(dec.value_conf, 4), "signal": dec.signal,
               "signal_conf": round(dec.signal_conf, 4), "n": dec.n_frames}
        with (self.dump_dir / "student.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def predict(self, tiles_bgr: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Per-tile softmax probabilities: value (n, 3) and signal (n, 5)."""
        x = preprocess_batch(tiles_bgr)
        if self._sess is not None:
            lv, ls = self._sess.run(None, {"pixels": x})
        else:
            import torch

            with torch.no_grad():
                tv, ts = self._torch(torch.from_numpy(x).to(self._device))
            lv, ls = tv.float().cpu().numpy(), ts.float().cpu().numpy()
        return _softmax(np.asarray(lv, dtype=np.float32)), _softmax(np.asarray(ls, dtype=np.float32))


def _load_torch_student(path: Path, device: str) -> tuple[Any, str]:  # pragma: no cover - needs torch + hub repo
    import torch

    hub_dir = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"

    class _Student(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = torch.hub.load(str(hub_dir), "dinov2_vits14", source="local", pretrained=False, verbose=False)
            self.value = torch.nn.Linear(768, 3)
            self.signal = torch.nn.Linear(768, len(SIGNAL_CLASSES))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            f = self.backbone.forward_features(x)
            z = torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], 1)
            return self.value(z), self.signal(z)

    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    model = _Student()
    model.load_state_dict(ckpt["state_dict"])
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    return model.to(dev).eval(), dev


def load_hand_student_from_env(model_dir: Path, device: str = "cpu") -> HandStudentClassifier | None:
    """Returns the student when ROLLMETRICS_HAND_STUDENT is truthy and a checkpoint exists, else None."""
    if os.environ.get("ROLLMETRICS_HAND_STUDENT", "").strip().lower() not in ("1", "true", "yes", "on"):
        return None
    explicit = os.environ.get("ROLLMETRICS_HAND_STUDENT_PATH", "").strip()
    cands = [Path(explicit)] if explicit else [
        Path(model_dir) / "hand_student_v1" / "student_final.onnx",
        Path(model_dir) / "hand_student_v1" / "student_final.pt",
    ]
    for p in cands:
        if p.is_file():
            clf = HandStudentClassifier(p, device=device)
            print(
                f"[hand_student] loaded {p} ({clf.backend}) value_thr={clf.value_threshold:.3f} "
                f"nonpoints_thr={clf.nonpoints_threshold:.2f}",
                flush=True,
            )
            return clf
    raise FileNotFoundError(f"ROLLMETRICS_HAND_STUDENT is on but no checkpoint found in {cands}")


@dataclass
class StudentDecision:
    mp_kind: str | None = None
    suppress_points: bool = False
    applied: bool = False  # True when the student overrides MediaPipe for this frame
    reason: str = "none"
    value_conf: float = 0.0
    signal: str = "none"
    signal_conf: float = 0.0
    n_frames: int = 0


@dataclass
class StudentHandVote:
    """Causal per-raise aggregation of student probabilities and the MediaPipe override rule.

    A raise episode is consecutive vertical-raise frames on the same arm with gaps <= gap_sec. Decisions use the
    running mean of the last `window` frames of the current episode (the OOF thresholds were calibrated on
    burst means), and only once `min_frames` frames have been seen.
    """

    value_threshold: float = 0.8
    nonpoints_threshold: float = 0.6
    gap_sec: float = 1.0
    window: int = 12
    min_frames: int = 2
    # "unusable" (hand masked, out of frame, blurred) carries no evidence against a score, so by default it abstains
    # and the MediaPipe / rule vote stands. Smoke test: on masked broadcasts the raised hand often sits inside the
    # black scoreboard mask, and suppressing there erased real points.
    abstain_signals: frozenset[int] = frozenset({4})
    _arm: str = "none"
    _last_t: float = -1e9
    _pv: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=12))
    _ps: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=12))
    _spans: deque[float] = field(default_factory=lambda: deque(maxlen=15))
    _centers: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=3))
    stats: dict[str, int] = field(default_factory=lambda: {
        "frames": 0, "crops": 0, "episodes": 0, "points_override": 0, "suppress": 0, "drop_mp_nonpoints": 0,
        "abstain": 0,
    })

    def __post_init__(self) -> None:
        self._pv = deque(maxlen=self.window)
        self._ps = deque(maxlen=self.window)

    def _maybe_reset(self, t_sec: float, arm: str) -> None:
        if arm != self._arm or (t_sec - self._last_t) > self.gap_sec:
            self._pv.clear()
            self._ps.clear()
            self._spans.clear()
            self._centers.clear()
            self._arm = arm
            self.stats["episodes"] += 1
        self._last_t = t_sec

    def hand_tile(self, frame_bgr: np.ndarray, kp133_frame: np.ndarray, sc133: np.ndarray, arm: str,
                  t_sec: float) -> np.ndarray | None:
        """Causal crop: smoothed centre (last 3 frames) and median span (current episode) from RTMW keypoints
        expressed in native-frame pixels."""
        geom = self.hand_tile_geometry(kp133_frame, sc133, arm, t_sec)
        if geom is None:
            return None
        return build_student_hand_crop(frame_bgr, geom[0], geom[1])

    def observe_frame(self, t_sec: float, arm: str, tile_ok: bool) -> None:
        """Replays hand_tile's episode and counter bookkeeping without pixels (feature-cache scoring)."""
        self._maybe_reset(t_sec, arm)
        self.stats["frames"] += 1
        if tile_ok:
            self.stats["crops"] += 1

    def hand_tile_geometry(self, kp133_frame: np.ndarray, sc133: np.ndarray, arm: str,
                           t_sec: float) -> tuple[tuple[float, float], float] | None:
        """Causal tile centre and raw side in native pixels (the state update behind hand_tile)."""
        self._maybe_reset(t_sec, arm)
        self.stats["frames"] += 1
        center, span = hand_center_and_span(kp133_frame, sc133, arm)
        if center is None:
            return None
        if span is not None and span > 1.0:
            self._spans.append(span)
        self._centers.append(center)
        if self._spans:
            side = HAND_SPAN_SCALE * float(np.median(self._spans))
        else:  # no confident finger keypoints yet: hand span is about 0.7 x forearm length
            _hs, _he, wi, el = HAND_KP["left" if arm == "left" else "right"]
            forearm = float(np.linalg.norm(kp133_frame[wi, :2] - kp133_frame[el, :2]))
            side = HAND_SPAN_SCALE * 0.7 * forearm
        cx = float(np.mean([c[0] for c in self._centers]))
        cy = float(np.mean([c[1] for c in self._centers]))
        self.stats["crops"] += 1
        return (cx, cy), side

    def update(self, pv: np.ndarray, ps: np.ndarray, mp_kind: str | None) -> StudentDecision:
        """Adds one frame of student probabilities and returns the (possibly overridden) MediaPipe kind."""
        self._pv.append(np.asarray(pv, dtype=np.float32))
        self._ps.append(np.asarray(ps, dtype=np.float32))
        return self.decide(mp_kind)

    def decide(self, mp_kind: str | None) -> StudentDecision:
        n = len(self._pv)
        if n < self.min_frames:
            return StudentDecision(mp_kind=mp_kind, n_frames=n, reason="warmup")
        pv_m = np.mean(np.stack(self._pv), axis=0)
        ps_m = np.mean(np.stack(self._ps), axis=0)
        vi, si = int(np.argmax(pv_m)), int(np.argmax(ps_m))
        d = StudentDecision(mp_kind=mp_kind, value_conf=float(pv_m[vi]), signal=SIGNAL_CLASSES[si],
                            signal_conf=float(ps_m[si]), n_frames=n)
        if si == 0 and d.value_conf >= self.value_threshold:
            d.mp_kind, d.applied, d.reason = VALUE_KINDS[vi], True, "points_value"
            self.stats["points_override"] += 1
        elif si != 0 and si not in self.abstain_signals and d.signal_conf >= self.nonpoints_threshold:
            d.suppress_points, d.applied = True, True
            d.mp_kind = {1: STUDENT_ADVANTAGE_KIND, 2: "penalty_fist"}.get(si)
            d.reason = f"suppress_{SIGNAL_CLASSES[si]}"
            self.stats["suppress"] += 1
        elif si == 0 and d.signal_conf >= self.nonpoints_threshold and mp_kind in NON_POINT_MP_KINDS:
            d.mp_kind, d.applied, d.reason = None, True, "drop_mp_nonpoints"
            self.stats["drop_mp_nonpoints"] += 1
        else:
            d.reason = "abstain"
            self.stats["abstain"] += 1
        return d
