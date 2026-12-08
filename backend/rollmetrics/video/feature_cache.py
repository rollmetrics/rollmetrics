"""Per-bout CV feature cache for the streaming referee scorer (schema, IO, and CPU-only scoring).

Extraction (rollmetrics.video.feature_extractor, GPU) runs every vision model once per bout and stores the raw
observations here. Everything downstream of the vision models (referee role, posture, MediaPipe finger kind,
student gating, causal IBJJF gesture head, match FSM, decoder) can then be re-run from the cache on CPU in
milliseconds per bout, so scorer and threshold iterations never re-read video.

Cache key: (match_id, mask_version, extractor_version, fps). Layout:
  gs://rollmetrics-ibjjf-vault/feature_cache/<extractor_version>/<mask_version>/<match_id>/features.npz
  gs://rollmetrics-ibjjf-vault/feature_cache/<extractor_version>/<mask_version>/<match_id>/meta.json  (written last)
  gs://rollmetrics-ibjjf-vault/feature_cache/<extractor_version>/<mask_version>/manifest.jsonl

features.npz (np.savez_compressed, no pickled objects). F frames sampled at `fps`, D detections, R raise frames:
  frame level (F)
    t float64 seconds, fi int32 native frame index, cut_score float32 (mean abs thumb diff vs previous frame),
    thumb uint8 (F, 18, 32, 3) BGR thumbnails (camera cut / replay work without video)
    det_off int32 (F + 1) offsets into the detection arrays
    ref_tid int32 (-1 none), ath_tid int32 (F, 2) athlete_a / athlete_b track ids (-1 none)
    ath_box float32 (F, 2, 4) final athlete boxes (NaN absent), ath_src int8 (F, 2) 0 absent / 1 YOLO / 2 SAM 2.1
    ath_poly_off int32 (2F + 1), ath_poly_xy float32 (P, 2) final athlete polygons (native px)
    sam_used bool (F) SAM 2.1 re-split merged athletes on this frame
    ath_kp float32 (F, 2, 17, 2), ath_sc float32 (F, 2, 17), ath_has_pose bool (F, 2) opponent-masked RTMPose-17
    ref_box float32 (F, 4) YOLO referee box, ref_crop int32 (F, 4) wholebody crop window (x1, y1, x2, y2) in px,
    ref_lbox float32 (F, 4) crop-local box, ref_kp float32 (F, 133, 2) RTMW keypoints in crop px,
    ref_sc float32 (F, 133), ref_has_kp bool (F)
  detection level (D): det_xyxy float32 (D, 4), det_tid int32, det_conf float32, det_dark float32 (dark-suit ratio),
    det_poly_off int32 (D + 1), det_poly_xy float32 (Q, 2) YOLO26-seg polygons (native px)
  raise level (R): referee vertical-raise frames (posture from the float32 keypoints above)
    r_frame int32, r_arm int8 (0 left, 1 right), r_zoom_ok bool, r_mp_found bool, r_mp_lms float32 (R, 21, 3)
    r_tile_ok bool, r_tile_center float32 (R, 2), r_tile_side float32 (R), r_pv float32 (R, 3), r_ps float32 (R, 5),
    r_emb float16 (R, 768) student embedding, r_crop_off int64 (R + 1), r_crop_jpeg uint8 native-resolution raw hand
    crops (side x side JPEG, rebuild the student tile with hand_student.build_student_hand_crop)
  dense raise level (optional): extra native frames inside each raise episode (between the sampled frames, at
    `dense_stride`), referee box carried from the nearest sampled frame: dr_t, dr_fi, dr_episode, dr_arm,
    dr_ref_crop, dr_ref_kp, dr_ref_sc, dr_mp_lms, dr_tile_ok, dr_tile_center, dr_tile_side, dr_pv, dr_ps, dr_emb,
    dr_crop_off, dr_crop_jpeg (same meanings as the r_* arrays; the live scorer does not read them)
  meta_json uint8: UTF-8 JSON (match_id, versions, fps, native_fps, stride, frame_hw, model settings, timings)
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rollmetrics.video.cv_referee_cascade import CascadedMatchTally, classify_hand_ibjjf
from rollmetrics.video.hand_student import StudentHandVote
from rollmetrics.video.ref_gesture_detector import classify_ref_arm_posture
from rollmetrics.video.streaming_state_cascade import (
    CausalIBJJFGestureHead,
    CoupledMatchStateMachine,
    extract_athlete_pose_observables,
    extract_ibjjf_rulebook_features,
)

CACHE_SCHEMA_VERSION = "rollmetrics-feature-cache-1"
DEFAULT_CACHE_ROOT = "gs://rollmetrics-ibjjf-vault/feature_cache"
ATHLETE_ROLES: tuple[str, str] = ("athlete_a", "athlete_b")


def cache_prefix(root: str, extractor_version: str, mask_version: str, match_id: str = "") -> str:
    base = f"{root.rstrip('/')}/{extractor_version}/{mask_version}"
    return f"{base}/{match_id}" if match_id else base


# ---------------------------------------------------------------------------------------------- role assignment
def foreground_gate(box: Any, frame_w: int, frame_h: int) -> bool:
    """True when the box is large enough to vote for referee (same arithmetic as the live cascade)."""
    x0, y0, x1, y1 = box
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    return bool((bw * bh) / float(frame_w * frame_h) > 0.012)


def referee_vote(box: Any, dark_r: float, frame_w: int, frame_h: int) -> float:
    """Per-detection referee vote used by the streaming cascade (dark suit + upright aspect, foreground gate)."""
    x0, y0, x1, y1 = box
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    upright = float(np.clip((bh / bw - 0.9) / 1.4, 0.0, 1.0))
    fg_gate = 1.0 if foreground_gate(box, frame_w, frame_h) else 0.0
    return fg_gate * (0.60 * dark_r + 0.40 * upright)


def assign_roles(
    track_ref_votes: dict[int, list[float]],
    ids: list[int],
    boxes: np.ndarray,
    dark: list[float],
    frame_w: int,
    frame_h: int,
) -> tuple[int | None, dict[int, str]]:
    """Track-level referee vote plus the two largest remaining tracks as athletes (mutates track_ref_votes)."""
    for bi, tid in enumerate(ids):
        track_ref_votes.setdefault(tid, []).append(referee_vote(boxes[bi], dark[bi], frame_w, frame_h))
    ref_tid = max(ids, key=lambda tid: float(np.mean(track_ref_votes.get(tid, [0.0])))) if ids else None
    ref_score = float(np.mean(track_ref_votes.get(ref_tid, [0.0]))) if ref_tid is not None else 0.0
    if ref_score < 0.25:
        ref_tid = None
    non_ref = sorted(
        [(bi, tid, (boxes[bi][2] - boxes[bi][0]) * (boxes[bi][3] - boxes[bi][1])) for bi, tid in enumerate(ids) if tid != ref_tid],
        key=lambda x: x[2],
        reverse=True,
    )
    role_map: dict[int, str] = {}
    if ref_tid is not None:
        role_map[ref_tid] = "referee"
    if len(non_ref) >= 1:
        role_map[non_ref[0][1]] = "athlete_a"
    if len(non_ref) >= 2:
        role_map[non_ref[1][1]] = "athlete_b"
    return ref_tid, role_map


# --------------------------------------------------------------------------------------------------- container
def _pack_ragged(items: list[np.ndarray | None], width: int = 2, dtype: Any = np.float32) -> tuple[np.ndarray, np.ndarray]:
    off = np.zeros(len(items) + 1, dtype=np.int32)
    chunks: list[np.ndarray] = []
    for i, it in enumerate(items):
        n = 0 if it is None else len(it)
        off[i + 1] = off[i] + n
        if n:
            chunks.append(np.asarray(it, dtype=dtype).reshape(-1, width))
    flat = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, width), dtype=dtype)
    return off, flat


def pack_bytes(blobs: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    off = np.zeros(len(blobs) + 1, dtype=np.int64)
    for i, b in enumerate(blobs):
        off[i + 1] = off[i] + len(b)
    flat = np.frombuffer(b"".join(blobs), dtype=np.uint8) if blobs else np.zeros(0, dtype=np.uint8)
    return off, flat.copy()


@dataclass
class BoutFeatures:
    """In-memory view of one bout's features.npz (see module docstring for the schema)."""

    arrays: dict[str, np.ndarray]
    meta: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> np.ndarray:
        return self.arrays[key]

    @property
    def n_frames(self) -> int:
        return len(self.arrays["t"])

    @property
    def frame_hw(self) -> tuple[int, int]:
        h, w = self.meta["frame_hw"]
        return int(h), int(w)

    def poly(self, kind: str, i: int) -> np.ndarray | None:
        off, xy = self.arrays[f"{kind}_poly_off"], self.arrays[f"{kind}_poly_xy"]
        a, b = int(off[i]), int(off[i + 1])
        return xy[a:b] if b > a else None

    def athlete_poly(self, frame: int, slot: int) -> np.ndarray | None:
        return self.poly("ath", 2 * frame + slot)

    def frame_detections(self, frame: int) -> slice:
        off = self.arrays["det_off"]
        return slice(int(off[frame]), int(off[frame + 1]))

    def raise_crop(self, r: int) -> np.ndarray | None:
        import cv2

        off, blob = self.arrays["r_crop_off"], self.arrays["r_crop_jpeg"]
        a, b = int(off[r]), int(off[r + 1])
        if b <= a:
            return None
        return cv2.imdecode(blob[a:b], cv2.IMREAD_COLOR)

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        payload = dict(self.arrays)
        payload["meta_json"] = np.frombuffer(json.dumps(self.meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)
        np.savez_compressed(buf, **payload)
        return buf.getvalue()

    def save(self, path: Path) -> int:
        data = self.to_bytes()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(data)
        return len(data)

    @classmethod
    def load(cls, path: Path | str) -> BoutFeatures:
        with np.load(str(path), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if k != "meta_json"}
            meta = json.loads(bytes(z["meta_json"]).decode("utf-8")) if "meta_json" in z.files else {}
        return cls(arrays=arrays, meta=meta)


class BoutFeatureBuilder:
    """Accumulates per-frame observations in extraction order and packs them into BoutFeatures."""

    def __init__(self) -> None:
        self.t: list[float] = []
        self.fi: list[int] = []
        self.cut: list[float] = []
        self.thumb: list[np.ndarray] = []
        self.det_counts: list[int] = []
        self.det_xyxy: list[np.ndarray] = []
        self.det_tid: list[int] = []
        self.det_conf: list[float] = []
        self.det_dark: list[float] = []
        self.det_poly: list[np.ndarray | None] = []
        self.ref_tid: list[int] = []
        self.ath_tid: list[tuple[int, int]] = []
        self.ath_box: list[np.ndarray] = []
        self.ath_src: list[tuple[int, int]] = []
        self.ath_poly: list[np.ndarray | None] = []
        self.sam_used: list[bool] = []
        self.ath_kp: list[np.ndarray] = []
        self.ath_sc: list[np.ndarray] = []
        self.ath_has_pose: list[tuple[bool, bool]] = []
        self.ref_box: list[np.ndarray] = []
        self.ref_crop: list[np.ndarray] = []
        self.ref_lbox: list[np.ndarray] = []
        self.ref_kp: list[np.ndarray] = []
        self.ref_sc: list[np.ndarray] = []
        self.ref_has_kp: list[bool] = []
        self.raises: list[dict[str, Any]] = []
        self.dense: list[dict[str, Any]] = []

    def add_frame(self, rec: dict[str, Any]) -> None:
        nan4 = np.full(4, np.nan, dtype=np.float32)
        self.t.append(float(rec["t"]))
        self.fi.append(int(rec["fi"]))
        self.cut.append(float(rec.get("cut_score", 0.0)))
        self.thumb.append(rec["thumb"])
        dets = rec["dets"]
        self.det_counts.append(len(dets))
        for d in dets:
            self.det_xyxy.append(np.asarray(d["xyxy"], dtype=np.float32))
            self.det_tid.append(int(d["tid"]))
            self.det_conf.append(float(d["conf"]))
            self.det_dark.append(float(d["dark"]))
            self.det_poly.append(d.get("poly"))
        self.ref_tid.append(-1 if rec.get("ref_tid") is None else int(rec["ref_tid"]))
        ath = rec.get("ath", {})
        tids, boxes, srcs, kps, scs, has = [], [], [], [], [], []
        for slot, rname in enumerate(ATHLETE_ROLES):
            a = ath.get(rname)
            tids.append(-1 if a is None or a.get("tid") is None else int(a["tid"]))
            boxes.append(nan4 if a is None or a.get("box") is None else np.asarray(a["box"], dtype=np.float32))
            srcs.append(0 if a is None else int(a.get("src", 1)))
            self.ath_poly.append(None if a is None else a.get("poly"))
            pose = None if a is None else a.get("pose")
            has.append(pose is not None)
            kps.append(np.full((17, 2), np.nan, np.float32) if pose is None else np.asarray(pose[0], np.float32))
            scs.append(np.zeros(17, np.float32) if pose is None else np.asarray(pose[1], np.float32))
            del slot
        self.ath_tid.append((tids[0], tids[1]))
        self.ath_box.append(np.stack(boxes))
        self.ath_src.append((srcs[0], srcs[1]))
        self.sam_used.append(bool(rec.get("sam_used", False)))
        self.ath_kp.append(np.stack(kps))
        self.ath_sc.append(np.stack(scs))
        self.ath_has_pose.append((has[0], has[1]))
        ref = rec.get("ref")
        if ref is None:
            self.ref_box.append(nan4)
            self.ref_crop.append(np.full(4, -1, np.int32))
            self.ref_lbox.append(nan4)
            self.ref_kp.append(np.full((133, 2), np.nan, np.float32))
            self.ref_sc.append(np.zeros(133, np.float32))
            self.ref_has_kp.append(False)
        else:
            self.ref_box.append(np.asarray(ref["box"], np.float32))
            self.ref_crop.append(np.asarray(ref["crop"], np.int32))
            self.ref_lbox.append(np.asarray(ref["lbox"], np.float32))
            has_kp = ref.get("kp") is not None
            self.ref_kp.append(np.asarray(ref["kp"], np.float32) if has_kp else np.full((133, 2), np.nan, np.float32))
            self.ref_sc.append(np.asarray(ref["sc"], np.float32) if has_kp else np.zeros(133, np.float32))
            self.ref_has_kp.append(has_kp)
        for r in rec.get("raises", []):
            self.raises.append({"frame": len(self.t) - 1, **r})

    def build(self, meta: dict[str, Any]) -> BoutFeatures:
        F = len(self.t)
        det_off = np.zeros(F + 1, dtype=np.int32)
        det_off[1:] = np.cumsum(self.det_counts) if F else []
        det_poly_off, det_poly_xy = _pack_ragged(self.det_poly)
        ath_poly_off, ath_poly_xy = _pack_ragged(self.ath_poly)
        R = len(self.raises)
        rr = self.raises
        crop_off, crop_blob = pack_bytes([r.get("crop_jpeg") or b"" for r in rr])
        a: dict[str, np.ndarray] = {
            "t": np.asarray(self.t, np.float64),
            "fi": np.asarray(self.fi, np.int32),
            "cut_score": np.asarray(self.cut, np.float32),
            "thumb": np.stack(self.thumb).astype(np.uint8) if F else np.zeros((0, 18, 32, 3), np.uint8),
            "det_off": det_off,
            "det_xyxy": np.stack(self.det_xyxy).astype(np.float32) if self.det_xyxy else np.zeros((0, 4), np.float32),
            "det_tid": np.asarray(self.det_tid, np.int32),
            "det_conf": np.asarray(self.det_conf, np.float32),
            "det_dark": np.asarray(self.det_dark, np.float32),
            "det_poly_off": det_poly_off,
            "det_poly_xy": det_poly_xy,
            "ref_tid": np.asarray(self.ref_tid, np.int32),
            "ath_tid": np.asarray(self.ath_tid, np.int32).reshape(F, 2),
            "ath_box": np.stack(self.ath_box).astype(np.float32) if F else np.zeros((0, 2, 4), np.float32),
            "ath_src": np.asarray(self.ath_src, np.int8).reshape(F, 2),
            "ath_poly_off": ath_poly_off,
            "ath_poly_xy": ath_poly_xy,
            "sam_used": np.asarray(self.sam_used, bool),
            "ath_kp": np.stack(self.ath_kp).astype(np.float32) if F else np.zeros((0, 2, 17, 2), np.float32),
            "ath_sc": np.stack(self.ath_sc).astype(np.float32) if F else np.zeros((0, 2, 17), np.float32),
            "ath_has_pose": np.asarray(self.ath_has_pose, bool).reshape(F, 2),
            "ref_box": np.stack(self.ref_box).astype(np.float32) if F else np.zeros((0, 4), np.float32),
            "ref_crop": np.stack(self.ref_crop).astype(np.int32) if F else np.zeros((0, 4), np.int32),
            "ref_lbox": np.stack(self.ref_lbox).astype(np.float32) if F else np.zeros((0, 4), np.float32),
            "ref_kp": np.stack(self.ref_kp).astype(np.float32) if F else np.zeros((0, 133, 2), np.float32),
            "ref_sc": np.stack(self.ref_sc).astype(np.float32) if F else np.zeros((0, 133), np.float32),
            "ref_has_kp": np.asarray(self.ref_has_kp, bool),
            "r_frame": np.asarray([r["frame"] for r in rr], np.int32),
            "r_arm": np.asarray([1 if r["arm"] == "right" else 0 for r in rr], np.int8),
            "r_zoom_ok": np.asarray([bool(r.get("zoom_ok")) for r in rr], bool),
            "r_mp_found": np.asarray([r.get("mp_lms") is not None for r in rr], bool),
            "r_mp_lms": np.stack([np.asarray(r["mp_lms"], np.float32) if r.get("mp_lms") is not None else np.full((21, 3), np.nan, np.float32) for r in rr]) if R else np.zeros((0, 21, 3), np.float32),
            "r_tile_ok": np.asarray([bool(r.get("tile_ok")) for r in rr], bool),
            "r_tile_center": np.asarray([r.get("tile_center") or (np.nan, np.nan) for r in rr], np.float32).reshape(R, 2),
            "r_tile_side": np.asarray([r.get("tile_side") or np.nan for r in rr], np.float32),
            "r_pv": np.stack([np.asarray(r["pv"], np.float32) if r.get("pv") is not None else np.full(3, np.nan, np.float32) for r in rr]) if R else np.zeros((0, 3), np.float32),
            "r_ps": np.stack([np.asarray(r["ps"], np.float32) if r.get("ps") is not None else np.full(5, np.nan, np.float32) for r in rr]) if R else np.zeros((0, 5), np.float32),
            "r_emb": np.stack([np.asarray(r["emb"], np.float16) if r.get("emb") is not None else np.zeros(768, np.float16) for r in rr]) if R else np.zeros((0, 768), np.float16),
            "r_crop_off": crop_off,
            "r_crop_jpeg": crop_blob,
        }
        a.update(self._pack_dense())
        meta = {"schema": CACHE_SCHEMA_VERSION, **meta, "n_frames": F, "n_detections": int(det_off[-1]) if F else 0,
                "n_raise_frames": R, "n_dense_raise_frames": len(self.dense)}
        return BoutFeatures(arrays=a, meta=meta)

    def _pack_dense(self) -> dict[str, np.ndarray]:
        dd = self.dense
        D = len(dd)
        off, blob = pack_bytes([d.get("crop_jpeg") or b"" for d in dd])

        def _stack(key: str, shape: tuple[int, ...], dtype: Any, fill: float = np.nan) -> np.ndarray:
            if not D:
                return np.zeros((0, *shape), dtype)
            return np.stack([np.asarray(d[key], dtype) if d.get(key) is not None else np.full(shape, fill, dtype) for d in dd])

        return {
            "dr_t": np.asarray([d["t"] for d in dd], np.float64),
            "dr_fi": np.asarray([d["fi"] for d in dd], np.int32),
            "dr_episode": np.asarray([d["episode"] for d in dd], np.int32),
            "dr_arm": np.asarray([1 if d["arm"] == "right" else 0 for d in dd], np.int8),
            "dr_ref_crop": _stack("crop", (4,), np.int32, -1),
            "dr_ref_kp": _stack("kp", (133, 2), np.float32),
            "dr_ref_sc": _stack("sc", (133,), np.float32, 0.0),
            "dr_mp_lms": _stack("mp_lms", (21, 3), np.float32),
            "dr_tile_ok": np.asarray([bool(d.get("tile_ok")) for d in dd], bool),
            "dr_tile_center": np.asarray([d.get("tile_center") or (np.nan, np.nan) for d in dd], np.float32).reshape(D, 2),
            "dr_tile_side": np.asarray([d.get("tile_side") or np.nan for d in dd], np.float32),
            "dr_pv": _stack("pv", (3,), np.float32),
            "dr_ps": _stack("ps", (5,), np.float32),
            "dr_emb": _stack("emb", (768,), np.float16, 0.0),
            "dr_crop_off": off,
            "dr_crop_jpeg": blob,
        }


# ------------------------------------------------------------------------------------------- cached scoring
@dataclass
class CachedScorerSettings:
    """Downstream knobs that can change without re-extraction."""

    student: bool = True
    value_threshold: float = 0.7781
    nonpoints_threshold: float = 0.5
    abstain_signals: frozenset[int] = frozenset({4})
    shadow_baseline: bool = False
    use_mediapipe: bool = True

    @classmethod
    def from_student_meta(cls, meta_path: Path | None = None, **overrides: Any) -> CachedScorerSettings:
        kw: dict[str, Any] = {}
        if meta_path is not None and Path(meta_path).is_file():
            m = json.loads(Path(meta_path).read_text())
            kw = {"value_threshold": float(m["value_threshold"]), "nonpoints_threshold": float(m["nonpoints_threshold"])}
        kw.update(overrides)
        return cls(**kw)


class _Lm:
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float) -> None:
        self.x, self.y, self.z = x, y, z


def _fsm_snapshot(fsm: CoupledMatchStateMachine) -> dict[str, Any]:
    return {
        "pts_right": fsm.pts_right, "pts_left": fsm.pts_left, "adv_right": fsm.adv_right, "adv_left": fsm.adv_left,
        "pen_right": fsm.pen_right, "pen_left": fsm.pen_left,
        "events": [e.model_dump() if hasattr(e, "model_dump") else dict(vars(e)) for e in fsm.events],
        "state_transitions": list(fsm.transitions),
    }


def score_from_cache(bf: BoutFeatures, settings: CachedScorerSettings | None = None) -> tuple[CascadedMatchTally, dict[str, Any]]:
    """Replays the streaming cascade's post-vision logic on cached features (CPU only, no video).

    Mirrors run_streaming_state_cascade_on_clip frame by frame: cached roles and opponent-masked athlete poses feed
    the pose observables; cached RTMW keypoints drive posture, rulebook features and the causal gesture head;
    cached MediaPipe landmarks and student probabilities feed the same StudentHandVote gating; the coupled FSM
    produces the tally. Returns (tally, extras) where extras carries student stats and the optional shadow baseline.
    """
    s = settings or CachedScorerSettings()
    a = bf.arrays
    h, _w = bf.frame_hw
    F = bf.n_frames
    head = CausalIBJJFGestureHead()
    fsm = CoupledMatchStateMachine()
    shadow_head = CausalIBJJFGestureHead() if (s.student and s.shadow_baseline) else None
    shadow_fsm = CoupledMatchStateMachine() if shadow_head is not None else None
    vote = (
        StudentHandVote(value_threshold=s.value_threshold, nonpoints_threshold=s.nonpoints_threshold,
                        abstain_signals=frozenset(s.abstain_signals))
        if s.student else None
    )
    raise_of_frame = {int(f): i for i, f in enumerate(a["r_frame"])}
    ref_visible = 0
    rtmw_calls = 0
    posture_mismatch = 0
    t_arr, ref_tid, ref_has_kp = a["t"], a["ref_tid"], a["ref_has_kp"]
    ath_has, ath_kp, ath_sc = a["ath_has_pose"], a["ath_kp"], a["ath_sc"]
    ref_kp, ref_sc, ref_crop = a["ref_kp"], a["ref_sc"], a["ref_crop"]

    for k in range(F):
        t_sec = float(t_arr[k])
        if int(ref_tid[k]) >= 0:
            ref_visible += 1
        ath_poses = {
            rname: (ath_kp[k, slot], ath_sc[k, slot]) for slot, rname in enumerate(ATHLETE_ROLES) if ath_has[k, slot]
        }
        obs = extract_athlete_pose_observables(ath_poses, h)

        ref_signal, ref_conf, ref_arm = "NONE", 0.0, "none"
        base_signal, base_conf = "NONE", 0.0
        if int(ref_tid[k]) >= 0:
            rtmw_calls += 1
        if bool(ref_has_kp[k]):
            kp133, sc133 = ref_kp[k], ref_sc[k]
            x1, y1, x2, y2 = (int(v) for v in ref_crop[k])
            cw, ch = x2 - x1, y2 - y1
            post = classify_ref_arm_posture([(float(x) / cw, float(y) / ch) for x, y in kp133[:17]], layout="coco17")
            ref_arm = post.signaling_arm
            mp_kind, hand21_px = None, None
            base_kind: str | None = None
            suppress_points = False
            if post.posture == "vertical_raise" and ref_arm in ("left", "right"):
                r = raise_of_frame.get(k)
                if r is None or (int(a["r_arm"][r]) == 1) != (ref_arm == "right"):
                    posture_mismatch += 1
                    r = None
                if r is not None and s.use_mediapipe and bool(a["r_mp_found"][r]):
                    lms_arr = a["r_mp_lms"][r]
                    lms = [_Lm(float(p[0]), float(p[1]), float(p[2])) for p in lms_arr]
                    mp_kind, _ = classify_hand_ibjjf(lms)
                    hand21_px = np.array([[lm.x * 200.0, lm.y * 200.0] for lm in lms], dtype=np.float32)
                if vote is not None:
                    base_kind = mp_kind
                    tile_ok = r is not None and bool(a["r_tile_ok"][r])
                    vote.observe_frame(t_sec, ref_arm, tile_ok)
                    if tile_ok:
                        dec = vote.update(a["r_pv"][r], a["r_ps"][r], mp_kind if mp_kind != "none" else None)
                        mp_kind, suppress_points = dec.mp_kind, dec.suppress_points
            feats = extract_ibjjf_rulebook_features(kp133, sc133, active_hand21=hand21_px)
            out = head.update(feats, mp_kind=mp_kind if mp_kind != "none" else None, suppress_points=suppress_points)
            ref_signal, ref_conf = out["top_class"], out["confidence"]
            if shadow_head is not None:
                bk = base_kind if post.posture == "vertical_raise" else mp_kind
                out_b = shadow_head.update(feats, mp_kind=bk if bk != "none" else None)
                base_signal, base_conf = out_b["top_class"], out_b["confidence"]

        fsm.step(t_sec, obs, ref_signal, ref_conf, ref_arm)
        if shadow_fsm is not None:
            shadow_fsm.step(t_sec, obs, base_signal, base_conf, ref_arm)

    extras: dict[str, Any] = {"posture_mismatch": posture_mismatch}
    if vote is not None:
        extras["student_stats"] = dict(vote.stats)
    if shadow_fsm is not None:
        extras["baseline"] = _fsm_snapshot(shadow_fsm)
    tally = CascadedMatchTally(
        pts_right=fsm.pts_right,
        pts_left=fsm.pts_left,
        adv_right=fsm.adv_right,
        adv_left=fsm.adv_left,
        pen_right=fsm.pen_right,
        pen_left=fsm.pen_left,
        dq=fsm.dq,
        parou_count=fsm.parou_count,
        deduction_count=fsm.deduction_count,
        ref_visible_pct=round(100.0 * ref_visible / max(1, F), 1),
        frames_processed=F,
        rtmw_calls=rtmw_calls,
        events=fsm.events,
        state_transitions=fsm.transitions,
    )
    return tally, extras


def compare_tallies(live: dict[str, Any], cached: dict[str, Any], *, t_tol: float = 0.5) -> dict[str, Any]:
    """Parity check between a live cascade shard record and a cached-scoring record (same schema)."""
    keys = ("cv_pts", "cv_adv", "cv_pen", "dq", "parou_count")
    tally_eq = all(live.get(k) == cached.get(k) for k in keys)
    le = [(round(float(e["t_start"]), 2), e["kind"], e["arm"]) for e in live.get("events", [])]
    ce = [(round(float(e["t_start"]), 2), e["kind"], e["arm"]) for e in cached.get("events", [])]
    matched = 0
    used: set[int] = set()
    for t, kind, arm in le:
        for j, (t2, k2, a2) in enumerate(ce):
            if j not in used and k2 == kind and a2 == arm and math.isclose(t, t2, abs_tol=t_tol):
                used.add(j)
                matched += 1
                break
    return {
        "tally_equal": tally_eq,
        "live": {k: live.get(k) for k in keys},
        "cached": {k: cached.get(k) for k in keys},
        "events_live": len(le),
        "events_cached": len(ce),
        "events_matched": matched,
        "events_equal": matched == len(le) == len(ce),
    }
