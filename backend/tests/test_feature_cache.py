"""Feature cache: schema round trip, exact fast dark-suit ratio, and live-vs-cached scoring parity with stub models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from rollmetrics.video.cv_referee_cascade import compute_referee_attire_ratios
from rollmetrics.video.feature_cache import (
    ActiveMatRoleTracker,
    BoutFeatureBuilder,
    BoutFeatures,
    CachedScorerSettings,
    assign_roles,
    cache_prefix,
    compare_tallies,
    pack_bytes,
    score_from_cache,
    wide_foreground_gate,
)
from rollmetrics.video.feature_extractor import (
    EXTRACTOR_VERSION,
    BatchedTopDownPose,
    GpuSampler,
    _bucket,
    _raise_episodes,
    candidate_raise_arms,
    extract_bout_features,
    extractor_version_name,
    fast_dark_suit_ratio,
    list_done,
    mask_version_for_uri,
    write_bout,
)
from rollmetrics.video.streaming_state_cascade import run_streaming_state_cascade_on_clip

TWO = [0.9, 0.05, 0.05]
SIG_POINTS = [0.9, 0.03, 0.02, 0.03, 0.02]
SIG_ADV = [0.05, 0.85, 0.02, 0.05, 0.03]


def _ref_kp133() -> tuple[np.ndarray, np.ndarray]:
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
        sc[112 + j] = 0.9
    return kp, sc


def _ath_kp17(y0: float) -> tuple[np.ndarray, np.ndarray]:
    kp = np.stack([np.linspace(20, 100, 17), np.linspace(y0, y0 + 50, 17)], axis=1).astype(np.float32)
    return kp, np.full(17, 0.8, np.float32)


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
    def __init__(self) -> None:
        self.xyxy = _Arr(np.array([[150, 20, 190, 180], [20, 160, 120, 220], [200, 160, 300, 220]], float))
        self.id = _Arr(np.array([1, 2, 3]))
        self.conf = _Arr(np.array([0.9, 0.8, 0.7]))


class _Res:
    def __init__(self) -> None:
        self.boxes = _Boxes()
        self.masks = None


class _Yolo:
    predictor = None

    def track(self, src: Any, **kw: Any) -> list[_Res]:
        return [_Res() for _ in range(len(src))] if isinstance(src, list) else [_Res()]


class _LiveRtmw:
    def pose_model(self, img: np.ndarray, bboxes: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
        kp, sc = _ref_kp133()
        return kp[None], sc[None]


class _LiveBody:
    def pose_model(self, img: np.ndarray, bboxes: list[list[float]]) -> tuple[list[Any], list[Any]]:
        kp, sc = _ath_kp17(float(bboxes[0][1]))
        return [kp], [sc]


class _StubStudent:
    value_threshold = 0.8
    nonpoints_threshold = 0.6
    backend = "stub"
    abstain_signals = frozenset({4})

    def __init__(self, pv: list[float], ps: list[float]) -> None:
        self.pv, self.ps = np.array([pv], np.float32), np.array([ps], np.float32)
        self.last_clip_stats: dict[str, Any] = {}
        self.shadow_baseline = True

    def predict(self, tiles: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        return np.repeat(self.pv, len(tiles), 0), np.repeat(self.ps, len(tiles), 0)


class _FxPose:
    """Stands in for BatchedTopDownPose: preprocess records the bbox, run_prepared returns stub keypoints."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.model_input_size = (192, 256)
        self.provider = "stub"

    def preprocess(self, img: np.ndarray, bbox: list[float]) -> tuple[Any, Any, Any]:
        return (bbox, None, None)

    def run_prepared(self, prepared: list[Any]) -> list[tuple[np.ndarray, np.ndarray]]:
        if self.kind == "rtmw":
            return [_ref_kp133() for _ in prepared]
        return [_ath_kp17(float(p[0][1])) for p in prepared]


class _FxModels:
    def __init__(self, student: _StubStudent) -> None:
        self.yolo = _Yolo()
        self.sam2 = None
        self.rtmw = _FxPose("rtmw")
        self.body = _FxPose("body")
        self.mp_hand = None
        self.student = student
        self.device = "cpu"
        self.yolo_imgsz = 960
        self.half = False
        self.rtmw_mode = "balanced"

    def reset_tracker(self) -> None:
        self.yolo = _Yolo()

    def student_predict(self, tiles: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pv, ps = self.student.predict(tiles)
        return pv, ps, np.ones((len(tiles), 768), np.float32)

    def describe(self) -> dict[str, Any]:
        return {"stub": True}


def _clip(tmp_path: Path, n: int = 90) -> Path:
    p = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 240))
    for i in range(n):
        f = np.full((240, 320, 3), 128, np.uint8)
        f[20:180, 150:190] = 30 + (i % 3)  # dark referee suit
        w.write(f)
    w.release()
    return p


def _live_record(clip: Path, student: _StubStudent) -> tuple[Any, dict[str, Any]]:
    tally = run_streaming_state_cascade_on_clip(
        clip, yolo_seg=_Yolo(), rtmw_wholebody=_LiveRtmw(), rtmpose_body=_LiveBody(), mp_hand=None, target_fps=6.0,
        hand_student=student,
    )
    return tally, dict(student.last_clip_stats)


def _as_rec(t: Any) -> dict[str, Any]:
    return {"cv_pts": [t.pts_right, t.pts_left], "cv_adv": [t.adv_right, t.adv_left], "cv_pen": [t.pen_right, t.pen_left],
            "dq": t.dq, "parou_count": t.parou_count, "events": [e.model_dump() for e in t.events]}


@pytest.mark.parametrize("pv,ps", [(TWO, SIG_POINTS), (TWO, SIG_ADV)])
def test_cached_scoring_matches_live_cascade(tmp_path: Path, pv: list[float], ps: list[float]) -> None:
    clip = _clip(tmp_path)
    live_student = _StubStudent(pv, ps)
    live, live_stats = _live_record(clip, live_student)
    bf, timing = extract_bout_features(clip, _FxModels(_StubStudent(pv, ps)), match_id="m1", mask_version="t",
                                       dense_stride=2)
    assert timing["frames"] == live.frames_processed and bf.meta["n_raise_frames"] > 0
    assert bf.meta["n_dense_raise_frames"] > 0 and not set(bf["dr_fi"].tolist()) & set(bf["fi"].tolist())
    assert bf["dr_emb"].shape == (bf.meta["n_dense_raise_frames"], 768) and bool(bf["dr_tile_ok"].all())
    path = tmp_path / "f.npz"
    bf.save(path)
    bf2 = BoutFeatures.load(path)
    settings = CachedScorerSettings(value_threshold=0.8, nonpoints_threshold=0.6, shadow_baseline=True)
    cached, extras = score_from_cache(bf2, settings)
    cmp = compare_tallies(_as_rec(live), _as_rec(cached))
    assert cmp["tally_equal"] and cmp["events_equal"], cmp
    assert (cached.ref_visible_pct, cached.rtmw_calls) == (live.ref_visible_pct, live.rtmw_calls)
    assert extras["posture_mismatch"] == 0
    assert {k: v for k, v in live_stats.items() if k != "baseline"} == extras["student_stats"]
    b_live, b_cache = live_stats["baseline"], extras["baseline"]
    assert (b_live["pts_right"], b_live["pts_left"], b_live["adv_right"]) == (b_cache["pts_right"], b_cache["pts_left"], b_cache["adv_right"])
    # crops round-trip as JPEG at native resolution and the embedding is stored
    r0 = int(np.flatnonzero(bf2["r_tile_ok"])[0])
    crop = bf2.raise_crop(r0)
    assert crop is not None and crop.shape[0] == crop.shape[1] >= 56
    assert bf2["r_emb"].shape == (bf2.meta["n_raise_frames"], 768)
    # student off reproduces the student-off baseline
    off, _ = score_from_cache(bf2, CachedScorerSettings(student=False))
    assert [off.pts_right, off.pts_left] == [b_live["pts_right"], b_live["pts_left"]]


def test_fast_dark_suit_ratio_is_exact() -> None:
    rng = np.random.default_rng(1)
    for _ in range(30):
        x = rng.integers(0, 256, (int(rng.integers(4, 64)), int(rng.integers(4, 64)), 3), dtype=np.uint8)
        assert fast_dark_suit_ratio(x) == compute_referee_attire_ratios(x)[0]
    dark = rng.integers(0, 100, (40, 30, 3), dtype=np.uint8)
    assert fast_dark_suit_ratio(dark) == compute_referee_attire_ratios(dark)[0]
    assert fast_dark_suit_ratio(np.zeros((2, 2, 3), np.uint8)) == 0.0


def test_assign_roles_and_versions() -> None:
    votes: dict[int, list[float]] = {}
    boxes = np.array([[150, 20, 190, 180], [20, 160, 120, 220], [200, 160, 260, 220]], float)
    ref, roles = assign_roles(votes, [1, 2, 3], boxes, [0.9, 0.0, 0.0], 320, 240)
    assert ref == 1 and roles == {1: "referee", 2: "athlete_a", 3: "athlete_b"}
    ref2, roles2 = assign_roles({}, [2, 3], boxes[1:], [0.0, 0.0], 320, 240)
    assert ref2 is None and set(roles2.values()) == {"athlete_a", "athlete_b"}
    assert mask_version_for_uri("gs://b/factory_clips_hd/x/masked.mp4") == "hudmask_v1"
    assert mask_version_for_uri("gs://b/factory_clips_hd/x/masked_v2.mp4") == "hudmask_v2"
    assert EXTRACTOR_VERSION == "fx2-wide-prox-raise-6fps"
    assert extractor_version_name(rtmw_mode="performance", sam2=True, fps=6.0) == "fx2-wide-prox-raise-6fps"
    assert extractor_version_name(rtmw_mode="balanced", sam2=False, fps=6.0) == "fx2-wide-prox-raise-rtmwbal-nosam-st1-6fps"
    assert cache_prefix("gs://r/", "fx", "m", "id") == "gs://r/fx/m/id"
    assert _bucket(3) == 4 and _bucket(100) == 100


def test_fx2_wide_prox_role_tracker_and_dual_angled_raises() -> None:
    w, h = 1280, 720
    tracker = ActiveMatRoleTracker()
    # Wide-shot Smoothcomp layout:
    # tid 10: center-mat referee (area ~0.0056 < 0.012, cx=0.45, upright dark suit)
    # tid 11: center-mat merged grappling pair (area ~0.0070, cx=0.43, horizontal ground box)
    # tid 99: adjacent-mat referee on far right edge (area ~0.016 > 0.012, cx=0.96, upright dark suit)
    # tid 88: distant bleacher spectator (area ~0.0013, foot=0.36)
    boxes = np.array([
        [554.0, 220.0, 600.0, 332.0],   # tid 10: area 5152 / 921600 = 0.00559, cx=0.451, foot=0.461, asp=2.43
        [495.0, 330.0, 605.0, 390.0],   # tid 11: area 6600 / 921600 = 0.00716, cx=0.430, foot=0.542, asp=0.55
        [1200.0, 210.0, 1265.0, 440.0],  # tid 99: area 14950 / 921600 = 0.01622, cx=0.963, foot=0.611, asp=3.54
        [300.0, 225.0, 332.0, 262.0],   # tid 88: area 1184 / 921600 = 0.00128, cx=0.247, foot=0.364
    ], dtype=float)
    assert wide_foreground_gate(boxes[0], w, h)
    assert not wide_foreground_gate(boxes[3], w, h)

    for _ in range(6):
        ref_tid, roles = tracker.step([10, 11, 99, 88], boxes, [0.44, 0.20, 0.42, -1.0], w, h)
    assert ref_tid == 10
    assert roles[10] == "referee"
    assert roles[11] == "athlete_a"
    assert 88 not in roles  # bleacher spectator excluded so merged athletes do not pair with bleachers

    # Dual-arm raise + angled raise detection in candidate_raise_arms
    kp_both, sc_both = _ref_kp133()
    kp_both[7], kp_both[9] = [55.0, 75.0], [55.0, 25.0]  # raise left arm vertically too
    arms_both = candidate_raise_arms(kp_both, sc_both, 200, 200)
    assert arms_both == [("left", True), ("right", True)]

    kp_angled, sc_angled = _ref_kp133()
    # Right arm neutral down; left arm angled 28 deg above shoulder (below strict 48 deg gate)
    kp_angled[8], kp_angled[10] = [125.0, 115.0], [125.0, 148.0]
    kp_angled[7], kp_angled[9] = [52.0, 74.0], [30.0, 53.0]
    arms_angled = candidate_raise_arms(kp_angled, sc_angled, 200, 200)
    assert arms_angled == [("left", False)]

    # Dual-arm frames inside BoutFeatureBuilder + _raise_episodes + score_from_cache
    builder = BoutFeatureBuilder()
    thumb = np.zeros((18, 32, 3), dtype=np.uint8)
    for k in range(4):
        builder.add_frame({
            "t": k / 6.0,
            "fi": k * 5,
            "thumb": thumb,
            "dets": [],
            "ref_tid": 1,
            "ath": {},
            "ref": {"box": [10.0, 10.0, 90.0, 190.0], "crop": [0, 0, 200, 200], "lbox": [10.0, 10.0, 90.0, 190.0],
                    "kp": kp_both, "sc": sc_both},
            "raises": [
                {"arm": "left", "strict": True, "tile_ok": True, "pv": [0.1, 0.8, 0.1], "ps": [0.2, 0.6, 0.05, 0.05, 0.1]},
                {"arm": "right", "strict": True, "tile_ok": True, "pv": [0.85, 0.1, 0.05], "ps": [0.92, 0.02, 0.02, 0.02, 0.02]},
            ],
        })
    eps = _raise_episodes(builder)
    assert len(eps) == 2 and len(eps[0]) == 4 and len(eps[1]) == 4
    bf_dual = builder.build({"match_id": "dual", "frame_hw": [240, 320]})
    assert bf_dual["r_strict"].shape == (8,) and bool(bf_dual["r_strict"].all())
    tally_dual, extras_dual = score_from_cache(bf_dual, CachedScorerSettings(value_threshold=0.8, nonpoints_threshold=0.6))
    assert extras_dual["posture_mismatch"] == 0
    assert tally_dual.frames_processed == 4


def test_builder_empty_and_storage(tmp_path: Path) -> None:
    bf = BoutFeatureBuilder().build({"match_id": "e", "frame_hw": [10, 10]})
    assert bf.n_frames == 0 and bf.meta["n_raise_frames"] == 0
    tally, extras = score_from_cache(bf, CachedScorerSettings(student=False))
    assert tally.frames_processed == 0 and "student_stats" not in extras
    off, flat = pack_bytes([b"ab", b"", b"cde"])
    assert off.tolist() == [0, 2, 2, 5] and bytes(flat) == b"abcde"
    meta = write_bout(str(tmp_path / "cache"), "e", bf, tmp_path)
    assert meta["features_bytes"] > 0 and len(meta["features_sha256"]) == 64
    assert list_done(str(tmp_path / "cache")) == {"e"}
    assert list_done(str(tmp_path / "nope")) == set()
    assert BoutFeatures.load(tmp_path / "cache" / "e" / "features.npz").meta["match_id"] == "e"


def test_compare_tallies_detects_differences() -> None:
    a = {"cv_pts": [2, 0], "cv_adv": [0, 0], "cv_pen": [0, 0], "dq": False, "parou_count": 0,
         "events": [{"t_start": 10.0, "kind": "two_fingers_vertical", "arm": "right"}]}
    b = dict(a, cv_pts=[0, 0], events=[])
    assert compare_tallies(a, a)["events_equal"]
    c = compare_tallies(a, b)
    assert not c["tally_equal"] and c["events_matched"] == 0


def test_batched_pose_matches_rtmlib_single_crop(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("rtmlib")
    from onnx import TensorProto, helper

    # Tiny model: simcc_x / simcc_y = per-channel spatial means broadcast onto a fixed 1-D ramp
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 8, 6])
    ox = helper.make_tensor_value_info("simcc_x", TensorProto.FLOAT, ["batch", 3, 12])
    oy = helper.make_tensor_value_info("simcc_y", TensorProto.FLOAT, ["batch", 3, 16])
    rx = helper.make_tensor("rx", TensorProto.FLOAT, [1, 1, 12], list(np.linspace(0, 1, 12)))
    ry = helper.make_tensor("ry", TensorProto.FLOAT, [1, 1, 16], list(np.linspace(1, 0, 16)))
    nodes = [
        helper.make_node("ReduceMean", ["input"], ["m"], axes=[3], keepdims=0),
        helper.make_node("ReduceMean", ["m"], ["m2"], axes=[2], keepdims=1),
        helper.make_node("Mul", ["m2", "rx"], ["simcc_x"]),
        helper.make_node("Mul", ["m2", "ry"], ["simcc_y"]),
    ]
    g = helper.make_graph(nodes, "g", [inp], [ox, oy], initializer=[rx, ry])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    path = tmp_path / "tiny.onnx"
    onnx.save(model, str(path))
    pose = BatchedTopDownPose(str(path), (6, 8), "cpu")
    img = np.random.default_rng(0).integers(0, 255, (60, 80, 3), dtype=np.uint8)
    boxes = [[5, 5, 40, 50], [30, 10, 70, 55]]
    batched = pose.run_prepared([pose.preprocess(img, b) for b in boxes])
    from rtmlib.tools.pose_estimation.rtmpose import RTMPose

    ref = RTMPose(str(path), model_input_size=(6, 8), backend="onnxruntime", device="cpu")
    for b, (kp, sc) in zip(boxes, batched, strict=True):
        k1, s1 = ref(img, bboxes=[b])
        assert np.allclose(k1[0], kp) and np.allclose(s1[0], sc)


def test_gpu_sampler_window_without_gpu() -> None:
    s = GpuSampler()
    s.samples = [(1.0, 50.0, 1000.0), (2.0, 70.0, 1200.0), (5.0, 10.0, 100.0)]
    w = s.window(0.5, 2.5)
    assert w == {"gpu_util_mean": 60.0, "gpu_mem_max_mib": 1200.0, "cpu_util_mean": None}
    assert s.window(10, 11)["gpu_util_mean"] is None
