"""Unit and integration tests for the production Pure-CV ($0.00 API cost) match scorer."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rollmetrics.cli as cli_mod
from rollmetrics.config import Settings
from rollmetrics.rules.schema import AthleteId, EventKind, MatchDivisionConfig
from rollmetrics.video import pure_cv_scorer as pcs
from rollmetrics.video.analyzer import MatchAnalyzer
from rollmetrics.video.feature_cache import BoutFeatureBuilder, BoutFeatures
from rollmetrics.video.pure_cv_scorer import (
    ENV_TEMPORAL_DECODER_PATH,
    PureCVMatchResult,
    clear_temporal_classifier_cache,
    format_pure_cv_summary,
    pure_cv_result_to_raw_events,
    resolve_temporal_decoder_path,
    score_bout_features_pure_cv,
    score_video_pure_cv,
)
from rollmetrics.video.temporal_match_decoder import (
    CORE_FEAT_DIM,
    P6_FEAT_DIM,
    SEQ_CHANNELS,
    SG_FEAT_DIM,
    VAL_FEAT_DIM,
    NumpyTemporalEpisodeClassifier,
    TemporalDecoderSettings,
)


def _make_ref_pose(*, right_up: bool = False, parou_t_pose: bool = False) -> tuple[np.ndarray, np.ndarray]:
    kp = np.zeros((133, 2), dtype=np.float32)
    sc = np.full(133, 0.88, dtype=np.float32)
    kp[0] = [120.0, 60.0]
    kp[5] = [150.0, 110.0]
    kp[6] = [90.0, 110.0]
    kp[11] = [145.0, 220.0]
    kp[12] = [95.0, 220.0]
    kp[15] = [145.0, 360.0]
    kp[16] = [95.0, 360.0]
    kp[7] = [160.0, 165.0]
    kp[9] = [162.0, 215.0]
    kp[8] = [80.0, 165.0]
    kp[10] = [78.0, 215.0]
    if parou_t_pose:
        kp[7] = [185.0, 112.0]
        kp[9] = [225.0, 112.0]
        kp[8] = [55.0, 112.0]
        kp[10] = [15.0, 112.0]
    elif right_up:
        kp[8] = [75.0, 95.0]
        kp[10] = [72.0, 35.0]
    for idx in range(91, 112):
        kp[idx] = kp[9] + np.array([(idx - 100) * 0.6, -4.0], dtype=np.float32)
    for idx in range(112, 133):
        kp[idx] = kp[10] + np.array([(idx - 122) * 0.6, -4.0], dtype=np.float32)
    return kp, sc


def _make_athlete_pose(center_x: float, top_y: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    kp = np.zeros((17, 2), dtype=np.float32)
    sc = np.full(17, 0.85, dtype=np.float32)
    kp[5] = [center_x - 25.0, top_y + 0.15 * height]
    kp[6] = [center_x + 25.0, top_y + 0.15 * height]
    kp[11] = [center_x - 20.0, top_y + 0.55 * height]
    kp[12] = [center_x + 20.0, top_y + 0.55 * height]
    kp[15] = [center_x - 20.0, top_y + 0.95 * height]
    kp[16] = [center_x + 20.0, top_y + 0.95 * height]
    return kp, sc


def _build_synthetic_bout(match_id: str = "pure_cv_test_01") -> BoutFeatures:
    """Builds a 72-frame (12s at 6 fps) bout with ground guard pass (+3 right) and Parou stoppage."""
    builder = BoutFeatureBuilder()
    w, h = 1280, 720
    thumb = np.zeros((18, 32, 3), dtype=np.uint8)

    for k in range(72):
        t_sec = round(k / 6.0, 4)
        if k < 12:
            box_a = [380.0, 220.0, 500.0, 560.0]
            box_b = [740.0, 220.0, 860.0, 560.0]
            pose_a = _make_athlete_pose(440.0, 220.0, 340.0)
            pose_b = _make_athlete_pose(800.0, 220.0, 340.0)
        else:
            box_a = [480.0, 380.0, 740.0, 540.0]
            box_b = [500.0, 420.0, 770.0, 565.0]
            pose_a = _make_athlete_pose(600.0, 390.0, 120.0)
            pose_b = _make_athlete_pose(625.0, 435.0, 110.0)

        is_raise = 34 <= k <= 42
        is_parou = 54 <= k <= 60
        rbox = [520.0, 160.0, 680.0, 560.0]
        rcrop = [480, 140, 720, 540]
        kp, sc = _make_ref_pose(right_up=is_raise, parou_t_pose=is_parou)

        raises = []
        if is_raise:
            raises.append(
                {
                    "arm": "right",
                    "strict": True,
                    "zoom_ok": True,
                    "mp_lms": None,
                    "tile_ok": True,
                    "tile_center": (552.0, 175.0),
                    "tile_side": 72.0,
                    "pv": np.array([0.05, 0.88, 0.07], dtype=np.float32),
                    "ps": np.array([0.88, 0.03, 0.03, 0.03, 0.03], dtype=np.float32),
                    "emb": np.ones(768, dtype=np.float16) * 0.04,
                }
            )

        builder.add_frame(
            {
                "t": t_sec,
                "fi": k * 5,
                "cut_score": 0.01,
                "thumb": thumb,
                "dets": [
                    {"xyxy": rbox, "tid": 1, "conf": 0.95, "dark": 0.48},
                    {"xyxy": box_a, "tid": 2, "conf": 0.91, "dark": 0.10},
                    {"xyxy": box_b, "tid": 3, "conf": 0.90, "dark": 0.12},
                ],
                "ref_tid": 1,
                "ath": {
                    "athlete_a": {"tid": 2, "box": box_a, "src": 1, "pose": pose_a},
                    "athlete_b": {"tid": 3, "box": box_b, "src": 1, "pose": pose_b},
                },
                "sam_used": 20 <= k <= 44,
                "ref": {"box": rbox, "crop": rcrop, "lbox": [40.0, 20.0, 200.0, 380.0], "kp": kp, "sc": sc},
                "raises": raises,
            }
        )

    return builder.build({"match_id": match_id, "fps": 6.0, "frame_hw": [h, w]})


def _make_dummy_checkpoint(path: Path, *, tag: str = "temporal_v2_test") -> Path:
    tab_dim = CORE_FEAT_DIM + P6_FEAT_DIM + SG_FEAT_DIM
    rng = np.random.default_rng(11)
    fc1_w = np.zeros((32, tab_dim + 32), dtype=np.float32)
    fc1_w[0, 7] = 3.6
    fc_det_w = np.zeros((1, 32), dtype=np.float32)
    fc_det_w[0, 0] = 2.4
    weights = {
        "tab_mu": np.zeros((1, tab_dim), dtype=np.float32),
        "tab_sd": np.ones((1, tab_dim), dtype=np.float32),
        "conv1_w": (rng.standard_normal((24, SEQ_CHANNELS, 3)) * 0.04).astype(np.float32),
        "conv1_b": np.zeros(24, dtype=np.float32),
        "conv2_w": (rng.standard_normal((24, 24, 3)) * 0.04).astype(np.float32),
        "conv2_b": np.zeros(24, dtype=np.float32),
        "conv3_w": (rng.standard_normal((16, 24, 3)) * 0.04).astype(np.float32),
        "conv3_b": np.zeros(16, dtype=np.float32),
        "fc1_w": fc1_w,
        "fc1_b": np.zeros(32, dtype=np.float32),
        "fc_det_w": fc_det_w,
        "fc_det_b": np.array([-1.2], dtype=np.float32),
        "fc_val_w": np.zeros((3, VAL_FEAT_DIM), dtype=np.float32),
        "fc_val_b": np.zeros(3, dtype=np.float32),
    }
    meta = {
        "model": tag,
        "use_p6": True,
        "use_sg": True,
        "use_tcn": True,
        "emb_dim": 0,
        "cal_alpha": 1.2,
        "cal_beta": 0.0,
        "q_floor": 0.10,
        "event_threshold": 0.40,
        "decoder": "joint_bayes",
    }
    NumpyTemporalEpisodeClassifier(weights=weights, meta=meta).save(path)
    return path


def test_score_bout_features_temporal_and_cascaded_tally(tmp_path: Path) -> None:
    clear_temporal_classifier_cache()
    ckpt = _make_dummy_checkpoint(tmp_path / "temporal_v1.npz")
    bf = _build_synthetic_bout("match_guard_pass")

    res = score_bout_features_pure_cv(
        bf,
        model_path=ckpt,
        settings=TemporalDecoderSettings(decoder="joint_bayes", event_threshold=0.40),
    )

    assert isinstance(res, PureCVMatchResult)
    assert res.match_id == "match_guard_pass"
    assert res.scorer_mode == "temporal_state_graph_v2"
    assert res.api_cost_usd == 0.0
    assert res.pts_right == 3
    assert res.pts_left == 0
    assert res.parou_count >= 1
    assert res.frames_processed == 72
    assert res.ref_visible_pct == 100.0
    assert res.model_path == str(ckpt)
    assert res.model_meta["model"] == "temporal_v2_test"
    assert res.wall_sec >= 0.0
    assert res.extraction_sec == 0.0
    assert any(tr.get("event") == "GUARD_PASS" and tr.get("pts") == 3 for tr in res.state_transitions)
    assert any(tr.get("event") == "PAROU" for tr in res.state_transitions)
    assert len(res.events) >= 1

    # Second call hits in-process classifier cache cleanly
    res2 = score_bout_features_pure_cv(bf, model_path=ckpt)
    assert res2.pts_right == 3
    assert res2.api_cost_usd == 0.0

    # Round-trip conversion to CascadedMatchTally
    tally = res.to_cascaded_tally()
    assert tally.pts_right == 3
    assert tally.pts_left == 0
    assert tally.parou_count == res.parou_count
    assert len(tally.events) == len(res.events)
    assert len(tally.state_transitions) == len(res.state_transitions)


def test_missing_checkpoint_graceful_fallback_and_env_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_temporal_classifier_cache()
    bf = _build_synthetic_bout("match_fallback")
    missing_ckpt = tmp_path / "does_not_exist.npz"

    # Explicit missing path falls back cleanly to heuristic score_from_cache
    res = score_bout_features_pure_cv(bf, model_path=missing_ckpt)
    assert res.scorer_mode == "heuristic_cache_fallback"
    assert res.model_path is None
    assert res.model_meta["fallback_reason"] == "temporal_checkpoint_missing"
    assert res.api_cost_usd == 0.0
    assert res.frames_processed == 72

    # Environment variable override: nonexistent path -> None -> fallback
    monkeypatch.setenv(ENV_TEMPORAL_DECODER_PATH, str(missing_ckpt))
    assert resolve_temporal_decoder_path(None) is None

    # Environment variable override: valid checkpoint -> resolved
    valid_ckpt = _make_dummy_checkpoint(tmp_path / "env_ckpt.npz", tag="env_model")
    monkeypatch.setenv(ENV_TEMPORAL_DECODER_PATH, str(valid_ckpt))
    assert resolve_temporal_decoder_path(None) == valid_ckpt
    res_env = score_bout_features_pure_cv(bf)
    assert res_env.scorer_mode == "temporal_state_graph_v2"
    assert res_env.model_meta["model"] == "env_model"

    # When env unset and default candidate locations absent -> returns None
    monkeypatch.delenv(ENV_TEMPORAL_DECODER_PATH, raising=False)
    monkeypatch.setattr(pcs, "REPO_ROOT", tmp_path / "empty_repo")
    monkeypatch.setattr(pcs, "DEFAULT_TEMPORAL_MODEL_REL", Path("missing_rel/temporal.npz"))
    monkeypatch.setattr(pcs, "get_settings", lambda: Settings(runtime_dir=tmp_path / "empty_runtime"))
    assert resolve_temporal_decoder_path(None) is None


def test_classifier_cache_eviction(tmp_path: Path) -> None:
    clear_temporal_classifier_cache()
    for idx in range(10):
        ckpt = _make_dummy_checkpoint(tmp_path / f"ckpt_{idx}.npz", tag=f"tag_{idx}")
        clf = pcs._load_cached_classifier(ckpt)
        assert clf.meta["model"] == f"tag_{idx}"
    assert len(pcs._CLASSIFIER_CACHE) <= 8
    clear_temporal_classifier_cache()
    assert len(pcs._CLASSIFIER_CACHE) == 0


def test_zero_pytorch_import_on_cached_npz_scoring(tmp_path: Path) -> None:
    """Guarantees cached features.npz scoring imports zero PyTorch modules at runtime."""
    bf = _build_synthetic_bout("zero_torch_check")
    npz_path = tmp_path / "features.npz"
    bf.save(npz_path)
    ckpt = _make_dummy_checkpoint(tmp_path / "temporal_v1.npz")

    probe = (
        "import sys; "
        "from rollmetrics.video.pure_cv_scorer import score_video_pure_cv; "
        f"res = score_video_pure_cv({str(npz_path)!r}, model_path={str(ckpt)!r}); "
        "assert res.api_cost_usd == 0.0; "
        "assert res.scorer_mode == 'temporal_state_graph_v2'; "
        "assert 'torch' not in sys.modules, 'torch must not be imported during CPU npz scoring'; "
        "print(f'OK pts={res.pts_right}-{res.pts_left}')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK pts=3-0" in proc.stdout


def test_score_video_pure_cv_npz_and_mocked_mp4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = _make_dummy_checkpoint(tmp_path / "temporal_v1.npz")
    bf = _build_synthetic_bout("bout_from_npz")
    npz_path = tmp_path / "bout_from_npz" / "features.npz"
    bf.save(npz_path)

    # Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        score_video_pure_cv(tmp_path / "nonexistent.mp4", model_path=ckpt)

    # Direct .npz scoring
    res_npz = score_video_pure_cv(npz_path, model_path=ckpt)
    assert res_npz.match_id == "bout_from_npz"
    assert res_npz.pts_right == 3
    assert res_npz.extraction_sec == 0.0
    assert res_npz.api_cost_usd == 0.0

    # Mocked raw MP4 extraction path + save_cache_path
    fake_mp4 = tmp_path / "match_clip.mp4"
    fake_mp4.write_bytes(b"fake-mp4-header")
    saved_cache = tmp_path / "saved" / "features.npz"

    created_models: dict[str, Any] = {}

    class _FakeExtractorModels:
        def __init__(self, model_dir: Path, device: str, **kwargs: Any) -> None:
            created_models["model_dir"] = model_dir
            created_models["device"] = device
            created_models["kwargs"] = kwargs

    def _fake_extract(
        video_path: Path,
        models: Any,
        *,
        match_id: str,
        mask_version: str,
        target_fps: float = 6.0,
    ) -> tuple[BoutFeatures, dict[str, Any]]:
        assert video_path == fake_mp4
        assert match_id == "match_clip"
        assert mask_version == "match_clip"
        assert target_fps == 6.0
        return _build_synthetic_bout(match_id), {"wall_sec": 0.12, "frames": 72}

    fake_fx_mod = types.ModuleType("rollmetrics.video.feature_extractor")
    fake_fx_mod.ExtractorModels = _FakeExtractorModels  # type: ignore[attr-defined]
    fake_fx_mod.extract_bout_features = _fake_extract  # type: ignore[attr-defined]
    fake_fx_mod.mask_version_for_uri = lambda uri: Path(uri).stem  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rollmetrics.video.feature_extractor", fake_fx_mod)

    res_mp4 = score_video_pure_cv(
        fake_mp4,
        model_path=ckpt,
        device="cpu",
        model_dir=tmp_path / "models",
        save_cache_path=saved_cache,
    )
    assert res_mp4.match_id == "match_clip"
    assert res_mp4.pts_right == 3
    assert res_mp4.api_cost_usd == 0.0
    assert res_mp4.extraction_sec >= 0.0
    assert res_mp4.decoder_extras["extraction_timing"]["frames"] == 72
    assert saved_cache.is_file()
    assert created_models["device"] == "cpu"
    assert created_models["model_dir"] == tmp_path / "models"


def test_detect_compute_device_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    assert pcs._detect_compute_device("cuda:1") == "cuda:1"
    assert pcs._detect_compute_device("cpu") == "cpu"

    fake_torch_cuda = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_cuda)
    assert pcs._detect_compute_device("auto") == "cuda:0"

    fake_torch_mps = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_mps)
    assert pcs._detect_compute_device("auto") == "mps"

    fake_torch_cpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_cpu)
    assert pcs._detect_compute_device("auto") == "cpu"


def test_pure_cv_result_to_raw_events_and_summary_formatting() -> None:
    res = PureCVMatchResult(
        match_id="fmt_test",
        pts_right=5,
        pts_left=2,
        adv_right=1,
        adv_left=0,
        pen_right=0,
        pen_left=1,
        parou_count=1,
        ref_visible_pct=93.5,
        frames_processed=600,
        wall_sec=0.0296,
        api_cost_usd=0.0,
        scorer_mode="temporal_state_graph_v2",
        state_transitions=[
            {
                "t_sec": 12.5,
                "from_state": "STANDING",
                "to_state": "GUARD",
                "event": "TAKEDOWN",
                "pts": 2,
                "arm": "right",
                "confidence": 0.91,
                "stabilization_sec": 3.4,
                "rule_article": "IBJJF v6.1 Art. 4.1",
            },
            {
                "t_sec": 30.0,
                "from_state": "GUARD",
                "to_state": "SIDE_CONTROL",
                "event": "GUARD_PASS",
                "pts": 3,
                "arm": "right",
                "confidence": 0.65,
                "stabilization_sec": 3.1,
            },
            {
                "t_sec": 42.0,
                "from_state": "SIDE_CONTROL",
                "to_state": "SCRAMBLE",
                "event": "NEAR_MOUNT_ADVANTAGE",
                "adv": 1,
                "arm": "right",
            },
            {
                "t_sec": 55.0,
                "from_state": "GUARD",
                "to_state": "GUARD",
                "event": "PENALTY_1_WARNING",
                "pen": 1,
                "arm": "left",
            },
            {
                "t_sec": 60.0,
                "from_state": "GUARD",
                "to_state": "GUARD",
                "event": "PAROU",
                "arm": "both",
            },
            {
                "t_sec": 65.0,
                "from_state": "GUARD",
                "to_state": "GUARD",
                "event": "UNKNOWN_EVENT",
                "arm": "right",
            },
            {
                "t_sec": 66.0,
                "from_state": "GUARD",
                "to_state": "GUARD",
                "event": "SWEEP",
                "arm": "both",
            },
        ],
    )

    events = pure_cv_result_to_raw_events(res, wristband_athlete_a_arm="right")
    assert [e.kind for e in events] == [
        EventKind.TAKEDOWN,
        EventKind.GUARD_PASS,
        EventKind.ADVANTAGE,
        EventKind.MINOR_FOUL,
    ]
    assert events[0].actor == AthleteId.ATHLETE_A
    assert events[0].identity_confidence == "high"
    assert events[1].identity_confidence == "medium"
    assert events[3].actor == AthleteId.ATHLETE_B

    events_swapped = pure_cv_result_to_raw_events(res, wristband_athlete_a_arm="left")
    assert events_swapped[0].actor == AthleteId.ATHLETE_B
    assert events_swapped[3].actor == AthleteId.ATHLETE_A

    summary = format_pure_cv_summary(res)
    assert "API Cost: $0.00" in summary
    assert "temporal_state_graph_v2" in summary
    assert "29.6 ms" in summary
    assert "TAKEDOWN" in summary
    assert "+2 pts" in summary
    assert "+1 adv" in summary
    assert "+1 pen" in summary
    assert "\u2014" not in summary

    empty_res = PureCVMatchResult(match_id="empty_match", wall_sec=1.5)
    empty_summary = format_pure_cv_summary(empty_res)
    assert "1.50 s" in empty_summary
    assert "none detected." in empty_summary


def test_match_analyzer_analyze_video_pure_cv(tmp_path: Path) -> None:
    ckpt = _make_dummy_checkpoint(tmp_path / "temporal_v1.npz")
    bf = _build_synthetic_bout("analyzer_pure_cv_01")
    npz_path = tmp_path / "features.npz"
    bf.save(npz_path)

    analyzer = MatchAnalyzer(settings=Settings(runtime_dir=tmp_path / "runtime"), retriever=None)
    report = analyzer.analyze_video_pure_cv(
        npz_path,
        division=MatchDivisionConfig(),
        model_path=ckpt,
    )

    assert report["athlete_a"]["points"] == 3
    assert report["athlete_b"]["points"] == 0
    assert report["winner"] == "A"
    assert report["source_meta"]["provider_profile"] == "pure_cv"
    assert report["source_meta"]["scorer_mode"] == "temporal_state_graph_v2"
    assert report["source_meta"]["api_cost_usd"] == 0.0
    assert report["source_meta"]["pure_cv_tally"]["pts_right"] == 3
    assert len(report["coaching_summary"]) >= 1


def test_cli_score_cv_and_analyze_cv_only(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt = _make_dummy_checkpoint(tmp_path / "temporal_v1.npz")
    bf = _build_synthetic_bout("cli_smoke_01")
    npz_path = tmp_path / "cli_smoke_01" / "features.npz"
    bf.save(npz_path)

    # 1. score-cv table output + --json-out
    out_json = tmp_path / "out" / "tally.json"
    code = cli_mod.main(
        ["score-cv", str(npz_path), "--model", str(ckpt), "--json-out", str(out_json)]
    )
    assert code == 0
    stdout = capsys.readouterr().out
    assert "API Cost: $0.00" in stdout
    assert "temporal_state_graph_v2" in stdout
    assert "GUARD_PASS" in stdout
    assert "\u2014" not in stdout
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["pts_right"] == 3
    assert saved["pts_left"] == 0
    assert saved["api_cost_usd"] == 0.0
    assert saved["scorer_mode"] == "temporal_state_graph_v2"

    # 2. score-cv --json + decoder/threshold overrides
    code_json = cli_mod.main(
        [
            "score-cv",
            str(npz_path),
            "--model",
            str(ckpt),
            "--decoder",
            "hard_sum",
            "--threshold",
            "0.40",
            "--json",
        ]
    )
    assert code_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["pts_right"] == 3
    assert parsed["decoder_extras"]["decoder"] == "hard_sum"
    assert parsed["api_cost_usd"] == 0.0

    # 3. score-cv missing file -> exit code 1
    code_missing = cli_mod.main(["score-cv", str(tmp_path / "missing.mp4")])
    assert code_missing == 1
    assert "does not exist" in capsys.readouterr().err

    # 4. analyze --cv-only on cached features.npz
    analyze_out = tmp_path / "analyze_cv.json"
    code_an = cli_mod.main(
        [
            "analyze",
            str(npz_path),
            "--cv-only",
            "--cv-model",
            str(ckpt),
            "--output",
            str(analyze_out),
        ]
    )
    assert code_an == 0
    capsys.readouterr()
    an_payload = json.loads(analyze_out.read_text(encoding="utf-8"))
    assert an_payload["athlete_a"]["points"] == 3
    assert an_payload["source_meta"]["api_cost_usd"] == 0.0
    assert an_payload["source_meta"]["scorer_mode"] == "temporal_state_graph_v2"

    # 5. analyze --cv-only missing file -> exit code 1
    code_an_missing = cli_mod.main(["analyze", str(tmp_path / "missing.mp4"), "--cv-only"])
    assert code_an_missing == 1
    assert "does not exist" in capsys.readouterr().err
