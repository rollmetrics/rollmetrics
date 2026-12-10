"""Unit tests for scripts/grow_cv_decision1_states.py (CV + gemini-decision-1 state grower)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

import grow_cv_decision1_states as mod
from rollmetrics.video.cv_neon_hybrid import BudgetExceededError, BudgetGuard


def _make_synthetic_fx2(duration_sec: float = 300.0, fps: float = 6.0) -> dict[str, np.ndarray]:
    """Builds a synthetic fx2 feature dictionary with sharp positional shifts at t=80s and t=210s."""
    n = round(duration_sec * fps)
    t = np.arange(n, dtype=np.float64) / fps

    ath_box = np.zeros((n, 2, 4), dtype=np.float32)
    ath_kp = np.zeros((n, 2, 17, 2), dtype=np.float32)
    ath_sc = np.full((n, 2, 17), 0.9, dtype=np.float32)
    thumb = np.full((n, 18, 32, 3), 40, dtype=np.uint8)
    cut_score = np.zeros((n,), dtype=np.float32)

    # Regime 1 (0..80s): tall standing boxes separated horizontally
    m1 = t < 80.0
    ath_box[m1, 0] = [300, 150, 440, 550]
    ath_box[m1, 1] = [780, 150, 920, 550]
    ath_kp[m1, :, 5:7, 1] = 220.0
    ath_kp[m1, :, 11:13, 1] = 380.0

    # Regime 2 (80..210s): low wide overlapping ground boxes
    m2 = (t >= 80.0) & (t < 210.0)
    ath_box[m2, 0] = [480, 420, 760, 580]
    ath_box[m2, 1] = [500, 380, 780, 550]
    ath_kp[m2, :, 5:7, 1] = 460.0
    ath_kp[m2, :, 11:13, 1] = 500.0
    thumb[m2] = 110

    # Regime 3 (210..300s): inverted separation / back up standing
    m3 = t >= 210.0
    ath_box[m3, 0] = [800, 160, 930, 560]
    ath_box[m3, 1] = [280, 160, 410, 560]
    ath_kp[m3, :, 5:7, 1] = 210.0
    ath_kp[m3, :, 11:13, 1] = 370.0
    thumb[m3] = 190

    return {
        "t": t,
        "ath_box": ath_box,
        "ath_kp": ath_kp,
        "ath_sc": ath_sc,
        "thumb": thumb,
        "cut_score": cut_score,
    }


def _prob_vec(top_state: str, top_p: float, runner_up: str | None = None, runner_p: float = 0.0) -> dict[str, float]:
    rem_states = [s for s in mod.CANONICAL_POSITIONS if s not in {top_state, runner_up}]
    rem_p = max(0.0, 1.0 - top_p - (runner_p if runner_up else 0.0))
    out = {s: rem_p / len(rem_states) for s in rem_states}
    out[top_state] = top_p
    if runner_up is not None:
        out[runner_up] = runner_p
    return out


def _top_probs(side: str, p: float = 0.90) -> dict[str, float]:
    others = [c for c in mod.TOP_CONTROL_CHOICES if c != side]
    rem = (1.0 - p) / len(others)
    out = {c: rem for c in others}
    out[side] = p
    return out


# ---------------------------------------------------------------------------
# 1. Keyframe Selection Tests
# ---------------------------------------------------------------------------


def test_select_state_keyframes_anchors_scoring_and_fx2_change_points() -> None:
    fx2 = _make_synthetic_fx2(duration_sec=300.0)
    moments = [
        {"t_sec": 134.0, "kind": "points", "value": 2, "athlete": "A"},
        # Rapid 1.5s follow-up should be deduplicated within 4.0s gap
        {"t_sec": 135.5, "kind": "points", "value": 3, "athlete": "A"},
        {"t_sec": 240.0, "kind": "points", "value": 4, "athlete": "B"},
    ]
    kfs = mod.select_state_keyframes(fx2, moments, duration_sec=300.0, max_keyframes=14)
    ts = [float(k["t_sec"]) for k in kfs]

    assert 8 <= len(kfs) <= 14
    assert ts == sorted(ts)
    # t_start = min(8.0, 300 * 0.08) = 8.0
    assert kfs[0]["reason"] == "match_start"
    assert kfs[0]["t_sec"] == 8.0

    # Both pre_score (130.0) and at_score (133.5) captured around t=134.0, and around t=240.0
    assert any(abs(t - 130.0) <= 0.1 for t in ts)
    assert any(abs(t - 133.5) <= 0.1 for t in ts)
    assert any(abs(t - 236.0) <= 0.1 for t in ts)
    assert any(abs(t - 239.5) <= 0.1 for t in ts)
    # Rapid duplicate at 135.5 (135.0) deduplicated against 133.5 (< 4.0s)
    assert not any(abs(t - 135.0) <= 0.1 for t in ts)

    # Synthetic fx2 shifts near t=80s and t=210s should be discovered by CV change-point selector
    cp_ts = [float(k["t_sec"]) for k in kfs if k["reason"] == "fx2_change_point"]
    assert any(abs(t - 80.0) <= 4.0 for t in cp_ts)
    assert any(abs(t - 210.0) <= 4.0 for t in cp_ts)

    # Change-points respect >= 12.0s minimum spacing from every other selected frame
    for kf in kfs:
        if kf["reason"] == "fx2_change_point":
            for other in kfs:
                if other is kf:
                    continue
                assert abs(float(kf["t_sec"]) - float(other["t_sec"])) >= 11.99


def test_select_state_keyframes_respects_max_cap_and_missing_fx2() -> None:
    many_moments = [
        {"t_sec": 20.0 + 18.0 * i, "kind": "points", "value": 2, "athlete": "A"}
        for i in range(15)
    ]
    kfs = mod.select_state_keyframes(None, many_moments, duration_sec=360.0, max_keyframes=14)
    assert len(kfs) == 14
    assert kfs[0]["reason"] == "match_start"

    # Zero-scoring match without fx2 still gets 8..14 evenly distributed keyframes
    kfs_zero = mod.select_state_keyframes(None, [], duration_sec=300.0, max_keyframes=14)
    assert 8 <= len(kfs_zero) <= 14
    assert kfs_zero[0]["t_sec"] == 8.0


def test_select_state_keyframes_snaps_t_start_to_both_athletes_visible() -> None:
    fx2 = _make_synthetic_fx2(duration_sec=300.0)
    hp = np.zeros((len(fx2["t"]), 2), dtype=bool)
    hp[fx2["t"] >= 24.0] = True
    fx2["ath_has_pose"] = hp
    kfs = mod.select_state_keyframes(fx2, [], duration_sec=300.0, max_keyframes=10)
    assert kfs[0]["reason"] == "match_start"
    assert abs(float(kfs[0]["t_sec"]) - 24.0) <= 0.25


# ---------------------------------------------------------------------------
# 2. Viterbi Smoother & IBJJF Transition Typing Tests
# ---------------------------------------------------------------------------


def test_viterbi_suppresses_weak_single_frame_flicker() -> None:
    obs = [
        {
            "t_sec": 10.0,
            "position_choice": "open_guard",
            "position_probs": _prob_vec("open_guard", 0.85),
            "top_control_probs": _top_probs("left_athlete", 0.90),
            "p_reset": 0.02,
        },
        {
            # Weak noisy blip toward mount for 1 frame (dt=3.0s) while open_guard still has 0.34
            "t_sec": 13.0,
            "position_choice": "mount",
            "position_probs": _prob_vec("mount", 0.42, "open_guard", 0.34),
            "top_control_probs": _top_probs("left_athlete", 0.85),
            "p_reset": 0.02,
        },
        {
            "t_sec": 16.0,
            "position_choice": "open_guard",
            "position_probs": _prob_vec("open_guard", 0.88),
            "top_control_probs": _top_probs("left_athlete", 0.90),
            "p_reset": 0.02,
        },
    ]
    decoded = mod.decode_ibjjf_state_timeline(obs)
    states = [f["state"] for f in decoded["decoded_frames"]]
    assert states == ["open_guard", "open_guard", "open_guard"]
    assert decoded["state_changes"] == []


def test_viterbi_legal_transition_typing_sequence() -> None:
    # Sequence:
    # t=8:   standing (neutral)
    # t=30:  open_guard (left_athlete on top) -> guard_pull
    # t=60:  open_guard (right_athlete on top!) -> sweep
    # t=95:  side_control (right_athlete stays on top) -> guard_pass
    # t=125: mount (right_athlete stays on top) -> mount_entry
    # t=160: back_control (right_athlete) -> back_take
    # t=200: open_guard (right_athlete) -> escape
    # t=230: standing (p_reset=0.88) -> reset
    obs = [
        {
            "t_sec": 8.0,
            "position_choice": "standing",
            "position_probs": _prob_vec("standing", 0.92),
            "top_control_probs": _top_probs("neutral_or_standing", 0.92),
            "p_reset": 0.0,
        },
        {
            "t_sec": 30.0,
            "position_choice": "open_guard",
            "position_probs": _prob_vec("open_guard", 0.90),
            "top_control_probs": _top_probs("left_athlete", 0.92),
            "p_reset": 0.05,
        },
        {
            "t_sec": 60.0,
            "position_choice": "open_guard",
            "position_probs": _prob_vec("open_guard", 0.88),
            "top_control_probs": _top_probs("right_athlete", 0.94),
            "p_reset": 0.02,
        },
        {
            "t_sec": 95.0,
            "position_choice": "side_control",
            "position_probs": _prob_vec("side_control", 0.91),
            "top_control_probs": _top_probs("right_athlete", 0.93),
            "p_reset": 0.02,
        },
        {
            "t_sec": 125.0,
            "position_choice": "mount",
            "position_probs": _prob_vec("mount", 0.93),
            "top_control_probs": _top_probs("right_athlete", 0.95),
            "p_reset": 0.01,
        },
        {
            "t_sec": 160.0,
            "position_choice": "back_control",
            "position_probs": _prob_vec("back_control", 0.91),
            "top_control_probs": _top_probs("right_athlete", 0.92),
            "p_reset": 0.01,
        },
        {
            "t_sec": 200.0,
            "position_choice": "open_guard",
            "position_probs": _prob_vec("open_guard", 0.89),
            "top_control_probs": _top_probs("right_athlete", 0.88),
            "p_reset": 0.03,
        },
        {
            "t_sec": 230.0,
            "position_choice": "standing",
            "position_probs": _prob_vec("standing", 0.86),
            "top_control_probs": _top_probs("neutral_or_standing", 0.90),
            "p_reset": 0.88,
        },
    ]
    decoded = mod.decode_ibjjf_state_timeline(obs)
    changes = decoded["state_changes"]
    assert [c["transition_type"] for c in changes] == [
        "guard_pull",
        "sweep",
        "guard_pass",
        "mount_entry",
        "back_take",
        "escape",
        "reset",
    ]
    assert changes[1]["from_state"] == "open_guard"
    assert changes[1]["to_state"] == "open_guard"
    assert changes[1]["top_side"] == "right_athlete"
    assert changes[2]["to_state"] == "side_control"
    assert changes[3]["to_state"] == "mount"
    assert changes[4]["to_state"] == "back_control"


def test_guard_to_side_control_with_top_flip_is_sweep() -> None:
    t_type = mod.classify_ibjjf_transition_type(
        "half_guard",
        "side_control",
        prev_top_side="left_athlete",
        cur_top_side="right_athlete",
    )
    assert t_type == "sweep"
    t_td = mod.classify_ibjjf_transition_type(
        "standing",
        "side_control",
        prev_top_side="neutral_or_standing",
        cur_top_side="left_athlete",
    )
    assert t_td == "takedown"


# ---------------------------------------------------------------------------
# 3. Zero-Raw-Video, Zero-Heldout, & Honest Outfit Mapping Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_uri",
    [
        "",
        "gs://rollmetrics-ibjjf-vault/factory_clips/m1/raw.mp4",
        "gs://rollmetrics-ibjjf-vault/factory_clips/m1/masked_raw.mp4",
        "gs://rollmetrics-ibjjf-vault/factory_clips/m1/hud_card.jpg",
        "gs://rollmetrics-ibjjf-vault/factory_clips/m1/video.mp4",
    ],
)
def test_assert_masked_video_uri_rejects_raw_or_unmasked(bad_uri: str) -> None:
    with pytest.raises(ValueError):
        mod.assert_masked_video_uri(bad_uri)


def test_assert_allowed_record_blocks_heldout_and_leakage() -> None:
    good = {
        "match_id": "m1",
        "split": "calibration",
        "leakage_check_passed": True,
        "gcs_masked_uri": "gs://bucket/m1/masked_v2.mp4",
    }
    assert mod.assert_allowed_record(good) == "gs://bucket/m1/masked_v2.mp4"

    with pytest.raises(ValueError, match="Heldout"):
        mod.assert_allowed_record({**good, "split": "heldout"})

    with pytest.raises(ValueError, match="leakage_check_passed"):
        mod.assert_allowed_record({**good, "leakage_check_passed": False})

    with pytest.raises(ValueError):
        mod.assert_allowed_record({**good, "gcs_masked_uri": "gs://bucket/m1/raw.mp4"})


def test_allow_heldout_opt_in_and_audit_gold_hd_filtering(tmp_path: Path) -> None:
    # CLI flag defaults strictly to False
    default_args = mod.build_arg_parser().parse_args([])
    assert default_args.allow_heldout is False
    opt_in_args = mod.build_arg_parser().parse_args(["--allow-heldout"])
    assert opt_in_args.allow_heldout is True

    ds_path = tmp_path / "dataset_hd_heldout.jsonl"
    audit_path = tmp_path / "heldout_audit.json"
    rows = [
        # 1. Valid Gold HD heldout (hd_available, 1080p, clean OCR, single fixed cam)
        {
            "match_id": "h_gold_ok",
            "split": "heldout",
            "hd_available": True,
            "hd_height": 1080,
            "leakage_check_passed": True,
            "gcs_masked_uri": "gs://bucket/h_gold_ok/masked_v2.mp4",
        },
        # 2. Rejected: 480p / not HD
        {
            "match_id": "h_480p",
            "split": "heldout",
            "hd_available": False,
            "hd_height": 480,
            "leakage_check_passed": True,
            "gcs_masked_uri": "gs://bucket/h_480p/masked_v2.mp4",
        },
        # 3. Rejected: multi_cam (single_fixed_camera=False in audit)
        {
            "match_id": "h_multicam",
            "split": "heldout",
            "hd_available": True,
            "hd_height": 1080,
            "leakage_check_passed": True,
            "gcs_masked_uri": "gs://bucket/h_multicam/masked_v2.mp4",
        },
        # 4. Rejected: OCR defect
        {
            "match_id": "h_dirty_ocr",
            "split": "heldout",
            "hd_available": True,
            "hd_height": 720,
            "leakage_check_passed": True,
            "gcs_masked_uri": "gs://bucket/h_dirty_ocr/masked_v2.mp4",
        },
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    audit_payload = {
        "bouts": [
            {"match_id": "h_gold_ok", "ocr_verified_clean": True, "single_fixed_camera": True},
            {"match_id": "h_480p", "ocr_verified_clean": True, "single_fixed_camera": True},
            {"match_id": "h_multicam", "ocr_verified_clean": True, "single_fixed_camera": False},
            {"match_id": "h_dirty_ocr", "ocr_verified_clean": False, "single_fixed_camera": True},
        ]
    }
    audit_path.write_text(json.dumps(audit_payload), encoding="utf-8")
    audit_map = mod.load_audit_by_match(audit_path)

    # Default allow_heldout=False MUST reject heldout
    with pytest.raises(ValueError, match="Heldout"):
        mod.load_dataset_records(ds_path, audit_by_match=audit_map, allow_heldout=False)

    # Opt-in allow_heldout=True allows strictly the 1 Gold HD clean masked heldout row
    loaded = mod.load_dataset_records(ds_path, audit_by_match=audit_map, allow_heldout=True)
    assert [r["match_id"] for r in loaded] == ["h_gold_ok"]

    # Even with allow_heldout=True, raw.mp4 MUST STILL be rejected!
    raw_row = {
        "match_id": "h_raw",
        "split": "heldout",
        "hd_available": True,
        "hd_height": 1080,
        "leakage_check_passed": True,
        "gcs_masked_uri": "gs://bucket/h_raw/raw.mp4",
    }
    with pytest.raises(ValueError):
        mod.assert_allowed_record(raw_row, allow_heldout=True)


def test_map_athlete_outfits_honest_without_hud() -> None:
    distinct = mod.map_athlete_outfits("white_gi", "blue_gi")
    assert distinct["starting_side_lr"] == "unknown"
    assert distinct["athlete_a_gi_color"] == "unknown"
    assert distinct["athlete_b_gi_color"] == "unknown"
    assert distinct["left_outfit"] == "white_gi"
    assert distinct["right_outfit"] == "blue_gi"

    same = mod.map_athlete_outfits("nogi_rashguard", "nogi_rashguard")
    assert same["starting_side_lr"] == "unknown"
    assert same["athlete_a_gi_color"] == "nogi_rashguard"
    assert same["athlete_b_gi_color"] == "nogi_rashguard"

    explicit = mod.map_athlete_outfits(
        "white_gi", "black_gi", explicit_starting_side_lr="B_left_A_right"
    )
    assert explicit["starting_side_lr"] == "B_left_A_right"
    assert explicit["athlete_a_gi_color"] == "black_gi"
    assert explicit["athlete_b_gi_color"] == "white_gi"


# ---------------------------------------------------------------------------
# 4. Cost Estimator, Decision-1 Client Mock, Budget Guard, & JSONL Resume
# ---------------------------------------------------------------------------


def test_cost_estimator_and_jsonl_resume_idempotency(tmp_path: Path) -> None:
    assert mod.estimate_decision1_cost_usd(0) == 0.0
    assert mod.estimate_decision1_cost_usd(1_000_000) == 0.10
    assert mod.estimate_decision1_cost_usd(3_200) == pytest.approx(0.00032, abs=1e-6)

    out_jsonl = tmp_path / "states.jsonl"
    assert mod.load_completed_match_ids(out_jsonl) == set()

    mod.append_jsonl_atomic(out_jsonl, {"match_id": "m_001", "cost_usd": 0.0003})
    mod.append_jsonl_atomic(out_jsonl, {"match_id": "m_002", "cost_usd": 0.0004})
    assert mod.load_completed_match_ids(out_jsonl) == {"m_001", "m_002"}

    # Resume filters out already completed match_ids
    all_recs = [{"match_id": "m_001"}, {"match_id": "m_002"}, {"match_id": "m_003"}]
    completed = mod.load_completed_match_ids(out_jsonl)
    pending = [r for r in all_recs if r["match_id"] not in completed]
    assert [r["match_id"] for r in pending] == ["m_003"]


class _FakeDecisionsAPI:
    def __init__(self, *, input_tokens_per_call: int = 320) -> None:
        self.calls: list[dict[str, Any]] = []
        self.input_tokens_per_call = input_tokens_per_call

    def create(self, *, model: str, input: list[dict[str, Any]], questions: dict[str, Any]) -> Any:
        assert model == "gemini-decision-1"
        self.calls.append({"model": model, "n_questions": len(questions), "q_keys": sorted(questions)})
        answers: dict[str, Any] = {}
        if "camera_angle_bucket" in questions:
            answers["camera_angle_bucket"] = SimpleNamespace(
                choice="elevated_wide",
                probabilities={"matside_low": 0.08, "elevated_wide": 0.87, "overhead": 0.05},
            )
        if "left_athlete_outfit" in questions:
            answers["left_athlete_outfit"] = SimpleNamespace(
                choice="white_gi",
                probabilities={
                    "white_gi": 0.91,
                    "blue_gi": 0.03,
                    "black_gi": 0.02,
                    "other_gi": 0.03,
                    "nogi_rashguard": 0.01,
                },
            )
        if "right_athlete_outfit" in questions:
            answers["right_athlete_outfit"] = SimpleNamespace(
                choice="blue_gi",
                probabilities={
                    "white_gi": 0.02,
                    "blue_gi": 0.92,
                    "black_gi": 0.03,
                    "other_gi": 0.02,
                    "nogi_rashguard": 0.01,
                },
            )
        if "position" in questions:
            pos = "standing" if "camera_angle_bucket" in questions else "side_control"
            answers["position"] = SimpleNamespace(
                choice=pos,
                probabilities=_prob_vec(pos, 0.88),
            )
        if "top_control_side" in questions:
            top = "neutral_or_standing" if "camera_angle_bucket" in questions else "left_athlete"
            answers["top_control_side"] = SimpleNamespace(
                choice=top,
                probabilities=_top_probs(top, 0.89),
            )
        if "is_reset_or_stopped" in questions:
            answers["is_reset_or_stopped"] = SimpleNamespace(
                choice="no",
                probabilities={"yes": 0.05, "no": 0.95},
            )
        return SimpleNamespace(
            answers=answers,
            usage=SimpleNamespace(total_input_tokens=self.input_tokens_per_call),
        )


def test_compute_athlete_pair_crop_box_padding_min_clamping_and_fallbacks() -> None:
    fx2 = _make_synthetic_fx2(duration_sec=30.0, fps=6.0)
    fx2["frame_hw"] = np.asarray([720.0, 1280.0], dtype=np.float64)

    # At t=5.0s, athlete boxes are [300, 150, 440, 550] and [780, 150, 920, 550] -> union [300, 150, 920, 550]
    # bw=620, bh=400 -> 30% pad => px=186, py=120 -> [114, 30, 1106, 670]
    x1, y1, x2, y2, src = mod.compute_athlete_pair_crop_box(fx2, 5.0, 1280, 720)
    assert src == "fx2_ath_box"
    assert (x1, y1, x2, y2) == (114, 30, 1106, 670)
    assert 0 <= x1 < x2 <= 1280
    assert 0 <= y1 < y2 <= 720

    # Resolution scaling check: 1920x1080 video with 1280x720 fx2 scales proportionally by 1.5x
    sx1, sy1, sx2, sy2, ssrc = mod.compute_athlete_pair_crop_box(fx2, 5.0, 1920, 1080)
    assert ssrc == "fx2_ath_box"
    assert abs(sx1 - 171) <= 1 and abs(sy1 - 45) <= 1
    assert abs(sx2 - 1659) <= 1 and abs(sy2 - 1005) <= 1

    # Tiny limb box at corner must expand to >= 25% of frame width/height and stay strictly inside bounds
    tiny_fx2 = {
        "t": np.array([0.0, 1.0]),
        "frame_hw": np.array([720.0, 1280.0]),
        "ath_box": np.array(
            [
                [[5.0, 5.0, 35.0, 35.0], [np.nan, np.nan, np.nan, np.nan]],
                [[5.0, 5.0, 35.0, 35.0], [np.nan, np.nan, np.nan, np.nan]],
            ],
            dtype=np.float32,
        ),
    }
    cx1, cy1, cx2, cy2, csrc = mod.compute_athlete_pair_crop_box(tiny_fx2, 0.0, 1280, 720)
    assert csrc == "fx2_ath_box"
    assert cx1 == 0 and cy1 == 0
    assert (cx2 - cx1) >= int(0.25 * 1280)
    assert (cy2 - cy1) >= int(0.25 * 720)
    assert cx2 <= 1280 and cy2 <= 720

    # Missing ath_box + missing ath_kp falls back cleanly to center 70% crop
    fx1, fy1, fx2_x, fy2_y, fsrc = mod.compute_athlete_pair_crop_box(None, 10.0, 1280, 720)
    assert fsrc == "center_fallback"
    assert abs((fx2_x - fx1) - round(0.70 * 1280)) <= 2
    assert abs((fy2_y - fy1) - round(0.70 * 720)) <= 2
    assert 0 <= fx1 < fx2_x <= 1280 and 0 <= fy1 < fy2_y <= 720


def test_classify_keyframes_decision1_split_start_crop_and_budget_guard() -> None:
    fake_api = _FakeDecisionsAPI(input_tokens_per_call=320)
    fake_client = SimpleNamespace(decisions=fake_api)
    frames = [
        {
            "t_sec": 6.0,
            "reason": "match_start",
            "crop_source": "fx2_ath_box",
            "jpeg_bytes": b"\xff\xd8crop0",
            "full_jpeg_bytes": b"\xff\xd8full0",
        },
        {
            "t_sec": 45.0,
            "reason": "at_score",
            "crop_source": "fx2_ath_box",
            "jpeg_bytes": b"\xff\xd8crop1",
        },
        {
            "t_sec": 90.0,
            "reason": "fx2_change_point",
            "crop_source": "fx2_ath_box",
            "jpeg_bytes": b"\xff\xd8crop2",
        },
    ]
    guard = BudgetGuard(max_budget_usd=0.05)
    out = mod.classify_keyframes_decision1(
        fake_client,
        frames,
        match_id="m_test",
        duration_sec=180.0,
        budget_guard=guard,
        concurrency=2,
        crop_athletes=True,
    )
    # 2 calls at t_start (full-frame camera angle + tight crop outfits/pos/top) + 2 subsequent = 4 calls
    assert out["api_calls"] == 4
    assert out["total_input_tokens"] == 1280
    assert out["total_cost_usd"] == pytest.approx(0.000128, abs=1e-6)
    assert out["camera_angle_bucket"] == "elevated_wide"
    assert out["left_outfit"] == "white_gi"
    assert out["right_outfit"] == "blue_gi"
    assert len(out["frame_observations"]) == 3
    q_sets = [set(c["q_keys"]) for c in fake_api.calls]
    assert {"camera_angle_bucket"} in q_sets
    assert {"left_athlete_outfit", "right_athlete_outfit", "position", "top_control_side"} in q_sets

    # Verify BudgetGuard blocks when cap is exhausted
    tiny_guard = BudgetGuard(max_budget_usd=0.0001)
    with pytest.raises(BudgetExceededError):
        mod.call_decision1_frame(
            fake_client,
            b"\xff\xd8fake",
            context_text="ctx",
            questions=mod.build_start_frame_questions(),
            budget_guard=tiny_guard,
        )


def test_extract_masked_keyframes_and_cleanup(tmp_path: Path) -> None:
    vid_path = tmp_path / "sample_masked_v2.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (1280, 720))
    assert writer.isOpened()
    for i in range(30):
        frame = np.full((720, 1280, 3), (i * 8) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    fx2 = _make_synthetic_fx2(duration_sec=4.0, fps=6.0)
    fx2["frame_hw"] = np.asarray([720.0, 1280.0], dtype=np.float64)

    extracted, meta = mod.extract_masked_keyframes_and_metadata(
        "gs://bucket/m1/masked_v2.mp4",
        "m1",
        [{"t_sec": 0.5, "reason": "match_start"}, {"t_sec": 2.0, "reason": "at_score"}],
        fx2_features=fx2,
        crop_athletes=True,
        tmp_root=tmp_path / "rm_tmp",
        target_width=768,
        local_video_path=vid_path,
    )
    assert len(extracted) == 2
    assert extracted[0]["crop_source"] == "fx2_ath_box"
    assert max(extracted[0]["frame_w"], extracted[0]["frame_h"]) <= 768
    assert extracted[0]["jpeg_bytes"][:2] == b"\xff\xd8"
    assert extracted[0]["full_jpeg_bytes"] is not None
    assert extracted[0]["full_jpeg_bytes"][:2] == b"\xff\xd8"
    assert extracted[1]["full_jpeg_bytes"] is None
    assert len(meta["masked_video_sha256"]) == 64
    assert meta["frame_count"] == 30
    assert meta["fps"] == pytest.approx(10.0, abs=0.5)

    # Confirm raw path raises before touching disk
    with pytest.raises(ValueError):
        mod.extract_masked_keyframes_and_metadata(
            "gs://bucket/m1/raw.mp4",
            "m1",
            [{"t_sec": 0.5, "reason": "match_start"}],
            tmp_root=tmp_path / "rm_tmp",
        )


def test_copy_hygiene_and_zero_neon_usage() -> None:
    script_text = (REPO_ROOT / "scripts/grow_cv_decision1_states.py").read_text(encoding="utf-8")
    test_text = Path(__file__).read_text(encoding="utf-8")
    for txt in (script_text, test_text):
        assert "\u2014" not in txt
        assert "\u2013" not in txt
    assert "gemini-4-neon" not in script_text
    assert "gemini-2.5-pro" not in script_text
    # Sanity check json round-trip on canonical constants
    assert json.loads(json.dumps(list(mod.CANONICAL_POSITIONS))) == list(mod.CANONICAL_POSITIONS)
