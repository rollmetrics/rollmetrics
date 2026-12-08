"""Unit tests for the train_v1 active-learning queue builder and label_hand_bursts compatibility."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_train_v1_active_queue as aq
import label_hand_bursts as lb


def _make_jpeg_bytes(seed: int = 0, size: int = 96) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(40, 220, size=(size, size, 3), dtype=np.uint8)
    cv2.line(img, (10, 10), (size - 10, size - 10), (255, 255, 255), 3)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return buf.tobytes()


def _make_frame_samples(
    t0: float,
    n: int,
    *,
    arm: str = "right",
    pv: tuple[float, float, float] = (0.2, 0.5, 0.3),
    ps: tuple[float, float, float, float, float] = (0.8, 0.1, 0.0, 0.1, 0.0),
    dt: float = 0.16,
) -> list[aq.FrameSample]:
    jb = _make_jpeg_bytes(seed=int(t0 * 10) % 97)
    return [
        aq.FrameSample(
            t=t0 + i * dt,
            arm=arm,
            source="r",
            jpeg_bytes=jb,
            sharp=180.0 + i * 5.0,
            black_frac=0.0,
            crop_px=96,
            wr_up=0.75,
            strict=True,
            pv=np.array(pv, dtype=np.float32),
            ps=np.array(ps, dtype=np.float32),
            attn_logit=float(i) * 0.2,
        )
        for i in range(n)
    ]


def _make_candidate(
    mid: str,
    tournament: str,
    t0: float,
    *,
    arm: str = "right",
    pv: tuple[float, float, float] = (0.2, 0.5, 0.3),
    ps: tuple[float, float, float, float, float] = (0.8, 0.1, 0.0, 0.1, 0.0),
    total_pts: int = 4,
    ev_any: dict | None = None,
    rel_any: float | None = None,
    ev_hv: dict | None = None,
    rel_hv: float | None = None,
    in_combo: bool = False,
) -> aq.BurstCandidate:
    frames = _make_frame_samples(t0, 5, arm=arm, pv=pv, ps=ps)
    pv_a = np.array(pv, dtype=np.float32)
    ps_a = np.array(ps, dtype=np.float32)
    pred_val_idx = int(np.argmax(pv_a))
    pred_sig_idx = int(np.argmax(ps_a))
    return aq.BurstCandidate(
        match_id=mid,
        tournament=tournament,
        video_id="vid1",
        hud_family="ibjjf_hud",
        arm=arm,
        t0=frames[0].t,
        t1=frames[-1].t,
        t_mid=0.5 * (frames[0].t + frames[-1].t),
        frames=frames,
        pv=pv_a,
        ps=ps_a,
        p_points=float(ps_a[0]),
        p_adv=float(ps_a[1]),
        p_pen=float(ps_a[2]),
        p_other=float(ps_a[3]),
        p_unusable=float(ps_a[4]),
        pred_signal=aq.SIGNAL_CLASSES[pred_sig_idx],
        pred_value=aq.VALUE_BY_IDX[pred_val_idx],
        val_conf=float(pv_a[pred_val_idx]),
        val_entropy=aq._shannon_entropy(pv_a),
        mean_sharp=190.0,
        strict_frac=1.0,
        total_match_points=total_pts,
        aligned_event=ev_any,
        aligned_rel_t=rel_any,
        aligned_highval_event=ev_hv,
        aligned_highval_rel_t=rel_hv,
        in_combo_chain=in_combo,
    )


def test_validate_non_heldout_refuses_heldout_and_non_train() -> None:
    with pytest.raises(ValueError, match="heldout"):
        aq.validate_non_heldout(Path("dataset_heldout.jsonl"), [{"match_id": "m1", "split": "train"}])
    with pytest.raises(ValueError, match="non-train"):
        aq.validate_non_heldout(Path("dataset_train_v1.jsonl"), [{"match_id": "m1", "split": "heldout"}])
    with pytest.raises(ValueError, match="non-train"):
        aq.validate_non_heldout(Path("dataset_train_v1.jsonl"), [{"match_id": "m1", "split": "calibration"}])
    aq.validate_non_heldout(Path("dataset_train_v1.jsonl"), [{"match_id": "trn_1", "split": "train"}])


def test_extract_burst_candidates_merges_r_and_dr_and_aligns_events(tmp_path: Path) -> None:
    raw_npz = tmp_path / "features.npz"
    ov_npz = tmp_path / "overlay.npz"

    t = np.arange(0.0, 20.0, 1.0 / 6.0, dtype=np.float64)
    # Create 4 sampled raises on right arm around t=10.0s (indices 60..63)
    r_frame = np.array([60, 61, 62, 63], dtype=np.int32)
    r_arm = np.array([1, 1, 1, 1], dtype=np.int8)
    r_strict = np.array([True, True, True, True], dtype=bool)
    r_tile_ok = np.array([True, True, True, True], dtype=bool)
    r_tile_side = np.array([96.0, 96.0, 96.0, 96.0], dtype=np.float32)

    jpegs = [_make_jpeg_bytes(seed=i + 1) for i in range(4)]
    offsets = [0]
    for jb in jpegs:
        offsets.append(offsets[-1] + len(jb))
    r_crop_jpeg = np.frombuffer(b"".join(jpegs), dtype=np.uint8)
    r_crop_off = np.array(offsets, dtype=np.int64)

    # Add 2 dense frames right inside the same episode
    dr_t = np.array([float(t[60]) + 0.08, float(t[61]) + 0.08], dtype=np.float64)
    dr_arm = np.array([1, 1], dtype=np.int8)
    dr_tile_ok = np.array([True, True], dtype=bool)
    dr_tile_side = np.array([96.0, 96.0], dtype=np.float32)
    dr_jpegs = [_make_jpeg_bytes(seed=20), _make_jpeg_bytes(seed=21)]
    dr_off = np.array([0, len(dr_jpegs[0]), len(dr_jpegs[0]) + len(dr_jpegs[1])], dtype=np.int64)
    dr_buf = np.frombuffer(b"".join(dr_jpegs), dtype=np.uint8)

    np.savez(
        raw_npz,
        t=t,
        r_frame=r_frame,
        r_arm=r_arm,
        r_strict=r_strict,
        r_tile_ok=r_tile_ok,
        r_tile_side=r_tile_side,
        r_crop_off=r_crop_off,
        r_crop_jpeg=r_crop_jpeg,
        dr_t=dr_t,
        dr_arm=dr_arm,
        dr_tile_ok=dr_tile_ok,
        dr_tile_side=dr_tile_side,
        dr_crop_off=dr_off,
        dr_crop_jpeg=dr_buf,
    )
    np.savez(
        ov_npz,
        r_pv=np.tile(np.array([0.45, 0.40, 0.15], dtype=np.float32), (4, 1)),
        r_ps=np.tile(np.array([0.82, 0.10, 0.02, 0.04, 0.02], dtype=np.float32), (4, 1)),
        r_attn_logit=np.array([0.1, 0.5, 0.3, 0.2], dtype=np.float32),
        dr_pv=np.tile(np.array([0.45, 0.40, 0.15], dtype=np.float32), (2, 1)),
        dr_ps=np.tile(np.array([0.82, 0.10, 0.02, 0.04, 0.02], dtype=np.float32), (2, 1)),
        dr_attn_logit=np.array([0.4, 0.6], dtype=np.float32),
    )

    row = {
        "match_id": "trn_test_001",
        "split": "train",
        "event_name": "Test Open 2026",
        "video_id": "vid_test",
        "hud_family": "ibjjf_hud",
        "ground_truth": {"points_a": 3, "points_b": 0},
    }
    events = [{"match_id": "trn_test_001", "kind": "points", "value": 3, "hud_t": 12.5}]

    cands = aq.extract_burst_candidates_for_bout(row, raw_npz, ov_npz, events)
    assert len(cands) == 1
    c = cands[0]
    assert len(c.frames) == 6
    assert c.arm == "right"
    assert c.pred_value == 2  # disagrees with +3 HUD
    assert c.aligned_highval_event is not None
    assert c.aligned_highval_event["value"] == 3


def test_select_and_materialize_compatible_with_label_hand_bursts(tmp_path: Path) -> None:
    ev_p3 = {"match_id": "trn_a", "kind": "points", "value": 3, "hud_t": 50.0}
    ev_p4 = {"match_id": "trn_b", "kind": "points", "value": 4, "hud_t": 90.0}
    ev_adv = {"match_id": "trn_c", "kind": "advantage", "value": 1, "hud_t": 30.0}
    ev_combo = {"match_id": "trn_d", "kind": "points", "value": 2, "hud_t": 70.0}

    cands = [
        # P1: disagrees on +3
        _make_candidate(
            "trn_a",
            "Tourney A",
            47.0,
            pv=(0.72, 0.20, 0.08),
            ps=(0.88, 0.06, 0.01, 0.04, 0.01),
            ev_any=ev_p3,
            rel_any=-2.6,
            ev_hv=ev_p3,
            rel_hv=-2.6,
        ),
        # P1: low confidence on +4
        _make_candidate(
            "trn_b",
            "Tourney B",
            87.0,
            pv=(0.15, 0.30, 0.55),
            ps=(0.91, 0.04, 0.01, 0.03, 0.01),
            ev_any=ev_p4,
            rel_any=-2.6,
            ev_hv=ev_p4,
            rel_hv=-2.6,
        ),
        # P2: borderline signal (p_points=0.52)
        _make_candidate(
            "trn_c",
            "Tourney C",
            27.0,
            pv=(0.80, 0.15, 0.05),
            ps=(0.52, 0.34, 0.02, 0.10, 0.02),
            ev_any=ev_adv,
            rel_any=-2.6,
        ),
        # P3: high-scoring combo match (>= 8 pts)
        _make_candidate(
            "trn_d",
            "Tourney D",
            67.0,
            pv=(0.92, 0.05, 0.03),
            ps=(0.93, 0.03, 0.01, 0.02, 0.01),
            total_pts=11,
            ev_any=ev_combo,
            rel_any=-2.6,
            in_combo=True,
        ),
    ]

    selected = aq.select_active_queue(cands, p1_quota=2, p2_quota=1, p3_quota=1)
    assert [b.priority_tier for b in selected] == ["P1", "P1", "P2", "P3"]

    out_dir = tmp_path / "train_v1_active_queue"
    summary_path = tmp_path / "active_label_queue_summary.json"
    summary = aq.materialize_active_queue(selected, out_dir, summary_path, render_gifs=True)

    assert summary["total_bursts"] == 4
    assert summary["gifs_rendered"] == 4
    assert summary["counts_by_priority"] == {"P1": 2, "P2": 1, "P3": 1}

    # Verify exact compatibility with scripts/label_hand_bursts.build_bursts
    rebuilt = lb.build_bursts(out_dir, seed=7)
    priority_ids = json.loads((out_dir / "priority.json").read_text(encoding="utf-8"))
    assert len(rebuilt) == 4
    assert {b["burst_id"] for b in rebuilt} == set(priority_ids)

    for b in rebuilt:
        gif_p = out_dir / "gifs" / f"{lb._safe(b['burst_id'])}.gif"
        assert gif_p.is_file() and gif_p.stat().st_size > 100
        assert len(b["frames"]) >= 3
        for rel_f in b["frames"]:
            img_p = out_dir / "raw" / rel_f
            assert img_p.is_file() and img_p.stat().st_size > 100
