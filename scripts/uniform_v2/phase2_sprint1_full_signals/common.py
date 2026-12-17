#!/usr/bin/env python3
"""Shared split guards, masked HTTP-Range frame extraction, metrics, and IBJJF engine wrapper.

Strict Invariants:
  - Asserts 3-way split integrity (Train-322 = 322 matches / 39 streams, Dev-Val-87 = 87 matches /
    11 streams, Heldout-103 = 103 matches LOCKED, 0 quarantined overlap).
  - Asserts masked GCS URIs only ("masked" in uri and "raw.mp4" not in uri).
  - Never touches Heldout-103 or prints Dev-Val-87 per-match identifiers.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP3_DIR = UNIFORM_DIR / "step3_adaptive_zoom_v3"
STEP4_DIR = UNIFORM_DIR / "step4_micro_var"
STEP5_DIR = UNIFORM_DIR / "step5_fast_cv_v4"
STEP6_DIR = UNIFORM_DIR / "step6_v4_vlm"
STEP6B_DIR = UNIFORM_DIR / "step6b_decision2"
STEP7_DIR = UNIFORM_DIR / "step7_agentic_blowout"
SPRINT1_DIR = UNIFORM_DIR / "phase2_sprint1_full_signals"
FX4_LOCAL_DIR = REPO_ROOT / "data/runtime/feature_cache/fx4_fast_cv_train322_dev87"

for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    UNIFORM_DIR,
    STEP3_DIR,
    STEP4_DIR,
    STEP5_DIR,
    STEP6_DIR,
    STEP6B_DIR,
    STEP7_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rollmetrics.rules.schema import (
    AgeDivision,
    AthleteId,
    BeltRank,
    EventKind,
    MatchDivisionConfig,
    RawObservedEvent,
    UniformType,
)
from rollmetrics.rules.state_machine import IBJJFRefereeEngine
from step3_adaptive_zoom_v3 import load_strict_split_manifest
from step6_micro_var_v4 import GcsTokenCache, gcs_https_url

# Official Hand Student v4 5-class signal order verified in backend/rollmetrics/video/hand_student.py
FX4_SIGNAL_CLASSES: tuple[str, ...] = ("points", "advantage", "penalty", "other", "unusable")
FX4_IDX_POINTS = 0
FX4_IDX_ADVANTAGE = 1
FX4_IDX_PENALTY = 2


def load_sprint1_split() -> dict[str, Any]:
    """Loads split_manifest_v2.json with strict assertions (0 Heldout, 0 quarantined)."""
    ctx = load_strict_split_manifest()
    sp = json.loads((UNIFORM_DIR / "split_manifest_v2.json").read_text(encoding="utf-8"))
    quarantined = set(sp.get("quarantined_corrupt_ids") or [])
    train_ids: list[str] = list(ctx["train_ids"])
    dev_ids: list[str] = list(ctx["dev_ids"])
    heldout_ids: set[str] = set(ctx["heldout_ids"])
    allowed_ids: set[str] = set(train_ids) | set(dev_ids)

    assert len(train_ids) == 322, len(train_ids)
    assert len(dev_ids) == 87, len(dev_ids)
    assert len(heldout_ids) == 103, len(heldout_ids)
    assert not (allowed_ids & heldout_ids), "Train/Dev overlap with Heldout-103"
    assert not (allowed_ids & quarantined), "Train/Dev overlap with quarantined IDs"

    ctx["quarantined_ids"] = quarantined
    ctx["train_set"] = set(train_ids)
    ctx["dev_set"] = set(dev_ids)
    return ctx


def assert_masked_uri(uri: str, mid: str, heldout_ids: set[str], quarantined_ids: set[str]) -> str:
    """Enforces masked-video-only and 0 Heldout/quarantined access."""
    if mid in heldout_ids:
        raise AssertionError(f"HELDOUT-103 ACCESS BLOCKED: {mid}")
    if mid in quarantined_ids:
        raise AssertionError(f"QUARANTINED MATCH BLOCKED: {mid}")
    s = str(uri or "").strip()
    if not s.startswith("gs://") or ("masked" not in s) or ("raw.mp4" in s):
        raise AssertionError(f"NON-MASKED GCS URI BLOCKED: {s}")
    return s


def extract_http_range_frame(
    safe_uri: str,
    timestamp_sec: float,
    token_cache: GcsTokenCache,
    *,
    timeout_sec: float = 25.0,
) -> np.ndarray | None:
    """Extracts a single BGR frame at timestamp_sec directly from GCS via HTTP-Range (-an)."""
    https_url = gcs_https_url(safe_uri)
    ts = max(0.0, float(timestamp_sec))
    for attempt in range(2):
        tok = token_cache.get(force_refresh=(attempt > 0))
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-headers",
            f"Authorization: Bearer {tok}\r\n",
            "-reconnect",
            "1",
            "-reconnect_streamed",
            "1",
            "-reconnect_delay_max",
            "2",
            "-rw_timeout",
            "20000000",
            "-ss",
            f"{ts:.3f}",
            "-i",
            https_url,
            "-an",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "3",
            "-",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            continue
        if proc.returncode == 0 and proc.stdout:
            arr = np.frombuffer(proc.stdout, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                return img
    return None


def extract_http_range_clip_frames(
    safe_uri: str,
    t_start: float,
    clip_dur: float,
    target_ts: list[float],
    token_cache: GcsTokenCache,
    *,
    decode_fps: float = 2.0,
    timeout_sec: float = 35.0,
) -> list[np.ndarray | None]:
    """Decodes ONE short HTTP-Range window [t_start, t_start+clip_dur] and samples nearest frames."""
    https_url = gcs_https_url(safe_uri)
    t0 = max(0.0, float(t_start))
    dur = max(0.6, float(clip_dur))
    for attempt in range(2):
        tok = token_cache.get(force_refresh=(attempt > 0))
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-headers",
            f"Authorization: Bearer {tok}\r\n",
            "-reconnect",
            "1",
            "-reconnect_streamed",
            "1",
            "-reconnect_delay_max",
            "2",
            "-rw_timeout",
            "25000000",
            "-ss",
            f"{t0:.3f}",
            "-i",
            https_url,
            "-t",
            f"{dur:.3f}",
            "-an",
            "-vf",
            f"fps={decode_fps:.2f}",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "3",
            "-",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            continue
        if proc.returncode == 0 and proc.stdout:
            raw = proc.stdout
            frames: list[np.ndarray] = []
            pos = 0
            while True:
                soi = raw.find(b"\xff\xd8", pos)
                if soi < 0:
                    break
                eoi = raw.find(b"\xff\xd9", soi + 2)
                if eoi < 0:
                    break
                im = cv2.imdecode(np.frombuffer(raw[soi : eoi + 2], dtype=np.uint8), cv2.IMREAD_COLOR)
                if im is not None and im.size > 0:
                    frames.append(im)
                pos = eoi + 2
            if frames:
                frame_ts = np.array([t0 + i / decode_fps for i in range(len(frames))], dtype=np.float64)
                out: list[np.ndarray | None] = []
                for ts in target_ts:
                    idx = int(np.argmin(np.abs(frame_ts - float(ts))))
                    out.append(frames[idx])
                return out
    return [None for _ in target_ts]


# ---------------------------------------------------------------------------
# Division Config & Deterministic IBJJFRefereeEngine Simulation
# ---------------------------------------------------------------------------


def division_from_record(rec: dict[str, Any]) -> MatchDivisionConfig:
    """Builds blind IBJJF MatchDivisionConfig strictly from division metadata (never HUD clock)."""
    belt_raw = str(rec.get("belt") or "blue").strip().lower()
    belt_map = {
        "white": BeltRank.WHITE,
        "blue": BeltRank.BLUE,
        "purple": BeltRank.PURPLE,
        "brown": BeltRank.BROWN,
        "black": BeltRank.BLACK,
    }
    belt = belt_map.get(belt_raw, BeltRank.BLUE)
    uni_raw = str(rec.get("uniform") or "gi").strip().lower()
    uniform = UniformType.NOGI if "nogi" in uni_raw or "no-gi" in uni_raw else UniformType.GI
    age_raw = str(rec.get("age_group") or "adult").strip().lower()
    if "kid" in age_raw:
        return MatchDivisionConfig(
            belt=belt, uniform=uniform, age_division=AgeDivision.JUVENILE, duration_sec=240
        )
    if "juvenile" in age_raw:
        age = AgeDivision.JUVENILE
    elif "master" in age_raw and "adult" not in age_raw:
        age = AgeDivision.MASTER
    else:
        age = AgeDivision.ADULT
    return MatchDivisionConfig(belt=belt, uniform=uniform, age_division=age)


def nominal_regulation_sec(rec: dict[str, Any]) -> float:
    """Official IBJJF regulation duration derived strictly from blind division metadata."""
    return float(division_from_record(rec).resolved_duration_sec())


def _points_to_event_kind(pts: int) -> EventKind:
    if pts == 2:
        return EventKind.TAKEDOWN
    if pts == 3:
        return EventKind.GUARD_PASS
    return EventKind.MOUNT


def simulate_ibjjf_match(
    rec: dict[str, Any],
    *,
    points_a: int,
    points_b: int,
    point_events: list[dict[str, Any]] | None = None,
    advantage_events: list[dict[str, Any]] | None = None,
    penalty_events: list[dict[str, Any]] | None = None,
    submission_detected: bool = False,
    submission_winner: str | None = None,
    dq_detected: bool = False,
    dq_offender: str | None = None,
    winner_hint: str | None = None,
    suppress_cascade_window_sec: float = 6.0,
) -> dict[str, Any]:
    """Runs decoded match signals strictly through IBJJFRefereeEngine for cascade & tie-break."""
    div = division_from_record(rec)
    dur_vid = max(10.0, float(rec.get("duration_sec") or div.resolved_duration_sec()))
    # Keep engine duration large enough for all match timestamps while retaining regulation tie-break
    div_run = div.model_copy(update={"duration_sec": max(round(dur_vid) + 30, div.resolved_duration_sec())})
    eng = IBJJFRefereeEngine(div_run)

    # 1. Build chronological event queue (points, explicit advantages, penalties, submission/DQ)
    raw_queue: list[tuple[float, int, RawObservedEvent]] = []

    if point_events:
        for ev in point_events:
            pts = int(ev.get("points", 0) or 0)
            if pts not in (2, 3, 4):
                continue
            side = str(ev.get("athlete") or "A").upper()
            actor = AthleteId.ATHLETE_A if side == "A" else AthleteId.ATHLETE_B
            ts = max(0.0, float(ev.get("timestamp_sec", 0.0) or 0.0))
            raw_queue.append(
                (
                    ts,
                    1,
                    RawObservedEvent(
                        timestamp_sec=ts,
                        actor=actor,
                        kind=_points_to_event_kind(pts),
                        hold_duration_sec=3.5,
                        in_bounds=True,
                        confidence=float(ev.get("confidence", 0.9) or 0.9),
                        summary=f"+{pts} pts",
                    ),
                )
            )
    else:
        # Synthesize minimal legal IBJJF point decompositions spaced > 7s apart (avoids 6s cooldown)
        t_cur = 10.0
        for side, total in (("A", max(0, int(points_a))), ("B", max(0, int(points_b)))):
            actor = AthleteId.ATHLETE_A if side == "A" else AthleteId.ATHLETE_B
            rem = total
            chunks: list[int] = []
            while rem > 0:
                if rem >= 4 and (rem - 4 != 1):
                    chunks.append(4)
                    rem -= 4
                elif rem >= 3 and (rem - 3 != 1):
                    chunks.append(3)
                    rem -= 3
                elif rem >= 2:
                    chunks.append(2)
                    rem -= 2
                else:
                    break
            for c_pts in chunks:
                raw_queue.append(
                    (
                        t_cur,
                        1,
                        RawObservedEvent(
                            timestamp_sec=t_cur,
                            actor=actor,
                            kind=_points_to_event_kind(c_pts),
                            hold_duration_sec=3.5,
                            in_bounds=True,
                            confidence=0.9,
                            summary=f"+{c_pts} pts",
                        ),
                    )
                )
                t_cur += 8.0

    # Track 2nd/3rd penalty timestamps per offender so visually echoed cascade adv/pts are not double-counted
    pen_sorted = sorted(
        penalty_events or [], key=lambda x: float(x.get("timestamp_sec", 0.0) or 0.0)
    )
    pen_count_by_side = {"A": 0, "B": 0}
    cascade_adv_windows: list[tuple[str, float]] = []
    for pev in pen_sorted:
        ts = max(0.0, float(pev.get("timestamp_sec", 0.0) or 0.0))
        is_double = bool(pev.get("double_stalling", False))
        if is_double:
            pen_count_by_side["A"] += 1
            pen_count_by_side["B"] += 1
            if pen_count_by_side["A"] == 2:
                cascade_adv_windows.append(("B", ts))
            if pen_count_by_side["B"] == 2:
                cascade_adv_windows.append(("A", ts))
            raw_queue.append(
                (
                    ts,
                    0,
                    RawObservedEvent(
                        timestamp_sec=ts,
                        actor=AthleteId.ATHLETE_A,
                        kind=EventKind.DOUBLE_STALLING,
                        confidence=float(pev.get("confidence", 0.85) or 0.85),
                        summary="Double stalling penalty",
                    ),
                )
            )
        else:
            side = str(pev.get("athlete") or "A").upper()
            side = "A" if side == "A" else "B"
            opp = "B" if side == "A" else "A"
            pen_count_by_side[side] += 1
            if pen_count_by_side[side] == 2:
                cascade_adv_windows.append((opp, ts))
            actor = AthleteId.ATHLETE_A if side == "A" else AthleteId.ATHLETE_B
            raw_queue.append(
                (
                    ts,
                    0,
                    RawObservedEvent(
                        timestamp_sec=ts,
                        actor=actor,
                        kind=EventKind.MINOR_FOUL,
                        technique_slug="stalling",
                        confidence=float(pev.get("confidence", 0.85) or 0.85),
                        summary=f"Penalty on Athlete {side}",
                    ),
                )
            )

    for aev in list(advantage_events or []):
        ts = max(0.0, float(aev.get("timestamp_sec", 0.0) or 0.0))
        side = str(aev.get("athlete") or "A").upper()
        side = "A" if side == "A" else "B"
        # Suppress explicit advantage already awarded automatically by a 2nd-penalty cascade nearby
        if any(
            (c_side == side and abs(ts - c_ts) <= suppress_cascade_window_sec)
            for c_side, c_ts in cascade_adv_windows
        ):
            continue
        actor = AthleteId.ATHLETE_A if side == "A" else AthleteId.ATHLETE_B
        raw_queue.append(
            (
                ts,
                2,
                RawObservedEvent(
                    timestamp_sec=ts,
                    actor=actor,
                    kind=EventKind.ADVANTAGE,
                    confidence=float(aev.get("confidence", 0.85) or 0.85),
                    summary=f"+1 Advantage Athlete {side}",
                ),
            )
        )

    raw_queue.sort(key=lambda item: (item[0], item[1]))
    for _, _, obs in raw_queue:
        if eng.ended:
            break
        eng.ingest_event(obs)

    # Apply explicit DQ or Submission terminal event if match not already ended by 4th penalty
    if not eng.ended and dq_detected:
        off_side = str(dq_offender or "B").upper()
        actor = AthleteId.ATHLETE_A if off_side == "A" else AthleteId.ATHLETE_B
        eng.ingest_event(
            RawObservedEvent(
                timestamp_sec=dur_vid,
                actor=actor,
                kind=EventKind.SERIOUS_FOUL,
                confidence=0.9,
                summary="DQ stop",
            )
        )
    elif not eng.ended and submission_detected:
        # Resolve submission winner: explicit submission_winner > winner_hint > score leader > A
        sw = str(submission_winner or "").upper()
        if sw not in ("A", "B"):
            wh = str(winner_hint or "").upper()
            if wh in ("A", "B"):
                sw = wh
            else:
                sa = eng.scores[AthleteId.ATHLETE_A]
                sb = eng.scores[AthleteId.ATHLETE_B]
                if sa.points != sb.points:
                    sw = "A" if sa.points > sb.points else "B"
                elif sa.advantages != sb.advantages:
                    sw = "A" if sa.advantages > sb.advantages else "B"
                elif sa.penalties != sb.penalties:
                    sw = "A" if sa.penalties < sb.penalties else "B"
                else:
                    sw = "A"
        actor = AthleteId.ATHLETE_A if sw == "A" else AthleteId.ATHLETE_B
        eng.ingest_event(
            RawObservedEvent(
                timestamp_sec=dur_vid,
                actor=actor,
                kind=EventKind.SUBMISSION,
                confidence=0.9,
                summary="Submission finish",
            )
        )

    snap = eng.finalize_regulation()

    # Map IBJJFRefereeEngine win_method to canonical gold end_method label
    wm_low = snap.win_method.lower()
    if "submission" in wm_low:
        end_method = "submission"
    elif "disqualification" in wm_low:
        end_method = "dq"
    elif wm_low.startswith("points"):
        end_method = "points"
    elif wm_low.startswith("advantages"):
        end_method = "advantages"
    elif wm_low.startswith("penalties"):
        end_method = "penalties"
    else:
        end_method = "referee_decision"

    winner_out = str(snap.winner)
    if winner_out == "referee_decision" and str(winner_hint or "").upper() in ("A", "B"):
        winner_out = str(winner_hint).upper()

    return {
        "points_a": int(snap.athlete_a.points),
        "points_b": int(snap.athlete_b.points),
        "adv_a": int(snap.athlete_a.advantages),
        "adv_b": int(snap.athlete_b.advantages),
        "pen_a": int(snap.athlete_a.penalties),
        "pen_b": int(snap.athlete_b.penalties),
        "end_method": end_method,
        "winner_side": winner_out,
        "engine_winner": str(snap.winner),
        "win_method_detail": snap.win_method,
    }


# ---------------------------------------------------------------------------
# 20,000-Draw Bootstrap Metrics Across All 5 Endpoints
# ---------------------------------------------------------------------------


def err_best_pair(pa: int, pb: int, ga: int, gb: int) -> float:
    return float(min(0.5 * (abs(pa - ga) + abs(pb - gb)), 0.5 * (abs(pa - gb) + abs(pb - ga))))


def err_side_pair(pa: int, pb: int, ga: int, gb: int) -> float:
    return float(0.5 * (abs(pa - ga) + abs(pb - gb)))


def bootstrap_mae(
    errs: list[float],
    *,
    exact_tol: float = 1e-9,
    le_tol: float = 2.0,
    n_boot: int = 20_000,
    seed: int = 42,
) -> dict[str, Any]:
    arr = np.asarray(errs, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean_mae": 0.0, "se": 0.0, "ci95": [0.0, 0.0], "exact_pct": 0.0, "le2_pct": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_mae": round(float(arr.mean()), 4),
        "se": round(float(means.std(ddof=1)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "exact_pct": round(100.0 * float((arr <= exact_tol).mean()), 2),
        "le2_pct": round(100.0 * float((arr <= le_tol + 1e-9).mean()), 2),
    }


def paired_bootstrap_mae_delta(
    cand_errs: list[float],
    base_errs: list[float],
    *,
    n_boot: int = 20_000,
    seed: int = 42,
) -> dict[str, Any]:
    a = np.asarray(cand_errs, dtype=np.float64)
    b = np.asarray(base_errs, dtype=np.float64)
    assert len(a) == len(b)
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = diff[idx].mean(axis=1)
    obs = float(diff.mean())
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    p_imp = float((bmeans >= 0.0).mean())
    p_worse = float((bmeans <= 0.0).mean())
    p_two = min(1.0, 2.0 * min(p_imp, p_worse))
    return {
        "n": int(n),
        "delta_mae": round(obs, 4),
        "delta_se": round(float(bmeans.std(ddof=1)), 4),
        "delta_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_one_sided_improve": round(p_imp, 5),
        "p_two_sided": round(p_two, 5),
        "wins": int((diff < -1e-9).sum()),
        "ties": int((np.abs(diff) <= 1e-9).sum()),
        "losses": int((diff > 1e-9).sum()),
    }


def _compute_binary_prf(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return f1, prec, rec


def _compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Rank-based exact Mann-Whitney U (fast even inside 20k bootstrap)
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_s = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    sum_pos_r = float(ranks[y_true == 1].sum())
    return float((sum_pos_r - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def bootstrap_binary_metrics(
    y_true: list[int],
    y_pred: list[int],
    scores: list[float] | None = None,
    *,
    n_boot: int = 20_000,
    seed: int = 42,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int8)
    yp = np.asarray(y_pred, dtype=np.int8)
    n = len(yt)
    f1, prec, rec = _compute_binary_prf(yt, yp)
    acc = float((yt == yp).mean()) if n > 0 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    yt_b = yt[idx]
    yp_b = yp[idx]
    tp_b = np.sum((yt_b == 1) & (yp_b == 1), axis=1).astype(np.float64)
    fp_b = np.sum((yt_b == 0) & (yp_b == 1), axis=1).astype(np.float64)
    fn_b = np.sum((yt_b == 1) & (yp_b == 0), axis=1).astype(np.float64)
    den_f1 = 2.0 * tp_b + fp_b + fn_b
    f1_b = np.where(den_f1 > 0, 2.0 * tp_b / den_f1, 0.0)
    f1_lo, f1_hi = np.percentile(f1_b, [2.5, 97.5])

    out: dict[str, Any] = {
        "n": int(n),
        "n_pos": int(yt.sum()),
        "n_pred_pos": int(yp.sum()),
        "f1": round(f1, 4),
        "f1_se": round(float(f1_b.std(ddof=1)), 4),
        "f1_ci95": [round(float(f1_lo), 4), round(float(f1_hi), 4)],
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "accuracy": round(acc, 4),
    }

    if scores is not None:
        sc = np.asarray(scores, dtype=np.float64)
        auc_obs = _compute_auroc(yt, sc)
        # Fast vectorized bootstrap AUROC using chunked Mann-Whitney comparisons
        n_boot_auc = min(n_boot, 4000)
        rng_a = np.random.default_rng(seed + 17)
        idx_a = rng_a.integers(0, n, size=(n_boot_auc, n))
        aucs = np.empty(n_boot_auc, dtype=np.float64)
        for bi in range(n_boot_auc):
            ii = idx_a[bi]
            aucs[bi] = _compute_auroc(yt[ii], sc[ii])
        a_lo, a_hi = np.percentile(aucs, [2.5, 97.5])
        out["auroc"] = round(auc_obs, 4)
        out["auroc_se"] = round(float(aucs.std(ddof=1)), 4)
        out["auroc_ci95"] = [round(float(a_lo), 4), round(float(a_hi), 4)]
    return out


def bootstrap_accuracy(
    correct: list[int],
    *,
    n_boot: int = 20_000,
    seed: int = 42,
) -> dict[str, Any]:
    arr = np.asarray(correct, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "se": 0.0, "ci95": [0.0, 0.0], "correct": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(n),
        "correct": int(arr.sum()),
        "accuracy": round(float(arr.mean()), 4),
        "accuracy_pct": round(100.0 * float(arr.mean()), 2),
        "se": round(float(means.std(ddof=1)), 4),
        "se_pct": round(100.0 * float(means.std(ddof=1)), 2),
        "ci95_pct": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
    }


def paired_bootstrap_rate_delta(
    cand_correct: list[int],
    base_correct: list[int],
    *,
    n_boot: int = 20_000,
    seed: int = 42,
) -> dict[str, Any]:
    a = np.asarray(cand_correct, dtype=np.float64)
    b = np.asarray(base_correct, dtype=np.float64)
    assert len(a) == len(b)
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = diff[idx].mean(axis=1)
    obs = float(diff.mean())
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    p_imp = float((bmeans <= 0.0).mean())
    p_worse = float((bmeans >= 0.0).mean())
    p_two = min(1.0, 2.0 * min(p_imp, p_worse))
    return {
        "n": int(n),
        "delta_acc": round(obs, 4),
        "delta_pp": round(100.0 * obs, 2),
        "delta_se_pp": round(100.0 * float(bmeans.std(ddof=1)), 2),
        "delta_ci95_pp": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "p_one_sided_improve": round(p_imp, 5),
        "p_two_sided": round(p_two, 5),
        "wins": int((diff > 0.5).sum()),
        "ties": int((np.abs(diff) <= 0.5).sum()),
        "losses": int((diff < -0.5).sum()),
    }


def evaluate_5_endpoints(
    match_ids: list[str],
    gold: dict[str, dict[str, Any]],
    preds: dict[str, dict[str, Any]],
    *,
    n_boot: int = 20_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Computes aggregate 20,000-draw bootstrap metrics across all 5 referee endpoints."""
    pts_eb, pts_es = [], []
    adv_eb, adv_es = [], []
    pen_eb, pen_es = [], []
    y_any_adv, p_any_adv, s_any_adv = [], [], []
    y_any_pen, p_any_pen, s_any_pen = [], [], []
    y_sub, p_sub, s_sub = [], [], []
    end_method_ok = []
    win_all_ok, win_nonsub_ok, win_sub_ok = [], [], []

    for m in match_ids:
        g = gold[m]
        pr = preds[m]
        gpa, gpb = int(g["final_points_a"]), int(g["final_points_b"])
        gaa, gab = int(g["final_adv_a"]), int(g["final_adv_b"])
        gna, gnb = int(g["final_pen_a"]), int(g["final_pen_b"])

        ppa, ppb = int(pr["points_a"]), int(pr["points_b"])
        paa, pab = int(pr["adv_a"]), int(pr["adv_b"])
        pna, pnb = int(pr["pen_a"]), int(pr["pen_b"])

        pts_eb.append(err_best_pair(ppa, ppb, gpa, gpb))
        pts_es.append(err_side_pair(ppa, ppb, gpa, gpb))
        adv_eb.append(err_best_pair(paa, pab, gaa, gab))
        adv_es.append(err_side_pair(paa, pab, gaa, gab))
        pen_eb.append(err_best_pair(pna, pnb, gna, gnb))
        pen_es.append(err_side_pair(pna, pnb, gna, gnb))

        y_any_adv.append(1 if (gaa + gab) > 0 else 0)
        p_any_adv.append(1 if (paa + pab) > 0 else 0)
        s_any_adv.append(float(pr.get("adv_score", paa + pab)))

        y_any_pen.append(1 if (gna + gnb) > 0 else 0)
        p_any_pen.append(1 if (pna + pnb) > 0 else 0)
        s_any_pen.append(float(pr.get("pen_score", pna + pnb)))

        g_em = str(g.get("end_method") or "")
        p_em = str(pr.get("end_method") or "")
        is_sub_g = 1 if g_em == "submission" else 0
        is_sub_p = 1 if p_em == "submission" else 0
        y_sub.append(is_sub_g)
        p_sub.append(is_sub_p)
        s_sub.append(float(pr.get("sub_prob", float(is_sub_p))))
        end_method_ok.append(1 if p_em == g_em else 0)

        g_ws = str(g.get("winner_side") or "")
        p_ws = str(pr.get("winner_side") or "")
        if g_ws in ("A", "B"):
            ok = 1 if p_ws == g_ws else 0
            win_all_ok.append(ok)
            if is_sub_g:
                win_sub_ok.append(ok)
            else:
                win_nonsub_ok.append(ok)

    return {
        "n_matches": len(match_ids),
        "points_err_best": bootstrap_mae(pts_eb, le_tol=2.0, n_boot=n_boot, seed=seed),
        "points_err_side": bootstrap_mae(pts_es, le_tol=2.0, n_boot=n_boot, seed=seed),
        "advantages_err_best": bootstrap_mae(adv_eb, le_tol=1.0, n_boot=n_boot, seed=seed),
        "advantages_err_side": bootstrap_mae(adv_es, le_tol=1.0, n_boot=n_boot, seed=seed),
        "any_advantage": bootstrap_binary_metrics(
            y_any_adv, p_any_adv, s_any_adv, n_boot=n_boot, seed=seed
        ),
        "penalties_err_best": bootstrap_mae(pen_eb, le_tol=1.0, n_boot=n_boot, seed=seed),
        "penalties_err_side": bootstrap_mae(pen_es, le_tol=1.0, n_boot=n_boot, seed=seed),
        "any_penalty": bootstrap_binary_metrics(
            y_any_pen, p_any_pen, s_any_pen, n_boot=n_boot, seed=seed
        ),
        "submission": bootstrap_binary_metrics(y_sub, p_sub, s_sub, n_boot=n_boot, seed=seed),
        "end_method_accuracy": bootstrap_accuracy(end_method_ok, n_boot=n_boot, seed=seed),
        "winner_side_accuracy": bootstrap_accuracy(win_all_ok, n_boot=n_boot, seed=seed),
        "winner_nonsub_accuracy": bootstrap_accuracy(win_nonsub_ok, n_boot=n_boot, seed=seed),
        "winner_sub_accuracy": bootstrap_accuracy(win_sub_ok, n_boot=n_boot, seed=seed),
        "_raw": {
            "pts_eb": pts_eb,
            "pts_es": pts_es,
            "adv_eb": adv_eb,
            "adv_es": adv_es,
            "pen_eb": pen_eb,
            "pen_es": pen_es,
            "end_method_ok": end_method_ok,
            "win_all_ok": win_all_ok,
        },
    }
