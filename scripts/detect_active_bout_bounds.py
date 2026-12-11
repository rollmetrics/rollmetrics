#!/usr/bin/env python3
"""Active-Bout Boundary ([t_bout_start, t_bout_end]) Detector for Masked BJJ Matches.

Detects referee winner hand-raise ceremonies and empty-mat gaps between bouts on 100%
masked Cal v2.4 videos using fx2 pose activity + calibrated `gemini-decision-1`
($0.10 / 1M input tokens) on 768px low-res full masked frames.

Strict Invariants:
- Strictly Cal v2.4 (216 matches inside train_cal); ZERO Dec10_Data_Pin heldout access.
- 100% masked video ONLY ("masked" in URI and "raw.mp4" absent); temp MP4s in
  /tmp/rm_bout_bounds/ deleted immediately in finally:.
- Hard API spend cap (default <= $0.58, hard max <= $0.60) tracked via pricing table.
- Zero em-dashes or en-dashes.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(BACKEND_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rollmetrics.config import get_settings
from rollmetrics.video.cv_neon_hybrid import (
    DECISION1_MODEL_ID,
    aggregate_metrics,
    assert_masked_calibration_record,
    assert_masked_uri,
    assert_not_dec10_heldout,
    compute_match_score_metrics,
    download_masked_gcs_video,
    estimate_decision1_cost_usd,
    load_clean_v24_calibration_records,
    sum_event_points,
)
from rollmetrics.video.event_meta_combiner import compute_bucket_breakdown

logger = logging.getLogger("detect_active_bout_bounds")

LOCKED_HELDOUT_STREAMS: frozenset[str] = frozenset(
    {
        "9HbgUSGukyQ",
        "LJaD3OXjecM",
        "htAqXZc6p_E",
        "rUXoseEaeuk",
        "sbbnwGeUhfI",
        "yKYIlLbQMvk",
    }
)

DEFAULT_DATASET = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl"
)
DEFAULT_FX2_ROOTS: tuple[Path, ...] = (
    REPO_ROOT / "data/runtime/feature_cache/fx2-cal-a518b42-scaleaug-6fps",
    REPO_ROOT / "data/runtime/feature_cache/fx2-student-v2-6fps",
)
DEFAULT_CACHE_JSONL = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_sub030_goal/cache/active_bout_bounds.jsonl"
)
DEFAULT_EVAL_PREFIX = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_sub030_goal/active_bout_bounds_eval"
)
DEFAULT_TMP_ROOT = Path("/tmp/rm_bout_bounds")

HARD_MAX_BUDGET_USD = 0.60

PILOT_20_MATCH_IDS: tuple[str, ...] = (
    # 5 target false-positive / suspected multi-bout boundary matches
    "fac_cbjj_hud_XYDpt34co0U_14060",
    "fac_cbjj_hud_XYDpt34co0U_18800",
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_09888",
    "fac_smoothcomp_sauev_k7OEkJf1aVM_09214",
    "fac_cbjj_hud_KferX2roQCo_19220",
    # 8 late-scoring exact normal matches (MUST NOT be prematurely truncated)
    "fac_cbjj_hud_KferX2roQCo_04530",
    "fac_ibjjf_hud_1TXZKaNWtHE_12154",
    "fac_smoothcomp_sauev_EMwRvVZX3Vg_12834",
    "fac_cbjj_hud_KferX2roQCo_07690",
    "fac_smoothcomp_sauev_EMwRvVZX3Vg_12486",
    "fac_smoothcomp_sauev_EMwRvVZX3Vg_05032",
    "fac_smoothcomp_pbjjf_mZVCSUssuOI_28740",
    "fac_cbjj_hud_KferX2roQCo_02002",
    # 7 early-scoring exact normal matches (MUST NOT have early valid events cut)
    "fac_smoothcomp_pbjjf_uS0oHo6GF2M_09674",
    "fac_smoothcomp_sauev_EMwRvVZX3Vg_03206",
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_26764",
    "fac_smoothcomp_pbjjf_uS0oHo6GF2M_20742",
    "fac_smoothcomp_sauev_k7OEkJf1aVM_03068",
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_05882",
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_12812",
)


# ---------------------------------------------------------------------------
# Strict Zero-Leakage, Masked-Video, and Budget Guards
# ---------------------------------------------------------------------------


def assert_strict_cal_masked_record(record: dict[str, Any]) -> str:
    """Enforces zero Dec10 heldout access and 100% masked GCS video URI."""
    assert_not_dec10_heldout(record)
    vid = str(record.get("video_id") or "")
    if vid in LOCKED_HELDOUT_STREAMS:
        raise ValueError(f"Zero-leakage violation: locked heldout stream {vid!r}.")
    split = str(record.get("split") or "").strip().lower()
    if split == "heldout":
        raise ValueError(f"Zero-leakage violation: heldout split for {record.get('match_id')}.")
    uri = assert_masked_calibration_record(record)
    assert_masked_uri(uri)
    low = uri.lower()
    if "masked" not in low or "raw.mp4" in low:
        raise ValueError(f"Masked-only video guard rejected URI: {uri!r}")
    return uri


class SpendBudgetGuard:
    """Thread-safe hard USD budget guard for gemini-decision-1 calls."""

    def __init__(self, max_budget_usd: float) -> None:
        if max_budget_usd > HARD_MAX_BUDGET_USD + 1e-9:
            raise ValueError(
                f"Requested budget ${max_budget_usd:.4f} exceeds hard cap ${HARD_MAX_BUDGET_USD:.2f}."
            )
        self.max_budget_usd = float(max_budget_usd)
        self.spent_usd = 0.0
        self.total_input_tokens = 0
        self.call_count = 0
        self._lock = threading.Lock()

    def check_can_spend(self, reserve_usd: float = 0.0002) -> None:
        with self._lock:
            if self.spent_usd + reserve_usd > self.max_budget_usd:
                raise RuntimeError(
                    f"Hard API budget cap reached: spent=${self.spent_usd:.6f}, "
                    f"cap=${self.max_budget_usd:.4f}."
                )

    def record(self, input_tokens: int) -> float:
        cost = float(estimate_decision1_cost_usd(int(input_tokens)))
        with self._lock:
            self.total_input_tokens += int(input_tokens)
            self.spent_usd = round(self.spent_usd + cost, 6)
            self.call_count += 1
        return cost


# ---------------------------------------------------------------------------
# Stage 1: fx2 Activity Loader + Adaptive Masked Frame Sampler
# ---------------------------------------------------------------------------


def find_fx2_npz(
    match_id: str,
    cache_roots: tuple[Path, ...] | list[Path] = DEFAULT_FX2_ROOTS,
) -> Path | None:
    """Finds precomputed fx2 features.npz for a match_id without modifying cache."""
    for root in cache_roots:
        if not root.is_dir():
            continue
        direct = root / match_id / "features.npz"
        if direct.is_file():
            return direct
        for sub in sorted(root.iterdir()):
            if sub.is_dir():
                cand = sub / match_id / "features.npz"
                if cand.is_file():
                    return cand
    return None


def load_fx2_activity(npz_path: Path | None) -> dict[str, np.ndarray] | None:
    """Loads minimal read-only pose/referee activity arrays from fx2 features.npz."""
    if npz_path is None or not npz_path.is_file():
        return None
    wanted = ("t", "ath_has_pose", "ath_box", "ref_has_kp", "cut_score")
    out: dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=True) as data:
        for k in wanted:
            if k in data.files:
                out[k] = np.asarray(data[k])
    return out if "t" in out and len(out["t"]) > 0 else None


def plan_stage1_sample_times(
    duration_sec: float,
    fx2: dict[str, np.ndarray] | None = None,
    *,
    base_step_sec: float = 16.0,
    early_window_sec: float = 35.0,
    min_spacing_sec: float = 5.0,
) -> list[float]:
    """Plans Stage 1 masked frame timestamps combining a uniform grid + fx2 candidate zones."""
    dur = float(duration_sec)
    if dur <= 6.0:
        return [round(max(0.5, dur * 0.5), 2)]

    # 1. Base uniform grid across full clip
    times: list[float] = [float(x) for x in np.arange(4.0, max(4.5, dur - 2.0), base_step_sec)]
    end_probe = max(2.0, dur - 2.5)
    if not times or (end_probe - times[-1]) >= 4.0:
        times.append(end_probe)

    # 2. Denser first 35s coverage (~every 8s) to catch pre-bout previous-match tails
    for t0 in (12.0, 28.0):
        if t0 < min(early_window_sec, dur - 3.0):
            times.append(t0)

    # 3. fx2-guided midpoints (~8s spacing) where both athletes are upright near ref OR low pose
    if fx2 is not None and "t" in fx2 and len(fx2["t"]) > 0:
        t_arr = fx2["t"].astype(np.float64)
        ahp = fx2.get("ath_has_pose")
        rhp = fx2.get("ref_has_kp")
        ab = fx2.get("ath_box")
        if (
            ahp is not None
            and ab is not None
            and rhp is not None
            and len(ahp) == len(t_arr)
            and len(ab) == len(t_arr)
            and len(rhp) == len(t_arr)
        ):
            bw = np.maximum(1.0, ab[:, :, 2] - ab[:, :, 0])
            bh = np.maximum(0.0, ab[:, :, 3] - ab[:, :, 1])
            aspect = bh / bw
            both_up = (
                ahp[:, 0].astype(bool)
                & ahp[:, 1].astype(bool)
                & (aspect[:, 0] > 1.25)
                & (aspect[:, 1] > 1.25)
                & rhp.astype(bool)
            )
            low_ath = ahp.astype(int).sum(axis=1) < 2
            step_half = base_step_sec / 2.0
            for center in np.arange(44.0, max(44.5, dur - 4.0), step_half):
                mask = (t_arr >= center - 3.5) & (t_arr <= center + 3.5)
                if np.any(mask) and (
                    float(np.mean(both_up[mask])) >= 0.55 or float(np.mean(low_ath[mask])) >= 0.55
                ):
                    times.append(float(center))

    times.sort()
    dedup: list[float] = []
    for x in times:
        clamped = round(max(1.0, min(dur - 1.0, x)), 2)
        if not dedup or (clamped - dedup[-1]) >= min_spacing_sec:
            dedup.append(clamped)
    return dedup


def compute_fx2_window_features(
    fx2: dict[str, np.ndarray] | None,
    t_sec: float,
    half_win: float = 2.0,
) -> dict[str, float]:
    """Computes lightweight pose/referee summary around t_sec from fx2."""
    if fx2 is None or "t" not in fx2 or len(fx2["t"]) == 0:
        return {"both_pose_frac": -1.0, "both_upright_frac": -1.0, "ref_vis_frac": -1.0}
    t_arr = fx2["t"].astype(np.float64)
    mask = (t_arr >= t_sec - half_win) & (t_arr <= t_sec + half_win)
    if not np.any(mask):
        return {"both_pose_frac": -1.0, "both_upright_frac": -1.0, "ref_vis_frac": -1.0}
    ahp = fx2["ath_has_pose"][mask]
    rhp = fx2["ref_has_kp"][mask].astype(bool)
    ab = fx2["ath_box"][mask]
    bw = np.maximum(1.0, ab[:, :, 2] - ab[:, :, 0])
    bh = np.maximum(0.0, ab[:, :, 3] - ab[:, :, 1])
    aspect = bh / bw
    both_pose = ahp[:, 0].astype(bool) & ahp[:, 1].astype(bool)
    both_up = both_pose & (aspect[:, 0] > 1.25) & (aspect[:, 1] > 1.25)
    return {
        "both_pose_frac": round(float(np.mean(both_pose)), 3),
        "both_upright_frac": round(float(np.mean(both_up)), 3),
        "ref_vis_frac": round(float(np.mean(rhp)), 3),
    }


# ---------------------------------------------------------------------------
# Stage 1b: gemini-decision-1 Calibrated Boundary Queries
# ---------------------------------------------------------------------------


def build_boundary_questions() -> dict[str, Any]:
    """Builds 3 crisp binary questions sharing a single low-res masked frame prefill."""
    return {
        "is_winner_hand_raise": {
            "type": "choice",
            "instructions": "Is the match over on the foreground mat with referee raising winner's arm or athletes bowing/walking off?",
            "criteria": {
                "yes": "Referee holding one standing athlete's arm up in center mat to declare winner, or post-match bow/walk-off.",
                "no": "Active grappling, standing tie-up/fighting, mid-match reset, pre-match wait, or empty mat.",
            },
        },
        "is_empty_mat_between_bouts": {
            "type": "choice",
            "instructions": "Is the foreground mat empty between matches (no two athletes paired up to fight)?",
            "criteria": {
                "yes": "Foreground mat empty or only referee/staff/one waiting athlete between bouts.",
                "no": "Two competing athletes on the foreground mat fighting, grappling, or standing with referee.",
            },
        },
        "is_active_grappling": {
            "type": "choice",
            "instructions": "Are two athletes actively grappling or standing fighting on the foreground mat?",
            "criteria": {
                "yes": "Active ground grappling or standing combat stance/gripping on foreground mat.",
                "no": "Stopped, winner ceremony, walk-off, pre-match wait, or empty mat.",
            },
        },
    }


BOUNDARY_CONTEXT_TEXT = (
    "Masked BJJ competition frame (scoreboards blacked out). Judge ONLY the primary foreground mat."
)


def _extract_yes_prob(ans_obj: Any) -> float:
    raw = dict(getattr(ans_obj, "probabilities", {}) or {})
    p_yes = float(raw.get("yes", 0.0))
    p_no = float(raw.get("no", 0.0))
    tot = p_yes + p_no
    if tot > 0.0:
        return round(p_yes / tot, 5)
    ch = str(getattr(ans_obj, "choice", "") or "").strip().lower()
    if ch == "yes":
        return 0.99
    if ch == "no":
        return 0.01
    return 0.5


def _is_transient_err(exc: Exception) -> bool:
    s = f"{type(exc).__name__}: {exc}".lower()
    return any(tok in s for tok in ("429", "500", "502", "503", "504", "timeout", "temporar", "rate", "quota", "connection"))


def call_decision1_boundary_frame(
    client: Any,
    jpeg_bytes: bytes,
    *,
    budget_guard: SpendBudgetGuard | None = None,
    resolution: str = "low",
) -> dict[str, Any]:
    """Calls gemini-decision-1 (v1beta) on one 768px full masked frame."""
    if budget_guard is not None:
        budget_guard.check_can_spend(reserve_usd=0.0002)

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    img_block: dict[str, Any] = {
        "type": "image",
        "data": b64,
        "mime_type": "image/jpeg",
    }
    if resolution:
        img_block["resolution"] = resolution

    questions = build_boundary_questions()
    t0 = time.perf_counter()
    res = None
    last_err = ""
    for attempt in range(4):
        try:
            res = client.decisions.create(
                model=DECISION1_MODEL_ID,
                input=[
                    {"type": "text", "text": BOUNDARY_CONTEXT_TEXT},
                    img_block,
                ],
                questions=questions,
            )
            break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            low = last_err.lower()
            if "prohibited_content" in low or "input blocked" in low:
                return {
                    "blocked": True,
                    "error": last_err[:200],
                    "p_winner": 0.0,
                    "p_empty": 0.0,
                    "p_active": 0.5,
                    "input_tokens": 0,
                    "cost_usd": 0.0,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
            if "resolution" in low and "resolution" in img_block:
                img_block.pop("resolution", None)
                continue
            if attempt + 1 >= 4 or not _is_transient_err(exc):
                raise
            time.sleep(1.2 * (attempt + 1))

    if res is None:
        raise RuntimeError(f"gemini-decision-1 boundary call failed: {last_err}")

    usage = getattr(res, "usage", None)
    in_tok = int(getattr(usage, "total_input_tokens", 0) or 0)
    cost_usd = (
        budget_guard.record(in_tok)
        if budget_guard is not None
        else float(estimate_decision1_cost_usd(in_tok))
    )
    answers = getattr(res, "answers", {}) or {}
    return {
        "blocked": False,
        "error": None,
        "p_winner": _extract_yes_prob(answers.get("is_winner_hand_raise")),
        "p_empty": _extract_yes_prob(answers.get("is_empty_mat_between_bouts")),
        "p_active": _extract_yes_prob(answers.get("is_active_grappling")),
        "input_tokens": in_tok,
        "cost_usd": cost_usd,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _resize_to_width(frame: np.ndarray, target_width: int = 768) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= target_width or w <= 0:
        return frame
    scale = float(target_width) / float(w)
    new_h = max(2, round(h * scale))
    return cv2.resize(frame, (int(target_width), new_h), interpolation=cv2.INTER_AREA)


def _grab_jpeg_at(
    cap: cv2.VideoCapture,
    t_sec: float,
    fps: float,
    frame_count: int,
    target_width: int = 768,
    jpeg_quality: int = 85,
) -> bytes | None:
    if fps > 0.0 and frame_count > 0:
        f_idx = max(0, min(frame_count - 1, round(t_sec * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    else:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_sec * 1000.0))
    ok, frame = cap.read()
    if (not ok or frame is None) and fps > 0.0 and frame_count > 5:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_count - 5))
        ok, frame = cap.read()
    if not ok or frame is None:
        return None
    resized = _resize_to_width(frame, target_width=target_width)
    enc_ok, buf = cv2.imencode(
        ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    )
    return buf.tobytes() if enc_ok else None


def scan_match_frames(
    record: dict[str, Any],
    client: Any,
    *,
    budget_guard: SpendBudgetGuard,
    fx2_roots: tuple[Path, ...] = DEFAULT_FX2_ROOTS,
    tmp_root: Path = DEFAULT_TMP_ROOT,
    resolution: str = "low",
    max_refine_frames: int = 8,
    frame_workers: int = 6,
) -> dict[str, Any]:
    """Downloads masked MP4 to /tmp/rm_bout_bounds/, scans Stage 1a + 1b frames, deletes MP4 in finally:."""
    safe_uri = assert_strict_cal_masked_record(record)
    mid = str(record["match_id"])
    dur = float(record.get("duration_sec") or 0.0)
    fx_path = find_fx2_npz(mid, fx2_roots)
    fx2 = load_fx2_activity(fx_path)
    base_times = plan_stage1_sample_times(dur, fx2)

    match_dir = tmp_root / mid
    match_dir.mkdir(parents=True, exist_ok=True)
    video_path = match_dir / "masked_src.mp4"

    t_wall0 = time.perf_counter()
    frames_out: list[dict[str, Any]] = []
    try:
        download_masked_gcs_video(safe_uri, video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open masked video for {mid}: {video_path}")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if dur <= 0.0 and fps > 0.0 and frame_count > 0:
                dur = round(frame_count / fps, 2)

            # Extract Stage 1a JPEGs sequentially (fast OpenCV seek)
            stage1a_jpegs: list[tuple[float, bytes]] = []
            for t_sec in base_times:
                jb = _grab_jpeg_at(cap, t_sec, fps, frame_count)
                if jb is not None:
                    stage1a_jpegs.append((t_sec, jb))

            # Query gemini-decision-1 concurrently across Stage 1a frames
            def _run_one(item: tuple[float, bytes, str]) -> dict[str, Any]:
                ts, jb, stage_tag = item
                res = call_decision1_boundary_frame(
                    client, jb, budget_guard=budget_guard, resolution=resolution
                )
                return {
                    "t_sec": round(float(ts), 2),
                    "stage": stage_tag,
                    "p_winner": float(res["p_winner"]),
                    "p_empty": float(res["p_empty"]),
                    "p_active": float(res["p_active"]),
                    "blocked": bool(res["blocked"]),
                    "input_tokens": int(res["input_tokens"]),
                    "cost_usd": float(res["cost_usd"]),
                    "fx2": compute_fx2_window_features(fx2, ts),
                }

            with ThreadPoolExecutor(max_workers=max(1, frame_workers)) as pool:
                futs = [
                    pool.submit(_run_one, (ts, jb, "stage1a")) for ts, jb in stage1a_jpegs
                ]
                for f in as_completed(futs):
                    frames_out.append(f.result())

            frames_out.sort(key=lambda x: x["t_sec"])

            # Stage 1b: Targeted +-4s refinement ONLY around winner-ceremony cues or active<->empty transition edges
            existing_ts = [f["t_sec"] for f in frames_out]
            refine_candidates: list[float] = []
            for idx_f, f in enumerate(frames_out):
                ts = float(f["t_sec"])
                if ts > dur - 8.0:
                    continue
                is_win_cue = f["p_winner"] >= 0.35
                prev_act = idx_f > 0 and _is_active_frame(frames_out[idx_f - 1])
                next_act = idx_f + 1 < len(frames_out) and _is_active_frame(frames_out[idx_f + 1])
                is_empty_edge = f["p_empty"] >= 0.60 and (prev_act or next_act)
                if is_win_cue or is_empty_edge:
                    for dt in (-4.0, 4.0):
                        cand = round(max(1.0, min(dur - 1.5, ts + dt)), 2)
                        if all(abs(cand - e) >= 2.5 for e in existing_ts) and all(
                            abs(cand - c) >= 2.5 for c in refine_candidates
                        ):
                            refine_candidates.append(cand)
            refine_candidates = refine_candidates[: max(0, int(max_refine_frames))]

            if refine_candidates:
                stage1b_jpegs: list[tuple[float, bytes]] = []
                for t_sec in refine_candidates:
                    jb = _grab_jpeg_at(cap, t_sec, fps, frame_count)
                    if jb is not None:
                        stage1b_jpegs.append((t_sec, jb))
                with ThreadPoolExecutor(max_workers=max(1, frame_workers)) as pool:
                    futs = [
                        pool.submit(_run_one, (ts, jb, "stage1b_refine"))
                        for ts, jb in stage1b_jpegs
                    ]
                    for f in as_completed(futs):
                        frames_out.append(f.result())
        finally:
            cap.release()
    finally:
        shutil.rmtree(match_dir, ignore_errors=True)

    frames_out.sort(key=lambda x: x["t_sec"])
    bounds = extract_primary_bout_window(frames_out, dur)
    total_tok = sum(int(f["input_tokens"]) for f in frames_out)
    total_cost = round(sum(float(f["cost_usd"]) for f in frames_out), 6)

    return {
        "match_id": mid,
        "video_id": str(record.get("video_id") or ""),
        "hud_template": str(record.get("hud_template") or ""),
        "duration_sec": round(dur, 2),
        "gcs_masked_uri": safe_uri,
        "n_frames": len(frames_out),
        "total_input_tokens": total_tok,
        "cost_usd": total_cost,
        "wall_sec": round(time.perf_counter() - t_wall0, 2),
        **bounds,
        "frames": frames_out,
    }


# ---------------------------------------------------------------------------
# Stage 2: Deterministic Primary-Bout Interval Extractor
# ---------------------------------------------------------------------------


def _is_active_frame(f: dict[str, Any]) -> bool:
    return (
        float(f.get("p_active", 0.0)) >= 0.55
        and float(f.get("p_winner", 0.0)) < 0.50
        and float(f.get("p_empty", 0.0)) < 0.50
    )


def _is_strong_empty_frame(f: dict[str, Any]) -> bool:
    return (
        float(f.get("p_empty", 0.0)) >= 0.65
        and float(f.get("p_active", 1.0)) <= 0.25
    )


def _is_non_active_support(f: dict[str, Any]) -> bool:
    return (
        float(f.get("p_winner", 0.0)) >= 0.50
        or float(f.get("p_empty", 0.0)) >= 0.50
        or float(f.get("p_active", 1.0)) <= 0.30
    )


def _fx2_mean(frames_slice: list[dict[str, Any]], key: str) -> float | None:
    vals = []
    for f in frames_slice:
        fx = f.get("fx2")
        if isinstance(fx, dict) and key in fx and float(fx[key]) >= 0.0:
            vals.append(float(fx[key]))
    return float(np.mean(vals)) if vals else None


def extract_primary_bout_window(
    frames: list[dict[str, Any]],
    duration_sec: float,
    *,
    winner_high_thresh: float = 0.70,
    winner_solo_thresh: float = 0.90,
    empty_gap_min_sec: float = 18.0,
    pre_bout_max_sec: float = 35.0,
    min_prior_active_sec: float = 10.0,
    min_prior_active_for_empty_sec: float = 25.0,
    winner_margin_sec: float = 2.0,
) -> dict[str, Any]:
    """Deterministically extracts [t_bout_start, t_bout_end] from calibrated frame probabilities.

    Rule B (Pre-Bout Lead-in / Tail Cutoff t_bout_start):
      - B1: Winner hand-raise within [0, pre_bout_max_sec] followed by substantial active
        grappling (>= 35s span) advances `t_bout_start` past the ceremony and any trailing empty mat.
      - B2: Continuous initial empty-mat lead-in starting near t=0 (before any sustained active
        grappling begins) spanning >= 12s advances `t_bout_start` past the empty mat.
      - B3: Mid-early >= 12s empty-mat gap starting within [0, pre_bout_max_sec] when corroborated
        by a hand-raise cue or absent referee (`ref_vis_frac <= 0.35`) advances `t_bout_start`.

    Rule A (Post-Bout Cutoff t_bout_end):
      - A1: After >= `min_prior_active_sec` of active grappling since `t_bout_start`, find the first
        corroborated `winner_hand_raise` (t >= max(t_bout_start + 15s, 20s)) with `p_winner >= 0.70`
        (or `p_winner >= 0.50` followed by `p_empty >= 0.75` within 20s).
      - A2: After >= `min_prior_active_for_empty_sec` of active grappling, a continuous >= 18s
        empty-mat gap (`p_empty >= 0.70, p_active <= 0.20`) ONLY cuts when genuinely between bouts
        (preceded/accompanied by a winner-ceremony cue `p_winner >= 0.45` OR referee absent
        `ref_vis_frac <= 0.35` / `both_pose_frac <= 0.35`), preventing false cuts when athletes roll
        below the bottom edge of a fixed camera while the referee stays on-mat watching.

    Safety Guard:
      Never truncates an active bout with continuous grappling and no clear ceremony or
      verified between-bout empty-mat gap.
    """
    dur = max(0.0, float(duration_sec))
    ordered = sorted(
        [dict(f) for f in frames if not bool(f.get("blocked", False))],
        key=lambda x: float(x["t_sec"]),
    )
    if not ordered or dur <= 0.0:
        return {
            "t_bout_start": 0.0,
            "t_bout_end": round(dur, 2),
            "trimmed_start": False,
            "trimmed_end": False,
            "start_reason": "full_clip",
            "end_reason": "full_clip",
            "confidence": 1.0,
            "evidence_frames": [],
        }

    evidence: list[dict[str, Any]] = []
    t_bout_start = 0.0
    start_reason = "full_clip"
    start_conf = 1.0

    # --- Rule B: Pre-Bout Lead-in / Previous-Match Tail Cutoff ---
    early_boundary_idx: int | None = None
    early_boundary_kind = ""
    early_boundary_conf = 0.0

    # B1: Early winner hand-raise in [0, pre_bout_max_sec] (previous bout ending at clip start)
    for i, f in enumerate(ordered):
        t = float(f["t_sec"])
        if t > pre_bout_max_sec:
            break
        pw = float(f["p_winner"])
        pa = float(f["p_active"])
        if pw >= winner_high_thresh and pa <= 0.35:
            later_active = [
                g for g in ordered[i + 1 :] if float(g["t_sec"]) > t + 4.0 and _is_active_frame(g)
            ]
            later_span = (
                (float(later_active[-1]["t_sec"]) - float(later_active[0]["t_sec"]))
                if len(later_active) >= 2
                else 0.0
            )
            if len(later_active) >= 3 and later_span >= 35.0 and (dur - t) >= max(55.0, 2.0 * t):
                has_support = (pw >= winner_solo_thresh and pa <= 0.15) or any(
                    _is_non_active_support(g)
                    for g in ordered
                    if g is not f and abs(float(g["t_sec"]) - t) <= 18.0
                )
                if has_support:
                    early_boundary_idx = i
                    early_boundary_kind = "pre_bout_winner_hand_raise"
                    early_boundary_conf = pw

    # B2: Continuous initial empty-mat lead-in from start of clip (no sustained active grappling prior)
    if early_boundary_idx is None:
        # Find first index that is strongly empty near start (t <= 8s, allowing a noisy t=1s frame)
        init_start: int | None = None
        for idx0, f0 in enumerate(ordered):
            if float(f0["t_sec"]) > 8.0:
                break
            if _is_strong_empty_frame(f0):
                init_start = idx0
                break
            if _is_active_frame(f0) and float(f0["t_sec"]) >= 3.5:
                break
        if init_start is not None:
            j = init_start
            # Allow traversing consecutive empty/non-active wait frames while no sustained grappling starts
            while j + 1 < len(ordered):
                nxt = ordered[j + 1]
                if _is_strong_empty_frame(nxt):
                    j += 1
                    continue
                # Tolerate a single isolated noisy frame inside a long empty lead-in if next frame is strong empty
                if (
                    j + 2 < len(ordered)
                    and float(nxt.get("p_empty", 0.0)) >= 0.50
                    and _is_strong_empty_frame(ordered[j + 2])
                ):
                    j += 1
                    continue
                break
            gap_start = float(ordered[init_start]["t_sec"])
            gap_end = float(ordered[j]["t_sec"])
            if (gap_end - gap_start) >= 12.0:
                later_active = [g for g in ordered[j + 1 :] if _is_active_frame(g)]
                if len(later_active) >= 2:
                    early_boundary_idx = j
                    early_boundary_kind = "pre_bout_empty_mat_gap"
                    early_boundary_conf = float(
                        np.mean([float(ordered[k]["p_empty"]) for k in range(init_start, j + 1)])
                    )

    # B3: Early post-previous-bout empty-mat gap starting within [8s, pre_bout_max_sec]
    if early_boundary_idx is None:
        i = 0
        while i < len(ordered):
            if float(ordered[i]["t_sec"]) > pre_bout_max_sec:
                break
            if _is_strong_empty_frame(ordered[i]):
                j = i
                while j + 1 < len(ordered) and _is_strong_empty_frame(ordered[j + 1]):
                    j += 1
                gap_start = float(ordered[i]["t_sec"])
                gap_end = float(ordered[j]["t_sec"])
                gap_slice = ordered[i : j + 1]
                ref_mean = _fx2_mean(gap_slice, "ref_vis_frac")
                has_win_near = any(
                    float(g.get("p_winner", 0.0)) >= 0.45
                    for g in ordered
                    if gap_start - 12.0 <= float(g["t_sec"]) <= gap_end + 12.0
                )
                ref_absent = (ref_mean is not None and ref_mean <= 0.35) or (
                    ref_mean is None
                    and float(np.mean([float(g["p_empty"]) for g in gap_slice])) >= 0.85
                )
                if (
                    (gap_end - gap_start) >= 12.0
                    and gap_end <= pre_bout_max_sec + 20.0
                    and (has_win_near or ref_absent)
                ):
                    later_active = [g for g in ordered[j + 1 :] if _is_active_frame(g)]
                    later_span = (
                        (float(later_active[-1]["t_sec"]) - float(later_active[0]["t_sec"]))
                        if len(later_active) >= 2
                        else 0.0
                    )
                    if len(later_active) >= 3 and later_span >= 35.0:
                        early_boundary_idx = j
                        early_boundary_kind = "pre_bout_empty_mat_gap"
                        early_boundary_conf = float(
                            np.mean([float(g["p_empty"]) for g in gap_slice])
                        )
                        break
                i = j + 1
            else:
                i += 1

    if early_boundary_idx is not None:
        k = early_boundary_idx
        while (
            k + 1 < len(ordered)
            and float(ordered[k + 1]["t_sec"]) <= float(ordered[k]["t_sec"]) + 20.0
            and not _is_active_frame(ordered[k + 1])
            and (
                float(ordered[k + 1]["p_winner"]) >= 0.45
                or float(ordered[k + 1]["p_empty"]) >= 0.50
            )
        ):
            k += 1
        last_non_active_t = float(ordered[k]["t_sec"])
        next_active = next(
            (float(g["t_sec"]) for g in ordered[k + 1 :] if _is_active_frame(g)),
            last_non_active_t + 2.0,
        )
        t_bout_start = round(min(next_active, last_non_active_t + 2.0), 2)
        start_reason = early_boundary_kind
        start_conf = round(early_boundary_conf, 4)
        evidence.append(
            {
                "role": "bout_start_boundary",
                "reason": early_boundary_kind,
                "t_sec": float(ordered[early_boundary_idx]["t_sec"]),
                "p_winner": float(ordered[early_boundary_idx]["p_winner"]),
                "p_empty": float(ordered[early_boundary_idx]["p_empty"]),
                "p_active": float(ordered[early_boundary_idx]["p_active"]),
            }
        )

    # --- Rule A: Post-Bout Winner Hand-Raise / Verified Empty-Mat Cutoff (t_bout_end) ---
    t_bout_end = round(dur, 2)
    end_reason = "full_clip"
    end_conf = 1.0

    post_start_frames = [f for f in ordered if float(f["t_sec"]) >= t_bout_start]

    def _prior_active_stats(t_cut: float) -> tuple[int, float]:
        act = [f for f in post_start_frames if float(f["t_sec"]) < t_cut and _is_active_frame(f)]
        if not act:
            return 0, 0.0
        span = float(act[-1]["t_sec"]) - float(act[0]["t_sec"])
        eff_span = span if len(act) >= 2 else (6.0 if float(act[0]["t_sec"]) < t_cut - 6.0 else 0.0)
        return len(act), eff_span

    cand_winner_t: float | None = None
    cand_winner_frame: dict[str, Any] | None = None
    cand_winner_conf = 0.0

    for idx, f in enumerate(post_start_frames):
        t = float(f["t_sec"])
        if t < max(t_bout_start + 15.0, 20.0):
            continue
        pw = float(f["p_winner"])
        pa = float(f["p_active"])
        if pw < 0.50 or pa > 0.35:
            continue

        n_act, act_span = _prior_active_stats(t)
        if n_act < 2 and act_span < min_prior_active_sec:
            continue
        if act_span < min_prior_active_sec and not (n_act >= 2 and (t - t_bout_start) >= 20.0):
            continue

        after_near = [
            g for g in post_start_frames[idx + 1 :] if 2.0 <= float(g["t_sec"]) - t <= 25.0
        ]
        immediate_active = [
            g
            for g in post_start_frames[idx + 1 :]
            if 2.0 <= float(g["t_sec"]) - t <= 12.0
            and float(g["p_active"]) >= 0.70
            and float(g["p_winner"]) < 0.30
        ]
        # Mid-match reset guard: a real match cannot end, run a winner ceremony, clear the mat,
        # and start a brand-new active match in <= 35s unless there are >= 2 strong winner frames.
        next_active_t = next(
            (
                float(g["t_sec"])
                for g in post_start_frames[idx + 1 :]
                if float(g["t_sec"]) >= t + 2.0 and _is_active_frame(g)
            ),
            None,
        )
        n_strong_win_cluster = sum(
            1
            for g in post_start_frames
            if abs(float(g["t_sec"]) - t) <= 12.0
            and float(g["p_winner"]) >= 0.65
            and float(g["p_active"]) <= 0.30
        )
        mid_match_reset_resume = (
            next_active_t is not None
            and (next_active_t - t) <= 45.0
            and n_strong_win_cluster < 2
        )
        if immediate_active or mid_match_reset_resume:
            continue

        has_ceremony_or_empty_after = any(
            float(g["p_winner"]) >= 0.55 or float(g["p_empty"]) >= 0.55 for g in after_near
        )
        has_strong_empty_after = any(
            float(g["p_empty"]) >= 0.75 and float(g["p_active"]) <= 0.15 for g in after_near
        )
        near_clip_end = (dur - t <= 22.0) and not any(_is_active_frame(g) for g in after_near)
        very_high_uncontradicted = (
            pw >= winner_solo_thresh
            and pa <= 0.15
            and (
                near_clip_end
                or any(
                    _is_non_active_support(g)
                    for g in post_start_frames[idx + 1 :]
                    if 2.0 <= float(g["t_sec"]) - t <= 18.0
                )
            )
        )

        confirmed_high = pw >= winner_high_thresh and (
            has_ceremony_or_empty_after or near_clip_end or very_high_uncontradicted
        )
        confirmed_mid_plus_empty = (
            pw >= 0.50 and pa <= 0.20 and has_strong_empty_after
        )

        if confirmed_high or confirmed_mid_plus_empty:
            cand_winner_t = t
            cand_winner_frame = f
            cand_winner_conf = pw
            break

    # Rule A2: Sustained >= 18s continuous empty-mat gap ONLY when verified truly between bouts
    # (never cuts off-camera-edge grappling where referee stays on-mat watching athletes!)
    cand_empty_t: float | None = None
    cand_empty_frame: dict[str, Any] | None = None
    cand_empty_conf = 0.0

    i = 0
    while i < len(post_start_frames):
        if _is_strong_empty_frame(post_start_frames[i]):
            j = i
            while j + 1 < len(post_start_frames) and _is_strong_empty_frame(post_start_frames[j + 1]):
                j += 1
            t_start_gap = float(post_start_frames[i]["t_sec"])
            t_end_gap = float(post_start_frames[j]["t_sec"])
            gap_dur = t_end_gap - t_start_gap
            n_act, act_span = _prior_active_stats(t_start_gap)
            if (
                j > i
                and gap_dur >= empty_gap_min_sec
                and n_act >= 2
                and act_span >= min_prior_active_for_empty_sec
            ):
                gap_slice = post_start_frames[i : j + 1]
                mean_pe = float(np.mean([float(g["p_empty"]) for g in gap_slice]))
                ref_mean = _fx2_mean(gap_slice, "ref_vis_frac")
                pose2_mean = _fx2_mean(gap_slice, "both_pose_frac")
                win_cue_near = any(
                    float(g.get("p_winner", 0.0)) >= 0.45
                    for g in post_start_frames
                    if t_start_gap - 15.0 <= float(g["t_sec"]) <= t_start_gap + 15.0
                )
                ref_or_athletes_gone = (
                    (ref_mean is not None and ref_mean <= 0.35)
                    or (pose2_mean is not None and pose2_mean <= 0.35 and mean_pe >= 0.85)
                    or (ref_mean is None and pose2_mean is None and mean_pe >= 0.85)
                )
                if win_cue_near or ref_or_athletes_gone:
                    cand_empty_t = t_start_gap
                    cand_empty_frame = post_start_frames[i]
                    cand_empty_conf = mean_pe
                    break
            i = j + 1
        else:
            i += 1

    # Choose the earlier confirmed post-bout boundary
    chosen_end_t: float | None = None
    if cand_winner_t is not None and (cand_empty_t is None or cand_winner_t <= cand_empty_t + 5.0):
        chosen_end_t = max(t_bout_start, cand_winner_t - winner_margin_sec)
        end_reason = "post_bout_winner_hand_raise"
        end_conf = round(cand_winner_conf, 4)
        if cand_winner_frame is not None:
            evidence.append(
                {
                    "role": "bout_end_boundary",
                    "reason": end_reason,
                    "t_sec": float(cand_winner_frame["t_sec"]),
                    "p_winner": float(cand_winner_frame["p_winner"]),
                    "p_empty": float(cand_winner_frame["p_empty"]),
                    "p_active": float(cand_winner_frame["p_active"]),
                }
            )
    elif cand_empty_t is not None:
        chosen_end_t = max(t_bout_start, cand_empty_t - 1.0)
        end_reason = "post_bout_empty_mat_gap"
        end_conf = round(cand_empty_conf, 4)
        if cand_empty_frame is not None:
            evidence.append(
                {
                    "role": "bout_end_boundary",
                    "reason": end_reason,
                    "t_sec": float(cand_empty_frame["t_sec"]),
                    "p_winner": float(cand_empty_frame["p_winner"]),
                    "p_empty": float(cand_empty_frame["p_empty"]),
                    "p_active": float(cand_empty_frame["p_active"]),
                }
            )

    if chosen_end_t is not None and chosen_end_t < dur - 0.5:
        t_bout_end = round(chosen_end_t, 2)

    trimmed_start = t_bout_start > 0.5
    trimmed_end = t_bout_end < dur - 0.5
    overall_conf = round(min(start_conf, end_conf), 4) if (trimmed_start or trimmed_end) else 1.0

    return {
        "t_bout_start": round(float(t_bout_start), 2),
        "t_bout_end": round(float(t_bout_end), 2),
        "trimmed_start": bool(trimmed_start),
        "trimmed_end": bool(trimmed_end),
        "start_reason": start_reason,
        "end_reason": end_reason,
        "confidence": overall_conf,
        "evidence_frames": evidence,
    }


def filter_events_by_bout_bounds(
    events: list[dict[str, Any]],
    t_bout_start: float,
    t_bout_end: float,
    *,
    start_slack_sec: float = 0.0,
    end_slack_sec: float = 0.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filters event list strictly to [t_bout_start - start_slack_sec, t_bout_end + end_slack_sec]."""
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    lo = float(t_bout_start) - float(start_slack_sec)
    hi = float(t_bout_end) + float(end_slack_sec)
    for ev in events:
        ts = float(ev.get("timestamp_sec", 0.0))
        if lo <= ts <= hi:
            kept.append(dict(ev))
        else:
            dropped.append(dict(ev))
    return kept, dropped


# ---------------------------------------------------------------------------
# Cache I/O & Resumable Runner
# ---------------------------------------------------------------------------


def load_bounds_cache(cache_jsonl: Path) -> dict[str, dict[str, Any]]:
    """Loads cached per-match boundary scan rows keyed by match_id."""
    out: dict[str, dict[str, Any]] = {}
    if not cache_jsonl.is_file():
        return out
    for line in cache_jsonl.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except json.JSONDecodeError:
            continue
        mid = str(row.get("match_id") or "")
        if mid:
            out[mid] = row
    return out


def append_bounds_cache_row(cache_jsonl: Path, row: dict[str, Any], lock: threading.Lock) -> None:
    cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, sort_keys=False) + "\n"
    with lock, cache_jsonl.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def recompute_bounds_on_cache(cache_jsonl: Path) -> dict[str, dict[str, Any]]:
    """Re-runs deterministic Stage 2 extraction over cached frames ($0.00 API) and rewrites cache."""
    cached = load_bounds_cache(cache_jsonl)
    updated: dict[str, dict[str, Any]] = {}
    for mid, row in cached.items():
        dur = float(row.get("duration_sec") or 0.0)
        frames = list(row.get("frames") or [])
        bounds = extract_primary_bout_window(frames, dur)
        new_row = {**row, **bounds}
        updated[mid] = new_row
    if updated:
        tmp_path = cache_jsonl.with_suffix(".jsonl.tmp")
        cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with tmp_path.open("w", encoding="utf-8") as fh:
            for mid in sorted(updated):
                fh.write(json.dumps(updated[mid], sort_keys=False) + "\n")
        tmp_path.replace(cache_jsonl)
    return updated


def _build_genai_client() -> Any:
    from google import genai

    cfg = get_settings()
    api_key = (cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("ROLLMETRICS_GEMINI_API_KEY / GEMINI_API_KEY is missing.")
    return genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})


# ---------------------------------------------------------------------------
# Stage 3: Wave 2b M1-Direct LOVO & LOFO Evaluation ($0.00 API)
# ---------------------------------------------------------------------------


def evaluate_bounds_on_m1_direct(
    records: list[dict[str, Any]],
    bounds_by_id: dict[str, dict[str, Any]],
    out_prefix: Path,
    *,
    recompute_from_frames: bool = True,
) -> dict[str, Any]:
    """Evaluates dropping events outside [t_bout_start, t_bout_end] on Wave 2b M1-Direct."""
    import eval_wave2_meta_combiner as w2

    for r in records:
        assert_strict_cal_masked_record(r)

    gt_by_id = {
        str(r["match_id"]): (
            int(r["in_clip_verified_points_a"]),
            int(r["in_clip_verified_points_b"]),
        )
        for r in records
    }

    ctx_v5 = w2._build_backbone_context(
        records,
        w2.DEFAULT_V5_SHARDS,
        w2.DEFAULT_FX_V5,
        w2.DEFAULT_NEON_DIR,
        w2.DEFAULT_D1_V1_DIR,
        w2.DEFAULT_T3_ORIG_DIR,
        w2.DEFAULT_CHUNKED_DIR,
        w2.DEFAULT_HF5_DIR,
        w2.DEFAULT_STATES,
    )
    v71_cached = w2._load_json_dir(w2.DEFAULT_V71_DIR, "match_id")
    base_rows, base_evs = w2._build_v71_base_stack(records, ctx_v5, v71_cached)

    v7_oof = w2._load_oof_map(w2.DEFAULT_V7_OOF)
    v8_oof = w2._load_oof_map(w2.DEFAULT_V8_OOF)
    carbon_all = w2._load_json_dir(w2.DEFAULT_T3_ORIG_DIR, "match_id")
    carbon_all.update(w2._load_json_dir(w2.DEFAULT_T3_EXP_DIR, "match_id"))
    cvar2_all = w2._load_json_dir(w2.DEFAULT_CHUNKED_DIR, "match_id")
    hf5_all = w2._load_json_dir(w2.DEFAULT_HF5_DIR, "match_id")
    fmrz3_all = w2._load_json_dir(w2.DEFAULT_FMRZ3_DIR, "match_id")
    dual_all = w2._load_json_dir(w2.DEFAULT_DUAL_DIR, "match_id")
    zoom8_all = w2._load_json_dir(w2.DEFAULT_ZOOM8_DIR, "match_id")
    wmrz2_all = w2._load_json_dir(w2.DEFAULT_WMRZ2_DIR, "match_id")
    d1_v2_all = w2._load_json_dir(w2.DEFAULT_D1_V2_DIR, "dispute_key")
    d1_v1_all = w2._load_json_dir(w2.DEFAULT_D1_V1_DIR, "dispute_key")

    d1_v2_by_mid: dict[str, list[dict[str, Any]]] = {}
    for v in d1_v2_all.values():
        d1_v2_by_mid.setdefault(str(v["match_id"]), []).append(v)
    d1_v1_by_mid: dict[str, list[dict[str, Any]]] = {}
    for v in d1_v1_all.values():
        d1_v1_by_mid.setdefault(str(v["match_id"]), []).append(v)

    ref_ts_by_mid = w2._load_ref_vis_series(w2.DEFAULT_FX_V5)

    # Optionally recompute deterministic bounds from cached frames
    eff_bounds: dict[str, dict[str, Any]] = {}
    for r in records:
        mid = str(r["match_id"])
        dur = float(r.get("duration_sec") or 0.0)
        row = bounds_by_id.get(mid)
        if row is not None and recompute_from_frames and row.get("frames"):
            eff_bounds[mid] = {**row, **extract_primary_bout_window(row["frames"], dur)}
        elif row is not None:
            eff_bounds[mid] = dict(row)

    total_api_tokens = sum(int(eff_bounds[m].get("total_input_tokens", 0)) for m in eff_bounds)
    total_api_usd = round(float(estimate_decision1_cost_usd(total_api_tokens)), 6)
    total_frames = sum(int(eff_bounds[m].get("n_frames", 0)) for m in eff_bounds)
    total_clip_sec = round(sum(float(eff_bounds[m].get("duration_sec", 0.0)) for m in eff_bounds), 1)
    total_trimmed_start_sec = round(
        sum(float(eff_bounds[m].get("t_bout_start", 0.0)) for m in eff_bounds), 1
    )
    total_trimmed_end_sec = round(
        sum(
            max(0.0, float(eff_bounds[m].get("duration_sec", 0.0)) - float(eff_bounds[m].get("t_bout_end", 0.0)))
            for m in eff_bounds
        ),
        1,
    )
    total_trimmed_sec = round(total_trimmed_start_sec + total_trimmed_end_sec, 1)
    top_trimmed_clips = sorted(
        [
            {
                "match_id": m,
                "duration_sec": round(float(eff_bounds[m]["duration_sec"]), 1),
                "t_bout_start": round(float(eff_bounds[m]["t_bout_start"]), 1),
                "t_bout_end": round(float(eff_bounds[m]["t_bout_end"]), 1),
                "trimmed_sec": round(
                    float(eff_bounds[m]["t_bout_start"])
                    + max(0.0, float(eff_bounds[m]["duration_sec"]) - float(eff_bounds[m]["t_bout_end"])),
                    1,
                ),
                "start_reason": str(eff_bounds[m].get("start_reason", "full_clip")),
                "end_reason": str(eff_bounds[m].get("end_reason", "full_clip")),
            }
            for m in eff_bounds
            if eff_bounds[m].get("trimmed_start") or eff_bounds[m].get("trimmed_end")
        ],
        key=lambda x: (-x["trimmed_sec"], x["match_id"]),
    )

    protocol_results: dict[str, Any] = {}
    trimmed_events_detail: list[dict[str, Any]] = []

    for proto, use_lofo in (("lovo", False), ("lofo", True)):
        bundles, _, _ = w2._build_bundles(
            records,
            ctx_v5,
            base_rows,
            base_evs,
            v7_oof,
            v8_oof,
            carbon_all,
            cvar2_all,
            hf5_all,
            v71_cached,
            fmrz3_all,
            dual_all,
            zoom8_all,
            wmrz2_all,
            d1_v2_by_mid,
            d1_v1_by_mid,
            ref_ts_by_mid,
            use_lofo_cv=use_lofo,
        )

        base_rows_eval: list[dict[str, Any]] = []
        filt_rows_eval: list[dict[str, Any]] = []
        base_preds: dict[str, tuple[int, int]] = {}
        filt_preds: dict[str, tuple[int, int]] = {}
        wins: list[dict[str, Any]] = []
        regressions: list[dict[str, Any]] = []
        unchanged_trimmed: list[dict[str, Any]] = []

        for b in bundles:
            mid = b.match_id
            gt = gt_by_id[mid]
            m1_pts = b.m1_points
            base_preds[mid] = m1_pts
            m_base = {
                **compute_match_score_metrics(gt[0], gt[1], m1_pts[0], m1_pts[1]),
                "gt_pts": list(gt),
                "hd_height": int(b.hd_height),
            }
            base_rows_eval.append(m_base)

            bnd = eff_bounds.get(mid)
            if bnd is not None and (bnd.get("trimmed_start") or bnd.get("trimmed_end")):
                raw_evs = [
                    {
                        "timestamp_sec": float(e.timestamp_sec),
                        "athlete": str(e.athlete),
                        "points": int(e.points),
                    }
                    for e in b.events_by_voter.get("m1", [])
                ]
                kept_evs, dropped_evs = filter_events_by_bout_bounds(
                    raw_evs,
                    float(bnd["t_bout_start"]),
                    float(bnd["t_bout_end"]),
                )
                if dropped_evs:
                    new_pts = sum_event_points(kept_evs)
                else:
                    new_pts = m1_pts
            else:
                dropped_evs = []
                new_pts = m1_pts

            filt_preds[mid] = new_pts
            m_filt = {
                **compute_match_score_metrics(gt[0], gt[1], new_pts[0], new_pts[1]),
                "gt_pts": list(gt),
                "hd_height": int(b.hd_height),
            }
            filt_rows_eval.append(m_filt)

            if dropped_evs:
                entry = {
                    "match_id": mid,
                    "hud_template": b.hud_template,
                    "duration_sec": round(b.duration_sec, 1),
                    "t_bout_start": float(bnd["t_bout_start"]) if bnd else 0.0,
                    "t_bout_end": float(bnd["t_bout_end"]) if bnd else round(b.duration_sec, 1),
                    "start_reason": str(bnd.get("start_reason", "")) if bnd else "",
                    "end_reason": str(bnd.get("end_reason", "")) if bnd else "",
                    "gt": list(gt),
                    "m1_before": list(m1_pts),
                    "m1_after": list(new_pts),
                    "err_before": float(m_base["err_best"]),
                    "err_after": float(m_filt["err_best"]),
                    "delta_err": round(float(m_filt["err_best"]) - float(m_base["err_best"]), 2),
                    "dropped_events": dropped_evs,
                }
                if proto == "lovo":
                    trimmed_events_detail.append(entry)
                if m_filt["err_best"] < m_base["err_best"]:
                    wins.append(entry)
                elif m_filt["err_best"] > m_base["err_best"]:
                    regressions.append(entry)
                else:
                    unchanged_trimmed.append(entry)

        agg_base = aggregate_metrics(base_rows_eval)
        agg_filt = aggregate_metrics(filt_rows_eval)
        agg_base["gt_2pt_count"] = sum(1 for r in base_rows_eval if float(r["err_best"]) > 2.0)
        agg_filt["gt_2pt_count"] = sum(1 for r in filt_rows_eval if float(r["err_best"]) > 2.0)
        buckets_base = compute_bucket_breakdown(base_rows_eval)
        buckets_filt = compute_bucket_breakdown(filt_rows_eval)

        protocol_results[proto] = {
            "baseline_m1": {**agg_base, "buckets": buckets_base},
            "m1_plus_bout_bounds": {**agg_filt, "buckets": buckets_filt},
            "delta_mae_best": round(agg_filt["mean_mae_best"] - agg_base["mean_mae_best"], 4),
            "delta_error_sum": round(
                sum(r["err_best"] for r in filt_rows_eval)
                - sum(r["err_best"] for r in base_rows_eval),
                2,
            ),
            "n_matches_with_dropped_events": len(wins) + len(regressions) + len(unchanged_trimmed),
            "n_wins": len(wins),
            "n_regressions": len(regressions),
            "n_unchanged_trimmed": len(unchanged_trimmed),
            "wins": sorted(wins, key=lambda x: x["delta_err"]),
            "regressions": sorted(regressions, key=lambda x: -x["delta_err"]),
        }

    # Summarize boundary detections across covered matches
    n_trimmed_start = sum(1 for b in eff_bounds.values() if b.get("trimmed_start"))
    n_trimmed_end = sum(1 for b in eff_bounds.values() if b.get("trimmed_end"))
    n_trimmed_any = sum(
        1 for b in eff_bounds.values() if b.get("trimmed_start") or b.get("trimmed_end")
    )

    report = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": "Cal v2.4 (216 matches strictly inside train_cal, zero Dec10 heldout)",
        "n_dataset_matches": len(records),
        "n_scanned_matches": len(eff_bounds),
        "total_frames_scanned": total_frames,
        "total_input_tokens": total_api_tokens,
        "total_api_spend_usd": total_api_usd,
        "hard_budget_cap_usd": HARD_MAX_BUDGET_USD,
        "boundary_summary": {
            "n_trimmed_any": n_trimmed_any,
            "n_trimmed_start": n_trimmed_start,
            "n_trimmed_end": n_trimmed_end,
            "n_matches_with_m1_events_trimmed": len(trimmed_events_detail),
            "total_clip_sec": total_clip_sec,
            "total_trimmed_start_sec": total_trimmed_start_sec,
            "total_trimmed_end_sec": total_trimmed_end_sec,
            "total_trimmed_sec": total_trimmed_sec,
            "trimmed_video_pct": round(100.0 * total_trimmed_sec / max(1.0, total_clip_sec), 2),
        },
        "top_trimmed_clips": top_trimmed_clips[:20],
        "protocols": protocol_results,
        "trimmed_m1_event_matches": sorted(
            trimmed_events_detail, key=lambda x: (x["delta_err"], x["match_id"])
        ),
    }

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_eval_markdown(report), encoding="utf-8")
    return report


def _render_eval_markdown(report: dict[str, Any]) -> str:
    lovo = report["protocols"]["lovo"]
    lofo = report["protocols"]["lofo"]
    b_lovo = lovo["baseline_m1"]
    f_lovo = lovo["m1_plus_bout_bounds"]
    b_lofo = lofo["baseline_m1"]
    f_lofo = lofo["m1_plus_bout_bounds"]
    bs = report["boundary_summary"]

    lines: list[str] = [
        "# Active-Bout Boundary Detector Evaluation (Cal v2.4 216)",
        "",
        f"Generated UTC: `{report['generated_utc']}`",
        "",
        "## 1. Scan Coverage, Spend, and Zero-Leakage Audit",
        f"- **Dataset**: {report['dataset']}",
        f"- **Matches Scanned**: `{report['n_scanned_matches']}/{report['n_dataset_matches']}` (100% masked video, temp MP4s purged in `finally:`)",
        f"- **Total Frames Scanned**: `{report['total_frames_scanned']}` (`gemini-decision-1`, `resolution=low`, `$0.10 / 1M` input tokens)",
        f"- **Exact API Spend**: **`${report['total_api_spend_usd']:.4f}`** (`{report['total_input_tokens']:,}` input tokens; hard cap `${report['hard_budget_cap_usd']:.2f}`)",
        f"- **Detected Bout Boundaries**: `{bs['n_trimmed_any']}` matches trimmed (`{bs['n_trimmed_start']}` pre-bout start trims, `{bs['n_trimmed_end']}` post-bout end trims; `{bs['total_trimmed_sec']:.1f}s` / `{bs['total_clip_sec']:.1f}s` = **`{bs['trimmed_video_pct']:.1f}%`** non-bout dead time removed); `{bs['n_matches_with_m1_events_trimmed']}` matches had M1-Direct events outside `[t_bout_start, t_bout_end]`.",
        "",
        "## 2. Impact on Wave 2b M1-Direct (12-Fold LOVO & 4-Fold LOFO)",
        "",
        "| System & Protocol | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | Delta MAE | Wins / Regs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| M1-Direct Baseline (12-Fold LOVO) | **{b_lovo['mean_mae_best']:.4f}** | {b_lovo['mean_mae_exact_side']:.4f} | {b_lovo['exact_match_pct']:.1f}% | {b_lovo['le_1pt_pct']:.1f}% | {b_lovo['le_2pt_pct']:.1f}% | {b_lovo['gt_2pt_count']} | 0.0000 | - |",
        f"| **M1-Direct + Bout Bounds (12-Fold LOVO)** | **{f_lovo['mean_mae_best']:.4f}** | {f_lovo['mean_mae_exact_side']:.4f} | {f_lovo['exact_match_pct']:.1f}% | {f_lovo['le_1pt_pct']:.1f}% | {f_lovo['le_2pt_pct']:.1f}% | {f_lovo['gt_2pt_count']} | **{lovo['delta_mae_best']:+.4f}** | {lovo['n_wins']} / {lovo['n_regressions']} |",
        f"| M1-Direct Baseline (4-Fold LOFO) | **{b_lofo['mean_mae_best']:.4f}** | {b_lofo['mean_mae_exact_side']:.4f} | {b_lofo['exact_match_pct']:.1f}% | {b_lofo['le_1pt_pct']:.1f}% | {b_lofo['le_2pt_pct']:.1f}% | {b_lofo['gt_2pt_count']} | 0.0000 | - |",
        f"| **M1-Direct + Bout Bounds (4-Fold LOFO)** | **{f_lofo['mean_mae_best']:.4f}** | {f_lofo['mean_mae_exact_side']:.4f} | {f_lofo['exact_match_pct']:.1f}% | {f_lofo['le_1pt_pct']:.1f}% | {f_lofo['le_2pt_pct']:.1f}% | {f_lofo['gt_2pt_count']} | **{lofo['delta_mae_best']:+.4f}** | {lofo['n_wins']} / {lofo['n_regressions']} |",
        "",
        "## 3. Matches With Trimmed M1-Direct Events (LOVO)",
        "",
        "| Delta Err | Match ID | Bounds [start, end] / Dur | Reason | GT | Before | After | Dropped Events |",
        "| ---: | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in report["trimmed_m1_event_matches"]:
        dropped_str = ", ".join(
            f"{d['timestamp_sec']:.1f}s:{d['athlete']}+{d['points']}" for d in e["dropped_events"]
        )
        reason = "/".join(
            x for x in (e["start_reason"], e["end_reason"]) if x and x != "full_clip"
        )
        lines.append(
            f"| {e['delta_err']:+.1f} | `{e['match_id']}` | `[{e['t_bout_start']:.1f}, {e['t_bout_end']:.1f}]` / {e['duration_sec']:.0f}s | `{reason}` | "
            f"{e['gt']} | {e['m1_before']} | {e['m1_after']} | {dropped_str} |"
        )
    if not report["trimmed_m1_event_matches"]:
        lines.append("| 0.0 | `(none: 100% of M1-Direct events occurred strictly inside detected [t_bout_start, t_bout_end])` | - | - | - | - | - | - |")
    lines.extend(
        [
            "",
            "## 4. Top Dead-Time Trims (Non-Bout Lead-In & Post-Ceremony Seconds Removed)",
            "",
            "| Trimmed (s) | Match ID | Active Window [start, end] / Dur | Start / End Reason |",
            "| ---: | --- | --- | --- |",
        ]
    )
    for row in report.get("top_trimmed_clips", [])[:15]:
        lines.append(
            f"| {row['trimmed_sec']:.1f}s | `{row['match_id']}` | `[{row['t_bout_start']:.1f}, {row['t_bout_end']:.1f}]` / {row['duration_sec']:.0f}s | `{row['start_reason']}` / `{row['end_reason']}` |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Detect active-bout [t_bout_start, t_bout_end] boundaries on masked Cal v2.4 clips."
    )
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--cache-jsonl", type=Path, default=DEFAULT_CACHE_JSONL)
    p.add_argument("--eval-prefix", type=Path, default=DEFAULT_EVAL_PREFIX)
    p.add_argument("--pilot20", action="store_true", help="Run strictly on the 20-match pilot list.")
    p.add_argument("--match-ids", type=str, default="", help="Comma-separated subset of match_ids.")
    p.add_argument("--workers", type=int, default=4, help="Concurrent match workers.")
    p.add_argument("--frame-workers", type=int, default=6, help="Concurrent Decision-1 calls per match.")
    p.add_argument("--max-budget-usd", type=float, default=0.58, help="Hard USD spend cap (<= 0.60).")
    p.add_argument("--resolution", type=str, default="low", help="Decision-1 image resolution.")
    p.add_argument("--max-refine-frames", type=int, default=8)
    p.add_argument("--eval-only", action="store_true", help="Skip API calls; evaluate cached bounds only.")
    p.add_argument("--recompute-bounds", action="store_true", help="Re-run Stage 2 rules on cached frames.")
    return p


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args()

    records = load_clean_v24_calibration_records(args.dataset)
    for r in records:
        assert_strict_cal_masked_record(r)
    logger.info("Loaded %d verified masked Cal v2.4 calibration records (zero heldout).", len(records))

    if args.recompute_bounds:
        recompute_bounds_on_cache(args.cache_jsonl)
        logger.info("Recomputed Stage 2 bounds on cached frames in %s.", args.cache_jsonl)

    cached = load_bounds_cache(args.cache_jsonl)
    prior_spend = round(sum(float(v.get("cost_usd", 0.0)) for v in cached.values()), 6)
    logger.info("Existing cache has %d matches (prior spend $%.4f).", len(cached), prior_spend)

    if not args.eval_only:
        if args.pilot20:
            wanted_ids = set(PILOT_20_MATCH_IDS)
            target_records = [r for r in records if str(r["match_id"]) in wanted_ids]
        elif args.match_ids.strip():
            wanted_ids = {m.strip() for m in args.match_ids.split(",") if m.strip()}
            target_records = [r for r in records if str(r["match_id"]) in wanted_ids]
        else:
            target_records = list(records)

        pending = [r for r in target_records if str(r["match_id"]) not in cached]
        logger.info(
            "Target matches: %d | Already cached: %d | Pending API scan: %d",
            len(target_records),
            len(target_records) - len(pending),
            len(pending),
        )

        if pending:
            remaining_cap = max(0.0, float(args.max_budget_usd) - prior_spend)
            if remaining_cap <= 0.001:
                raise RuntimeError(
                    f"Prior spend ${prior_spend:.4f} already reached budget cap ${args.max_budget_usd:.4f}."
                )
            guard = SpendBudgetGuard(max_budget_usd=min(HARD_MAX_BUDGET_USD, float(args.max_budget_usd)))
            guard.spent_usd = prior_spend
            client = _build_genai_client()
            write_lock = threading.Lock()
            completed = 0

            try:
                with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
                    fut_map = {
                        pool.submit(
                            scan_match_frames,
                            rec,
                            client,
                            budget_guard=guard,
                            resolution=args.resolution,
                            max_refine_frames=int(args.max_refine_frames),
                            frame_workers=int(args.frame_workers),
                        ): str(rec["match_id"])
                        for rec in pending
                    }
                    for fut in as_completed(fut_map):
                        mid = fut_map[fut]
                        row = fut.result()
                        append_bounds_cache_row(args.cache_jsonl, row, write_lock)
                        cached[mid] = row
                        completed += 1
                        if completed % 5 == 0 or completed == len(pending):
                            logger.info(
                                "Progress %d/%d | last=%s bounds=[%.1f, %.1f]/%.0fs (%s/%s) | total_spend=$%.4f",
                                completed,
                                len(pending),
                                mid,
                                row["t_bout_start"],
                                row["t_bout_end"],
                                row["duration_sec"],
                                row["start_reason"],
                                row["end_reason"],
                                guard.spent_usd,
                            )
            finally:
                if DEFAULT_TMP_ROOT.exists():
                    shutil.rmtree(DEFAULT_TMP_ROOT, ignore_errors=True)

            logger.info(
                "Scan complete: %d newly scanned matches | cumulative spend=$%.4f (cap=$%.2f)",
                completed,
                guard.spent_usd,
                guard.max_budget_usd,
            )

    # Always run Stage 3 evaluation if full or eval-only (and print pilot summary if pilot20)
    if args.pilot20 and not args.eval_only:
        logger.info("Pilot 20 summary:")
        for mid in PILOT_20_MATCH_IDS:
            row = cached.get(mid)
            if not row:
                logger.warning("  MISSING %s", mid)
                continue
            logger.info(
                "  %s | dur=%.0fs | bounds=[%.1f, %.1f] | start=%s end=%s | frames=%d cost=$%.4f",
                mid,
                row["duration_sec"],
                row["t_bout_start"],
                row["t_bout_end"],
                row["start_reason"],
                row["end_reason"],
                row["n_frames"],
                row["cost_usd"],
            )
    else:
        report = evaluate_bounds_on_m1_direct(records, cached, args.eval_prefix)
        lovo = report["protocols"]["lovo"]
        lofo = report["protocols"]["lofo"]
        logger.info(
            "Eval complete -> LOVO: %.4f -> %.4f (%+.4f, %dW/%dR) | LOFO: %.4f -> %.4f (%+.4f, %dW/%dR) | Spend=$%.4f",
            lovo["baseline_m1"]["mean_mae_best"],
            lovo["m1_plus_bout_bounds"]["mean_mae_best"],
            lovo["delta_mae_best"],
            lovo["n_wins"],
            lovo["n_regressions"],
            lofo["baseline_m1"]["mean_mae_best"],
            lofo["m1_plus_bout_bounds"]["mean_mae_best"],
            lofo["delta_mae_best"],
            lofo["n_wins"],
            lofo["n_regressions"],
            report["total_api_spend_usd"],
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
