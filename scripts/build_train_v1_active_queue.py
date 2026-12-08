#!/usr/bin/env python3
"""Build a focused ~150-burst active-learning queue from rescored `train_v1` HD matches.

Reads raw `fx2-wide-prox-raise-6fps` `features.npz` files together with `hand_student_v2`
rescored overlays, identifies the highest-ROI uncertainty bursts strictly within the `55`
new `train_v1` matches (zero heldout access), renders compact animated GIFs and still JPEG
tiles directly compatible with `scripts/label_hand_bursts.py`, and writes a summary JSON.

Priority tiers (default target ~150 bursts):
  - P1 (~75): bursts aligned near `+3` (guard pass) and `+4` (mount/back) events in
    `event_labels_train_v1.jsonl` where `hand_student_v2` confidence < 0.90 or disagrees
    with the HUD value or signal class.
  - P2 (~50): borderline signal raises (`0.30 <= p_points <= 0.78`) distinguishing points
    vs advantage vs procedural arms across brand-new venues.
  - P3 (~25): bursts from high-scoring combo matches (`points_a + points_b >= 8`) to
    diagnose multi-point chains.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.video.hand_student import SIGNAL_CLASSES
from rollmetrics.video.hand_student_v2 import preprocess_raw_crop_to_tile

DEFAULT_DATASET = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/train_v1/dataset_train_v1.jsonl"
DEFAULT_EVENTS = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/train_v1/event_labels_train_v1.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "data/runtime/hand_crops/train_v1_active_queue"
DEFAULT_SUMMARY_OUT = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/train_v1/active_label_queue_summary.json"

VALUE_BY_IDX: tuple[int, int, int] = (2, 3, 4)
ARM_NAMES: dict[int, str] = {0: "left", 1: "right"}
BURST_GAP_SEC = 0.40
MIN_BURST_FRAMES = 3
MAX_BURST_FRAMES = 14
DEDUP_TIME_SEC = 0.035
HIGH_VALUE_WIN_PRE = -12.0
HIGH_VALUE_WIN_POST = 4.0
HIGH_VALUE_WIDE_PRE = -16.0
HIGH_VALUE_WIDE_POST = 6.0


def safe_burst_id(burst_id: str) -> str:
    """Matches `scripts/label_hand_bursts._safe` filename sanitization."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", burst_id)


def sample_id_for_burst(burst_id: str) -> str:
    """Matches `scripts/label_hand_bursts.sample_id`."""
    return "HB-" + hashlib.sha1(burst_id.encode("utf-8")).hexdigest()[:8]


def validate_non_heldout(path: Path, rows: list[dict[str, Any]]) -> None:
    """Refuses any heldout path or non-train row (zero-leakage guard)."""
    if "heldout" in str(path).lower():
        raise ValueError(f"Refusing heldout path: {path}")
    for r in rows:
        split = str(r.get("split") or "").strip().lower()
        mid = str(r.get("match_id") or "")
        if "heldout" in split or "heldout" in mid.lower() or split != "train":
            raise ValueError(f"Refusing non-train row in active queue builder: match_id={mid!r} split={split!r}")


def _laplacian_sharpness(bgr: np.ndarray) -> float:
    if bgr is None or bgr.size == 0:
        return 0.0
    h, w = bgr.shape[:2]
    y0, y1 = h // 5, max(h // 5 + 1, (4 * h) // 5)
    x0, x1 = w // 5, max(w // 5 + 1, (4 * w) // 5)
    roi = bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi if roi.size else bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _black_fraction(bgr: np.ndarray) -> float:
    if bgr is None or bgr.size == 0:
        return 1.0
    return float(np.mean(bgr.max(axis=2) < 8))


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) == 0:
        return np.zeros(0, dtype=np.float64)
    arr = arr - np.max(arr)
    e = np.exp(np.clip(arr, -30.0, 0.0))
    s = float(np.sum(e))
    return e / s if s > 0 else np.full(len(arr), 1.0 / len(arr), dtype=np.float64)


def _shannon_entropy(p: np.ndarray) -> float:
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1.0)
    q = q / float(np.sum(q))
    return float(-np.sum(q * np.log(q)))


def _compute_wr_up(kp: np.ndarray | None, sc: np.ndarray | None, arm_int: int) -> float:
    """Computes normalized wrist elevation above shoulder from COCO-133 keypoints."""
    if kp is None or sc is None or kp.shape[0] < 13:
        return 0.60
    sh_i = 5 if arm_int == 0 else 6
    wr_i = 9 if arm_int == 0 else 10
    hp_i = 11 if arm_int == 0 else 12
    if float(sc[sh_i]) < 0.2 or float(sc[wr_i]) < 0.2:
        return 0.60
    torso = abs(float(kp[hp_i, 1] - kp[sh_i, 1])) if float(sc[hp_i]) >= 0.2 else 80.0
    torso = max(20.0, torso)
    # Image y grows downward, so wrist above shoulder yields positive elevation
    raw_up = float(kp[sh_i, 1] - kp[wr_i, 1]) / torso
    return float(np.clip(raw_up, 0.30, 2.50))


@dataclass
class FrameSample:
    t: float
    arm: str
    source: str  # "r" or "dr"
    jpeg_bytes: bytes
    sharp: float
    black_frac: float
    crop_px: int
    wr_up: float
    strict: bool
    pv: np.ndarray  # (3,)
    ps: np.ndarray  # (5,)
    attn_logit: float


@dataclass
class BurstCandidate:
    match_id: str
    tournament: str
    video_id: str
    hud_family: str
    arm: str
    t0: float
    t1: float
    t_mid: float
    frames: list[FrameSample]
    pv: np.ndarray  # (3,)
    ps: np.ndarray  # (5,)
    p_points: float
    p_adv: float
    p_pen: float
    p_other: float
    p_unusable: float
    pred_signal: str
    pred_value: int
    val_conf: float
    val_entropy: float
    mean_sharp: float
    strict_frac: float
    total_match_points: int
    aligned_event: dict[str, Any] | None = None
    aligned_rel_t: float | None = None
    aligned_highval_event: dict[str, Any] | None = None
    aligned_highval_rel_t: float | None = None
    in_combo_chain: bool = False
    priority_tier: str = ""
    subtier: str = ""
    roi_score: float = 0.0
    burst_key: str = field(default="")

    def __post_init__(self) -> None:
        if not self.burst_key:
            self.burst_key = f"{self.match_id}|{self.arm}|{self.t0:.2f}|{self.t1:.2f}"


def _select_contiguous_window(frames: list[FrameSample], max_frames: int = MAX_BURST_FRAMES) -> list[FrameSample]:
    """Keeps up to `max_frames` contiguous frames centered on peak attention/sharpness."""
    if len(frames) <= max_frames:
        return frames
    scores = [f.attn_logit + 0.15 * math.log1p(max(0.0, f.sharp)) for f in frames]
    peak = int(np.argmax(scores))
    half = max_frames // 2
    s0 = max(0, peak - half)
    s1 = min(len(frames), s0 + max_frames)
    s0 = max(0, s1 - max_frames)
    return frames[s0:s1]


def _align_events(
    t_mid: float,
    events: list[dict[str, Any]],
    *,
    win_pre: float,
    win_post: float,
    allowed_values: set[int] | None = None,
    only_points: bool = False,
) -> tuple[dict[str, Any] | None, float | None]:
    """Finds the best-aligned HUD event whose offset `t_mid - hud_t` lies in `[win_pre, win_post]`."""
    best_ev: dict[str, Any] | None = None
    best_rel: float | None = None
    best_dist = 1e9
    for ev in events:
        if only_points and ev.get("kind") != "points":
            continue
        if allowed_values is not None and int(ev.get("value") or 0) not in allowed_values:
            continue
        hud_t = float(ev["hud_t"])
        rel = t_mid - hud_t
        if win_pre <= rel <= win_post:
            # IBJJF referee signals typically happen ~2.5s before HUD update
            dist = abs(rel - (-2.5))
            if dist < best_dist:
                best_dist = dist
                best_ev = ev
                best_rel = rel
    return best_ev, best_rel


def _is_combo_event(ev: dict[str, Any], all_events: list[dict[str, Any]], window_sec: float = 30.0) -> bool:
    """True when a points event occurs within `window_sec` of another points event in the same match."""
    if ev.get("kind") != "points":
        return False
    t_ev = float(ev["hud_t"])
    for other in all_events:
        if other is ev or other.get("kind") != "points":
            continue
        if abs(float(other["hud_t"]) - t_ev) <= window_sec:
            return True
    return False


def extract_burst_candidates_for_bout(
    row: dict[str, Any],
    raw_npz_path: Path,
    overlay_npz_path: Path,
    bout_events: list[dict[str, Any]],
) -> list[BurstCandidate]:
    """Extracts deduplicated multi-frame raise burst candidates from one rescored bout."""
    mid = str(row["match_id"])
    tournament = str(row.get("event_name") or row.get("event_id") or mid)
    video_id = str(row.get("video_id") or row.get("event_id") or "")
    hud_family = str(row.get("hud_family") or row.get("hud_template") or "unknown")
    gt = row.get("ground_truth") or {}
    total_pts = int(gt.get("points_a") or 0) + int(gt.get("points_b") or 0)

    samples_by_arm: dict[str, list[FrameSample]] = {"left": [], "right": []}

    with np.load(str(raw_npz_path), allow_pickle=False) as z, np.load(str(overlay_npz_path), allow_pickle=False) as ov:
        files = set(z.files)
        t_arr = z["t"]
        ref_kp = z["ref_kp"] if "ref_kp" in files else None
        ref_sc = z["ref_sc"] if "ref_sc" in files else None

        # 1. Sampled 6fps raises (`r_*`)
        r_frame = z["r_frame"]
        r_arm = z["r_arm"]
        r_strict = z["r_strict"] if "r_strict" in files else np.ones(len(r_frame), dtype=bool)
        r_tile_ok = z["r_tile_ok"].astype(bool)
        r_tile_side = z["r_tile_side"] if "r_tile_side" in files else np.full(len(r_frame), 120.0)
        r_off = z["r_crop_off"] if "r_crop_off" in files else np.zeros(0, dtype=np.int64)
        r_buf = z["r_crop_jpeg"] if "r_crop_jpeg" in files else np.zeros(0, dtype=np.uint8)
        r_pv = ov["r_pv"]
        r_ps = ov["r_ps"]
        r_attn = ov["r_attn_logit"] if "r_attn_logit" in ov.files else np.zeros(len(r_frame), dtype=np.float32)

        for i in range(len(r_tile_ok)):
            if not bool(r_tile_ok[i]) or i + 1 >= len(r_off):
                continue
            pv_i, ps_i = r_pv[i], r_ps[i]
            if not (np.all(np.isfinite(pv_i)) and np.all(np.isfinite(ps_i))):
                continue
            s0, s1 = int(r_off[i]), int(r_off[i + 1])
            if s1 <= s0 or s1 > len(r_buf):
                continue
            jb = r_buf[s0:s1].tobytes()
            bgr = cv2.imdecode(np.frombuffer(jb, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            bf = _black_fraction(bgr)
            if bf > 0.10:
                continue
            cpx = max(20, round(float(r_tile_side[i]))) if i < len(r_tile_side) else max(20, min(bgr.shape[:2]))
            fi = int(r_frame[i])
            arm_int = int(r_arm[i])
            arm_str = ARM_NAMES.get(arm_int, "right")
            kp_i = ref_kp[fi] if (ref_kp is not None and 0 <= fi < len(ref_kp)) else None
            sc_i = ref_sc[fi] if (ref_sc is not None and 0 <= fi < len(ref_sc)) else None
            samples_by_arm[arm_str].append(
                FrameSample(
                    t=float(t_arr[fi]),
                    arm=arm_str,
                    source="r",
                    jpeg_bytes=jb,
                    sharp=_laplacian_sharpness(bgr),
                    black_frac=bf,
                    crop_px=cpx,
                    wr_up=_compute_wr_up(kp_i, sc_i, arm_int),
                    strict=bool(r_strict[i]),
                    pv=np.asarray(pv_i, dtype=np.float32),
                    ps=np.asarray(ps_i, dtype=np.float32),
                    attn_logit=float(r_attn[i]) if i < len(r_attn) else 0.0,
                )
            )

        # 2. Dense native-fps raises (`dr_*`)
        has_dr = "dr_tile_ok" in files and "dr_crop_off" in files and "dr_crop_jpeg" in files
        if has_dr and len(z["dr_tile_ok"]) > 0:
            dr_t = z["dr_t"]
            dr_arm = z["dr_arm"]
            dr_tile_ok = z["dr_tile_ok"].astype(bool)
            dr_tile_side = z["dr_tile_side"] if "dr_tile_side" in files else np.full(len(dr_t), 120.0)
            dr_off = z["dr_crop_off"]
            dr_buf = z["dr_crop_jpeg"]
            dr_ref_kp = z["dr_ref_kp"] if "dr_ref_kp" in files else None
            dr_ref_sc = z["dr_ref_sc"] if "dr_ref_sc" in files else None
            dr_pv = ov["dr_pv"]
            dr_ps = ov["dr_ps"]
            dr_attn = ov["dr_attn_logit"] if "dr_attn_logit" in ov.files else np.zeros(len(dr_t), dtype=np.float32)

            for i in range(len(dr_tile_ok)):
                if not bool(dr_tile_ok[i]) or i + 1 >= len(dr_off):
                    continue
                pv_i, ps_i = dr_pv[i], dr_ps[i]
                if not (np.all(np.isfinite(pv_i)) and np.all(np.isfinite(ps_i))):
                    continue
                s0, s1 = int(dr_off[i]), int(dr_off[i + 1])
                if s1 <= s0 or s1 > len(dr_buf):
                    continue
                jb = dr_buf[s0:s1].tobytes()
                bgr = cv2.imdecode(np.frombuffer(jb, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                bf = _black_fraction(bgr)
                if bf > 0.10:
                    continue
                cpx = max(20, round(float(dr_tile_side[i]))) if i < len(dr_tile_side) else max(20, min(bgr.shape[:2]))
                arm_int = int(dr_arm[i])
                arm_str = ARM_NAMES.get(arm_int, "right")
                kp_i = dr_ref_kp[i] if (dr_ref_kp is not None and i < len(dr_ref_kp)) else None
                sc_i = dr_ref_sc[i] if (dr_ref_sc is not None and i < len(dr_ref_sc)) else None
                samples_by_arm[arm_str].append(
                    FrameSample(
                        t=float(dr_t[i]),
                        arm=arm_str,
                        source="dr",
                        jpeg_bytes=jb,
                        sharp=_laplacian_sharpness(bgr),
                        black_frac=bf,
                        crop_px=cpx,
                        wr_up=_compute_wr_up(kp_i, sc_i, arm_int),
                        strict=True,
                        pv=np.asarray(pv_i, dtype=np.float32),
                        ps=np.asarray(ps_i, dtype=np.float32),
                        attn_logit=float(dr_attn[i]) if i < len(dr_attn) else 0.0,
                    )
                )

    candidates: list[BurstCandidate] = []
    for arm_str in ("left", "right"):
        raw_fr = sorted(samples_by_arm[arm_str], key=lambda f: f.t)
        if not raw_fr:
            continue
        # Deduplicate overlapping r_* and dr_* timestamps within DEDUP_TIME_SEC
        deduped: list[FrameSample] = []
        for f in raw_fr:
            if deduped and abs(f.t - deduped[-1].t) < DEDUP_TIME_SEC:
                if f.sharp > deduped[-1].sharp:
                    deduped[-1] = f
            else:
                deduped.append(f)

        # Split into temporal bursts matching label_hand_bursts._relaxed_bursts (gap <= 0.40s)
        groups: list[list[FrameSample]] = []
        cur: list[FrameSample] = []
        for f in deduped:
            if cur and (f.t - cur[-1].t) > BURST_GAP_SEC:
                groups.append(cur)
                cur = []
            cur.append(f)
        if cur:
            groups.append(cur)

        for grp in groups:
            if len(grp) < MIN_BURST_FRAMES:
                continue
            win = _select_contiguous_window(grp, max_frames=MAX_BURST_FRAMES)
            if len(win) < MIN_BURST_FRAMES:
                continue

            weights = _softmax_1d(np.array([f.attn_logit for f in win], dtype=np.float64))
            pv_agg = np.sum(np.stack([f.pv for f in win], axis=0) * weights[:, None], axis=0).astype(np.float32)
            ps_agg = np.sum(np.stack([f.ps for f in win], axis=0) * weights[:, None], axis=0).astype(np.float32)
            pv_sum = float(np.sum(pv_agg))
            if pv_sum > 0:
                pv_agg = pv_agg / pv_sum
            ps_sum = float(np.sum(ps_agg))
            if ps_sum > 0:
                ps_agg = ps_agg / ps_sum

            pred_sig_idx = int(np.argmax(ps_agg))
            pred_val_idx = int(np.argmax(pv_agg))
            top_sharps = sorted((f.sharp for f in win), reverse=True)[:4]
            t0 = float(win[0].t)
            t1 = float(win[-1].t)
            t_mid = 0.5 * (t0 + t1)

            ev_any, rel_any = _align_events(t_mid, bout_events, win_pre=HIGH_VALUE_WIN_PRE, win_post=HIGH_VALUE_WIN_POST)
            ev_hv, rel_hv = _align_events(
                t_mid,
                bout_events,
                win_pre=HIGH_VALUE_WIN_PRE,
                win_post=HIGH_VALUE_WIN_POST,
                allowed_values={3, 4},
                only_points=True,
            )
            if ev_hv is None:
                ev_hv, rel_hv = _align_events(
                    t_mid,
                    bout_events,
                    win_pre=HIGH_VALUE_WIDE_PRE,
                    win_post=HIGH_VALUE_WIDE_POST,
                    allowed_values={3, 4, 5},
                    only_points=True,
                )

            in_combo = bool(ev_any is not None and _is_combo_event(ev_any, bout_events))
            candidates.append(
                BurstCandidate(
                    match_id=mid,
                    tournament=tournament,
                    video_id=video_id,
                    hud_family=hud_family,
                    arm=arm_str,
                    t0=t0,
                    t1=t1,
                    t_mid=t_mid,
                    frames=win,
                    pv=pv_agg,
                    ps=ps_agg,
                    p_points=float(ps_agg[0]),
                    p_adv=float(ps_agg[1]),
                    p_pen=float(ps_agg[2]),
                    p_other=float(ps_agg[3]),
                    p_unusable=float(ps_agg[4]),
                    pred_signal=SIGNAL_CLASSES[pred_sig_idx],
                    pred_value=VALUE_BY_IDX[pred_val_idx],
                    val_conf=float(pv_agg[pred_val_idx]),
                    val_entropy=_shannon_entropy(pv_agg),
                    mean_sharp=float(np.mean(top_sharps)) if top_sharps else 0.0,
                    strict_frac=float(np.mean([1.0 if f.strict else 0.0 for f in win])),
                    total_match_points=total_pts,
                    aligned_event=ev_any,
                    aligned_rel_t=rel_any,
                    aligned_highval_event=ev_hv,
                    aligned_highval_rel_t=rel_hv,
                    in_combo_chain=in_combo,
                )
            )
    return candidates


def _round_robin_pick(
    pool: list[BurstCandidate],
    quota: int,
    *,
    group_key_fn: Any,
    max_per_group: int | None = None,
) -> list[BurstCandidate]:
    """Selects up to `quota` bursts round-robin across groups, preserving descending `roi_score` within each group."""
    if quota <= 0 or not pool:
        return []
    buckets: dict[str, list[BurstCandidate]] = defaultdict(list)
    for b in pool:
        buckets[str(group_key_fn(b))].append(b)
    for items in buckets.values():
        items.sort(key=lambda x: -x.roi_score)

    # Order groups by their highest-ROI candidate so the strongest groups go first
    group_order = sorted(buckets.keys(), key=lambda g: -buckets[g][0].roi_score)
    picked: list[BurstCandidate] = []
    counts: Counter[str] = Counter()

    while len(picked) < quota:
        progressed = False
        for g in group_order:
            if len(picked) >= quota:
                break
            if max_per_group is not None and counts[g] >= max_per_group:
                continue
            if buckets[g]:
                picked.append(buckets[g].pop(0))
                counts[g] += 1
                progressed = True
        if not progressed:
            break
    return picked


def select_active_queue(
    candidates: list[BurstCandidate],
    *,
    p1_quota: int = 75,
    p2_quota: int = 50,
    p3_quota: int = 25,
) -> list[BurstCandidate]:
    """Selects a diverse ~150-burst active-learning queue across Priorities 1, 2, and 3."""
    selected: list[BurstCandidate] = []
    used_keys: set[str] = set()
    # Prevent selecting overlapping bursts on the same match + arm within 1.5s
    used_spans: list[tuple[str, str, float, float]] = []

    def _overlaps(b: BurstCandidate) -> bool:
        if b.burst_key in used_keys:
            return True
        for mid, arm, t0, t1 in used_spans:
            if mid == b.match_id and arm == b.arm and not (b.t1 < t0 - 1.5 or b.t0 > t1 + 1.5):
                return True
        return False

    def _commit(items: list[BurstCandidate], tier: str) -> int:
        added = 0
        for b in items:
            if _overlaps(b):
                continue
            b.priority_tier = tier
            selected.append(b)
            used_keys.add(b.burst_key)
            used_spans.append((b.match_id, b.arm, b.t0, b.t1))
            added += 1
        return added

    # ---------------- Priority 1 (~75): +3 / +4 aligned uncertainties & disagreements ----------------
    p1a: list[BurstCandidate] = []
    p1b: list[BurstCandidate] = []
    p1c: list[BurstCandidate] = []

    for b in candidates:
        sharp_bonus = min(1.0, math.log1p(max(0.0, b.mean_sharp)) / 6.0)
        unusable_pen = 0.6 * max(0.0, b.p_unusable - 0.35)

        if b.aligned_highval_event is not None and b.aligned_highval_rel_t is not None:
            hud_val = int(b.aligned_highval_event.get("value") or 0)
            rel = float(b.aligned_highval_rel_t)
            in_tight = HIGH_VALUE_WIN_PRE <= rel <= HIGH_VALUE_WIN_POST and hud_val in (3, 4)
            disagrees_val = (hud_val in (3, 4) and b.pred_value != hud_val) or (hud_val == 5 and b.pred_value == 2)
            disagrees_sig = b.pred_signal != "points"
            low_conf = b.val_conf < 0.90
            if disagrees_val or disagrees_sig or low_conf:
                time_closeness = max(0.0, 1.0 - abs(rel - (-2.5)) / 14.0)
                score = (
                    (1.20 if disagrees_val else 0.0)
                    + (0.75 if disagrees_sig and b.p_points >= 0.15 else 0.0)
                    + (1.0 - b.val_conf)
                    + 0.45 * time_closeness
                    + 0.25 * sharp_bonus
                    + 0.20 * b.strict_frac
                    - unusable_pen
                )
                b.roi_score = round(score, 4)
                if in_tight:
                    b.subtier = "p1a_hv_tight_uncertain"
                    p1a.append(b)
                else:
                    b.subtier = "p1b_hv_wide_uncertain"
                    p1b.append(b)
                continue

        # Fallback subtier p1c: student predicts +3/+4 (or substantial +3/+4 mass) with low conf or disagrees with +2 HUD
        p34 = float(b.pv[1] + b.pv[2])
        ev_val = int(b.aligned_event.get("value") or 0) if (b.aligned_event and b.aligned_event.get("kind") == "points") else 0
        hv_conflict = (b.pred_value in (3, 4) and ev_val == 2) or (b.pred_value in (3, 4) and b.val_conf < 0.90)
        if b.p_points >= 0.35 and p34 >= 0.35 and (hv_conflict or b.val_conf < 0.85):
            score = (
                (0.90 if (b.pred_value in (3, 4) and ev_val == 2) else 0.0)
                + (1.0 - b.val_conf)
                + 0.50 * p34
                + 0.25 * sharp_bonus
                + 0.20 * b.strict_frac
                - unusable_pen
            )
            b.roi_score = round(score, 4)
            b.subtier = "p1c_student_hv_boundary"
            p1c.append(b)

    p1_picked: list[BurstCandidate] = []
    # First cover unique +3/+4 events via round-robin (up to 3 bursts per event so every hard event is represented)
    p1a_sel = _round_robin_pick(
        p1a,
        p1_quota,
        group_key_fn=lambda b: f"{b.match_id}@{b.aligned_highval_event['hud_t']}" if b.aligned_highval_event else b.match_id,
        max_per_group=3,
    )
    p1_picked.extend(p1a_sel)
    rem = p1_quota - len(p1_picked)
    if rem > 0:
        taken = {b.burst_key for b in p1_picked}
        p1b_sel = _round_robin_pick(
            [b for b in p1b if b.burst_key not in taken],
            rem,
            group_key_fn=lambda b: b.match_id,
            max_per_group=3,
        )
        p1_picked.extend(p1b_sel)
    rem = p1_quota - len(p1_picked)
    if rem > 0:
        taken = {b.burst_key for b in p1_picked}
        # Allow leftover p1a bursts before falling back to p1c
        p1a_extra = _round_robin_pick(
            [b for b in p1a if b.burst_key not in taken],
            rem,
            group_key_fn=lambda b: b.tournament,
        )
        p1_picked.extend(p1a_extra)
    rem = p1_quota - len(p1_picked)
    if rem > 0:
        taken = {b.burst_key for b in p1_picked}
        p1c_sel = _round_robin_pick(
            [b for b in p1c if b.burst_key not in taken],
            rem,
            group_key_fn=lambda b: b.tournament,
            max_per_group=6,
        )
        p1_picked.extend(p1c_sel)

    _commit(p1_picked, "P1")

    # ---------------- Priority 2 (~50): borderline signal raises (0.30 <= p_points <= 0.78) ----------------
    p2_pool: list[BurstCandidate] = []
    for b in candidates:
        if _overlaps(b):
            continue
        if not (0.30 <= b.p_points <= 0.78):
            continue
        # Emphasize points vs advantage vs procedural boundaries, downweight unreadable crops
        mid_closeness = max(0.0, 1.0 - abs(b.p_points - 0.52) / 0.30)
        boundary_mass = float(b.p_adv + b.p_other + 0.5 * b.p_pen)
        sharp_bonus = min(1.0, math.log1p(max(0.0, b.mean_sharp)) / 6.0)
        unusable_pen = 0.85 * b.p_unusable
        adv_align_bonus = 0.35 if (b.aligned_event and b.aligned_event.get("kind") == "advantage") else 0.0
        b.roi_score = round(
            0.90 * mid_closeness + 0.80 * boundary_mass + 0.30 * sharp_bonus + adv_align_bonus - unusable_pen,
            4,
        )
        b.subtier = "p2_borderline_signal"
        p2_pool.append(b)

    p2_picked = _round_robin_pick(p2_pool, p2_quota, group_key_fn=lambda b: b.tournament, max_per_group=6)
    if len(p2_picked) < p2_quota:
        taken = {b.burst_key for b in p2_picked}
        p2_picked.extend(
            _round_robin_pick([b for b in p2_pool if b.burst_key not in taken], p2_quota - len(p2_picked), group_key_fn=lambda b: b.match_id)
        )
    _commit(p2_picked, "P2")

    # ---------------- Priority 3 (~25): high-scoring combo matches (>= 8 total points) ----------------
    p3_pool: list[BurstCandidate] = []
    for b in candidates:
        if _overlaps(b):
            continue
        if b.total_match_points < 8:
            continue
        sharp_bonus = min(1.0, math.log1p(max(0.0, b.mean_sharp)) / 6.0)
        ev_pts_bonus = 0.70 if (b.aligned_event and b.aligned_event.get("kind") == "points") else 0.0
        combo_bonus = 0.65 if b.in_combo_chain else 0.0
        uncertainty = (1.0 - b.val_conf) + 0.6 * (1.0 - abs(2.0 * b.p_points - 1.0))
        disagree_bonus = 0.0
        if b.aligned_event and b.aligned_event.get("kind") == "points":
            hv = int(b.aligned_event.get("value") or 0)
            if hv in (2, 3, 4) and b.pred_value != hv:
                disagree_bonus = 0.75
        b.roi_score = round(
            ev_pts_bonus + combo_bonus + uncertainty + disagree_bonus + 0.25 * sharp_bonus - 0.5 * b.p_unusable,
            4,
        )
        b.subtier = "p3_combo_chain" if b.in_combo_chain else "p3_high_score_bout"
        p3_pool.append(b)

    p3_picked = _round_robin_pick(p3_pool, p3_quota, group_key_fn=lambda b: b.match_id, max_per_group=4)
    if len(p3_picked) < p3_quota:
        taken = {b.burst_key for b in p3_picked}
        p3_picked.extend(
            _round_robin_pick([b for b in p3_pool if b.burst_key not in taken], p3_quota - len(p3_picked), group_key_fn=lambda b: b.match_id)
        )
    _commit(p3_picked, "P3")

    return selected


def render_burst_gif(frames: list[FrameSample], out_gif: Path, *, tile_px: int = 240, fps: float = 6.0) -> bool:
    """Renders a blind side-by-side animated GIF: [raw hand crop | CLAHE-enhanced hand crop]."""
    pil_frames: list[Image.Image] = []
    n = len(frames)
    if n == 0:
        return False

    t0 = frames[0].t
    gap = 6
    footer_h = 22
    canvas_w = tile_px * 2 + gap
    canvas_h = tile_px + footer_h

    for idx, f in enumerate(frames):
        raw = cv2.imdecode(np.frombuffer(f.jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            continue
        interp = cv2.INTER_CUBIC if max(raw.shape[:2]) < tile_px else cv2.INTER_AREA
        left_panel = cv2.resize(raw, (tile_px, tile_px), interpolation=interp)
        clahe_tile = preprocess_raw_crop_to_tile(raw, size=tile_px)

        # Green border on enhanced tile when strict raise frame (matches label_hand_bursts legend)
        border_col = (34, 197, 94) if f.strict else (100, 116, 139)
        cv2.rectangle(clahe_tile, (0, 0), (tile_px - 1, tile_px - 1), border_col, 3)

        canvas = np.full((canvas_h, canvas_w, 3), 15, dtype=np.uint8)
        canvas[:tile_px, :tile_px] = left_panel
        canvas[:tile_px, tile_px + gap :] = clahe_tile

        label_txt = f"f{idx + 1}/{n}  +{f.t - t0:.2f}s  ({f.arm})"
        cv2.putText(
            canvas,
            label_txt,
            (8, tile_px + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        pil_frames.append(Image.fromarray(rgb).convert("P", palette=Image.ADAPTIVE, colors=128))

    if not pil_frames:
        return False
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    dur_ms = max(80, round(1000.0 / max(1.0, fps)))
    # Hold the final frame slightly longer for easier counting before loop repeats
    durations = [dur_ms] * len(pil_frames)
    durations[-1] = dur_ms * 3
    pil_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return True


def materialize_active_queue(
    selected: list[BurstCandidate],
    out_dir: Path,
    summary_path: Path,
    *,
    render_gifs: bool = True,
) -> dict[str, Any]:
    """Writes `crops_meta.jsonl`, `raw/<match_id>/*.jpg`, `gifs/*.gif`, `priority.json`, and summary JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_root = out_dir / "raw"
    gifs_root = out_dir / "gifs"
    raw_root.mkdir(parents=True, exist_ok=True)
    gifs_root.mkdir(parents=True, exist_ok=True)

    win_counter: Counter[str] = Counter()
    meta_lines: list[str] = []
    priority_ids: list[str] = []
    queue_entries: list[dict[str, Any]] = []
    n_gifs = 0
    total_frames = 0

    for b in selected:
        widx = win_counter[b.match_id]
        win_counter[b.match_id] += 1
        bid = f"{b.match_id}@{widx}@{b.arm}@{b.frames[0].t:.2f}"
        sid = sample_id_for_burst(bid)
        priority_ids.append(bid)

        ev = b.aligned_highval_event if (b.priority_tier == "P1" and b.aligned_highval_event is not None) else b.aligned_event
        hud_t = float(ev["hud_t"]) if ev is not None else None
        win_val = int(ev.get("value") or 0) if (ev is not None and ev.get("kind") == "points") else 0

        match_raw_dir = raw_root / b.match_id
        match_raw_dir.mkdir(parents=True, exist_ok=True)

        for fi, f in enumerate(b.frames):
            fname = f"{b.match_id}_w{widx:02d}_{f.t:08.2f}_{b.arm}_f{fi:02d}.jpg"
            (match_raw_dir / fname).write_bytes(f.jpeg_bytes)
            rec = {
                "kind": "crop",
                "match_id": b.match_id,
                "event_id": b.tournament,
                "video_id": b.video_id,
                "family": b.hud_family,
                "file": fname,
                "t": round(float(f.t), 3),
                "win_idx": widx,
                "win_type": b.subtier or b.priority_tier.lower(),
                "win_value": win_val,
                "hud_t": round(hud_t, 2) if hud_t is not None else None,
                "rel_t": round(float(f.t - hud_t), 2) if hud_t is not None else None,
                "arm": b.arm,
                "wr_up": round(float(f.wr_up), 3),
                "crop_px": int(f.crop_px),
                "sharp": round(float(f.sharp), 2),
                "black_frac": round(float(f.black_frac), 4),
                "strict": bool(f.strict),
                "priority_tier": b.priority_tier,
                "p_points": round(b.p_points, 4),
                "pred_signal": b.pred_signal,
                "pred_value": b.pred_value,
                "val_conf": round(b.val_conf, 4),
            }
            meta_lines.append(json.dumps(rec))
            total_frames += 1

        gif_ok = False
        if render_gifs:
            gif_ok = render_burst_gif(b.frames, gifs_root / f"{safe_burst_id(bid)}.gif")
            if gif_ok:
                n_gifs += 1

        queue_entries.append(
            {
                "burst_id": bid,
                "sample_id": sid,
                "priority_tier": b.priority_tier,
                "subtier": b.subtier,
                "roi_score": b.roi_score,
                "match_id": b.match_id,
                "tournament": b.tournament,
                "arm": b.arm,
                "t0": round(b.t0, 2),
                "t1": round(b.t1, 2),
                "n_frames": len(b.frames),
                "hud_event_kind": ev.get("kind") if ev is not None else None,
                "hud_value": win_val if ev is not None else None,
                "rel_t": round(float(b.t_mid - hud_t), 2) if hud_t is not None else None,
                "total_match_points": b.total_match_points,
                "p_points": round(b.p_points, 4),
                "p_adv": round(b.p_adv, 4),
                "p_other": round(b.p_other, 4),
                "pred_signal": b.pred_signal,
                "pred_value": b.pred_value,
                "val_conf": round(b.val_conf, 4),
                "pv": [round(float(x), 4) for x in b.pv],
                "has_gif": gif_ok,
            }
        )

    (out_dir / "crops_meta.jsonl").write_text("\n".join(meta_lines) + ("\n" if meta_lines else ""), encoding="utf-8")
    (out_dir / "priority.json").write_text(json.dumps(priority_ids, indent=2) + "\n", encoding="utf-8")

    summary: dict[str, Any] = {
        "source_dataset": str(DEFAULT_DATASET.relative_to(REPO_ROOT)),
        "crops_dir": str(out_dir.relative_to(REPO_ROOT)) if out_dir.is_relative_to(REPO_ROOT) else str(out_dir),
        "total_bursts": len(selected),
        "total_frames": total_frames,
        "gifs_rendered": n_gifs,
        "unique_matches": len({b.match_id for b in selected}),
        "unique_tournaments": len({b.tournament for b in selected}),
        "counts_by_priority": dict(Counter(b.priority_tier for b in selected)),
        "counts_by_subtier": dict(Counter(b.subtier for b in selected)),
        "counts_by_tournament": dict(Counter(b.tournament for b in selected).most_common()),
        "counts_by_pred_signal": dict(Counter(b.pred_signal for b in selected)),
        "counts_by_pred_value": dict(Counter(str(b.pred_value) for b in selected)),
        "counts_by_hud_value": dict(Counter(str(e["hud_value"]) for e in queue_entries)),
        "label_command": (
            ".venv/bin/python scripts/label_hand_bursts.py "
            "--crops data/runtime/hand_crops/train_v1_active_queue "
            "--priority data/runtime/hand_crops/train_v1_active_queue/priority.json"
        ),
        "queue_entries": queue_entries,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Build focused ~150-burst active-learning queue from rescored train_v1 bouts")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    ap.add_argument("--raw-cache-dir", type=Path, required=True, help="Dir containing hudmask_v2/<match_id>/features.npz")
    ap.add_argument("--overlay-dir", type=Path, required=True, help="Dir containing hudmask_v2/<match_id>.npz")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY_OUT)
    ap.add_argument("--p1-quota", type=int, default=75)
    ap.add_argument("--p2-quota", type=int, default=50)
    ap.add_argument("--p3-quota", type=int, default=25)
    ap.add_argument("--no-gifs", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    validate_non_heldout(args.dataset, rows)

    events_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line in args.events.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ev = json.loads(line)
            events_by_mid[str(ev["match_id"])].append(ev)

    all_candidates: list[BurstCandidate] = []
    bouts_scanned = 0
    for row in rows:
        mid = str(row["match_id"])
        raw_npz: Path | None = None
        ov_npz: Path | None = None
        for mv in ("hudmask_v2", "hudmask_v1"):
            cand_raw = args.raw_cache_dir / mv / mid / "features.npz"
            cand_ov = args.overlay_dir / mv / f"{mid}.npz"
            if cand_raw.is_file() and cand_ov.is_file():
                raw_npz, ov_npz = cand_raw, cand_ov
                break
        if raw_npz is None or ov_npz is None:
            print(f"WARNING: missing raw/overlay npz for {mid}", flush=True)
            continue
        cands = extract_burst_candidates_for_bout(row, raw_npz, ov_npz, events_by_mid.get(mid, []))
        all_candidates.extend(cands)
        bouts_scanned += 1

    print(f"Scanned {bouts_scanned}/{len(rows)} bouts -> {len(all_candidates)} candidate bursts", flush=True)
    selected = select_active_queue(
        all_candidates,
        p1_quota=args.p1_quota,
        p2_quota=args.p2_quota,
        p3_quota=args.p3_quota,
    )
    summary = materialize_active_queue(
        selected,
        args.out_dir,
        args.summary_out,
        render_gifs=not args.no_gifs,
    )
    print(
        f"Queue ready: {summary['total_bursts']} bursts ({summary['counts_by_priority']}), "
        f"{summary['total_frames']} frames, {summary['gifs_rendered']} GIFs across "
        f"{summary['unique_matches']} matches and {summary['unique_tournaments']} tournaments.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
