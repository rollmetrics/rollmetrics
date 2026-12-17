#!/usr/bin/env python3
"""Pillar 1: Blind-Referee Athlete-Transition Verifier via gemini-4-neon (4 fps HTTP-Range).

Detects strictly causal BLIND_REF_TRANSITION windows where:
  1. The referee is missing, edge-sliced, top-border clipped, or ground-athlete hallucinated.
  2. Sprint 2's ref-blind position timeline detects a 3.0s-stabilized scoring transition.
  3. No counted on-camera referee scoring event exists in [t_trans - 25s, t_trans + 20s].

Verifies each candidate with a 16s 4 fps zoomed athlete-pair + full-mat masked clip (-an).
Hard Invariants:
  - 0 Heldout-103 and 0 quarantined match access.
  - 0 Dev-Val-87 per-match logging or printing.
  - 100% masked GCS MP4s, temp files and Gemini Files deleted in finally:.
  - Thread-safe UnifiedCycleBudgetGuard enforcing <= $4.50 Pillar 1 cap (<= $10.00 cumulative).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from google import genai
from google.genai import types

SPRINT3_DIR = Path(__file__).resolve().parent
UNIFORM_DIR = SPRINT3_DIR.parent
for _p in (SPRINT3_DIR, UNIFORM_DIR / "phase2_sprint1_full_signals", UNIFORM_DIR / "phase2_sprint2_position_map"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import assert_masked_uri, err_best_pair
from common_sprint3 import (
    FX4_LOCAL_DIR,
    UnifiedCycleBudgetGuard,
    get_model_rates,
    load_all_cached_409,
    load_sprint3_split,
)
from extract_athlete_crops import build_athlete_pair_tracks
from rollmetrics.config import get_settings
from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import extract_interaction_text
from rollmetrics.video.cv_neon_hybrid import (
    _TERMINAL_POLL_STATUSES,
    _atomic_write_json,
    _call_with_retries,
    _interaction_field,
    _upload_wait_active,
    download_masked_gcs_video,
)
from stage3_full_signal_neon_var import mask_ending_banner_pixel_adaptive
from step3_adaptive_zoom_v3 import NeonServiceTierTracker
from step6_micro_var_v4 import GcsTokenCache, _decode_clip_frames_pipe, gcs_https_url
from step7_blowout_runner import extract_detailed_usage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("google_genai").setLevel(logging.WARNING)
logger = logging.getLogger("stage1_blind_ref_neon")

MODEL_NAME = "gemini-4-neon"
CACHE_DIR = SPRINT3_DIR / "cache_blind_ref_neon"
SMOKE_DIR = SPRINT3_DIR / "smoke_blind_ref_train322"
_RENDER_SEM = threading.Semaphore(4)

BLIND_REF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "new_uncounted_score_confirmed": {"type": "boolean"},
        "event_type": {
            "type": "string",
            "enum": [
                "takedown",
                "sweep",
                "guard_pass",
                "knee_on_belly",
                "mount",
                "back_control",
                "none",
            ],
        },
        "points": {"type": "integer", "enum": [0, 2, 3, 4]},
        "stabilized_3s_in_bounds": {"type": "boolean"},
        "already_in_position_before_clip": {"type": "boolean"},
        "referee_visible_signaling_here": {"type": "boolean"},
        "scorer_side": {"type": "string", "enum": ["A", "B", "unclear"]},
        "scorer_gi_desc": {"type": "string"},
        "confidence": {"type": "number"},
        "evidence": {"type": "string"},
    },
    "required": [
        "new_uncounted_score_confirmed",
        "event_type",
        "points",
        "stabilized_3s_in_bounds",
        "already_in_position_before_clip",
        "referee_visible_signaling_here",
        "scorer_side",
        "scorer_gi_desc",
        "confidence",
        "evidence",
    ],
}


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    ba = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1.0, aa + ba - inter)


def _valid_box(b: np.ndarray) -> bool:
    return (
        b.shape == (4,)
        and bool(np.all(np.isfinite(b)))
        and float(b[2] - b[0]) > 5.0
        and float(b[3] - b[1]) > 5.0
    )


def compute_blind_ref_flags(mid: str) -> tuple[np.ndarray, np.ndarray]:
    """Computes strictly causal per-frame blind-referee booleans from local fx4 features."""
    fx = np.load(FX4_LOCAL_DIR / mid / "features.npz", allow_pickle=False)
    meta = json.loads(bytes(fx["meta_json"]).decode("utf-8"))
    fh, fw = float(meta["frame_hw"][0]), float(meta["frame_hw"][1])
    t = np.asarray(fx["t"], dtype=np.float64)
    rb = np.asarray(fx["ref_box"], dtype=np.float32)
    ab = np.asarray(fx["ath_box"], dtype=np.float32)

    n = len(t)
    blind = np.zeros(n, dtype=bool)
    for i in range(n):
        r = rb[i]
        if not _valid_box(r):
            blind[i] = True
            continue
        x1, y1, x2, y2 = float(r[0]), float(r[1]), float(r[2]), float(r[3])
        rw, rh = x2 - x1, y2 - y1
        if x1 <= 8.0 or x2 >= fw - 8.0:
            blind[i] = True
            continue
        if y1 <= 20.0 and rh >= 0.70 * fh:
            blind[i] = True
            continue
        if rw / max(1.0, rh) > 1.05:
            b0, b1 = ab[i, 0], ab[i, 1]
            v0, v1 = _valid_box(b0), _valid_box(b1)
            if v0 or v1:
                if v0 and v1:
                    u = np.array(
                        [min(b0[0], b1[0]), min(b0[1], b1[1]), max(b0[2], b1[2]), max(b0[3], b1[3])],
                        dtype=np.float32,
                    )
                else:
                    u = b0 if v0 else b1
                if _box_iou(r, u) >= 0.35:
                    blind[i] = True
                    continue
    return t, blind


def counted_oncam_events(mid: str, caches: dict[str, Any]) -> list[dict[str, Any]]:
    """Returns counted on-camera referee scoring events from the witness matching pts_vlm_3w."""
    pa, pb = caches["signals"][mid]["pts_vlm_3w"]
    tot_p = int(pa) + int(pb)
    docs = []
    for k in ("step7_docs", "step6_docs", "step4_docs", "zoom_docs"):
        d = caches[k].get(mid)
        if d is not None:
            docs.append(d)
    chosen = None
    for d in docs:
        if int(d.get("points_a", -1)) + int(d.get("points_b", -1)) == tot_p:
            chosen = d
            break
    if chosen is None and docs:
        chosen = min(
            docs,
            key=lambda x: abs((int(x.get("points_a", 0)) + int(x.get("points_b", 0))) - tot_p),
        )
    if not chosen:
        return []
    out = []
    for ev in chosen.get("events") or []:
        pts = int(ev.get("points", 0) or 0)
        if pts in (2, 3, 4) and ev.get("timestamp_sec") is not None:
            out.append(
                {
                    "timestamp_sec": float(ev["timestamp_sec"]),
                    "points": pts,
                    "athlete": str(ev.get("athlete") or "unclear"),
                    "event_type": str(ev.get("event_type") or ""),
                    "evidence": str(ev.get("position_transition") or ev.get("evidence") or "")[:140],
                }
            )
    return sorted(out, key=lambda x: x["timestamp_sec"])


def detect_blind_ref_candidates(
    mid: str,
    caches: dict[str, Any],
    *,
    min_blind_frac: float = 0.45,
    min_run_sec: float = 4.0,
) -> list[dict[str, Any]]:
    """Finds causal BLIND_REF_TRANSITION windows for one match (0 GT, identical across splits)."""
    t_fx, blind = compute_blind_ref_flags(mid)
    oncam = counted_oncam_events(mid, caches)
    oncam_ts = [e["timestamp_sec"] for e in oncam]
    tl = caches["s2_timelines"][mid]
    cands: list[dict[str, Any]] = []

    for tr in tl.get("scoring_transitions") or []:
        if int(tr.get("awarded_pts", 0)) <= 0:
            continue
        t0 = float(tr["t_sec"])
        te = float(tr.get("t_end", t0 + float(tr.get("hold_dur_sec", 3.0))))
        # Bidirectional exclusion around counted on-camera scoring events
        if any((t0 - 25.0) <= ot <= (t0 + 20.0) for ot in oncam_ts):
            continue
        mw = (t_fx >= t0 - 2.0) & (t_fx <= min(te + 6.0, t0 + 22.0))
        if not np.any(mw):
            continue
        bf = float(blind[mw].mean())
        bw = blind[mw]
        tw = t_fx[mw]
        max_run = 0.0
        cur_start: float | None = None
        for idx_b, is_b in enumerate(bw):
            if is_b:
                if cur_start is None:
                    cur_start = float(tw[idx_b])
                max_run = max(max_run, float(tw[idx_b]) - cur_start)
            else:
                cur_start = None
        if bf >= min_blind_frac and max_run >= min_run_sec:
            # Avoid duplicate clips within 18s
            if any(abs(t0 - c["t_trans"]) <= 18.0 for c in cands):
                continue
            cands.append(
                {
                    "match_id": mid,
                    "t_trans": round(t0, 2),
                    "t_end": round(te, 2),
                    "s2_kind": str(tr["kind"]),
                    "s2_pts": int(tr["awarded_pts"]),
                    "s2_actor_dark_light": str(tr.get("actor") or "A"),
                    "s2_hold_sec": round(float(tr.get("hold_dur_sec", 3.0)), 2),
                    "s2_conf": round(float(tr.get("confidence", 0.0)), 4),
                    "blind_frac": round(bf, 4),
                    "max_blind_run_sec": round(max_run, 2),
                    "oncam_events": oncam,
                }
            )
    return cands[:2]


def _clamp_square_crop(
    box: np.ndarray,
    fw: int,
    fh: int,
    pad_scale: float = 1.45,
) -> tuple[int, int, int, int]:
    cx = 0.5 * float(box[0] + box[2])
    cy = 0.5 * float(box[1] + box[3])
    bw = max(80.0, float(box[2] - box[0]))
    bh = max(80.0, float(box[3] - box[1]))
    side = min(float(min(fw, fh)), max(bw, bh) * pad_scale)
    side = max(side, 0.34 * float(min(fw, fh)))
    x0 = round(float(np.clip(cx - 0.5 * side, 0.0, max(0.0, fw - side))))
    y0 = round(float(np.clip(cy - 0.5 * side, 0.0, max(0.0, fh - side))))
    x1 = min(fw, x0 + round(side))
    y1 = min(fh, y0 + round(side))
    return x0, y0, max(x0 + 16, x1), max(y0 + 16, y1)


def render_athlete_transition_clip(
    safe_uri: str,
    dest_mp4: Path,
    tmp_dir: Path,
    mid: str,
    t_trans: float,
    dur_match: float,
    token_cache: GcsTokenCache,
    *,
    decode_fps: float = 4.0,
    smoke_save_dir: Path | None = None,
    smoke_prefix: str = "",
) -> dict[str, Any]:
    """Renders a 16s 4 fps split-screen clip (zoomed athlete-pair left + full masked mat right)."""
    t_r0 = time.perf_counter()
    fx = np.load(FX4_LOCAL_DIR / mid / "features.npz", allow_pickle=False)
    tracks = build_athlete_pair_tracks(fx)
    fh, fw = tracks["frame_hw"]
    fx_t = tracks["t"]
    smooth_u = tracks["smooth_union"]

    w0 = max(0.0, float(t_trans) - 10.0)
    w1 = min(float(dur_match), float(t_trans) + 6.0)
    clip_dur = max(4.0, w1 - w0)
    near_end = w1 >= float(dur_match) - 20.0

    https_url = gcs_https_url(safe_uri)
    io_mode = "http_range"
    fallback_dl: Path | None = None

    frames = None
    for attempt in range(2):
        tok = token_cache.get(force_refresh=(attempt > 0))
        frames = _decode_clip_frames_pipe(
            https_url,
            w0,
            clip_dur,
            fw,
            fh,
            decode_fps=round(decode_fps),
            bearer_token=tok,
        )
        if frames is not None and len(frames) >= 6:
            break
        frames = None

    if frames is None:
        fallback_dl = tmp_dir / "masked_fallback.mp4"
        download_masked_gcs_video(safe_uri, fallback_dl)
        io_mode = "gcs_download_fallback"
        frames = _decode_clip_frames_pipe(
            str(fallback_dl), w0, clip_dur, fw, fh, decode_fps=round(decode_fps)
        )
        if not frames:
            raise RuntimeError(f"Failed to decode transition clip for {mid}")

    out_h = 480
    left_w = 480
    right_w = 480
    out_w = left_w + right_w

    enc_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{decode_fps:.2f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        str(dest_mp4),
    ]
    proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    written = 0
    try:
        save_indices = {max(0, len(frames) // 4), max(0, (3 * len(frames)) // 4)}
        for idx, frm in enumerate(frames):
            if near_end:
                frm = mask_ending_banner_pixel_adaptive(frm)
            cur_t = w0 + idx / float(decode_fps)
            j = int(np.argmin(np.abs(fx_t - cur_t)))
            x0, y0, x1, y1 = _clamp_square_crop(smooth_u[j], fw, fh, pad_scale=1.45)
            crop = frm[y0:y1, x0:x1]
            left = cv2.resize(crop, (left_w, out_h), interpolation=cv2.INTER_CUBIC)
            right = cv2.resize(frm, (right_w, out_h), interpolation=cv2.INTER_AREA)
            comp = np.hstack([left, right])
            cv2.rectangle(comp, (0, out_h - 28), (out_w - 1, out_h - 1), (12, 16, 22), -1)
            cv2.line(comp, (left_w, 0), (left_w, out_h - 1), (45, 55, 70), 2)
            cv2.putText(
                comp,
                f"ZOOM ATHLETES | t={cur_t:.1f}s",
                (10, out_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (140, 240, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                comp,
                f"FULL MASKED MAT | target={t_trans:.1f}s",
                (left_w + 10, out_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            proc.stdin.write(comp.tobytes())
            written += 1
            if smoke_save_dir is not None and idx in save_indices:
                smoke_save_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(smoke_save_dir / f"{smoke_prefix}_f{idx}.jpg"), comp)
    finally:
        proc.stdin.close()
        rc = proc.wait()
        if fallback_dl is not None:
            with contextlib.suppress(OSError):
                fallback_dl.unlink(missing_ok=True)
        if rc != 0:
            raise RuntimeError(f"ffmpeg encode failed (rc={rc})")

    return {
        "io_mode": io_mode,
        "w0": round(w0, 2),
        "w1": round(w1, 2),
        "n_frames": written,
        "render_sec": round(time.perf_counter() - t_r0, 2),
        "video_bytes": int(dest_mp4.stat().st_size) if dest_mp4.is_file() else 0,
    }


def _poll_interaction(raw_client: Any, inter_obj: Any, *, tier_try: str, timeout_sec: float) -> Any:
    iid = str(_interaction_field(inter_obj, "id") or "").strip()
    status = str(_interaction_field(inter_obj, "status") or "").strip().lower()
    t0 = time.perf_counter()
    inter = inter_obj
    poll_dt = 4.0 if tier_try == "flex" else 2.5
    while status and status != "completed" and iid:
        if status in _TERMINAL_POLL_STATUSES or status == "incomplete":
            err = _interaction_field(inter, "error")
            raise RuntimeError(f"Interaction {iid} ({tier_try}) ended with status={status}: {err}")
        if time.perf_counter() - t0 > timeout_sec:
            with contextlib.suppress(Exception):
                raw_client.interactions.cancel(id=iid)
            raise TimeoutError(f"Interaction {iid} ({tier_try}) timed out after {timeout_sec:.0f}s")
        time.sleep(poll_dt)
        inter = _call_with_retries(lambda _id=iid: raw_client.interactions.get(id=_id))
        status = str(_interaction_field(inter, "status") or "").strip().lower()
    if status != "completed":
        err = _interaction_field(inter, "error")
        raise RuntimeError(f"Interaction {iid} ({tier_try}) ended with status={status}: {err}")
    return inter


def build_blind_ref_prompt(cand: dict[str, Any], rec: dict[str, Any], sig: dict[str, Any]) -> str:
    oncam = cand.get("oncam_events") or []
    if oncam:
        oncam_txt = "\n".join(
            f"  - t={e['timestamp_sec']:.1f}s: +{e['points']} pts Athlete {e['athlete']} ({e['event_type']}) {e['evidence']}"
            for e in oncam
        )
    else:
        oncam_txt = "  - None counted on camera yet (0-0 so far)."
    pa, pb = sig["pts_vlm_3w"]
    arm_arm = str((sig.get("polarity") or {}).get("armband_arm") or "unknown")
    return (
        "You are an elite IBJJF Black-Belt Referee auditing a 16-second 4 fps clip from a BJJ match "
        "during a window where the center referee was off-camera, edge-clipped, or occluded.\n"
        "Left pane = zoomed pair of athletes. Right pane = full masked mat view. Scoreboards are masked.\n"
        f"Division: {rec.get('uniform', 'gi')} / {rec.get('belt', 'unknown')} belt / {rec.get('age_group', 'adult')}.\n"
        f"Base on-camera score already counted in this match: Athlete A (Armband) = {pa}, Athlete B (No-Armband) = {pb}.\n"
        f"Known referee wristband arm: {arm_arm}.\n"
        f"On-camera scoring events ALREADY counted (do NOT double-count these):\n{oncam_txt}\n\n"
        f"Automated position map flagged a possible uncounted {cand['s2_kind']} (+{cand['s2_pts']} pts) "
        f"near t={cand['t_trans']:.1f}s.\n"
        "Strict IBJJF audit rules:\n"
        "1. Confirm `new_uncounted_score_confirmed=true` ONLY if you clearly observe a BRAND NEW IBJJF "
        "scoring transition initiated and completed inside this clip, stabilized for >= 3.0 seconds INSIDE "
        "mat bounds, before any match stoppage:\n"
        "   - Takedown (+2): starts standing, ends cleanly on top for >= 3.0s (a guard pull is 0 pts!).\n"
        "   - Sweep (+2): bottom guard player reverses to top position and stabilizes >= 3.0s.\n"
        "   - Guard Pass (+3): top player clearly passes opponent's legs/guard into side control, north-south, "
        "knee on belly, or mount and stabilizes >= 3.0s.\n"
        "   - Knee on Belly (+2): knee clearly planted on opponent's belly/chest, far foot posted, held >= 3.0s.\n"
        "   - Mount (+4): top player gets both knees/feet straddling opponent's torso (or technical S-mount), held >= 3.0s.\n"
        "   - Back Control (+4): attacker behind opponent with BOTH hooks inside thighs or full body triangle, held >= 3.0s.\n"
        "2. Set `new_uncounted_score_confirmed=false` and `points=0` if:\n"
        "   - Athletes were ALREADY in that top/dominant position at the very start of the clip (`already_in_position_before_clip=true`),\n"
        "   - It was a guard pull, scramble without 3.0s control, or out of bounds,\n"
        "   - The match had already ended or reset, OR\n"
        "   - You are unsure (when in doubt, return false and 0 pts; false positives hurt more than misses!).\n"
        "3. Identify `scorer_side` ('A' = armband side, 'B' = no-armband side, or 'unclear') using any "
        "visible green/yellow belt/ankle band or matching the gi description from the already-counted events above.\n"
        "Return ONLY valid JSON matching the exact schema."
    )


def verify_one_candidate(
    cand: dict[str, Any],
    rec: dict[str, Any],
    sig: dict[str, Any],
    *,
    split_v2: str,
    heldout_ids: set[str],
    quarantined_ids: set[str],
    raw_client: Any,
    token_cache: GcsTokenCache,
    neon_tier: NeonServiceTierTracker,
    guard: UnifiedCycleBudgetGuard,
    tag: str,
    save_smoke_frames: bool = False,
) -> dict[str, Any]:
    mid = str(cand["match_id"])
    t_tr = float(cand["t_trans"])
    safe_uri = assert_masked_uri(str(rec.get("gcs_masked_uri") or ""), mid, heldout_ids, quarantined_ids)
    cache_key = f"{mid}__t{round(t_tr):04d}"
    cache_path = CACHE_DIR / f"{cache_key}.json"
    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        d["from_cache"] = True
        return d

    in_rate, out_rate = get_model_rates(MODEL_NAME)
    est_in = 64.0 * 285.0 + 1800.0
    reserve_usd = max(0.05, 0.70 * ((est_in / 1e6) * in_rate + (1800.0 / 1e6) * out_rate))
    res_amt = guard.reserve(reserve_usd)
    released = False
    t_m0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"rm_br_{mid[:10]}_") as td:
        tmp_dir = Path(td)
        clip_path = tmp_dir / "blind_ref_4fps.mp4"
        up_name = ""
        try:
            with _RENDER_SEM:
                vmeta = render_athlete_transition_clip(
                    safe_uri,
                    clip_path,
                    tmp_dir,
                    mid,
                    t_tr,
                    float(rec.get("duration_sec") or sig.get("duration_sec") or 300.0),
                    token_cache,
                    decode_fps=4.0,
                    smoke_save_dir=(SMOKE_DIR if (save_smoke_frames and split_v2 == "train_322") else None),
                    smoke_prefix=cache_key,
                )

            uploaded = _upload_wait_active(raw_client, clip_path)
            up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
            up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

            prompt = build_blind_ref_prompt(cand, rec, sig)
            video_input = {
                "type": "video",
                "uri": up_uri,
                "mime_type": "video/mp4",
                "processing": {"fps": 4.0, "content_layers": ["frames"]},
                "resolution": "high",
            }
            base_kwargs: dict[str, Any] = {
                "model": MODEL_NAME,
                "input": [video_input, {"type": "text", "text": prompt}],
                "generation_config": {
                    "temperature": 0.1,
                    "thinking_level": "low",
                    "max_output_tokens": 4096,
                },
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": BLIND_REF_SCHEMA,
                },
                "background": True,
            }

            cur_t = neon_tier.current_tier()
            tiers_plan: tuple[str, ...] = ("flex", "standard") if cur_t == "flex" else ("standard",)
            inter = None
            actual_tier = "standard"
            last_exc: Exception | None = None
            t_api0 = time.perf_counter()

            for tier_try in tiers_plan:
                call_kw = dict(base_kwargs)
                if tier_try == "flex":
                    call_kw["service_tier"] = "flex"
                try:
                    inter_obj = _call_with_retries(lambda _kw=call_kw: raw_client.interactions.create(**_kw))
                    inter = _poll_interaction(
                        raw_client,
                        inter_obj,
                        tier_try=tier_try,
                        timeout_sec=300.0 if tier_try == "flex" else 400.0,
                    )
                    actual_tier = tier_try
                    if tier_try == "flex":
                        neon_tier.report_flex_success()
                    break
                except Exception as exc:
                    last_exc = exc
                    if tier_try == "flex":
                        msg_l = str(exc).lower()
                        hard = any(k in msg_l for k in ("503", "unavailable", "exhausted", "400"))
                        neon_tier.report_flex_failure(f"blind_ref: {type(exc).__name__}", hard_error=hard)
                        continue
                    raise

            if inter is None:
                assert last_exc is not None
                raise last_exc

            api_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
            parsed = parse_json_lenient(extract_interaction_text(inter))
            if not isinstance(parsed, dict):
                parsed = {}
            usage = extract_detailed_usage(inter)
            cost_usd = guard.record_call(
                model=MODEL_NAME,
                input_tokens=int(usage["billable_input_tokens"]),
                output_tokens=int(usage["total_output_tokens"]),
                thought_tokens=int(usage["total_thought_tokens"]),
                service_tier=actual_tier,
                tag=tag,
                split_v2=split_v2,
                reserved_usd=res_amt,
            )
            released = True

            res = {
                "cache_key": cache_key,
                "match_id": mid,
                "split_v2": split_v2,
                "t_trans": t_tr,
                "candidate": {k: v for k, v in cand.items() if k != "oncam_events"},
                "video_meta": vmeta,
                "model": MODEL_NAME,
                "service_tier": actual_tier,
                "api_latency_ms": api_ms,
                "wall_ms": round((time.perf_counter() - t_m0) * 1000.0, 1),
                "usage": usage,
                "pricing_table_cost_usd": cost_usd,
                "new_uncounted_score_confirmed": bool(parsed.get("new_uncounted_score_confirmed", False)),
                "event_type": str(parsed.get("event_type") or "none"),
                "points": int(parsed.get("points", 0) or 0),
                "stabilized_3s_in_bounds": bool(parsed.get("stabilized_3s_in_bounds", False)),
                "already_in_position_before_clip": bool(parsed.get("already_in_position_before_clip", False)),
                "referee_visible_signaling_here": bool(parsed.get("referee_visible_signaling_here", False)),
                "scorer_side": str(parsed.get("scorer_side") or "unclear"),
                "scorer_gi_desc": str(parsed.get("scorer_gi_desc") or ""),
                "confidence": float(parsed.get("confidence", 0.0) or 0.0),
                "evidence": str(parsed.get("evidence") or ""),
                "from_cache": False,
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(cache_path, res)
            return res
        finally:
            if not released:
                guard.release(res_amt)
            if up_name:
                with contextlib.suppress(Exception):
                    raw_client.files.delete(name=up_name)
            with contextlib.suppress(OSError):
                clip_path.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "scale"), required=True)
    ap.add_argument("--max-budget", type=float, default=4.50)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    sp = load_sprint3_split()
    gold = sp["gold_by_id"]
    train_set = sp["train_set"]
    heldout_ids = sp["heldout_ids"]
    quarantined_ids = sp["quarantined_ids"]
    caches = load_all_cached_409(sp)

    settings = get_settings()
    raw_client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    token_cache = GcsTokenCache()
    neon_tier = NeonServiceTierTracker(raw_client)
    guard = UnifiedCycleBudgetGuard(max_budget_usd=min(args.max_budget, 4.50))

    if args.mode == "smoke":
        # 5 Train-322 smoke matches including 6v2DdMcGJ-E_16114 and 1TXZKaNWtHE_06454 plus negative control
        smoke_specs: list[tuple[str, float | None]] = [
            ("trn_smoothcomp_sauev_6v2DdMcGJ-E_16114", None),
            ("fac_ibjjf_hud_1TXZKaNWtHE_06454", 229.5),
            ("fac_ibjjf_hud_1TXZKaNWtHE_06754", None),
            ("fac_cbjj_hud_chfbGb6-kEg_02854", None),
            ("fac_cbjj_hud_KferX2roQCo_13766", None),
        ]
        tasks: list[dict[str, Any]] = []
        for mid, force_t in smoke_specs:
            assert mid in train_set, f"Smoke match must be in Train-322: {mid}"
            cands = detect_blind_ref_candidates(mid, caches)
            if cands:
                tasks.append(cands[0])
            elif force_t is not None:
                # For 1TXZKaNWtHE_06454, check its unmatched S2 transition explicitly in smoke
                tl = caches["s2_timelines"][mid]
                trs = [tr for tr in (tl.get("scoring_transitions") or []) if int(tr.get("awarded_pts", 0)) > 0]
                tr = min(trs, key=lambda x: abs(float(x["t_sec"]) - force_t))
                tasks.append(
                    {
                        "match_id": mid,
                        "t_trans": round(float(tr["t_sec"]), 2),
                        "t_end": round(float(tr.get("t_end", tr["t_sec"])), 2),
                        "s2_kind": str(tr["kind"]),
                        "s2_pts": int(tr["awarded_pts"]),
                        "s2_actor_dark_light": str(tr.get("actor") or "A"),
                        "s2_hold_sec": round(float(tr.get("hold_dur_sec", 3.0)), 2),
                        "s2_conf": round(float(tr.get("confidence", 0.0)), 4),
                        "blind_frac": 0.0,
                        "max_blind_run_sec": 0.0,
                        "oncam_events": counted_oncam_events(mid, caches),
                    }
                )

        logger.info("Running 5-match Train-322 Blind-Ref smoke test (cap <= $0.60)...")
        smoke_guard = UnifiedCycleBudgetGuard(max_budget_usd=min(0.60 + guard.spent_pricing_table_usd, 4.50))
        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=min(3, len(tasks))) as pool:
            futs = [
                pool.submit(
                    verify_one_candidate,
                    c,
                    gold[c["match_id"]],
                    caches["signals"][c["match_id"]],
                    split_v2="train_322",
                    heldout_ids=heldout_ids,
                    quarantined_ids=quarantined_ids,
                    raw_client=raw_client,
                    token_cache=token_cache,
                    neon_tier=neon_tier,
                    guard=smoke_guard,
                    tag="pillar1_blind_ref_smoke",
                    save_smoke_frames=True,
                )
                for c in tasks
            ]
            for fut in as_completed(futs):
                results.append(fut.result())

        wins = losses = ties = 0
        costs = []
        print("\n=== PILLAR 1 SMOKE RESULTS (Train-322 ONLY) ===")
        for r in sorted(results, key=lambda x: x["match_id"]):
            mid = r["match_id"]
            g = gold[mid]
            pa, pb = caches["signals"][mid]["pts_vlm_3w"]
            ga, gb = int(g["final_points_a"]), int(g["final_points_b"])
            eb_before = err_best_pair(pa, pb, ga, gb)
            add_pts = int(r["points"]) if (r["new_uncounted_score_confirmed"] and r["stabilized_3s_in_bounds"] and not r["already_in_position_before_clip"] and r["confidence"] >= 0.70) else 0
            na, nb = pa, pb
            if add_pts > 0:
                if r["scorer_side"] == "A":
                    na += add_pts
                elif r["scorer_side"] == "B":
                    nb += add_pts
                else:
                    if pa >= pb:
                        na += add_pts
                    else:
                        nb += add_pts
            eb_after = err_best_pair(na, nb, ga, gb)
            if eb_after < eb_before:
                wins += 1
            elif eb_after > eb_before:
                losses += 1
            else:
                ties += 1
            costs.append(float(r["pricing_table_cost_usd"]))
            print(
                f"  {mid} t={r['t_trans']:5.1f}s gold=({ga},{gb}) before=({pa},{pb}) after=({na},{nb}) "
                f"eb:{eb_before:.1f}->{eb_after:.1f} conf={r['confidence']:.2f} "
                f"confirmed={r['new_uncounted_score_confirmed']} +{r['points']}({r['event_type']},side={r['scorer_side']}) "
                f"cost=${r['pricing_table_cost_usd']:.4f} | {r['evidence'][:95]}"
            )
        mean_cost = float(np.mean(costs)) if costs else 0.0
        print(f"\nSmoke Summary: W={wins} T={ties} L={losses} | mean_cost=${mean_cost:.4f}/call | total=${sum(costs):.4f}")
        print(f"Smoke Gate (W > L and <= $0.08/call): {'PASS' if (wins > losses and mean_cost <= 0.08) else 'CHECK'}")
        return 0

    # SCALE MODE: Run across all deterministic causal BLIND_REF_TRANSITION candidates on Train-322 + Dev-Val-87
    all_tasks: list[tuple[dict[str, Any], str]] = []
    n_tr_cands = 0
    n_dv_cands = 0
    for mid in sp["allowed_ids"]:
        split_v2 = "train_322" if mid in train_set else "dev_val_87"
        cands = detect_blind_ref_candidates(mid, caches)
        for c in cands:
            all_tasks.append((c, split_v2))
            if split_v2 == "train_322":
                n_tr_cands += 1
            else:
                n_dv_cands += 1

    logger.info(
        "Scaling Pillar 1 Blind-Ref Verifier: total=%d candidates (train=%d, dev_val=%d, cap=$%.2f)",
        len(all_tasks),
        n_tr_cands,
        n_dv_cands,
        guard.max_budget_usd,
    )
    done = 0
    n_fresh = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [
            pool.submit(
                verify_one_candidate,
                c,
                gold[c["match_id"]],
                caches["signals"][c["match_id"]],
                split_v2=sv,
                heldout_ids=heldout_ids,
                quarantined_ids=quarantined_ids,
                raw_client=raw_client,
                token_cache=token_cache,
                neon_tier=neon_tier,
                guard=guard,
                tag="pillar1_blind_ref_scale",
                save_smoke_frames=False,
            )
            for c, sv in all_tasks
        ]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if not res.get("from_cache"):
                n_fresh += 1
            # Never log Dev-Val-87 match IDs!
            if done % 5 == 0 or done == len(all_tasks):
                snap = guard.snapshot()
                logger.info(
                    "Progress %d/%d (fresh=%d) | spent=$%.4f / $%.2f",
                    done,
                    len(all_tasks),
                    n_fresh,
                    snap["spent_pricing_table_usd"],
                    snap["max_budget_usd"],
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
