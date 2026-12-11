#!/usr/bin/env python3
"""Track 4: Dual-Evidence Referee + IBJJF 3-Second Position Rulebook for Off-Camera / Occluded Referees.

Strictly operates on `Cal v2.4 (216)` (`train_cal` ONLY, ZERO access to `Dec10_Data_Pin`
`heldout` 103 matches across `9HbgUSGukyQ, LJaD3OXjecM, htAqXZc6p_E, rUXoseEaeuk,
sbbnwGeUhfI, yKYIlLbQMvk`).

Key invariants:
1. 100% masked GCS video ONLY (`"masked" in uri and "raw.mp4" not in uri`), audio stripped (`-an`),
   and every temp MP4 and Gemini Files API upload deleted in `finally:`.
2. Strictly causal target selection (ZERO GT peeking):
   - Gate A: `ref_visible_pct < 85.0` from `fx2-cal-a518b42-scaleaug-6fps`.
   - Gate B: `cv_decision1_states.jsonl` (strictly blind calibration keyframes) detects `>= 2`
     high-value positional transitions (`guard_pass`, `mount_entry`, `back_take`, `sweep`) while
     Pure-CV v7 + Neon Mode B combined predict `<= 2` points.
   - Guarantees at least `5` causally `0-0`-predicted low-visibility regression guards (`rv < 85.0`
     and `cv_tot + neon_tot == 0`) inside the capped `25`-match cohort.
3. Hard API spend circuit breaker: `<= $3.50` (`pricing.py` table, default cap `$3.45`).
4. Deterministic IBJJF v6.1 cross-check through `backend/rollmetrics/rules/state_machine.py`
   (`IBJJFRefereeEngine` enforcing 3.0s stabilization, in-bounds, no locked submission, canonical
   points, and cooldown deduplication).
5. Nested 12-Fold LOVO (`video_id`) and strict 4-Fold LOFO (`hud_template`) evaluation across all
   `216` `Cal v2.4` matches on both `v5` and `v7` backbones (including `v7.1` Adaptive VAR).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from google import genai
from google.genai import types

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.config import get_settings
from rollmetrics.evals.pricing import get_model_pricing
from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import (
    estimate_gemini_cost_usd,
    extract_interaction_text,
    extract_interaction_usage,
)
from rollmetrics.rules.schema import (
    AthleteId,
    EventKind,
    MatchDivisionConfig,
    RawObservedEvent,
)
from rollmetrics.rules.state_machine import MIN_STABILIZATION_SEC, IBJJFRefereeEngine
from rollmetrics.video.cv_neon_hybrid import (
    _TERMINAL_POLL_STATUSES,
    VALID_POINT_VALUES,
    BudgetExceededError,
    BudgetGuard,
    CVMatchEvidence,
    Decision1VetoConfig,
    EventArbitrationConfig,
    _atomic_write_json,
    _call_with_retries,
    _interaction_field,
    _upload_wait_active,
    aggregate_metrics,
    apply_decision1_dispute_veto,
    apply_whole_match_ibjjf_state_constraints,
    arbitrate_v5_and_neon_events,
    assert_masked_calibration_record,
    assert_masked_uri,
    assert_not_dec10_heldout,
    collect_disputed_events_for_decision1,
    compute_match_score_metrics,
    compute_tier3_escalation_priority,
    download_masked_gcs_video,
    extract_identity_header_from_cache,
    extract_precall_cv_features,
    format_mmss,
    fuse_adaptive_highfps_var_with_stack,
    fuse_chunked_var_with_stack,
    fuse_highfps_var_with_stack,
    fuse_three_way_cv_neon_carbon,
    load_clean_v24_calibration_records,
    load_cv_evidence,
    load_soft_ibjjf_trajectory,
    sanitize_neon_events,
    sum_event_points,
)

logger = logging.getLogger(__name__)

# Default paths (strictly isolated from Tracks 1/2/3)
DEFAULT_DATASET = (
    REPO_ROOT
    / "knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl"
)
DEFAULT_FX_SCALEAUG = (
    REPO_ROOT / "data/runtime/feature_cache/fx2-cal-a518b42-scaleaug-6fps"
)
DEFAULT_FX_STD = REPO_ROOT / "data/runtime/feature_cache/fx2-student-v2-6fps"
DEFAULT_V5_SHARDS = (
    REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/v5_overnight_pure_cv/shards"
)
DEFAULT_V7_SHARDS = (
    REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/dec10_v7_pure_cv/shards"
)
DEFAULT_STATES = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/cv_decision1_states.jsonl"
)
DEFAULT_NEON_CACHE = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/mode_b"
)
DEFAULT_D1_CACHE = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/decision1_disputes"
)
DEFAULT_T3_CACHE = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/tier3_carbon"
)
DEFAULT_CHUNKED_CACHE = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/chunked_var"
)
DEFAULT_PRIOR_HF5_CACHE = (
    REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v7_agentic_var/cache"
)
DEFAULT_V71_CACHE = (
    REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v71_adaptive_var/cache"
)
DEFAULT_CACHE_DIR = (
    REPO_ROOT
    / "benchmarks/scoreboard_v2/overnight_sub030_goal/cache/dual_evidence_offscreen"
)
DEFAULT_OUT_PREFIX = (
    REPO_ROOT
    / "benchmarks/scoreboard_v2/overnight_sub030_goal/track4_dual_evidence_eval"
)

HIGH_VAL_TRANSITIONS: frozenset[str] = frozenset(
    {"guard_pass", "mount_entry", "back_take", "sweep"}
)
CANONICAL_POINTS: dict[str, int] = {
    "takedown": 2,
    "sweep": 2,
    "knee_on_belly": 2,
    "guard_pass": 3,
    "mount": 4,
    "back_control": 4,
    "penalty_points": 2,
}
EVENT_TYPE_TO_KIND: dict[str, EventKind] = {
    "takedown": EventKind.TAKEDOWN,
    "sweep": EventKind.SWEEP,
    "knee_on_belly": EventKind.KNEE_ON_BELLY,
    "guard_pass": EventKind.GUARD_PASS,
    "mount": EventKind.MOUNT,
    "back_control": EventKind.BACK_CONTROL,
}

DUAL_EVIDENCE_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "athlete_a_attire": {"type": "string"},
        "athlete_b_attire": {"type": "string"},
        "wristband_arm": {
            "type": "string",
            "enum": ["right", "left", "unknown"],
        },
        "ref_offscreen_or_occluded_notes": {"type": "string"},
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp_sec": {"type": "number"},
                    "athlete": {"type": "string", "enum": ["A", "B"]},
                    "ref_arm": {
                        "type": "string",
                        "enum": ["right", "left", "offscreen_or_occluded"],
                    },
                    "evidence_type": {
                        "type": "string",
                        "enum": ["referee_signal", "offscreen_ref_3s_position"],
                    },
                    "ref_visibility_state": {
                        "type": "string",
                        "enum": ["visible_clear", "offscreen", "back_turned", "occluded"],
                    },
                    "event_type": {
                        "type": "string",
                        "enum": [
                            "takedown",
                            "sweep",
                            "knee_on_belly",
                            "guard_pass",
                            "mount",
                            "back_control",
                            "penalty_points",
                        ],
                    },
                    "points": {"type": "integer", "enum": [2, 3, 4]},
                    "control_start_sec": {"type": "number"},
                    "control_end_sec": {"type": "number"},
                    "stabilization_sec": {"type": "number"},
                    "in_bounds": {"type": "boolean"},
                    "opponent_locked_submission": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "timestamp_sec",
                    "athlete",
                    "ref_arm",
                    "evidence_type",
                    "ref_visibility_state",
                    "event_type",
                    "points",
                    "control_start_sec",
                    "control_end_sec",
                    "stabilization_sec",
                    "in_bounds",
                    "opponent_locked_submission",
                    "confidence",
                    "evidence",
                ],
            },
        },
        "points_a": {"type": "integer"},
        "points_b": {"type": "integer"},
    },
    "required": [
        "athlete_a_attire",
        "athlete_b_attire",
        "wristband_arm",
        "ref_offscreen_or_occluded_notes",
        "events",
        "points_a",
        "points_b",
    ],
}

FUSION_MODES: tuple[str, ...] = (
    "noop_keep_base",
    "dual_ref_only_append",
    "dual_offscreen_pos_cv_gated_085",
    "dual_cv_offscreen_gated_union_085",
    "dual_offscreen_pos_any_vis_085",
    "dual_offscreen_pos_any_vis_080",
    "dual_ref_plus_pos_union_085",
    "dual_pos_only_when_low_base",
    "dual_full_replace_adjudicated",
)


# ---------------------------------------------------------------------------
# Data Loading & Strictly Causal Target Selection
# ---------------------------------------------------------------------------


def _load_json_dir(cache_dir: Path, key_field: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not cache_dir.is_dir():
        return out
    for p in sorted(cache_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict) and d.get(key_field):
                out[str(d[key_field])] = d
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Skipping corrupt cache file %s: %s", p.name, exc)
    return out


def _load_calibration_state_changes(states_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Loads state_changes strictly for calibration records (hard-blocks heldout)."""
    out: dict[str, list[dict[str, Any]]] = {}
    if not states_path.is_file():
        return out
    for line in states_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if str(d.get("split") or "").strip().lower() != "calibration":
            continue
        assert_not_dec10_heldout(d)
        mid = str(d.get("match_id") or "")
        if mid:
            out[mid] = list(d.get("state_changes") or [])
    return out


def extract_scaleaug_visibility_stats(
    fx_scaleaug_dir: Path,
    *,
    min_offscreen_dur_sec: float = 3.0,
    merge_gap_sec: float = 2.0,
) -> dict[str, dict[str, Any]]:
    """Extracts blind referee visibility and offscreen `[t0, t1]` intervals from fx2 scaleaug npz."""
    out: dict[str, dict[str, Any]] = {}
    if not fx_scaleaug_dir.is_dir():
        return out
    for npz_path in sorted(fx_scaleaug_dir.rglob("features.npz")):
        mid = npz_path.parent.name
        with np.load(npz_path, allow_pickle=True) as z:
            rt = np.asarray(z["ref_tid"], dtype=np.int32)
            t = np.asarray(z["t"], dtype=np.float64)
            n = int(rt.shape[0])
            vis = rt >= 0
            vis_pct = round(100.0 * int(vis.sum()) / max(1, n), 2)
            raw_ivs: list[tuple[float, float]] = []
            in_off = False
            t0 = 0.0
            for i in range(n):
                if not vis[i] and not in_off:
                    in_off = True
                    t0 = float(t[i])
                elif vis[i] and in_off:
                    raw_ivs.append((t0, float(t[i])))
                    in_off = False
            if in_off and n > 0:
                raw_ivs.append((t0, float(t[-1])))
            merged: list[tuple[float, float]] = []
            for s, e in raw_ivs:
                if merged and (s - merged[-1][1]) <= merge_gap_sec:
                    merged[-1] = (merged[-1][0], e)
                else:
                    merged.append((s, e))
            off_ivs = [
                (round(s, 1), round(e, 1))
                for s, e in merged
                if (e - s) >= min_offscreen_dur_sec
            ]
            max_off = max((e - s for s, e in off_ivs), default=0.0)
            tot_off = round(sum(e - s for s, e in off_ivs), 1)
            out[mid] = {
                "ref_visible_pct": vis_pct,
                "is_ref_offscreen_heavy": bool(vis_pct < 85.0),
                "offscreen_intervals": off_ivs,
                "max_offscreen_streak_sec": round(max_off, 1),
                "total_offscreen_sec": tot_off,
                "n_offscreen_intervals_ge3s": len(off_ivs),
            }
    return out


def select_causal_dual_evidence_targets(
    records: list[dict[str, Any]],
    vis_stats: dict[str, dict[str, Any]],
    v7_cv_by_id: dict[str, CVMatchEvidence],
    neon_san_by_id: dict[str, list[dict[str, Any]]],
    states_by_id: dict[str, list[dict[str, Any]]],
    *,
    ref_vis_threshold: float = 85.0,
    min_zero_guards: int = 5,
    max_targets: int = 25,
) -> dict[str, Any]:
    """Strictly causal target selection with ZERO GT access.

    Triggers on:
    - Gate A: `ref_visible_pct < ref_vis_threshold` (default 85.0%)
    - Gate B: `cv_decision1_states.jsonl` has `>= 2` high-value transitions
      (`guard_pass`, `mount_entry`, `back_take`, `sweep`) while `v7_cv + neon_mode_b <= 2`.

    Deterministic cap at `max_targets` (25):
    1. All Gate B position-vs-ref mismatch matches (sorted by `n_hv` desc, `ref_visible_pct` asc).
    2. At least `min_zero_guards` (5) causally `0-0`-predicted low-vis regression guards
       (`gate_a and not gate_b and cv_tot + neon_tot == 0`), sorted by `ref_visible_pct` asc.
    3. Remaining slots filled by Gate A matches sorted by lowest `ref_visible_pct`.
    """
    candidates: list[dict[str, Any]] = []
    for r in records:
        assert_not_dec10_heldout(r)
        mid = str(r["match_id"])
        vs = vis_stats.get(mid) or {
            "ref_visible_pct": 100.0,
            "offscreen_intervals": [],
            "max_offscreen_streak_sec": 0.0,
            "total_offscreen_sec": 0.0,
        }
        rv = float(vs["ref_visible_pct"])
        ev = v7_cv_by_id[mid]
        cv_tot = int(ev.cv_pts_a + ev.cv_pts_b)
        na, nb = sum_event_points(neon_san_by_id.get(mid) or [])
        neon_tot = int(na + nb)
        comb_tot = cv_tot + neon_tot
        scs = states_by_id.get(mid) or []
        hv_events = [
            sc
            for sc in scs
            if str(sc.get("transition_type") or "").strip().lower() in HIGH_VAL_TRANSITIONS
        ]
        n_hv = len(hv_events)
        gate_a = rv < ref_vis_threshold
        gate_b = (n_hv >= 2) and (comb_tot <= 2)
        candidates.append(
            {
                "match_id": mid,
                "video_id": str(r["video_id"]),
                "hud_template": str(r["hud_template"]),
                "duration_sec": round(float(ev.duration_sec), 1),
                "ref_visible_pct": rv,
                "max_offscreen_streak_sec": float(vs["max_offscreen_streak_sec"]),
                "total_offscreen_sec": float(vs["total_offscreen_sec"]),
                "v7_cv_tot": cv_tot,
                "neon_mode_b_tot": neon_tot,
                "combined_cv_neon_tot": comb_tot,
                "n_high_val_state_changes": n_hv,
                "gate_a_low_ref_vis": gate_a,
                "gate_b_pos_vs_ref_mismatch": gate_b,
                "triggered_causal_union": bool(gate_a or gate_b),
                "is_causal_zero_pred_low_vis": bool(gate_a and (not gate_b) and comb_tot == 0),
            }
        )

    union_rows = [c for c in candidates if c["triggered_causal_union"]]
    gate_a_rows = [c for c in candidates if c["gate_a_low_ref_vis"]]
    gate_b_rows = sorted(
        [c for c in candidates if c["gate_b_pos_vs_ref_mismatch"]],
        key=lambda x: (-x["n_high_val_state_changes"], x["ref_visible_pct"], x["match_id"]),
    )
    zero_guard_pool = sorted(
        [c for c in candidates if c["is_causal_zero_pred_low_vis"]],
        key=lambda x: (x["ref_visible_pct"], x["match_id"]),
    )

    selected_map: dict[str, dict[str, Any]] = {}
    selected_order: list[str] = []

    def _add(item: dict[str, Any], cohort_role: str) -> None:
        mid = item["match_id"]
        if mid in selected_map:
            return
        entry = dict(item)
        entry["cohort_role"] = cohort_role
        selected_map[mid] = entry
        selected_order.append(mid)

    for item in gate_b_rows:
        if len(selected_order) < max_targets:
            _add(item, "gate_b_pos_mismatch")
    for item in zero_guard_pool[:min_zero_guards]:
        if len(selected_order) < max_targets:
            _add(item, "zero_pred_low_vis_guard")
    rem_gate_a = sorted(
        [c for c in gate_a_rows if c["match_id"] not in selected_map],
        key=lambda x: (x["ref_visible_pct"], x["match_id"]),
    )
    for item in rem_gate_a:
        if len(selected_order) >= max_targets:
            break
        _add(item, "gate_a_low_ref_vis")

    excluded_union = [c for c in union_rows if c["match_id"] not in selected_map]
    return {
        "n_total_cal_v24": len(records),
        "n_gate_a_low_ref_vis": len(gate_a_rows),
        "n_gate_b_pos_mismatch": len(gate_b_rows),
        "n_triggered_union": len(union_rows),
        "n_causal_zero_pred_low_vis_pool": len(zero_guard_pool),
        "n_selected": len(selected_order),
        "selected_ids": selected_order,
        "selected_by_id": selected_map,
        "excluded_union_ids": [c["match_id"] for c in excluded_union],
        "all_causal_by_id": {c["match_id"]: c for c in candidates},
    }


# ---------------------------------------------------------------------------
# Video Prep, Dual-Evidence Prompt & Deterministic IBJJF Adjudication
# ---------------------------------------------------------------------------


def prepare_dual_evidence_video(
    src_masked_mp4: Path,
    dest_mp4: Path,
    *,
    fps: float,
    max_height: int = 720,
) -> Path:
    """Transcodes masked match MP4 to exact target fps (2 or 3 fps), <=720p, audio stripped (`-an`)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH.")
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_masked_mp4),
        "-an",
        "-vf",
        f"fps={fps:g},scale=-2:min({int(max_height)}\\,ih)",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not dest_mp4.is_file() or dest_mp4.stat().st_size == 0:
        raise RuntimeError(
            f"ffmpeg prepare_dual_evidence_video failed: {res.stderr.strip()[-400:]}"
        )
    return dest_mp4


def build_dual_evidence_prompt(
    cv_ev: CVMatchEvidence,
    identity_header: dict[str, str],
    vis_info: dict[str, Any],
    state_changes: list[dict[str, Any]],
) -> str:
    """Builds the Dual-Evidence Referee + IBJJF 3.0s Off-Camera Position Stabilization prompt."""
    a_attire = identity_header.get("athlete_a_attire") or "Athlete A (referee right arm / wristband side)"
    b_attire = identity_header.get("athlete_b_attire") or "Athlete B (referee left arm / bare wrist side)"
    wb_arm = identity_header.get("wristband_arm") or "right"
    dur = float(cv_ev.duration_sec)
    rv = float(vis_info.get("ref_visible_pct", 100.0))
    off_ivs = list(vis_info.get("offscreen_intervals") or [])

    off_lines = [
        f"  * {s:5.1f}s - {e:5.1f}s ({format_mmss(s)}-{format_mmss(e)}, dur={e - s:.1f}s)"
        for s, e in off_ivs[:18]
    ]
    if not off_lines:
        off_lines = ["  * None flagged by tracker (check visually for back-turned or athlete-occluded referee hands)."]

    sc_lines: list[str] = []
    for sc in state_changes[:20]:
        tt = str(sc.get("transition_type") or "")
        if tt in ("guard_pass", "mount_entry", "back_take", "sweep", "takedown"):
            ts = float(sc.get("t_sec", 0.0) or 0.0)
            sc_lines.append(
                f"  * {ts:5.1f}s ({format_mmss(ts)}): {sc.get('from_state')} -> {sc.get('to_state')} "
                f"[{tt}, top={sc.get('top_side')}, conf={float(sc.get('confidence', 0.0)):.2f}]"
            )
    if not sc_lines:
        sc_lines = ["  * None"]

    cv_lines: list[str] = []
    for cl in cv_ev.candidate_raises[:16]:
        if cl.p_points_max >= 0.35:
            t_mid = 0.5 * (cl.t_start + cl.t_end)
            cv_lines.append(
                f"  * {cl.t_start:5.1f}s-{cl.t_end:5.1f}s ({format_mmss(t_mid)}): "
                f"{cl.arm} arm raise (p_pts={cl.p_points_max:.2f})"
            )
    if not cv_lines:
        cv_lines = ["  * None"]

    return (
        "You are an IBJJF Black-Belt Head Referee conducting a DUAL-EVIDENCE video review on a "
        f"scoreboard-masked BJJ match clip (duration {dur:.1f}s / {format_mmss(dur)}).\n\n"
        "ATHLETE IDENTITY LOCK (maintain consistently across the entire clip):\n"
        f"- Athlete A: {a_attire}\n"
        f"- Athlete B: {b_attire}\n"
        f"- Referee wristband arm (when visible): {wb_arm} arm = Athlete A, opposite arm = Athlete B.\n"
        "  Verify from the video which athlete corresponds to the referee's right arm (usually green/yellow wristband) "
        "vs left arm, and describe both athletes' gi/rashguard colors clearly in your JSON output.\n\n"
        "BLIND COMPUTER-VISION CONTEXT (hints ONLY, verify everything visually in the video!):\n"
        f"- Automated referee visibility: {rv:.1f}% of frames.\n"
        "- Intervals where referee was OFF-CAMERA or lost by tracker:\n"
        + "\n".join(off_lines)
        + "\n- Blind grappling position-change hints (unverified, may include guard pulls or <3s scrambles):\n"
        + "\n".join(sc_lines)
        + "\n- Blind referee arm-raise hints:\n"
        + "\n".join(cv_lines)
        + "\n\n"
        "STRICT DUAL-EVIDENCE SCORING PROTOCOL (TWO PASSES, ZERO DOUBLE-COUNTING):\n\n"
        "PASS 1 - VISIBLE REFEREE SIGNALS (PRIMARY GROUND TRUTH, `evidence_type = \"referee_signal\"`):\n"
        "- Record EVERY clear IBJJF scoring gesture made by the referee:\n"
        "  * 2 fingers raised = +2 pts (takedown, sweep, knee_on_belly, or 3rd penalty_points)\n"
        "  * 3 fingers raised = +3 pts (guard_pass)\n"
        "  * 4 fingers raised = +4 pts (mount or back_control)\n"
        "- Do NOT score advantages (arm extended horizontally/sideways at waist/shoulder with open palm/thumbs up), "
        "penalties #1/#2 (arm pointing down/clenched fist), PAROU/COMBATE gestures, or post-match winner hand raises.\n"
        "- Set `ref_visibility_state = \"visible_clear\"`, `evidence_type = \"referee_signal\"`, and `ref_arm = \"right\"` or `\"left\"`.\n\n"
        "PASS 2 - OFF-CAMERA / BACK-TURNED / OCCLUDED REFEREE ONLY (`evidence_type = \"offscreen_ref_3s_position\"`):\n"
        "- CRITICAL ANTI-FALSE-POSITIVE RULE: If the referee IS clearly visible facing the athletes during a transition "
        "and keeps both hands DOWN for 5+ seconds afterward, the referee intentionally ruled 0 POINTS (e.g. guard pull, "
        "reversal, half-guard, turtle, or <3s control). NEVER override a visible referee who declined to score!\n"
        "- ONLY when the referee is VISIBLY OFF-CAMERA (`offscreen`), facing away (`back_turned`), or physically blocked "
        "behind athletes/mat edge (`occluded`) during the transition AND the 5-second post-stabilization window, apply "
        "strict official IBJJF v6.1 stabilization rules:\n"
        "  1. `takedown` (+2): BOTH athletes start standing; scoring athlete initiates takedown and holds clear top "
        "control on the mat for >= 3.0 full seconds. ZERO points if opponent pulled/sat to guard!\n"
        "  2. `sweep` (+2): MUST start from a guard (closed/open/half/DLR/X-guard) on bottom, invert/topple opponent, "
        "and hold clear top control for >= 3.0 full seconds. Reversals from bottom side control or mount = 0 POINTS!\n"
        "  3. `knee_on_belly` (+2): Knee clearly placed on opponent's torso/belly with other foot planted on mat "
        "(NOT knee on mat), held >= 3.0 full seconds.\n"
        "  4. `guard_pass` (+3): Starts inside opponent's legs, completely clears BOTH legs to chest-to-chest side control "
        "or north-south with opponent's back/shoulders controlled on mat for >= 3.0 full seconds. Half-guard or opponent "
        "turtling = 0 POINTS!\n"
        "  5. `mount` (+4): Top athlete sits cleanly on opponent's torso (knees/feet on mat or S-mount) with legs NOT "
        "trapped in half-guard, held >= 3.0 full seconds.\n"
        "  6. `back_control` (+4): BOTH hooks clearly inside opponent's thighs (or legal body triangle) behind opponent's "
        "back, held >= 3.0 full seconds. One hook only or turtle ride without both hooks = 0 POINTS!\n"
        "- For EVERY `offscreen_ref_3s_position` event, you MUST:\n"
        "  * Verify `control_end_sec - control_start_sec >= 3.0` AND `stabilization_sec >= 3.0` without reversal.\n"
        "  * Verify `in_bounds = true` and `opponent_locked_submission = false`.\n"
        "  * Verify NO Pass 1 `referee_signal` already scored this exchange (zero double-counting!).\n"
        "  * If a match is a 0-0 tactical battle or submission finish with no 3.0s stabilized points, return `events: []`, "
        "`points_a: 0`, `points_b: 0`. Never hallucinate points!\n\n"
        "Return strict JSON matching the provided schema."
    )


def adjudicate_dual_evidence_with_ibjjf_engine(
    raw_parsed: dict[str, Any],
    *,
    duration_sec: float,
    offscreen_intervals: list[tuple[float, float]],
    state_changes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Sanitizes Dual-Evidence events and cross-checks them through `IBJJFRefereeEngine`."""
    raw_events = raw_parsed.get("events")
    if not isinstance(raw_events, list):
        raw_events = []

    cleaned: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for idx, ev in enumerate(raw_events):
        if not isinstance(ev, dict):
            continue
        ath = str(ev.get("athlete") or "").strip().upper()
        if ath not in ("A", "B"):
            rejected.append({"raw_idx": idx, "reason": "invalid_athlete", "raw": ev})
            continue
        etype = str(ev.get("event_type") or "").strip().lower()
        if etype not in CANONICAL_POINTS:
            rejected.append({"raw_idx": idx, "reason": "invalid_event_type", "raw": ev})
            continue
        ev_type = str(ev.get("evidence_type") or "referee_signal").strip().lower()
        if ev_type not in ("referee_signal", "offscreen_ref_3s_position"):
            ev_type = "referee_signal"
        vis_state = str(ev.get("ref_visibility_state") or "visible_clear").strip().lower()
        ts = float(ev.get("timestamp_sec") or 0.0)
        if ts < 0.0 or ts > duration_sec + 5.0:
            rejected.append({"raw_idx": idx, "reason": "timestamp_out_of_bounds", "raw": ev})
            continue
        ts = min(duration_sec, max(0.0, ts))

        c_start = float(ev.get("control_start_sec") or 0.0)
        c_end = float(ev.get("control_end_sec") or 0.0)
        stab = float(ev.get("stabilization_sec") or 0.0)
        if c_end > c_start:
            eff_hold = min(stab, c_end - c_start) if stab > 0.0 else (c_end - c_start)
        else:
            eff_hold = stab

        in_bounds = bool(ev.get("in_bounds", True))
        opp_sub = bool(ev.get("opponent_locked_submission", False))
        conf = max(0.0, min(1.0, float(ev.get("confidence") or 0.0)))
        pts_canon = int(CANONICAL_POINTS[etype])

        # Hard Dual-Evidence protocol guardrails before IBJJF engine
        if ev_type == "offscreen_ref_3s_position":
            if vis_state == "visible_clear":
                rejected.append(
                    {"raw_idx": idx, "reason": "offscreen_pos_forbidden_when_ref_visible_clear", "raw": ev}
                )
                continue
            if etype == "penalty_points":
                rejected.append(
                    {"raw_idx": idx, "reason": "penalty_points_forbidden_offscreen", "raw": ev}
                )
                continue

        # Check overlap with blind CV offscreen intervals (+/- 8s around control/timestamp)
        t_lo = min(ts, c_start) if c_start > 0.0 else ts
        t_hi = max(ts, c_end) if c_end > 0.0 else ts
        cv_off_overlap = any(
            (e >= t_lo - 8.0) and (s <= t_hi + 6.0) for s, e in offscreen_intervals
        )
        # Check overlap with blind decision1 state change (+/- 10s)
        state_overlap = any(
            abs(float(sc.get("t_sec", -999.0)) - ts) <= 10.0
            and str(sc.get("transition_type") or "")
            in ("guard_pass", "mount_entry", "back_take", "sweep", "takedown")
            for sc in state_changes
        )

        cleaned.append(
            {
                "timestamp_sec": round(ts, 2),
                "athlete": ath,
                "ref_arm": str(ev.get("ref_arm") or ("offscreen_or_occluded" if ev_type != "referee_signal" else "right")),
                "evidence_type": ev_type,
                "ref_visibility_state": vis_state,
                "event_type": etype,
                "points": pts_canon,
                "control_start_sec": round(c_start, 2),
                "control_end_sec": round(c_end, 2),
                "stabilization_sec": round(stab, 2),
                "effective_hold_sec": round(eff_hold, 2),
                "in_bounds": in_bounds,
                "opponent_locked_submission": opp_sub,
                "confidence": round(conf, 3),
                "evidence": str(ev.get("evidence") or "")[:280],
                "cv_ref_offscreen_overlap": bool(cv_off_overlap),
                "cv_state_change_overlap": bool(state_overlap),
            }
        )

    # Deduplicate offscreen_ref_3s_position events that collide within +/- 10s of a referee_signal
    ref_events = [e for e in cleaned if e["evidence_type"] == "referee_signal"]
    deduped: list[dict[str, Any]] = []
    for e in sorted(cleaned, key=lambda x: (x["timestamp_sec"], 0 if x["evidence_type"] == "referee_signal" else 1)):
        if e["evidence_type"] == "offscreen_ref_3s_position":
            collides = any(
                (r["athlete"] == e["athlete"] or r["event_type"] == e["event_type"])
                and abs(r["timestamp_sec"] - e["timestamp_sec"]) <= 10.0
                for r in ref_events
            )
            if collides:
                rejected.append({"reason": "deduped_against_referee_signal_10s", "event": e})
                continue
        deduped.append(e)

    # Cross-check chronologically through deterministic IBJJFRefereeEngine
    engine = IBJJFRefereeEngine(
        MatchDivisionConfig(duration_sec=max(60, round(duration_sec)))
    )
    adjudicated_events: list[dict[str, Any]] = []
    penalty_pts_extra = {"A": 0, "B": 0}

    for e in deduped:
        if e["event_type"] == "penalty_points":
            # Referee-confirmed 3rd penalty +2 pts (already blocked for offscreen_pos above)
            penalty_pts_extra[e["athlete"]] += 2
            ev_out = dict(e)
            ev_out["ibjjf_awarded_points"] = 2
            ev_out["ibjjf_rule_article"] = "IBJJF Art. 5.3 / 7.2 (3rd Penalty +2 pts referee confirmed)"
            ev_out["ibjjf_ruling_reason"] = "Referee-confirmed 3rd penalty +2 pts."
            adjudicated_events.append(ev_out)
            continue

        kind = EVENT_TYPE_TO_KIND[e["event_type"]]
        actor = AthleteId.ATHLETE_A if e["athlete"] == "A" else AthleteId.ATHLETE_B
        # Referee-confirmed signals carry official referee stabilization; offscreen position uses exact measured hold
        hold_for_engine = (
            max(MIN_STABILIZATION_SEC, float(e["effective_hold_sec"]))
            if e["evidence_type"] == "referee_signal"
            else float(e["effective_hold_sec"])
        )
        raw_obs = RawObservedEvent(
            timestamp_sec=float(e["timestamp_sec"]),
            actor=actor,
            kind=kind,
            hold_duration_sec=max(0.0, hold_for_engine),
            in_bounds=True if e["evidence_type"] == "referee_signal" else bool(e["in_bounds"]),
            opponent_locked_submission=False
            if e["evidence_type"] == "referee_signal"
            else bool(e["opponent_locked_submission"]),
            confidence=float(e["confidence"]),
            occluded=(e["evidence_type"] == "offscreen_ref_3s_position"),
            summary=e["evidence"],
        )
        adj = engine.ingest_event(raw_obs)
        if adj.awarded_points > 0:
            ev_out = dict(e)
            ev_out["points"] = int(adj.awarded_points)
            ev_out["ibjjf_awarded_points"] = int(adj.awarded_points)
            ev_out["ibjjf_rule_article"] = adj.rule_article
            ev_out["ibjjf_ruling_reason"] = adj.ruling_reason
            adjudicated_events.append(ev_out)
        else:
            rejected.append(
                {
                    "reason": "ibjjf_engine_rejected_or_downgraded",
                    "ruling_reason": adj.ruling_reason,
                    "awarded_advantages": int(adj.awarded_advantages),
                    "event": e,
                }
            )

    pts_a = int(engine.scores[AthleteId.ATHLETE_A].points) + penalty_pts_extra["A"]
    pts_b = int(engine.scores[AthleteId.ATHLETE_B].points) + penalty_pts_extra["B"]
    return {
        "adjudicated_events": adjudicated_events,
        "rejected_events": rejected,
        "adjudicated_points_a": pts_a,
        "adjudicated_points_b": pts_b,
        "n_ref_signal_events": sum(
            1 for e in adjudicated_events if e["evidence_type"] == "referee_signal"
        ),
        "n_offscreen_pos_events": sum(
            1 for e in adjudicated_events if e["evidence_type"] == "offscreen_ref_3s_position"
        ),
        "n_rejected_events": len(rejected),
    }


def run_single_match_dual_evidence(
    record: dict[str, Any],
    cv_ev: CVMatchEvidence,
    identity_header: dict[str, str],
    vis_info: dict[str, Any],
    state_changes: list[dict[str, Any]],
    *,
    cache_dir: Path,
    client: Any,
    model: str = "gemini-4-neon",
    thinking_level: str = "high",
    media_resolution: str = "medium",
    service_tier: str = "flex",
    short_clip_fps: float = 3.0,
    long_clip_fps: float = 2.0,
    long_clip_threshold_sec: float = 300.0,
    budget_guard: BudgetGuard | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Runs Dual-Evidence Neon inference on one masked calibration clip with atomic caching."""
    assert_not_dec10_heldout(record)
    safe_uri = assert_masked_calibration_record(record)
    assert_masked_uri(safe_uri)

    match_id = str(record["match_id"])
    cache_path = cache_dir / f"{match_id}.json"
    if cache_path.is_file() and not force_refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        # Re-run deterministic adjudication in case logic improved (zero API cost)
        adj = adjudicate_dual_evidence_with_ibjjf_engine(
            cached.get("raw_parsed") or {},
            duration_sec=cv_ev.duration_sec,
            offscreen_intervals=list(vis_info.get("offscreen_intervals") or []),
            state_changes=state_changes,
        )
        cached.update(adj)
        return cached

    chosen_fps = (
        float(short_clip_fps)
        if float(cv_ev.duration_sec) <= float(long_clip_threshold_sec)
        else float(long_clip_fps)
    )

    if budget_guard is not None:
        budget_guard.check_can_spend(reserve_usd=0.06)

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"rm_dual_{match_id[:14]}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        raw_dl_path = tmp_dir / "masked_src.mp4"
        prep_path = tmp_dir / "masked_dual_an.mp4"
        up_name = ""
        try:
            download_masked_gcs_video(safe_uri, raw_dl_path)
            prepare_dual_evidence_video(raw_dl_path, prep_path, fps=chosen_fps, max_height=720)
            with contextlib.suppress(OSError):
                raw_dl_path.unlink()

            uploaded = _upload_wait_active(client, prep_path)
            up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
            up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

            prompt = build_dual_evidence_prompt(cv_ev, identity_header, vis_info, state_changes)
            req_tier = (service_tier or "flex").strip().lower()
            actual_tier = req_tier if req_tier in ("flex", "priority") else "standard"

            video_input: dict[str, Any] = {
                "type": "video",
                "uri": up_uri,
                "mime_type": "video/mp4",
                "processing": {"fps": float(chosen_fps), "content_layers": ["frames"]},
                "resolution": (media_resolution or "medium").strip().lower(),
            }
            kwargs: dict[str, Any] = {
                "model": model,
                "input": [video_input, {"type": "text", "text": prompt}],
                "generation_config": {
                    "temperature": 0.1,
                    "thinking_level": (thinking_level or "high").strip().lower(),
                },
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": DUAL_EVIDENCE_RESPONSE_SCHEMA,
                },
                "background": True,
            }
            if actual_tier in ("flex", "priority"):
                kwargs["service_tier"] = actual_tier

            def _submit_and_poll(call_kw: dict[str, Any], poll_timeout_s: float) -> Any:
                inter = _call_with_retries(lambda: client.interactions.create(**call_kw))
                st = str(_interaction_field(inter, "status") or "").strip().lower()
                cur_id = str(_interaction_field(inter, "id") or "").strip()
                dl = time.monotonic() + poll_timeout_s
                while st and st != "completed" and cur_id:
                    if st in _TERMINAL_POLL_STATUSES:
                        raise RuntimeError(f"Dual-Evidence interaction {cur_id} terminated status={st}")
                    if time.monotonic() >= dl:
                        raise TimeoutError(f"Dual-Evidence interaction {cur_id} timed out")
                    time.sleep(3.0)
                    inter = _call_with_retries(lambda _id=cur_id: client.interactions.get(id=_id))
                    st = str(_interaction_field(inter, "status") or "").strip().lower()
                return inter

            try:
                poll_s = 240.0 if actual_tier == "flex" else 600.0
                interaction = _submit_and_poll(kwargs, poll_s)
            except Exception as exc:
                if actual_tier == "flex":
                    logger.warning(
                        "Dual-Evidence flex tier failed/timed out on %s (%s); retrying standard.",
                        match_id,
                        exc,
                    )
                    std_kwargs = {k: v for k, v in kwargs.items() if k != "service_tier"}
                    actual_tier = "standard"
                    interaction = _submit_and_poll(std_kwargs, 600.0)
                else:
                    raise

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            raw_text = extract_interaction_text(interaction)
            in_tok, out_tok, th_tok = extract_interaction_usage(interaction)
            parsed = parse_json_lenient(raw_text)

            if budget_guard is not None:
                costs = budget_guard.record_usage(
                    model, in_tok, out_tok, th_tok, service_tier=actual_tier
                )
            else:
                pr = get_model_pricing(model)
                mult = 0.5 if actual_tier in ("flex", "deferred") else 1.0
                costs = {
                    "estimated_cost_usd": estimate_gemini_cost_usd(model, in_tok, out_tok, actual_tier),
                    "pricing_table_cost_usd": round(
                        mult
                        * (
                            (in_tok / 1_000_000.0) * pr.input_usd_per_1m_tokens
                            + (out_tok / 1_000_000.0) * pr.output_usd_per_1m_tokens
                        ),
                        6,
                    ),
                }

            adj = adjudicate_dual_evidence_with_ibjjf_engine(
                parsed,
                duration_sec=cv_ev.duration_sec,
                offscreen_intervals=list(vis_info.get("offscreen_intervals") or []),
                state_changes=state_changes,
            )

            result = {
                "match_id": match_id,
                "mode": "dual_evidence_offscreen_ref",
                "gcs_masked_uri": safe_uri,
                "model": model,
                "thinking_level": thinking_level,
                "media_resolution": media_resolution,
                "fps": chosen_fps,
                "duration_sec": round(float(cv_ev.duration_sec), 1),
                "ref_visible_pct": float(vis_info.get("ref_visible_pct", 100.0)),
                "offscreen_intervals": list(vis_info.get("offscreen_intervals") or []),
                "service_tier": actual_tier,
                "latency_ms": latency_ms,
                "input_tokens": int(in_tok),
                "output_tokens": int(out_tok),
                "thought_tokens": int(th_tok),
                "estimated_cost_usd": float(costs["estimated_cost_usd"]),
                "pricing_table_cost_usd": float(costs["pricing_table_cost_usd"]),
                "identity_header_in": identity_header,
                "raw_parsed": parsed,
                **adj,
            }
            cache_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(cache_path, result)
            return result
        finally:
            if up_name:
                with contextlib.suppress(Exception):
                    client.files.delete(name=up_name)
            for p in (raw_dl_path, prep_path):
                with contextlib.suppress(OSError):
                    if p.exists():
                        p.unlink()


# ---------------------------------------------------------------------------
# Fusion Policies & Nested LOVO / LOFO Evaluation
# ---------------------------------------------------------------------------


def _make_row(
    rec: dict[str, Any],
    pred_a: int,
    pred_b: int,
    *,
    latency_sec: float,
    cost_cons: float,
    cost_tbl: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    gt_a = int(rec["in_clip_verified_points_a"])
    gt_b = int(rec["in_clip_verified_points_b"])
    m = compute_match_score_metrics(gt_a, gt_b, pred_a, pred_b)
    row = {
        "match_id": str(rec["match_id"]),
        "video_id": str(rec["video_id"]),
        "hud_template": str(rec["hud_template"]),
        "hd_height": int(rec.get("hd_height") or 1080),
        "gt_pts": [gt_a, gt_b],
        "pred_pts": [int(pred_a), int(pred_b)],
        "latency_sec": round(float(latency_sec), 2),
        "estimated_cost_usd": round(float(cost_cons), 6),
        "pricing_table_cost_usd": round(float(cost_tbl), 6),
        **m,
    }
    if extra:
        row.update(extra)
    return row


def _append_non_overlapping(
    base_events: list[dict[str, Any]],
    extra_events: list[dict[str, Any]],
    *,
    dedup_window_sec: float = 12.0,
) -> list[dict[str, Any]]:
    """Appends extra events that do not collide within `dedup_window_sec` of existing events."""
    merged = [dict(e) for e in base_events]
    for cand in sorted(extra_events, key=lambda x: float(x.get("timestamp_sec") or 0.0)):
        t = float(cand.get("timestamp_sec") or 0.0)
        ath = str(cand.get("athlete") or "")
        pts = int(cand.get("points") or 0)
        if pts not in VALID_POINT_VALUES or ath not in ("A", "B"):
            continue
        overlaps = any(
            abs(float(ex.get("timestamp_sec") or 0.0) - t) <= dedup_window_sec
            and (
                str(ex.get("athlete") or "") == ath
                or int(ex.get("points") or 0) == pts
            )
            for ex in merged
        )
        if not overlaps:
            item = dict(cand)
            item["arb_source"] = "dual_evidence_append"
            merged.append(item)
    merged.sort(key=lambda x: (float(x.get("timestamp_sec") or 0.0), str(x.get("athlete") or "")))
    return merged


def fuse_dual_evidence_with_base(
    cv_ev: CVMatchEvidence,
    base_pts: tuple[int, int],
    base_events: list[dict[str, Any]],
    dual_cached: dict[str, Any],
    traj: Any | None,
    *,
    mode: str,
    ref_visible_pct: float,
) -> tuple[tuple[int, int], list[dict[str, Any]]]:
    """Applies one deterministic Dual-Evidence fusion policy on top of the base stack."""
    if mode == "noop_keep_base":
        return base_pts, list(base_events)

    adj_events = list(dual_cached.get("adjudicated_events") or [])
    ref_evs = [e for e in adj_events if e.get("evidence_type") == "referee_signal"]
    pos_evs = [e for e in adj_events if e.get("evidence_type") == "offscreen_ref_3s_position"]

    if mode == "dual_ref_only_append":
        cands = [e for e in ref_evs if float(e.get("confidence", 0.0)) >= 0.80]
        merged = _append_non_overlapping(base_events, cands, dedup_window_sec=12.0)
        (pa, pb), clean, _ = apply_whole_match_ibjjf_state_constraints(merged, cv_ev, traj)
        return (pa, pb), clean

    if mode == "dual_offscreen_pos_cv_gated_085":
        cands = [
            e
            for e in pos_evs
            if bool(e.get("cv_ref_offscreen_overlap"))
            and float(e.get("confidence", 0.0)) >= 0.85
            and float(e.get("effective_hold_sec", 0.0)) >= MIN_STABILIZATION_SEC
        ]
        merged = _append_non_overlapping(base_events, cands, dedup_window_sec=12.0)
        (pa, pb), clean, _ = apply_whole_match_ibjjf_state_constraints(merged, cv_ev, traj)
        return (pa, pb), clean

    if mode == "dual_cv_offscreen_gated_union_085":
        cands = [
            e
            for e in adj_events
            if bool(e.get("cv_ref_offscreen_overlap"))
            and float(e.get("confidence", 0.0)) >= 0.85
            and (
                e.get("evidence_type") == "referee_signal"
                or (
                    e.get("evidence_type") == "offscreen_ref_3s_position"
                    and float(e.get("effective_hold_sec", 0.0)) >= MIN_STABILIZATION_SEC
                )
            )
        ]
        merged = _append_non_overlapping(base_events, cands, dedup_window_sec=12.0)
        (pa, pb), clean, _ = apply_whole_match_ibjjf_state_constraints(merged, cv_ev, traj)
        return (pa, pb), clean

    if mode == "dual_offscreen_pos_any_vis_085":
        cands = [
            e
            for e in pos_evs
            if float(e.get("confidence", 0.0)) >= 0.85
            and float(e.get("effective_hold_sec", 0.0)) >= MIN_STABILIZATION_SEC
        ]
        merged = _append_non_overlapping(base_events, cands, dedup_window_sec=12.0)
        (pa, pb), clean, _ = apply_whole_match_ibjjf_state_constraints(merged, cv_ev, traj)
        return (pa, pb), clean

    if mode == "dual_offscreen_pos_any_vis_080":
        cands = [
            e
            for e in pos_evs
            if float(e.get("confidence", 0.0)) >= 0.80
            and float(e.get("effective_hold_sec", 0.0)) >= MIN_STABILIZATION_SEC
        ]
        merged = _append_non_overlapping(base_events, cands, dedup_window_sec=12.0)
        (pa, pb), clean, _ = apply_whole_match_ibjjf_state_constraints(merged, cv_ev, traj)
        return (pa, pb), clean

    if mode == "dual_ref_plus_pos_union_085":
        cands = [
            e
            for e in adj_events
            if (
                e.get("evidence_type") == "referee_signal"
                and float(e.get("confidence", 0.0)) >= 0.80
            )
            or (
                e.get("evidence_type") == "offscreen_ref_3s_position"
                and float(e.get("confidence", 0.0)) >= 0.85
                and float(e.get("effective_hold_sec", 0.0)) >= MIN_STABILIZATION_SEC
            )
        ]
        merged = _append_non_overlapping(base_events, cands, dedup_window_sec=12.0)
        (pa, pb), clean, _ = apply_whole_match_ibjjf_state_constraints(merged, cv_ev, traj)
        return (pa, pb), clean

    if mode == "dual_pos_only_when_low_base":
        base_tot = int(base_pts[0]) + int(base_pts[1])
        if ref_visible_pct >= 75.0 and base_tot > 2:
            return base_pts, list(base_events)
        cands = [
            e
            for e in pos_evs
            if float(e.get("confidence", 0.0)) >= 0.85
            and float(e.get("effective_hold_sec", 0.0)) >= MIN_STABILIZATION_SEC
        ]
        merged = _append_non_overlapping(base_events, cands, dedup_window_sec=12.0)
        (pa, pb), clean, _ = apply_whole_match_ibjjf_state_constraints(merged, cv_ev, traj)
        return (pa, pb), clean

    if mode == "dual_full_replace_adjudicated":
        kept = [
            dict(e, arb_source="dual_replace")
            for e in adj_events
            if (
                e.get("evidence_type") == "referee_signal"
                and float(e.get("confidence", 0.0)) >= 0.70
            )
            or (
                e.get("evidence_type") == "offscreen_ref_3s_position"
                and float(e.get("confidence", 0.0)) >= 0.80
                and float(e.get("effective_hold_sec", 0.0)) >= MIN_STABILIZATION_SEC
            )
        ]
        (pa, pb), clean, _ = apply_whole_match_ibjjf_state_constraints(kept, cv_ev, traj)
        return (pa, pb), clean

    raise ValueError(f"Unknown fusion mode: {mode}")


def _build_stack_context(
    records: list[dict[str, Any]],
    cv_shards_dir: Path,
    fx_std_dir: Path,
    neon_dir: Path,
    d1_dir: Path,
    t3_dir: Path,
    chunked_dir: Path,
    prior_hf5_dir: Path,
    v71_dir: Path,
    states_by_id: dict[str, list[dict[str, Any]]],
    *,
    use_v71_base: bool = True,
) -> dict[str, Any]:
    """Rebuilds the exact best current stack (Tier 1..5 + v7.1 Adaptive VAR) per backbone."""
    d1_by_key = _load_json_dir(d1_dir, "dispute_key")
    t3_by_id = _load_json_dir(t3_dir, "match_id")
    chunked_by_id = _load_json_dir(chunked_dir, "match_id")
    prior_hf5_by_id = _load_json_dir(prior_hf5_dir, "match_id")
    v71_by_id = _load_json_dir(v71_dir, "match_id") if use_v71_base else {}
    combined_var = dict(prior_hf5_by_id)
    combined_var.update(v71_by_id)

    arb_cfg = EventArbitrationConfig()
    d1_cfg = Decision1VetoConfig(neon_only_min_ref_p=0.40, neon_only_max_v5_tot=6)

    cv_by_id: dict[str, CVMatchEvidence] = {}
    pf_by_id: dict[str, Any] = {}
    traj_by_id: dict[str, Any] = {}
    neon_san_by_id: dict[str, list[dict[str, Any]]] = {}
    id_header_by_id: dict[str, dict[str, str]] = {}
    disps_by_id: dict[str, list[dict[str, Any]]] = {}
    d1_rows_by_id: dict[str, dict[str, Any]] = {}
    d1_events_by_id: dict[str, list[dict[str, Any]]] = {}
    t3_prio_by_id: dict[str, float] = {}
    t3_rows_by_id: dict[str, dict[str, Any]] = {}
    t3_events_by_id: dict[str, list[dict[str, Any]]] = {}
    base_rows_by_id: dict[str, dict[str, Any]] = {}
    base_events_by_id: dict[str, list[dict[str, Any]]] = {}

    for r in records:
        assert_not_dec10_heldout(r)
        mid = str(r["match_id"])
        ev = load_cv_evidence(r, cv_shards_dir, fx_std_dir)
        cv_by_id[mid] = ev
        pf_by_id[mid] = extract_precall_cv_features(r, ev, fx_std_dir)
        traj = load_soft_ibjjf_trajectory(r, fx_std_dir)
        traj_by_id[mid] = traj

        nd = json.loads((neon_dir / f"{mid}.json").read_text(encoding="utf-8"))
        san = sanitize_neon_events(nd.get("raw_parsed") or {}, ev.duration_sec)
        neon_san_by_id[mid] = san
        id_header_by_id[mid] = extract_identity_header_from_cache(nd)

        _, k0, _ = arbitrate_v5_and_neon_events(ev, nd.get("raw_parsed") or {}, config=arb_cfg)
        _, ksg, _ = apply_whole_match_ibjjf_state_constraints(k0, ev, traj)
        disps = collect_disputed_events_for_decision1(ev, ksg, include_agreed_val_disagree=True)
        disps_by_id[mid] = disps
        cv_tot = ev.cv_pts_a + ev.cv_pts_b
        (d1a, d1b), d1_evs, _ = apply_decision1_dispute_veto(
            ksg, disps, d1_by_key, config=d1_cfg, v5_total_pts=cv_tot
        )
        d1_events_by_id[mid] = d1_evs
        d1_cost = sum(
            float(d1_by_key[dp["dispute_key"]].get("cost_usd", 0.0))
            for dp in disps
            if dp["dispute_kind"] == "neon_only" and cv_tot <= 6 and dp["dispute_key"] in d1_by_key
        )
        d1_rows_by_id[mid] = _make_row(
            r,
            d1a,
            d1b,
            latency_sec=float(nd.get("latency_ms", 0.0)) / 1000.0,
            cost_cons=float(nd.get("estimated_cost_usd", 0.0)) + d1_cost,
            cost_tbl=float(nd.get("pricing_table_cost_usd", 0.0)) + d1_cost,
        )
        t3_p, _ = compute_tier3_escalation_priority(ev, san, (d1a, d1b), disps)
        t3_prio_by_id[mid] = t3_p

    t3_thr = float(np.quantile(list(t3_prio_by_id.values()), 0.85))
    for r in records:
        mid = str(r["match_id"])
        d1_r = d1_rows_by_id[mid]
        d1_pts = (int(d1_r["pred_pts"][0]), int(d1_r["pred_pts"][1]))
        if t3_prio_by_id[mid] >= t3_thr and mid in t3_by_id:
            cd = t3_by_id[mid]
            (pa, pb), t3_evs, _ = fuse_three_way_cv_neon_carbon(
                cv_by_id[mid],
                neon_san_by_id[mid],
                cd.get("raw_parsed") or {},
                traj_by_id[mid],
                mode="carbon_override_stack",
                d1_fallback_pts=d1_pts,
            )
            t3_events_by_id[mid] = t3_evs if t3_evs else d1_events_by_id[mid]
            t3_rows_by_id[mid] = _make_row(
                r,
                pa,
                pb,
                latency_sec=float(d1_r["latency_sec"]) + float(cd.get("latency_ms", 0.0)) / 1000.0,
                cost_cons=float(d1_r["estimated_cost_usd"]) + float(cd.get("estimated_cost_usd", 0.0)),
                cost_tbl=float(d1_r["pricing_table_cost_usd"]) + float(cd.get("pricing_table_cost_usd", 0.0)),
            )
        else:
            t3_events_by_id[mid] = d1_events_by_id[mid]
            t3_rows_by_id[mid] = d1_r

        t3_pts = (int(t3_rows_by_id[mid]["pred_pts"][0]), int(t3_rows_by_id[mid]["pred_pts"][1]))
        if mid in chunked_by_id:
            chd = chunked_by_id[mid]
            (p4a, p4b), t4_evs, _ = fuse_chunked_var_with_stack(
                cv_by_id[mid],
                t3_pts,
                t3_events_by_id[mid],
                chd.get("stitched_events") or [],
                traj_by_id[mid],
                mode="chunked_leader_or_cv_corroborated_union",
            )
            t4_r = _make_row(
                r,
                p4a,
                p4b,
                latency_sec=float(t3_rows_by_id[mid]["latency_sec"]) + float(chd.get("latency_ms", 0.0)) / 1000.0,
                cost_cons=float(t3_rows_by_id[mid]["estimated_cost_usd"]) + float(chd.get("estimated_cost_usd", 0.0)),
                cost_tbl=float(t3_rows_by_id[mid]["pricing_table_cost_usd"]) + float(chd.get("pricing_table_cost_usd", 0.0)),
            )
        else:
            t4_evs = t3_events_by_id[mid]
            t4_r = t3_rows_by_id[mid]

        t4_pts = (int(t4_r["pred_pts"][0]), int(t4_r["pred_pts"][1]))
        if mid in combined_var:
            av = combined_var[mid]
            ch_evs = (chunked_by_id.get(mid) or {}).get("stitched_events") or []
            if use_v71_base and mid in v71_by_id:
                (p5a, p5b), b_evs, _ = fuse_adaptive_highfps_var_with_stack(
                    cv_by_id[mid],
                    t4_pts,
                    t4_evs,
                    av,
                    traj_by_id[mid],
                    mode="adaptive_uncapped_combo_union",
                    chunked_events=ch_evs,
                )
            else:
                (p5a, p5b), b_evs, _ = fuse_highfps_var_with_stack(
                    cv_by_id[mid],
                    t4_pts,
                    t4_evs,
                    av.get("sanitized_events") or [],
                    traj_by_id[mid],
                    mode="highfps_dual_var_combo_rescue",
                    chunked_events=ch_evs,
                )
            base_events_by_id[mid] = b_evs
            base_rows_by_id[mid] = _make_row(
                r,
                p5a,
                p5b,
                latency_sec=float(t4_r["latency_sec"]) + float(av.get("latency_ms", 0.0)) / 1000.0,
                cost_cons=float(t4_r["estimated_cost_usd"]) + float(av.get("estimated_cost_usd", 0.0)),
                cost_tbl=float(t4_r["pricing_table_cost_usd"]) + float(av.get("pricing_table_cost_usd", 0.0)),
            )
        else:
            base_events_by_id[mid] = t4_evs
            base_rows_by_id[mid] = t4_r

    return {
        "cv_by_id": cv_by_id,
        "traj_by_id": traj_by_id,
        "neon_san_by_id": neon_san_by_id,
        "id_header_by_id": id_header_by_id,
        "base_rows_by_id": base_rows_by_id,
        "base_events_by_id": base_events_by_id,
    }


def _count_big_misses(rows: list[dict[str, Any]]) -> int:
    return sum(1 for r in rows if float(r["err_best"]) > 2.0)


def evaluate_nested_oof_dual_evidence(
    records: list[dict[str, Any]],
    ctx: dict[str, Any],
    dual_cached: dict[str, dict[str, Any]],
    vis_stats: dict[str, dict[str, Any]],
    selected_ids: set[str],
    group_key: str,
) -> dict[str, Any]:
    """Strictly nested OOF evaluation selecting the best fusion mode inside each training fold."""
    mode_rows: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in FUSION_MODES}
    for r in records:
        mid = str(r["match_id"])
        base_r = ctx["base_rows_by_id"][mid]
        base_pts = (int(base_r["pred_pts"][0]), int(base_r["pred_pts"][1]))
        base_evs = ctx["base_events_by_id"][mid]
        if mid not in selected_ids or mid not in dual_cached:
            for m in FUSION_MODES:
                mode_rows[m][mid] = base_r
            continue
        dc = dual_cached[mid]
        rv = float((vis_stats.get(mid) or {}).get("ref_visible_pct", 100.0))
        for m in FUSION_MODES:
            (pa, pb), _ = fuse_dual_evidence_with_base(
                ctx["cv_by_id"][mid],
                base_pts,
                base_evs,
                dc,
                ctx["traj_by_id"][mid],
                mode=m,
                ref_visible_pct=rv,
            )
            mode_rows[m][mid] = _make_row(
                r,
                pa,
                pb,
                latency_sec=float(base_r["latency_sec"]) + float(dc.get("latency_ms", 0.0)) / 1000.0,
                cost_cons=float(base_r["estimated_cost_usd"]) + float(dc.get("estimated_cost_usd", 0.0)),
                cost_tbl=float(base_r["pricing_table_cost_usd"]) + float(dc.get("pricing_table_cost_usd", 0.0)),
            )

    groups = sorted({str(r[group_key]) for r in records})
    oof_rows: list[dict[str, Any]] = []
    fold_modes: dict[str, str] = {}

    for g in groups:
        tr_idx = [i for i, r in enumerate(records) if str(r[group_key]) != g]
        te_idx = [i for i, r in enumerate(records) if str(r[group_key]) == g]

        best_mode = "noop_keep_base"
        best_tr_err = float("inf")
        for m in FUSION_MODES:
            tr_err = sum(float(mode_rows[m][str(records[i]["match_id"])]["err_best"]) for i in tr_idx)
            if tr_err < best_tr_err - 1e-9:
                best_tr_err = tr_err
                best_mode = m
        fold_modes[g] = best_mode

        for i in te_idx:
            mid = str(records[i]["match_id"])
            oof_rows.append(mode_rows[best_mode][mid])

    base_all_rows = [ctx["base_rows_by_id"][str(r["match_id"])] for r in records]
    diag_modes: dict[str, Any] = {}
    for m in FUSION_MODES:
        rows_m = [mode_rows[m][str(r["match_id"])] for r in records]
        sub_sel = [mode_rows[m][mid] for mid in sorted(selected_ids) if mid in dual_cached]
        sub_base = [ctx["base_rows_by_id"][mid] for mid in sorted(selected_ids) if mid in dual_cached]
        diag_modes[m] = {
            "full_216": {
                **aggregate_metrics(rows_m),
                "big_misses_gt2": _count_big_misses(rows_m),
            },
            "triggered_subset": {
                **aggregate_metrics(sub_sel),
                "big_misses_gt2": _count_big_misses(sub_sel),
                "base_mean_mae_best": aggregate_metrics(sub_base)["mean_mae_best"] if sub_base else 0.0,
            }
            if sub_sel
            else {},
        }

    oof_by_id = {r["match_id"]: r for r in oof_rows}
    sub_oof = [oof_by_id[mid] for mid in sorted(selected_ids) if mid in dual_cached]
    sub_base = [ctx["base_rows_by_id"][mid] for mid in sorted(selected_ids) if mid in dual_cached]

    return {
        "group_key": group_key,
        "n_folds": len(groups),
        "fold_modes": fold_modes,
        "base_full_216": {
            **aggregate_metrics(base_all_rows),
            "big_misses_gt2": _count_big_misses(base_all_rows),
        },
        "oof_full_216": {
            **aggregate_metrics(oof_rows),
            "big_misses_gt2": _count_big_misses(oof_rows),
        },
        "base_triggered_subset": {
            **aggregate_metrics(sub_base),
            "big_misses_gt2": _count_big_misses(sub_base),
        }
        if sub_base
        else {},
        "oof_triggered_subset": {
            **aggregate_metrics(sub_oof),
            "big_misses_gt2": _count_big_misses(sub_oof),
        }
        if sub_oof
        else {},
        "diagnostic_all_modes": diag_modes,
        "oof_rows_by_id": oof_by_id,
        "mode_rows": mode_rows,
    }


def _diff_rows(
    mids: list[str],
    old_by_id: dict[str, dict[str, Any]],
    new_by_id: dict[str, dict[str, Any]],
    cohort_by_id: dict[str, dict[str, Any]],
    dual_cached: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    imp: list[dict[str, Any]] = []
    reg: list[dict[str, Any]] = []
    for mid in mids:
        o = old_by_id[mid]
        n = new_by_id[mid]
        eo, en = float(o["err_best"]), float(n["err_best"])
        dc = dual_cached.get(mid) or {}
        ci = cohort_by_id.get(mid) or {}
        item = {
            "match_id": mid,
            "cohort_role": str(ci.get("cohort_role") or ""),
            "ref_visible_pct": float(ci.get("ref_visible_pct", 100.0)),
            "gt_pts": list(o["gt_pts"]),
            "old_pts": list(o["pred_pts"]),
            "new_pts": list(n["pred_pts"]),
            "dual_raw_adj_pts": [
                int(dc.get("adjudicated_points_a", 0)),
                int(dc.get("adjudicated_points_b", 0)),
            ],
            "n_ref_evs": int(dc.get("n_ref_signal_events", 0)),
            "n_pos_evs": int(dc.get("n_offscreen_pos_events", 0)),
            "err_old": eo,
            "err_new": en,
            "delta": round(en - eo, 2),
        }
        if en < eo - 1e-9:
            imp.append(item)
        elif en > eo + 1e-9:
            reg.append(item)
    imp.sort(key=lambda x: (x["delta"], -x["err_old"]))
    reg.sort(key=lambda x: (-x["delta"], -x["err_new"]))
    return imp, reg


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Renders Track 4 report with zero em-dashes or en-dashes."""
    sel = summary["causal_selection"]
    sp = summary["spend"]
    lines: list[str] = [
        "# Track 4: Dual-Evidence Referee + IBJJF 3-Second Position Rulebook Evaluation (Cal v2.4 216)",
        "",
        f"Generated UTC: `{summary['generated_utc']}`",
        "",
        "## 1. Strictly Causal Target Selection (Zero GT Peeking, Zero Heldout Access)",
        f"- **Dataset**: Clean `Cal v2.4` (`{sel['n_total_cal_v24']}` bouts inside `train_cal`, zero `Dec10_Data_Pin` `heldout` access).",
        f"- **Gate A (`ref_visible_pct < 85.0%` from `fx2-cal-a518b42-scaleaug-6fps`)**: `{sel['n_gate_a_low_ref_vis']}` matches.",
        f"- **Gate B (`>= 2` high-value transitions in `cv_decision1_states.jsonl` while `v7_cv + neon_mode_b <= 2`)**: `{sel['n_gate_b_pos_mismatch']}` matches.",
        f"- **Causal Union (Gate A | Gate B)**: `{sel['n_triggered_union']}` matches.",
        f"- **Selected Capped Cohort (`<= 25`)**: `{sel['n_selected']}` matches (`{sum(1 for x in sel['selected_by_id'].values() if x['cohort_role']=='gate_b_pos_mismatch')}` Gate B mismatch, `{sum(1 for x in sel['selected_by_id'].values() if x['cohort_role']=='zero_pred_low_vis_guard')}` causal `0-0` low-vis regression guards, `{sum(1 for x in sel['selected_by_id'].values() if x['cohort_role']=='gate_a_low_ref_vis')}` Gate A low-vis).",
        "",
        "## 2. API Spend, Video Hygiene & Deterministic IBJJF Rulebook Audit",
        f"- **Cached Dual-Evidence matches**: `{sp['n_cached_matches']}` (`{sp['n_flex_calls']}` flex tier, `{sp['n_standard_calls']}` standard tier).",
        f"- **Exact Total USD Spend (`pricing.py` table)**: **${sp['total_pricing_table_usd']:.4f}** (hard cap `$3.50`) | Conservative tariff: `${sp['total_conservative_usd']:.4f}`.",
        f"- **Mean cost / latency per match**: `${sp['mean_pricing_table_usd']:.4f}` / `{sp['mean_latency_sec']:.1f}s`.",
        f"- **Events adjudicated through `IBJJFRefereeEngine`**: `{sp['total_ref_signal_events']}` `referee_signal` + `{sp['total_offscreen_pos_events']}` `offscreen_ref_3s_position` accepted (`{sp['total_rejected_events']}` raw events rejected/downgraded by 3.0s stabilization, visibility, or dedup guards).",
        "- **Zero-leakage hygiene**: 100% masked GCS MP4s (`-an`), temp MP4s and Gemini Files deleted in `finally:`, raw cache gitignored.",
        "",
        "## 3. Nested 12-Fold LOVO & 4-Fold LOFO Results (All 216 Clean Cal v2.4 Matches)",
        "",
        f"| Backbone & Fold | Base 216 MAE | Dual-Evidence OOF 216 MAE | Delta | Base Sub MAE ({sp['n_cached_matches']}) | Dual OOF Sub MAE ({sp['n_cached_matches']}) | Sub Delta | Modes Picked |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for bk_label, bk_key in (
        ("v5 + v7.1 Base", "v5_v71_base"),
        ("v7 + v7.1 Base", "v7_v71_base"),
        ("v7 + Prior T5 Base", "v7_prior_t5_base"),
    ):
        blk = summary["backbones"][bk_key]
        for fold_label, fkey in (("12-Fold LOVO", "lovo_12fold"), ("4-Fold LOFO", "lofo_4fold")):
            fb = blk[fkey]
            b216 = fb["base_full_216"]["mean_mae_best"]
            o216 = fb["oof_full_216"]["mean_mae_best"]
            bsub = fb["base_triggered_subset"].get("mean_mae_best", 0.0)
            osub = fb["oof_triggered_subset"].get("mean_mae_best", 0.0)
            ms = ", ".join(sorted(set(fb["fold_modes"].values())))
            lines.append(
                f"| {bk_label} ({fold_label}) | {b216:.4f} | **{o216:.4f}** | {o216 - b216:+.4f} | "
                f"{bsub:.4f} | **{osub:.4f}** | {osub - bsub:+.4f} | `{ms}` |"
            )

    lines.extend(
        [
            "",
            "## 4. Fusion Policy Ablation on Triggered Cohort (Diagnostic, `v7 + v7.1 Base`)",
            "",
            f"| Fusion Policy | Full 216 MAE | Triggered {sp['n_cached_matches']} MAE | Sub Exact % | Sub >2 pt | Improved | Regressed |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    v7_diag = summary["backbones"]["v7_v71_base"]["mode_diagnostics"]
    for m in FUSION_MODES:
        dm = v7_diag[m]
        f216 = dm["full_216"]["mean_mae_best"]
        sub = dm["triggered_subset"]
        lines.append(
            f"| `{m}` | {f216:.4f} | **{sub['mean_mae_best']:.4f}** | {sub['exact_match_pct']:.1f}% | "
            f"{sub['big_misses_gt2']} | {dm['n_improved']} | {dm['n_regressed']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Per-Match Audit on All Triggered Matches (`v7 + v7.1 Base` vs Best Non-Noop Mode & Standalone Dual-Evidence)",
            "",
            "| Role | Match ID | RefVis | GT | Base | Dual Standalone | Best Non-Noop | Ref/Pos Evs | Base Err -> Best Err |",
            "| --- | --- | ---: | --- | --- | --- | --- | :---: | --- |",
        ]
    )
    for row in summary["per_match_audit"]:
        lines.append(
            f"| `{row['cohort_role']}` | `{row['match_id']}` | {row['ref_visible_pct']:.1f}% | "
            f"{row['gt_pts']} | {row['base_pts']} | {row['dual_standalone_pts']} | "
            f"**{row['best_mode_pts']}** | {row['n_ref_evs']}/{row['n_pos_evs']} | "
            f"{row['err_base']:.1f} -> **{row['err_best_mode']:.1f}** |"
        )

    lines.extend(
        [
            "",
            "## 6. Zero-Zero Low-Visibility Regression Guard Audit",
            "",
            "| Match ID | RefVis | GT | Base | Dual Standalone | Pos Evs Fired | Verdict |",
            "| --- | ---: | --- | --- | --- | ---: | --- |",
        ]
    )
    for row in summary["zero_guard_audit"]:
        lines.append(
            f"| `{row['match_id']}` | {row['ref_visible_pct']:.1f}% | {row['gt_pts']} | "
            f"{row['base_pts']} | {row['dual_standalone_pts']} | {row['n_pos_evs']} | {row['verdict']} |"
        )

    lines.extend(["", "## 7. Honest Verdict", summary["verdict"]])
    text = "\n".join(lines) + "\n"
    assert "\u2014" not in text and "\u2013" not in text, "Em-dash/en-dash forbidden!"
    return text


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="Run Gemini 4 Neon Dual-Evidence API calls.")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate cached outputs only (zero API spend).")
    parser.add_argument("--smoke", action="store_true", help="Run 1 short triggered match as a live API smoke test.")
    parser.add_argument("--smoke-match-id", type=str, default="", help="Optional specific match_id for --smoke.")
    parser.add_argument("--max-targets", type=int, default=25)
    parser.add_argument("--max-budget-usd", type=float, default=3.45)
    parser.add_argument("--short-fps", type=float, default=3.0)
    parser.add_argument("--long-fps", type=float, default=2.0)
    parser.add_argument("--long-threshold-sec", type=float, default=300.0)
    parser.add_argument("--service-tier", type=str, default="flex")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--force-refresh", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-prefix", type=Path, default=DEFAULT_OUT_PREFIX)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    records = load_clean_v24_calibration_records(DEFAULT_DATASET)
    rec_by_id = {str(r["match_id"]): r for r in records}
    vis_stats = extract_scaleaug_visibility_stats(DEFAULT_FX_SCALEAUG)
    states_by_id = _load_calibration_state_changes(DEFAULT_STATES)

    logger.info("Building v7 + v7.1 stack context for causal selection and baseline...")
    ctx_v7_v71 = _build_stack_context(
        records,
        DEFAULT_V7_SHARDS,
        DEFAULT_FX_STD,
        DEFAULT_NEON_CACHE,
        DEFAULT_D1_CACHE,
        DEFAULT_T3_CACHE,
        DEFAULT_CHUNKED_CACHE,
        DEFAULT_PRIOR_HF5_CACHE,
        DEFAULT_V71_CACHE,
        states_by_id,
        use_v71_base=True,
    )

    causal = select_causal_dual_evidence_targets(
        records,
        vis_stats,
        ctx_v7_v71["cv_by_id"],
        ctx_v7_v71["neon_san_by_id"],
        states_by_id,
        max_targets=int(args.max_targets),
    )
    selected_ids: list[str] = list(causal["selected_ids"])
    logger.info(
        "Causal targets: Gate A=%d, Gate B=%d, Union=%d -> Selected=%d",
        causal["n_gate_a_low_ref_vis"],
        causal["n_gate_b_pos_mismatch"],
        causal["n_triggered_union"],
        causal["n_selected"],
    )

    # Load existing cache
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    existing = _load_json_dir(args.cache_dir, "match_id")
    spent_tbl = sum(float(d.get("pricing_table_cost_usd", 0.0)) for d in existing.values())
    spent_cons = sum(float(d.get("estimated_cost_usd", 0.0)) for d in existing.values())
    guard = BudgetGuard(max_budget_usd=float(args.max_budget_usd), basis="pricing_table")
    guard.spent_pricing_table_usd = round(spent_tbl, 6)
    guard.spent_conservative_usd = round(spent_cons, 6)
    guard.call_count = len(existing)

    if args.smoke or (args.collect and not args.eval_only):
        if args.smoke:
            if args.smoke_match_id:
                run_ids = [args.smoke_match_id]
            else:
                # Pick shortest Gate A non-zero match for fast verification
                run_ids = [
                    min(
                        selected_ids,
                        key=lambda m: (
                            0 if causal["selected_by_id"][m]["cohort_role"] == "gate_a_low_ref_vis" else 1,
                            causal["selected_by_id"][m]["duration_sec"],
                        ),
                    )
                ]
        else:
            run_ids = selected_ids

        pending = [m for m in run_ids if args.force_refresh or m not in existing]
        logger.info(
            "Dual-Evidence collection: %d cached, %d pending / %d targets | spent=$%.4f / cap=$%.2f",
            len(existing),
            len(pending),
            len(run_ids),
            spent_tbl,
            args.max_budget_usd,
        )
        if pending:
            api_key = (get_settings().gemini_api_key or "").strip()
            if not api_key:
                raise RuntimeError("Missing ROLLMETRICS_GEMINI_API_KEY / GEMINI_API_KEY")
            client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=600000))

            def _worker(idx_mid: tuple[int, str]) -> tuple[str, dict[str, Any] | None]:
                idx, mid = idx_mid
                rec = rec_by_id[mid]
                ev = ctx_v7_v71["cv_by_id"][mid]
                try:
                    res = run_single_match_dual_evidence(
                        rec,
                        ev,
                        ctx_v7_v71["id_header_by_id"][mid],
                        vis_stats.get(mid) or {},
                        states_by_id.get(mid) or [],
                        cache_dir=args.cache_dir,
                        client=client,
                        service_tier=args.service_tier,
                        short_clip_fps=args.short_fps,
                        long_clip_fps=args.long_fps,
                        long_clip_threshold_sec=args.long_threshold_sec,
                        budget_guard=guard,
                        force_refresh=args.force_refresh,
                    )
                    gt_a = int(rec["in_clip_verified_points_a"])
                    gt_b = int(rec["in_clip_verified_points_b"])
                    da = int(res["adjudicated_points_a"])
                    db = int(res["adjudicated_points_b"])
                    bpts = ctx_v7_v71["base_rows_by_id"][mid]["pred_pts"]
                    logger.info(
                        "[Dual %d/%d %gfps %s] %s rv=%.1f%% gt=(%d,%d) base=%s dual=(%d,%d) "
                        "ref=%d pos=%d rej=%d in=%d out=%d th=%d cost=$%.4f tot=$%.4f/$%.2f lat=%.1fs",
                        idx + 1,
                        len(pending),
                        float(res["fps"]),
                        res["service_tier"],
                        mid,
                        float(res["ref_visible_pct"]),
                        gt_a,
                        gt_b,
                        bpts,
                        da,
                        db,
                        int(res["n_ref_signal_events"]),
                        int(res["n_offscreen_pos_events"]),
                        int(res["n_rejected_events"]),
                        int(res["input_tokens"]),
                        int(res["output_tokens"]),
                        int(res["thought_tokens"]),
                        float(res["pricing_table_cost_usd"]),
                        guard.spent_pricing_table_usd,
                        args.max_budget_usd,
                        float(res["latency_ms"]) / 1000.0,
                    )
                    return mid, res
                except BudgetExceededError as exc:
                    logger.warning("Budget cap reached before %s: %s", mid, exc)
                    return mid, None
                except Exception:
                    logger.exception("Dual-Evidence failed on %s", mid)
                    return mid, None

            max_w = 1 if args.smoke else max(1, int(args.concurrency))
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                futs = [pool.submit(_worker, (i, mid)) for i, mid in enumerate(pending)]
                for fut in as_completed(futs):
                    mid, res = fut.result()
                    if res is not None:
                        existing[mid] = res

    if args.smoke:
        logger.info("Smoke run complete. Spent=$%.4f", guard.spent_pricing_table_usd)
        return 0

    # Re-adjudicate all cached files deterministically (in case adjudication rules were refined)
    dual_cached: dict[str, dict[str, Any]] = {}
    for mid in selected_ids:
        p = args.cache_dir / f"{mid}.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        adj = adjudicate_dual_evidence_with_ibjjf_engine(
            d.get("raw_parsed") or {},
            duration_sec=ctx_v7_v71["cv_by_id"][mid].duration_sec,
            offscreen_intervals=list((vis_stats.get(mid) or {}).get("offscreen_intervals") or []),
            state_changes=states_by_id.get(mid) or [],
        )
        d.update(adj)
        dual_cached[mid] = d

    # Build v5 + v7.1 and v7 + Prior T5 contexts for full cross-backbone evaluation
    ctx_v5_v71 = _build_stack_context(
        records,
        DEFAULT_V5_SHARDS,
        DEFAULT_FX_STD,
        DEFAULT_NEON_CACHE,
        DEFAULT_D1_CACHE,
        DEFAULT_T3_CACHE,
        DEFAULT_CHUNKED_CACHE,
        DEFAULT_PRIOR_HF5_CACHE,
        DEFAULT_V71_CACHE,
        states_by_id,
        use_v71_base=True,
    )
    ctx_v7_t5 = _build_stack_context(
        records,
        DEFAULT_V7_SHARDS,
        DEFAULT_FX_STD,
        DEFAULT_NEON_CACHE,
        DEFAULT_D1_CACHE,
        DEFAULT_T3_CACHE,
        DEFAULT_CHUNKED_CACHE,
        DEFAULT_PRIOR_HF5_CACHE,
        DEFAULT_V71_CACHE,
        states_by_id,
        use_v71_base=False,
    )

    selected_set = set(selected_ids)
    backbones_out: dict[str, Any] = {}
    for bkey, ctx in (
        ("v5_v71_base", ctx_v5_v71),
        ("v7_v71_base", ctx_v7_v71),
        ("v7_prior_t5_base", ctx_v7_t5),
    ):
        lovo = evaluate_nested_oof_dual_evidence(
            records, ctx, dual_cached, vis_stats, selected_set, "video_id"
        )
        lofo = evaluate_nested_oof_dual_evidence(
            records, ctx, dual_cached, vis_stats, selected_set, "hud_template"
        )
        mode_diags: dict[str, Any] = {}
        cached_sel = [m for m in selected_ids if m in dual_cached]
        for m in FUSION_MODES:
            imp, reg = _diff_rows(
                cached_sel,
                ctx["base_rows_by_id"],
                lovo["mode_rows"][m],
                causal["selected_by_id"],
                dual_cached,
            )
            mode_diags[m] = {
                **lovo["diagnostic_all_modes"][m],
                "n_improved": len(imp),
                "n_regressed": len(reg),
                "improved": imp,
                "regressed": reg,
            }
        backbones_out[bkey] = {
            "lovo_12fold": {k: v for k, v in lovo.items() if k not in ("oof_rows_by_id", "mode_rows")},
            "lofo_4fold": {k: v for k, v in lofo.items() if k not in ("oof_rows_by_id", "mode_rows")},
            "mode_diagnostics": mode_diags,
        }

    # Pick best non-noop mode on v7_v71_base for per-match diagnostic table
    v7_md = backbones_out["v7_v71_base"]["mode_diagnostics"]
    non_noop_modes = [m for m in FUSION_MODES if m != "noop_keep_base"]
    best_non_noop = min(
        non_noop_modes,
        key=lambda m: float((v7_md[m].get("triggered_subset") or {}).get("mean_mae_best", 999.0)),
    )
    v7_lovo_full = evaluate_nested_oof_dual_evidence(
        records, ctx_v7_v71, dual_cached, vis_stats, selected_set, "video_id"
    )

    per_match_audit: list[dict[str, Any]] = []
    zero_guard_audit: list[dict[str, Any]] = []
    for mid in selected_ids:
        if mid not in dual_cached:
            continue
        dc = dual_cached[mid]
        ci = causal["selected_by_id"][mid]
        base_r = ctx_v7_v71["base_rows_by_id"][mid]
        best_r = v7_lovo_full["mode_rows"][best_non_noop][mid]
        da, db = int(dc["adjudicated_points_a"]), int(dc["adjudicated_points_b"])
        dual_err = compute_match_score_metrics(
            int(base_r["gt_pts"][0]), int(base_r["gt_pts"][1]), da, db
        )["err_best"]
        row = {
            "match_id": mid,
            "cohort_role": ci["cohort_role"],
            "ref_visible_pct": ci["ref_visible_pct"],
            "gt_pts": list(base_r["gt_pts"]),
            "base_pts": list(base_r["pred_pts"]),
            "dual_standalone_pts": [da, db],
            "best_mode": best_non_noop,
            "best_mode_pts": list(best_r["pred_pts"]),
            "n_ref_evs": int(dc["n_ref_signal_events"]),
            "n_pos_evs": int(dc["n_offscreen_pos_events"]),
            "n_rej_evs": int(dc["n_rejected_events"]),
            "err_base": float(base_r["err_best"]),
            "err_dual_standalone": float(dual_err),
            "err_best_mode": float(best_r["err_best"]),
        }
        per_match_audit.append(row)
        if ci["cohort_role"] == "zero_pred_low_vis_guard" or (
            base_r["gt_pts"] == [0, 0] and ci["ref_visible_pct"] < 85.0
        ):
            fp = (da + db) > 0 and base_r["gt_pts"] == [0, 0]
            zero_guard_audit.append(
                {
                    **row,
                    "verdict": "FALSE_POSITIVE" if fp else ("TRUE_RESCUE" if base_r["gt_pts"] != [0, 0] and dual_err < float(base_r["err_best"]) else "CLEAN"),
                }
            )

    cached_vals = list(dual_cached.values())
    tot_tbl = round(sum(float(d.get("pricing_table_cost_usd", 0.0)) for d in cached_vals), 6)
    tot_cons = round(sum(float(d.get("estimated_cost_usd", 0.0)) for d in cached_vals), 6)
    spend_summary = {
        "n_cached_matches": len(cached_vals),
        "n_flex_calls": sum(1 for d in cached_vals if d.get("service_tier") == "flex"),
        "n_standard_calls": sum(1 for d in cached_vals if d.get("service_tier") != "flex"),
        "total_pricing_table_usd": tot_tbl,
        "total_conservative_usd": tot_cons,
        "mean_pricing_table_usd": round(tot_tbl / max(1, len(cached_vals)), 6),
        "mean_latency_sec": round(
            sum(float(d.get("latency_ms", 0.0)) for d in cached_vals) / (1000.0 * max(1, len(cached_vals))),
            2,
        ),
        "total_ref_signal_events": sum(int(d.get("n_ref_signal_events", 0)) for d in cached_vals),
        "total_offscreen_pos_events": sum(int(d.get("n_offscreen_pos_events", 0)) for d in cached_vals),
        "total_rejected_events": sum(int(d.get("n_rejected_events", 0)) for d in cached_vals),
    }

    v7_lovo = backbones_out["v7_v71_base"]["lovo_12fold"]
    v7_lofo = backbones_out["v7_v71_base"]["lofo_4fold"]
    d_lovo = v7_lovo["oof_full_216"]["mean_mae_best"] - v7_lovo["base_full_216"]["mean_mae_best"]
    d_lofo = v7_lofo["oof_full_216"]["mean_mae_best"] - v7_lofo["base_full_216"]["mean_mae_best"]
    best_m_info = v7_md[best_non_noop]
    if d_lovo < -0.002 and d_lofo < -0.002:
        verdict = (
            f"POSITIVE: Dual-Evidence improves both 12-Fold LOVO ({d_lovo:+.4f} MAE) and "
            f"4-Fold LOFO ({d_lofo:+.4f} MAE) on Cal v2.4 (216). Best non-noop mode `{best_non_noop}` "
            f"scores {best_m_info['n_improved']} wins vs {best_m_info['n_regressed']} regressions on the "
            f"triggered cohort. Recommend ingesting into Wave 2 Meta-Combiner."
        )
    elif best_m_info["n_improved"] > best_m_info["n_regressed"] and float(best_m_info["triggered_subset"]["mean_mae_best"]) < float(v7_lovo["base_triggered_subset"]["mean_mae_best"]):
        verdict = (
            f"MIXED / SELECTIVE SIGNAL: Best non-noop policy `{best_non_noop}` reduces triggered-subset MAE "
            f"from {v7_lovo['base_triggered_subset']['mean_mae_best']:.4f} to "
            f"{best_m_info['triggered_subset']['mean_mae_best']:.4f} ({best_m_info['n_improved']} wins vs "
            f"{best_m_info['n_regressed']} regressions), while nested LOVO/LOFO delta is {d_lovo:+.4f}/{d_lofo:+.4f}. "
            f"Keep cached features for Wave 2 Meta-Combiner gating rather than unconditional override."
        )
    else:
        verdict = (
            f"NEGATIVE / OVER-FIRES: Dual-Evidence does not beat the existing stack under nested LOVO/LOFO "
            f"({d_lovo:+.4f} / {d_lofo:+.4f}); best non-noop mode `{best_non_noop}` has "
            f"{best_m_info['n_improved']} wins vs {best_m_info['n_regressed']} regressions. "
            f"Do NOT promote unconditional position-inferred scoring; use only as a diagnostic signal."
        )

    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "best_non_noop_mode": best_non_noop,
        "causal_selection": {k: v for k, v in causal.items() if k != "all_causal_by_id"},
        "spend": spend_summary,
        "backbones": backbones_out,
        "per_match_audit": per_match_audit,
        "zero_guard_audit": zero_guard_audit,
        "verdict": verdict,
    }

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(f"{args.out_prefix}.json")
    md_path = Path(f"{args.out_prefix}.md")
    _atomic_write_json(json_path, summary)
    md_text = render_markdown_report(summary)
    md_path.write_text(md_text, encoding="utf-8")
    logger.info("Wrote %s and %s", json_path, md_path)
    logger.info("Verdict: %s", verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
