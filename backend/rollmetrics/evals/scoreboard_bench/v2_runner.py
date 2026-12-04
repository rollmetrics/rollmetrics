"""Scoreboard-v2 GCS-backed benchmark runner with referee-leakage and failure-mode diagnostics."""

from __future__ import annotations

import base64
import datetime as dt
import json
import logging
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from rollmetrics.config import Settings, get_settings
from rollmetrics.encyclopedia.annotator import build_storyboard_sheets
from rollmetrics.encyclopedia.gcs_vault import GCSVault
from rollmetrics.evals.scoreboard_bench.masking import _find_binary
from rollmetrics.evals.scoreboard_bench.metrics import aggregate_split_metrics, score_match_prediction
from rollmetrics.evals.scoreboard_bench.ref_ablation import (
    detect_standing_referee_box,
    evaluate_pre_signal_cutoff,
    render_ref_ablated_clip,
)
from rollmetrics.evals.scoreboard_bench.runner import (
    AGENTIC_VIDEO_SCORING_SCHEMA,
    _reconcile_observed_winner,
    adjudicate_raw_events_to_prediction,
    load_labels_jsonl,
    load_matches_jsonl,
)
from rollmetrics.evals.scoreboard_bench.schema import (
    GroundTruthMatchLabel,
    MatchManifestEntry,
    MatchPredictionRecord,
)
from rollmetrics.evals.scoreboard_bench.splits import enforce_split_discipline, load_and_verify_splits
from rollmetrics.evals.scoreboard_bench.stabilization_verifier import (
    apply_6s_zoom_verification,
    dedupe_rapid_duplicate_events,
)
from rollmetrics.providers.base import coerce_raw_event, parse_json_lenient
from rollmetrics.rules.schema import AgeDivision, BeltRank, MatchDivisionConfig, UniformType

logger = logging.getLogger(__name__)


def _load_annotations_map(v2_dir: Path) -> dict[str, dict[str, Any]]:
    path = v2_dir / "annotations.jsonl"
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            if mid := obj.get("match_id"):
                out[str(mid)] = obj
    return out


def _extract_mid_frame(video_path: Path) -> Image.Image | None:
    ffmpeg = _find_binary("ffmpeg")
    if not ffmpeg:
        return None
    with tempfile.TemporaryDirectory() as td:
        jpg = Path(td) / "mid.jpg"
        subprocess.run(
            [ffmpeg, "-y", "-ss", "15.0", "-i", str(video_path), "-frames:v", "1", str(jpg)],
            check=False,
            capture_output=True,
            timeout=30,
        )
        if jpg.exists():
            with Image.open(jpg) as im:
                return im.convert("RGB")
    return None


def _build_v2_scoring_prompt(
    entry: MatchManifestEntry,
    div_cfg: MatchDivisionConfig,
    bout_dur: float,
    *,
    prompt_variant: Literal["standard_ref_aware", "grappling_only", "id_locked_v2"],
) -> str:
    id_block = (
        f"ATHLETE IDENTITY ANCHOR (CRITICAL - NEVER SWAP A AND B):\n"
        f"- Athlete A = {div_cfg.athlete_a_appearance} (starts on LEFT side of the mat at t=0s).\n"
        f"- Athlete B = {div_cfg.athlete_b_appearance} (starts on RIGHT side of the mat at t=0s).\n"
        "Re-verify Gi/rashguard color before EVERY single scoring event. Never assign a top pass or sweep "
        "to the athlete who is on bottom."
    )

    if prompt_variant == "grappling_only":
        return (
            "You are an IBJJF Black Belt Head Referee evaluating a BJJ match with NO scoreboard and NO referee "
            "assistance (simulating gym sparring / matside phone footage).\n"
            f"Division: {entry.age_division.upper()} {entry.belt.upper()} BELT ({entry.uniform.upper()}). "
            f"Clip duration: 0.0s to {bout_dur:.1f}s.\n"
            f"{id_block}\n"
            "Score STRICTLY from grappling mechanics and body control (DO NOT rely on referee hand signals):\n"
            "- +2 pts: takedown, sweep (bottom guard player reverses to top), or knee_on_belly held >= 3.0s.\n"
            "- +3 pts: guard_pass (top player clears legs to side control / north-south) held >= 3.0s.\n"
            "- +4 pts: mount or back_control (both hooks or body triangle) held >= 3.0s.\n"
            "- +1 advantage: near-pass, near-sweep, or deep submission threat held 1.0..2.9s (< 3.0s).\n"
            "- penalty: stalling (20s inactivity) or technical foul.\n"
            "- submission: tap, verbal tap, or stoppage at any point.\n"
            "Emit timestamps at the moment the 3.0s stabilization completes (before any referee hand signal).\n"
            "Return strict JSON matching `{summary, events, observed_winner, observed_win_method}`."
        )

    if prompt_variant == "id_locked_v2":
        return (
            "You are an official IBJJF Black Belt Head Referee scoring a blind BJJ match video "
            "(scoreboard blacked out).\n"
            f"Division: {entry.age_division.upper()} {entry.belt.upper()} BELT ({entry.uniform.upper()}). "
            f"Clip duration: 0.0s to {bout_dur:.1f}s.\n"
            f"{id_block}\n"
            "THREE MANDATORY CHECKS ON EVERY EXCHANGE:\n"
            "1. IDENTITY CHECK: Confirm which Gi/rashguard color is attacking/on-top before setting `athlete` to A or B.\n"
            "2. 3.0-SECOND STABILIZATION CHECK: Count 3 full seconds of clear control in-bounds before awarding "
            "2 pts (takedown/sweep/knee_on_belly), 3 pts (guard_pass), or 4 pts (mount/back_control). "
            "If the opponent scrambles out in 1.0..2.9s, emit `advantage` (+1 adv), NOT points.\n"
            "3. FINISH & WINNER CHECK: Check the end of the bout carefully for a tap/submission or the referee's "
            "final hand raise (`observed_winner`: A or B, `observed_win_method`).\n"
            "Emit `timestamp_sec` at the exact moment control stabilizes or the exchange completes.\n"
            "Return strict JSON matching `{summary, events, observed_winner, observed_win_method}`."
        )

    # standard_ref_aware
    return (
        "You are an official IBJJF Black Belt Head Referee watching a full continuous BJJ match video "
        "whose on-screen scoreboard has been completely blacked out.\n"
        f"Division: {entry.age_division.upper()} {entry.belt.upper()} BELT ({entry.uniform.upper()}). "
        f"Clip duration: 0.0s to {bout_dur:.1f}s.\n"
        f"{id_block}\n"
        "Track both athletes and observe official IBJJF scoring and referee signals:\n"
        "- +2 pts: takedown, sweep, knee_on_belly (>= 3.0s) / 2 fingers\n"
        "- +3 pts: guard_pass (>= 3.0s) / 3 fingers\n"
        "- +4 pts: mount or back_control (>= 3.0s) / 4 fingers\n"
        "- +1 advantage: near-pass, near-sweep, or horizontal arm signal\n"
        "- penalty: stalling / minor_foul; submission: tap or stoppage; dq: serious_foul\n"
        "- Report observed_winner (A or B) and observed_win_method.\n"
        "Return strict JSON matching `{summary, events, observed_winner, observed_win_method}`."
    )


def score_segmented_clip_agentic(
    entry: MatchManifestEntry,
    gt: GroundTruthMatchLabel,
    clip_path: Path,
    *,
    model_id: str,
    prompt_variant: Literal["standard_ref_aware", "grappling_only", "id_locked_v2"] = "standard_ref_aware",
    thinking_level: str = "medium",
    dedupe_cooldown_sec: float = 0.0,
    zoom_verifier_model: str = "",
    settings: Settings | None = None,
) -> MatchPredictionRecord:
    """Scores a pre-masked, time+space segmented GCS clip via Gemini 4 Agentic Video Understanding."""
    from google import genai
    from google.genai import types

    cfg = settings or get_settings()
    if not cfg.gemini_api_key.strip():
        raise RuntimeError("GEMINI_API_KEY is required for cloud agentic video scoring.")

    client = genai.Client(
        api_key=cfg.gemini_api_key.strip(),
        http_options=types.HttpOptions(timeout=480000),
    )

    bout_dur = max(10.0, gt.active_bout_end_sec - gt.active_bout_start_sec)
    div_cfg = MatchDivisionConfig(
        uniform=UniformType(entry.uniform),
        belt=BeltRank(entry.belt),
        age_division=AgeDivision(entry.age_division),
        duration_sec=round(bout_dur),
        athlete_a_name="Athlete A",
        athlete_a_appearance=gt.athlete_a_appearance or entry.athlete_a_appearance,
        athlete_b_name="Athlete B",
        athlete_b_appearance=gt.athlete_b_appearance or entry.athlete_b_appearance,
    )
    prompt = _build_v2_scoring_prompt(entry, div_cfg, bout_dur, prompt_variant=prompt_variant)

    # Extract t=3s anchor frame from already-masked segmented clip
    anchor_bytes: bytes | None = None
    ffmpeg = _find_binary("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [
                ffmpeg, "-y", "-ss", "3.0", "-i", str(clip_path), "-frames:v", "1",
                "-vf", "scale=640:-2", "-q:v", "3", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
            ],
            check=False,
            capture_output=True,
            timeout=30,
        )
        if proc.returncode == 0 and proc.stdout:
            anchor_bytes = proc.stdout

    from rollmetrics.video.motion_pause_scorer import _call_with_transient_retries

    uploaded = _call_with_transient_retries(lambda: client.files.upload(file=str(clip_path)))
    try:
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            st = str(getattr(uploaded, "state", "") or "").upper()
            if st.endswith("ACTIVE") or st == "ACTIVE":
                break
            if st.endswith("FAILED"):
                raise RuntimeError(f"Gemini File API failed for {entry.match_id}")
            time.sleep(2.0)
            up_name = uploaded.name
            uploaded = _call_with_transient_retries(lambda _n=up_name: client.files.get(name=_n))

        items: list[dict[str, Any]] = []
        if anchor_bytes:
            items.append({"type": "image", "data": base64.b64encode(anchor_bytes).decode("ascii"), "mime_type": "image/jpeg"})
        items.append({"type": "video", "uri": uploaded.uri, "mime_type": "video/mp4", "processing": "agentic"})
        items.append({"type": "text", "text": prompt})

        t0 = time.perf_counter()
        resp = _call_with_transient_retries(
            lambda: client.interactions.create(
                model=model_id,
                input=items,
                generation_config={"thinking_level": thinking_level},
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": AGENTIC_VIDEO_SCORING_SCHEMA,
                },
            )
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        out_txt = str(getattr(resp, "output_text", "") or getattr(resp, "text", "") or "")
        u = getattr(resp, "usage", None)
        in_tok = int(getattr(u, "total_input_tokens", 0) or 0) if u else 0
        th_tok = int(getattr(u, "total_thought_tokens", 0) or 0) if u else 0
        out_tok = (int(getattr(u, "total_output_tokens", 0) or 0) + th_tok) if u else 0

        parsed = parse_json_lenient(out_txt)
        raw_evs = [ev for item in (parsed.get("events") or []) if (ev := coerce_raw_event(item)) is not None]
        if zoom_verifier_model:
            raw_evs, z_stats = apply_6s_zoom_verification(
                raw_evs,
                video_path=clip_path,
                division=div_cfg,
                verifier_model=zoom_verifier_model,
                settings=cfg,
            )
            in_tok += z_stats["verifier_in_tokens"]
            out_tok += z_stats["verifier_out_tokens"]
        elif dedupe_cooldown_sec > 0.0:
            raw_evs = dedupe_rapid_duplicate_events(raw_evs, cooldown_sec=dedupe_cooldown_sec)
        rec = adjudicate_raw_events_to_prediction(
            match_id=entry.match_id,
            model_id=model_id,
            division=div_cfg,
            raw_events=raw_evs,
            leakage_verified=True,
            latency_ms=latency_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            bout_duration_sec=bout_dur,
            thought_tokens=th_tok,
            thinking_level=thinking_level,
        )
        rec = _reconcile_observed_winner(
            rec,
            str(parsed.get("observed_winner", "") or ""),
            str(parsed.get("observed_win_method", "") or ""),
        )
        rec.model_id = f"{model_id}:{prompt_variant}"
        return rec
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Ignoring Gemini file cleanup error: %s", exc)


def score_segmented_clip_storyboard(
    entry: MatchManifestEntry,
    gt: GroundTruthMatchLabel,
    clip_path: Path,
    *,
    model_id: str,
    prompt_variant: Literal["standard_ref_aware", "grappling_only", "id_locked_v2"] = "standard_ref_aware",
    settings: Settings | None = None,
) -> MatchPredictionRecord:
    """Scores a pre-masked segmented clip via timestamped storyboard sheets (Ollama local or Gemma 4 cloud)."""
    import httpx

    cfg = settings or get_settings()
    bout_dur = max(10.0, gt.active_bout_end_sec - gt.active_bout_start_sec)
    div_cfg = MatchDivisionConfig(
        uniform=UniformType(entry.uniform),
        belt=BeltRank(entry.belt),
        age_division=AgeDivision(entry.age_division),
        duration_sec=round(bout_dur),
        athlete_a_name="Athlete A",
        athlete_a_appearance=gt.athlete_a_appearance or entry.athlete_a_appearance,
        athlete_b_name="Athlete B",
        athlete_b_appearance=gt.athlete_b_appearance or entry.athlete_b_appearance,
    )
    prompt = _build_v2_scoring_prompt(entry, div_cfg, bout_dur, prompt_variant=prompt_variant)
    sheets = build_storyboard_sheets(clip_path, duration_sec=bout_dur, max_sheets=3)

    t0 = time.perf_counter()
    in_tok = 0
    out_tok = 0
    if model_id.startswith("ollama/"):
        ollama_model = model_id.split("/", 1)[1]
        b64_imgs = [base64.b64encode(s).decode("ascii") for s in sheets]
        resp = httpx.post(
            f"{cfg.ollama_base_url.rstrip('/')}/api/chat",
            json={
                "model": ollama_model,
                "stream": False,
                "format": "json",
                "messages": [{"role": "user", "content": prompt, "images": b64_imgs}],
                "options": {"temperature": 0.1},
            },
            timeout=240.0,
        )
        resp.raise_for_status()
        data = resp.json()
        out_txt = str(((data.get("message") or {}).get("content")) or "")
        in_tok = int(data.get("prompt_eval_count") or 0)
        out_tok = int(data.get("eval_count") or 0)
    else:
        from google import genai

        client = genai.Client(api_key=cfg.gemini_api_key.strip())
        items: list[dict[str, Any]] = [
            {"type": "image", "data": base64.b64encode(s).decode("ascii"), "mime_type": "image/jpeg"}
            for s in sheets
        ]
        items.append({"type": "text", "text": prompt})
        resp_g = client.interactions.create(
            model=model_id,
            input=items,
            response_format={"type": "text", "mime_type": "application/json", "schema": AGENTIC_VIDEO_SCORING_SCHEMA},
        )
        out_txt = str(getattr(resp_g, "output_text", "") or getattr(resp_g, "text", "") or "")
        u = getattr(resp_g, "usage", None)
        in_tok = int(getattr(u, "total_input_tokens", 0) or 0) if u else 0
        out_tok = int(getattr(u, "total_output_tokens", 0) or 0) if u else 0

    latency_ms = (time.perf_counter() - t0) * 1000.0
    parsed = parse_json_lenient(out_txt)
    raw_evs = [ev for item in (parsed.get("events") or []) if (ev := coerce_raw_event(item)) is not None]
    rec = adjudicate_raw_events_to_prediction(
        match_id=entry.match_id,
        model_id=model_id,
        division=div_cfg,
        raw_events=raw_evs,
        leakage_verified=True,
        latency_ms=latency_ms,
        input_tokens=in_tok,
        output_tokens=out_tok,
        bout_duration_sec=bout_dur,
    )
    rec = _reconcile_observed_winner(
        rec,
        str(parsed.get("observed_winner", "") or ""),
        str(parsed.get("observed_win_method", "") or ""),
    )
    rec.model_id = f"{model_id}:{prompt_variant}"
    return rec


def diagnose_failure_modes(
    preds: list[MatchPredictionRecord],
    labels: dict[str, GroundTruthMatchLabel],
    annotations: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Computes failure-mode breakdown: A/B ID swaps, missed events, false positives, and ref-signal gap."""
    id_swaps: list[str] = []
    zero_event_underpreds: list[str] = []
    winner_wrong: list[str] = []
    pre_f1s: list[float] = []
    full_f1s: list[float] = []
    gaps: list[float] = []
    per_match_rows: list[dict[str, Any]] = []

    for pred in preds:
        gt = labels.get(pred.match_id)
        if gt is None:
            continue
        m_score = score_match_prediction(gt, pred)
        pa, pb = pred.final_score_a.points, pred.final_score_b.points
        ga, gb = gt.final_score_a.points, gt.final_score_b.points
        direct_err = abs(pa - ga) + abs(pb - gb)
        swapped_err = abs(pb - ga) + abs(pa - gb)
        is_swap = (direct_err - swapped_err) >= 2 and (pa != pb) and (ga != gb)
        if is_swap:
            id_swaps.append(pred.match_id)
        if len(pred.events) == 0 and len(gt.events) >= 2:
            zero_event_underpreds.append(pred.match_id)
        win_ok = bool(m_score.get("winner_ok", pred.winner == gt.winner))
        if not win_ok:
            winner_wrong.append(pred.match_id)

        ann = annotations.get(pred.match_id) or {}
        ref_sigs = [
            float(s["video_sec"])
            for s in ((ann.get("vision_metadata") or {}).get("referee_signals") or [])
            if isinstance(s, dict) and "video_sec" in s
        ]
        # Shift ref_sigs relative to bout start for elapsed alignment
        rel_sigs = [max(0.0, t - gt.active_bout_start_sec) for t in ref_sigs]
        ref_rep = evaluate_pre_signal_cutoff(pred, gt, ref_signal_times=rel_sigs, lead_sec=1.5)
        full_f1s.append(ref_rep.full_mat_event_f1)
        pre_f1s.append(ref_rep.pre_signal_event_f1)
        gaps.append(ref_rep.ref_signal_dependency_gap)

        pts_errs = m_score.get("pts_abs_errors") or [0, 0]
        per_match_rows.append(
            {
                "match_id": pred.match_id,
                "gt_score": f"{ga}-{gb}",
                "pred_score": f"{pa}-{pb}",
                "gt_winner": gt.winner,
                "pred_winner": pred.winner,
                "winner_correct": win_ok,
                "points_mae": round(sum(pts_errs) / max(1, len(pts_errs)), 2),
                "full_f1": ref_rep.full_mat_event_f1,
                "pre_signal_f1": ref_rep.pre_signal_event_f1,
                "ref_gap": ref_rep.ref_signal_dependency_gap,
                "is_id_swap": is_swap,
                "gt_events": len(gt.events),
                "pred_events": len(pred.events),
            }
        )

    n = max(1, len(per_match_rows))
    return {
        "evaluated_matches": len(per_match_rows),
        "id_swap_count": len(id_swaps),
        "id_swap_rate": round(len(id_swaps) / n, 4),
        "id_swap_match_ids": id_swaps,
        "zero_event_underpred_count": len(zero_event_underpreds),
        "winner_wrong_count": len(winner_wrong),
        "mean_full_mat_f1": round(sum(full_f1s) / n, 4),
        "mean_pre_signal_f1": round(sum(pre_f1s) / n, 4),
        "mean_ref_signal_dependency_gap": round(sum(gaps) / n, 4),
        "per_match": per_match_rows,
    }


def score_segmented_clip_motion_pause(
    entry: MatchManifestEntry,
    gt: GroundTruthMatchLabel,
    clip_path: Path,
    *,
    chunk_model: str,
    verifier_model: str,
    prompt_variant: Literal["standard_ref_aware", "grappling_only", "id_locked_v2"] = "id_locked_v2",
    dedupe_cooldown_sec: float = 8.0,
    settings: Settings | None = None,
) -> MatchPredictionRecord:
    """Scores a pre-masked segmented clip via Motion-Pause Adaptive Chunking + Stage-2 Biomechanical Verifier."""
    from rollmetrics.video.motion_pause_scorer import score_video_motion_pause_me

    cfg = settings or get_settings()
    bout_dur = max(10.0, gt.active_bout_end_sec - gt.active_bout_start_sec)
    div_cfg = MatchDivisionConfig(
        uniform=UniformType(entry.uniform),
        belt=BeltRank(entry.belt),
        age_division=AgeDivision(entry.age_division),
        duration_sec=round(bout_dur),
        athlete_a_name="Athlete A",
        athlete_a_appearance=gt.athlete_a_appearance or entry.athlete_a_appearance,
        athlete_b_name="Athlete B",
        athlete_b_appearance=gt.athlete_b_appearance or entry.athlete_b_appearance,
    )
    mp_out = score_video_motion_pause_me(
        video_path=clip_path,
        division=div_cfg,
        chunk_model=chunk_model,
        verifier_model=verifier_model,
        prompt_variant=prompt_variant,
        settings=cfg,
    )
    raw_evs = mp_out.events
    if dedupe_cooldown_sec > 0.0:
        raw_evs = dedupe_rapid_duplicate_events(raw_evs, cooldown_sec=dedupe_cooldown_sec)

    rec = adjudicate_raw_events_to_prediction(
        match_id=entry.match_id,
        model_id=chunk_model,
        division=div_cfg,
        raw_events=raw_evs,
        leakage_verified=True,
        latency_ms=mp_out.latency_ms,
        input_tokens=mp_out.input_tokens,
        output_tokens=mp_out.output_tokens,
        bout_duration_sec=bout_dur,
        thought_tokens=mp_out.thought_tokens,
        thinking_level="medium",
    )
    rec.cost_usd = mp_out.cost_usd
    rec = _reconcile_observed_winner(rec, mp_out.observed_winner, mp_out.observed_win_method)
    return rec


def score_segmented_clip_global_var(
    entry: MatchManifestEntry,
    gt: GroundTruthMatchLabel,
    clip_path: Path,
    *,
    primary_model: str = "gemini-4-neon",
    companion_model: str = "gemini-4-hydrogen",
    var_model: str = "gemini-4-neon",
    prompt_variant: Literal["standard_ref_aware", "grappling_only", "id_locked_v2"] = "id_locked_v2",
    settings: Settings | None = None,
) -> MatchPredictionRecord:
    """Scores a pre-masked segmented clip via Stage 0 Identity Grounding + Dual-Global Proposal + Video VAR."""
    from rollmetrics.video.global_var_scorer import score_video_global_var

    cfg = settings or get_settings()
    bout_dur = max(10.0, gt.active_bout_end_sec - gt.active_bout_start_sec)
    div_cfg = MatchDivisionConfig(
        uniform=UniformType(entry.uniform),
        belt=BeltRank(entry.belt),
        age_division=AgeDivision(entry.age_division),
        duration_sec=round(bout_dur),
        athlete_a_name="Athlete A",
        athlete_a_appearance=gt.athlete_a_appearance or entry.athlete_a_appearance,
        athlete_b_name="Athlete B",
        athlete_b_appearance=gt.athlete_b_appearance or entry.athlete_b_appearance,
    )
    gv_out = score_video_global_var(
        video_path=clip_path,
        division=div_cfg,
        primary_model=primary_model,
        companion_model=companion_model,
        var_model=var_model,
        prompt_variant=prompt_variant,
        settings=cfg,
    )
    rec = adjudicate_raw_events_to_prediction(
        match_id=entry.match_id,
        model_id=primary_model,
        division=div_cfg,
        raw_events=gv_out.events,
        leakage_verified=True,
        latency_ms=gv_out.latency_ms,
        input_tokens=gv_out.input_tokens,
        output_tokens=gv_out.output_tokens,
        bout_duration_sec=bout_dur,
        thought_tokens=gv_out.thought_tokens,
        thinking_level="medium",
    )
    rec.cost_usd = gv_out.cost_usd
    # Only break dead 0-0 / 6-counter ties using full-match positional dominance (never override real points/adv/pen!)
    if rec.winner == "referee_decision" and gv_out.tiebreak_leader in ("A", "B"):
        rec.winner = gv_out.tiebreak_leader  # type: ignore[assignment]
        rec.method = "advantages"
    return rec


def score_segmented_clip_agentic_consensus(
    entry: MatchManifestEntry,
    gt: GroundTruthMatchLabel,
    clip_path: Path,
    *,
    primary_model: str = "gemini-4-neon",
    tiebreaker_model: str = "gemini-4-carbon",
    num_passes: int = 3,
    allow_referee_signals: bool = True,
    use_mat_tracker: bool = False,
    use_som_overlay: bool = False,
    som_hard_bouts_only: bool = False,
    mixed_grappling_pass: bool = False,
    ref_authority_mode: bool = False,
    tiebreaker_background: bool = True,
    settings: Settings | None = None,
) -> MatchPredictionRecord:
    """Scores a pre-masked segmented clip via k=3 agentic Neon consensus + targeted Carbon tie-breaker."""
    from rollmetrics.video.agentic_consensus_scorer import score_video_agentic_consensus

    cfg = settings or get_settings()
    bout_dur = max(10.0, gt.active_bout_end_sec - gt.active_bout_start_sec)
    div_cfg = MatchDivisionConfig(
        uniform=UniformType(entry.uniform),
        belt=BeltRank(entry.belt),
        age_division=AgeDivision(entry.age_division),
        duration_sec=round(bout_dur),
        athlete_a_name="Athlete A",
        athlete_a_appearance=gt.athlete_a_appearance or entry.athlete_a_appearance,
        athlete_b_name="Athlete B",
        athlete_b_appearance=gt.athlete_b_appearance or entry.athlete_b_appearance,
    )
    ac_out = score_video_agentic_consensus(
        video_path=clip_path,
        division=div_cfg,
        primary_model=primary_model,
        tiebreaker_model=tiebreaker_model,
        num_passes=num_passes,
        allow_referee_signals=allow_referee_signals,
        use_mat_tracker=use_mat_tracker,
        use_som_overlay=use_som_overlay,
        som_hard_bouts_only=som_hard_bouts_only,
        mixed_grappling_pass=mixed_grappling_pass,
        ref_authority_mode=ref_authority_mode,
        tiebreaker_background=tiebreaker_background,
        settings=cfg,
    )
    rec = adjudicate_raw_events_to_prediction(
        match_id=entry.match_id,
        model_id=primary_model,
        division=div_cfg,
        raw_events=ac_out.events,
        leakage_verified=True,
        latency_ms=ac_out.latency_ms,
        input_tokens=ac_out.input_tokens,
        output_tokens=ac_out.output_tokens,
        bout_duration_sec=bout_dur,
        thought_tokens=ac_out.thought_tokens,
        thinking_level="medium",
    )
    rec.cost_usd = ac_out.cost_usd
    if rec.winner == "referee_decision" and ac_out.tiebreak_leader in ("A", "B"):
        rec.winner = ac_out.tiebreak_leader  # type: ignore[assignment]
        rec.method = "advantages"
    return rec


def run_scoreboard_v2_eval(
    *,
    v2_dir: Path,
    split: Literal["calibration", "heldout"] = "calibration",
    model_id: str = "gemini-4-hydrogen",
    prompt_variant: Literal["standard_ref_aware", "grappling_only", "id_locked_v2"] = "standard_ref_aware",
    strategy: Literal[
        "whole_video",
        "motion_pause_me",
        "motion_pause_hybrid",
        "global_var",
        "agentic_consensus",
        "agentic_consensus_tracked",
        "agentic_consensus_ref_auth",
    ] = "whole_video",
    ref_masked: bool = False,
    dedupe_cooldown_sec: float = 0.0,
    zoom_verifier_model: str = "",
    max_matches: int | None = None,
    match_ids: list[str] | None = None,
    parallel_matches: int = 1,
    tuning_mode: bool = True,
    bucket: str = "gs://rollmetrics-ibjjf-vault",
    force_recompute: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Runs a disciplined, GCS-backed evaluation on rollmetrics-scoreboard-v2."""
    cfg = settings or get_settings()
    entries = load_matches_jsonl(v2_dir / "matches.jsonl")
    labels = load_labels_jsonl(v2_dir / "labels.jsonl")
    annotations = _load_annotations_map(v2_dir)
    splits = load_and_verify_splits(v2_dir / "splits.json")

    enforce_split_discipline(
        splits_path=v2_dir / "splits.json",
        requested_split=split,
        tuning_mode=tuning_mode,
        run_id=f"v2-{model_id}-{prompt_variant}-{strategy}-refmask{int(ref_masked)}",
    )

    target_ids = set(splits.calibration_match_ids if split == "calibration" else splits.heldout_match_ids)
    if match_ids:
        target_ids &= set(match_ids)
    # Filter to OCR-labeled matches in the requested split
    eval_entries = [e for e in entries if e.match_id in target_ids and e.match_id in labels]
    if max_matches is not None and max_matches > 0:
        eval_entries = eval_entries[:max_matches]

    cache_path = v2_dir / "predictions_cache.jsonl"
    suffix = ""
    if strategy != "whole_video":
        suffix += f":{strategy}"
    if ref_masked:
        suffix += ":ref_masked"
    if zoom_verifier_model:
        suffix += f":zoom_{zoom_verifier_model}"
    elif dedupe_cooldown_sec > 0.0:
        suffix += f":dedupe_{int(dedupe_cooldown_sec)}s"
    variant_key = f"{model_id}:{prompt_variant}{suffix}"
    cached: dict[tuple[str, str], MatchPredictionRecord] = {}
    if cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = MatchPredictionRecord.model_validate_json(ln)
                cached[(rec.match_id, rec.model_id)] = rec

    vault = GCSVault(bucket=bucket)
    scratch = cfg.runtime_dir / "encyclopedia" / "tmp" / "eval_v2"
    scratch.mkdir(parents=True, exist_ok=True)

    preds_by_id: dict[str, MatchPredictionRecord] = {}
    errors: list[dict[str, str]] = []
    ref_masked_applied = 0
    cache_lock = threading.Lock()

    def _eval_one_entry(entry: MatchManifestEntry) -> None:
        nonlocal ref_masked_applied
        gt = labels[entry.match_id]
        if not force_recompute and (entry.match_id, variant_key) in cached:
            with cache_lock:
                preds_by_id[entry.match_id] = cached[(entry.match_id, variant_key)]
            return

        safe_tag = variant_key.replace("/", "_").replace(":", "_")
        work_dir = scratch / f"{entry.match_id}_{safe_tag}"
        work_dir.mkdir(parents=True, exist_ok=True)
        seg_mp4 = work_dir / "segmented.mp4"
        input_mp4 = seg_mp4

        try:
            try:
                vault.download_file(f"clips/{entry.match_id}/segmented.mp4", seg_mp4)
            except Exception:  # noqa: BLE001
                vault.download_file(f"clips/{entry.match_id}/masked.mp4", seg_mp4)
            if ref_masked:
                mid_im = _extract_mid_frame(seg_mp4)
                if mid_im is not None:
                    rbox = detect_standing_referee_box(mid_im)
                    if rbox is not None:
                        if (
                            strategy
                            in (
                                "global_var",
                                "agentic_consensus",
                                "agentic_consensus_tracked",
                                "agentic_consensus_ref_auth",
                            )
                            and hasattr(rbox, "model_copy")
                            and getattr(rbox, "y1", 0.0) > 0.48
                        ):
                            rbox = rbox.model_copy(update={"y1": max(float(rbox.y0) + 0.16, 0.48)})
                        ablated_mp4 = work_dir / "ref_ablated.mp4"
                        ablate_mode: Literal["black", "blur"] = (
                            "blur"
                            if strategy
                            in (
                                "global_var",
                                "agentic_consensus",
                                "agentic_consensus_tracked",
                                "agentic_consensus_ref_auth",
                            )
                            else "black"
                        )
                        render_ref_ablated_clip(seg_mp4, ablated_mp4, rbox, mode=ablate_mode)
                        input_mp4 = ablated_mp4
                        with cache_lock:
                            ref_masked_applied += 1

            if strategy in ("agentic_consensus", "agentic_consensus_tracked", "agentic_consensus_ref_auth"):
                allow_ref_sigs = (not ref_masked) and (prompt_variant != "grappling_only")
                tracked_mode = strategy in ("agentic_consensus_tracked", "agentic_consensus_ref_auth")
                ref_auth_mode = strategy == "agentic_consensus_ref_auth"
                tb_model = "gemini-4-neon" if ref_auth_mode else "gemini-4-carbon"
                tb_bg = True if ref_auth_mode else (not tracked_mode)
                pred = score_segmented_clip_agentic_consensus(
                    entry=entry,
                    gt=gt,
                    clip_path=input_mp4,
                    primary_model=model_id,
                    tiebreaker_model=tb_model,
                    allow_referee_signals=allow_ref_sigs,
                    use_mat_tracker=tracked_mode,
                    use_som_overlay=tracked_mode,
                    som_hard_bouts_only=ref_auth_mode,
                    mixed_grappling_pass=tracked_mode,
                    ref_authority_mode=ref_auth_mode,
                    tiebreaker_background=tb_bg,
                    settings=cfg,
                )
                pred.model_id = variant_key
            elif strategy == "global_var":
                comp_mod = "gemini-4-hydrogen" if model_id != "gemini-4-hydrogen" else ""
                pred = score_segmented_clip_global_var(
                    entry=entry,
                    gt=gt,
                    clip_path=input_mp4,
                    primary_model=model_id,
                    companion_model=comp_mod,
                    var_model="gemini-4-neon",
                    prompt_variant=prompt_variant,
                    settings=cfg,
                )
                pred.model_id = variant_key
            elif strategy in ("motion_pause_me", "motion_pause_hybrid"):
                c_mod = "gemini-4-hydrogen" if strategy == "motion_pause_hybrid" else model_id
                v_mod = "gemini-4-neon" if strategy == "motion_pause_hybrid" else model_id
                eff_dedupe = dedupe_cooldown_sec if dedupe_cooldown_sec > 0.0 else 8.0
                pred = score_segmented_clip_motion_pause(
                    entry=entry,
                    gt=gt,
                    clip_path=input_mp4,
                    chunk_model=c_mod,
                    verifier_model=v_mod,
                    prompt_variant=prompt_variant,
                    dedupe_cooldown_sec=eff_dedupe,
                    settings=cfg,
                )
                pred.model_id = variant_key
            elif model_id.startswith("ollama/") or "gemma-4" in model_id:
                pred = score_segmented_clip_storyboard(
                    entry=entry,
                    gt=gt,
                    clip_path=input_mp4,
                    model_id=model_id,
                    prompt_variant=prompt_variant,
                    settings=cfg,
                )
                pred.model_id = variant_key
            else:
                pred = score_segmented_clip_agentic(
                    entry=entry,
                    gt=gt,
                    clip_path=input_mp4,
                    model_id=model_id,
                    prompt_variant=prompt_variant,
                    dedupe_cooldown_sec=dedupe_cooldown_sec,
                    zoom_verifier_model=zoom_verifier_model,
                    settings=cfg,
                )
                pred.model_id = variant_key

            with cache_lock:
                preds_by_id[entry.match_id] = pred
                cached[(pred.match_id, pred.model_id)] = pred
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(pred.model_dump_json() + "\n")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Eval failed for %s (%s): %s", entry.match_id, variant_key, exc)
            with cache_lock:
                errors.append({"match_id": entry.match_id, "error": str(exc)})
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    if parallel_matches <= 1:
        for entry in eval_entries:
            _eval_one_entry(entry)
    else:
        with ThreadPoolExecutor(max_workers=parallel_matches) as ex:
            futs = [ex.submit(_eval_one_entry, entry) for entry in eval_entries]
            for fut in as_completed(futs):
                fut.result()

    preds = [preds_by_id[e.match_id] for e in eval_entries if e.match_id in preds_by_id]
    match_evals = [score_match_prediction(labels[p.match_id], p) for p in preds if p.match_id in labels]
    agg = aggregate_split_metrics(
        model_id=variant_key,
        split=split,
        match_evals=match_evals,
    )
    diag = diagnose_failure_modes(preds, labels, annotations)
    return {
        "benchmark_id": "rollmetrics-scoreboard-v2",
        "evaluated_at": dt.datetime.now(dt.UTC).isoformat(),
        "split": split,
        "model_id": model_id,
        "prompt_variant": prompt_variant,
        "strategy": strategy,
        "ref_masked": ref_masked,
        "ref_masked_applied": ref_masked_applied,
        "variant_key": variant_key,
        "metrics": agg.model_dump(),
        "diagnostics": diag,
        "errors": errors,
    }
