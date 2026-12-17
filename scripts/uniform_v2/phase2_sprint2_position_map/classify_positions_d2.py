#!/usr/bin/env python3
"""Ref-Blind BJJ Position Classifier powered by gemini-decision-2 (v1beta).

Evaluates chronological ref-blind athlete-pair crops from 100% masked videos and
returns calibrated probability distributions per sampled timestamp for:
  1. 11 canonical BJJ positions (`CANONICAL_POSITIONS`)
  2. Dominant/top/attacking athlete (`darker_gi_or_left`, `lighter_gi_or_right`, `neutral_equal`)
  3. Dedicated active submission / tap probability (`sub_active_noul`)

Hard Invariants:
  - Asserts 0 Heldout-103 and 0 quarantined match access.
  - Tracks EVERY Gemini API call (including smoke and safety fallbacks) in UnifiedCycleBudgetGuard.
  - NEVER prints Dev-Val-87 match IDs, predictions, or per-match diagnostics.
"""

from __future__ import annotations

import base64
import threading
import time
from typing import Any

import cv2
import numpy as np
from common_sprint2 import (
    CANONICAL_POSITIONS,
    DOMINANT_SIDES,
    UnifiedCycleBudgetGuard,
)
from google import genai

MODEL_NAME = "gemini-decision-2"

POSITION_CRITERIA: dict[str, str] = {
    "standing": "Both athletes upright on feet, grip fighting, clinch, or initiating a takedown.",
    "closed_guard": "Bottom athlete on back with legs wrapped and ankles locked around top athlete's waist (even if top athlete stacks or hunches forward).",
    "open_guard": "Bottom athlete on back/seated using feet/legs/hooks/grips against standing or kneeling top athlete (spider, lasso, DLR, butterfly, 50/50, seated).",
    "half_guard": "Bottom athlete on back/side entangling ONE leg of top athlete between their legs.",
    "side_control": "Top athlete cleanly PAST both legs controlling chest-to-chest, crossface, north-south, or kesa gatame.",
    "knee_on_belly": "Top athlete past the guard driving ONE knee firmly across bottom athlete's torso/belly while posting the other foot.",
    "mount": "Top athlete straddling bottom athlete's chest/torso with knees/feet on both sides (full, high, S-mount, technical mount).",
    "back_control": "Attacking athlete strictly BEHIND opponent's back with chest-to-back seatbelt and BOTH hooks inside thighs or body triangle (NOT top of guard or turtle without hooks).",
    "turtle": "Defending athlete balled up on hands and knees / elbows and knees protecting neck while attacker is beside or behind without hooks.",
    "submission_attempt": "Clear locked active choke, armbar, triangle, kimura, wristlock, or leglock causing defensive distress or visible tap.",
    "scramble_or_reset": "Fast mid-air/mid-roll scramble with no settled position, out-of-bounds walk-back reset, or post-match standup/hug/bow.",
}

DOMINANT_CRITERIA: dict[str, str] = {
    "darker_gi_or_left": "Athlete in the darker gi/rashguard (or starting left if outfits match) is on top, passing, pinning, taking the back, or applying the active submission.",
    "lighter_gi_or_right": "Athlete in the lighter gi/rashguard (or starting right if outfits match) is on top, passing, pinning, taking the back, or applying the active submission.",
    "neutral_equal": "Neither athlete has clear top/back/submission dominance (standing neutral, 50/50 scramble, reset, or unclear).",
}


def encode_crop_b64(img_bgr: np.ndarray, quality: int = 84) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode crop JPEG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def build_chunk_payload(
    chunk_items: list[dict[str, Any]],
    *,
    score_local_indices: list[int],
    anchor_item: dict[str, Any] | None = None,
    resolution: str = "medium",
    ask_submission_noul: bool = True,
    ask_match_end_submission: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Builds one batched gemini-decision-2 multimodal input + parallel per-frame questions."""
    inputs: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "You are an expert IBJJF Brazilian Jiu-Jitsu black-belt referee and film analyst. "
                "Below are chronological square crops of the TWO competing athletes from ONE BJJ match "
                "(any black rectangles intentionally mask the scoreboard or referee). "
                "Identify each target frame's exact BJJ position and which athlete is dominant (on top, "
                "pinning, on the back, or applying a submission). Keep the athlete identity label "
                "(`darker_gi_or_left` vs `lighter_gi_or_right`) strictly consistent across all frames "
                "based on gi/rashguard darkness (or initial left/right side if outfits are similar)."
            ),
        }
    ]

    if anchor_item is not None:
        inputs.append(
            {
                "type": "text",
                "text": (
                    f"=== IDENTITY ANCHOR FRAME (t={float(anchor_item['t_sec']):.1f}s): "
                    "use this early frame only to keep darker_gi_or_left vs lighter_gi_or_right consistent ==="
                ),
            }
        )
        inputs.append(
            {
                "type": "image",
                "mime_type": "image/jpeg",
                "data": anchor_item["b64"],
                "resolution": "low",
            }
        )

    for loc_i, item in enumerate(chunk_items):
        inputs.append(
            {
                "type": "text",
                "text": f"=== FRAME #{loc_i} (t={float(item['t_sec']):.1f}s) ===",
            }
        )
        inputs.append(
            {
                "type": "image",
                "mime_type": "image/jpeg",
                "data": item["b64"],
                "resolution": resolution,
            }
        )

    questions: dict[str, Any] = {}
    for loc_i in score_local_indices:
        t_s = float(chunk_items[loc_i]["t_sec"])
        questions[f"f_{loc_i}_pos"] = {
            "type": "choice",
            "instructions": (
                f"For FRAME #{loc_i} (t={t_s:.1f}s) ONLY (using adjacent frames for motion context): "
                "what is the canonical BJJ grappling position?"
            ),
            "criteria": POSITION_CRITERIA,
        }
        questions[f"f_{loc_i}_dom"] = {
            "type": "choice",
            "instructions": (
                f"For FRAME #{loc_i} (t={t_s:.1f}s) ONLY: which athlete is dominant "
                "(top/passing/pinning/back/submitting)?"
            ),
            "criteria": DOMINANT_CRITERIA,
        }
        if ask_submission_noul:
            questions[f"f_{loc_i}_sub"] = {
                "type": "noul",
                "instructions": (
                    f"For FRAME #{loc_i} (t={t_s:.1f}s) ONLY: is a locked submission hold "
                    "(choke, armbar, triangle, kimura, leglock) actively being applied or tapped to?"
                ),
                "criteria": {
                    "true_description": (
                        "Active locked choke, armbar, triangle, shoulder lock, leglock, or athlete tapping/ref stepping in for tap."
                    ),
                    "false_description": (
                        "Normal positional grappling, guard work, passing, pinning, standing, or reset with no locked submission."
                    ),
                },
            }

    if ask_match_end_submission:
        questions["match_end_submission"] = {
            "type": "noul",
            "instructions": (
                "Looking across the FULL chronological sequence of athlete grappling frames (especially "
                "the final grappling exchange right before the athletes release, stand up, or hug): "
                "did this BJJ match end by a SUBMISSION / TAP finish?"
            ),
            "criteria": {
                "true_description": (
                    "The final active grappling sequence shows a locked choke, armbar, triangle, kimura, "
                    "wristlock, or leglock (or tight finishing attack from back/mount/guard) followed by "
                    "the defender tapping or abruptly releasing and both athletes standing up / hugging to end the match."
                ),
                "false_description": (
                    "The match ended by regulation time expiring during normal positional grappling, "
                    "guard play, standing grip fighting, or stalling with no decisive finishing submission."
                ),
            },
        }

    return inputs, questions


class Decision2PositionRunner:
    """Thread-safe gemini-decision-2 client wrapper with budget guard and safety fallback."""

    def __init__(self, api_key: str, guard: UnifiedCycleBudgetGuard) -> None:
        self._api_key = api_key
        self._guard = guard
        self._tl = threading.local()

    def _client(self) -> genai.Client:
        c = getattr(self._tl, "client", None)
        if c is None:
            c = genai.Client(
                api_key=self._api_key,
                http_options={"api_version": "v1beta", "timeout": 120_000},
            )
            self._tl.client = c
        return c

    def _call_chunk(
        self,
        chunk_items: list[dict[str, Any]],
        score_local_indices: list[int],
        *,
        anchor_item: dict[str, Any] | None,
        resolution: str,
        ask_submission_noul: bool,
        ask_match_end_submission: bool,
        tag: str,
        split_v2: str,
    ) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
        inputs, questions = build_chunk_payload(
            chunk_items,
            score_local_indices=score_local_indices,
            anchor_item=anchor_item,
            resolution=resolution,
            ask_submission_noul=ask_submission_noul,
            ask_match_end_submission=ask_match_end_submission,
        )
        # Conservative reserve: ~$0.008 per chunk
        est_reserve = 0.010
        resv = self._guard.reserve(est_reserve)
        last_exc: Exception | None = None
        resp = None
        prohibited = False
        t0 = time.perf_counter()
        try:
            for attempt in range(4):
                try:
                    resp = self._client().decisions.create(
                        model=MODEL_NAME,
                        input=inputs,
                        questions=questions,
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    err_s = str(exc)
                    if "prohibited_content" in err_s:
                        prohibited = True
                        break
                    if "400" in err_s or "invalid_request" in err_s:
                        raise
                    time.sleep(2.0 * (attempt + 1))
        except Exception:
            self._guard.release(resv)
            raise

        api_ms = (time.perf_counter() - t0) * 1000.0
        if not prohibited:
            if resp is None:
                self._guard.release(resv)
                raise RuntimeError(f"gemini-decision-2 chunk failed: {last_exc}")
            in_tok = int(getattr(resp.usage, "total_input_tokens", 0) or 0)
            out_tok = int(getattr(resp.usage, "total_output_tokens", 0) or 0)
            cost = self._guard.record_call(
                model=MODEL_NAME,
                input_tokens=in_tok,
                output_tokens=out_tok,
                tag=tag,
                split_v2=split_v2,
                reserved_usd=resv,
                status="completed",
            )
            parsed: dict[int, dict[str, Any]] = {}
            for loc_i in score_local_indices:
                parsed[loc_i] = _extract_frame_answer(
                    resp.answers, loc_i, ask_submission_noul=ask_submission_noul
                )
            end_sub_noul = None
            end_sub_conf = None
            if ask_match_end_submission and "match_end_submission" in resp.answers:
                a_es = resp.answers["match_end_submission"]
                end_sub_noul = round(float(a_es.noul), 6)
                end_sub_conf = round(float(a_es.confidence), 5)
            return parsed, {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": cost,
                "api_ms": round(api_ms, 1),
                "n_questions": len(questions),
                "prohibited_fallback": False,
                "prohibited_skipped": 0,
                "match_end_submission_noul": end_sub_noul,
                "match_end_submission_confidence": end_sub_conf,
            }

        # Prohibited content fallback: isolate via smaller sub-chunks (size 12) before single-frame
        self._guard.release(resv)
        parsed = {}
        tot_in = 0
        tot_out = 0
        tot_cost = 0.0
        skipped = 0
        t_fb0 = time.perf_counter()

        def _score_subset(sub_locals: list[int]) -> None:
            nonlocal tot_in, tot_out, tot_cost, skipped
            if not sub_locals:
                return
            sub_items = [chunk_items[i] for i in sub_locals]
            sub_in, sub_q = build_chunk_payload(
                sub_items,
                score_local_indices=list(range(len(sub_items))),
                anchor_item=None,
                resolution=resolution,
                ask_submission_noul=ask_submission_noul,
            )
            r_sub = self._guard.reserve(0.004)
            sub_resp = None
            sub_prohib = False
            try:
                for attempt in range(3):
                    try:
                        sub_resp = self._client().decisions.create(
                            model=MODEL_NAME,
                            input=sub_in,
                            questions=sub_q,
                        )
                        break
                    except Exception as exc_s:
                        if "prohibited_content" in str(exc_s):
                            sub_prohib = True
                            break
                        if "400" in str(exc_s) or "invalid_request" in str(exc_s):
                            raise
                        time.sleep(1.5 * (attempt + 1))
            except Exception:
                self._guard.release(r_sub)
                raise

            if not sub_prohib and sub_resp is not None:
                i_t = int(getattr(sub_resp.usage, "total_input_tokens", 0) or 0)
                o_t = int(getattr(sub_resp.usage, "total_output_tokens", 0) or 0)
                c_u = self._guard.record_call(
                    model=MODEL_NAME,
                    input_tokens=i_t,
                    output_tokens=o_t,
                    tag=f"{tag}_fallback",
                    split_v2=split_v2,
                    reserved_usd=r_sub,
                    status="completed",
                )
                tot_in += i_t
                tot_out += o_t
                tot_cost += c_u
                for j, orig_loc in enumerate(sub_locals):
                    parsed[orig_loc] = _extract_frame_answer(
                        sub_resp.answers, j, ask_submission_noul=ask_submission_noul
                    )
                return

            self._guard.release(r_sub)
            if len(sub_locals) == 1:
                skipped += 1
                parsed[sub_locals[0]] = _uniform_fallback_answer()
                return
            mid_pt = len(sub_locals) // 2
            _score_subset(sub_locals[:mid_pt])
            _score_subset(sub_locals[mid_pt:])

        for b0 in range(0, len(score_local_indices), 12):
            _score_subset(score_local_indices[b0 : b0 + 12])

        return parsed, {
            "input_tokens": tot_in,
            "output_tokens": tot_out,
            "cost_usd": round(tot_cost, 7),
            "api_ms": round((time.perf_counter() - t_fb0) * 1000.0, 1),
            "n_questions": len(questions),
            "prohibited_fallback": True,
            "prohibited_skipped": skipped,
            "match_end_submission_noul": None,
            "match_end_submission_confidence": None,
        }

    def score_match_crops(
        self,
        crops: list[np.ndarray],
        frames_meta: list[dict[str, Any]],
        *,
        resolution: str = "medium",
        chunk_size: int = 24,
        context_overlap: int = 2,
        ask_submission_noul: bool = True,
        tag: str = "stage2",
        split_v2: str = "train",
        jpeg_quality: int = 84,
    ) -> dict[str, Any]:
        """Scores all chronological athlete crops for one match in overlapped chunks."""
        n = len(crops)
        assert n == len(frames_meta)
        items = [
            {
                "frame_idx": i,
                "t_sec": float(frames_meta[i]["t_sec"]),
                "b64": encode_crop_b64(crops[i], quality=jpeg_quality),
            }
            for i in range(n)
        ]

        # Pick an early anchor frame (near t=3-10s where both athletes are visible) for chunk consistency
        anchor_idx = min(1, n - 1) if n > 0 else 0
        for i in range(min(6, n)):
            if int(frames_meta[i].get("n_ath", 0)) >= 2:
                anchor_idx = i
                break

        preds: list[dict[str, Any]] = [{} for _ in range(n)]
        tot_in = 0
        tot_out = 0
        tot_cost = 0.0
        tot_api_ms = 0.0
        tot_q = 0
        n_chunks = 0
        any_prohibited = False
        tot_skipped = 0
        match_end_sub_noul: float | None = None
        match_end_sub_conf: float | None = None

        start = 0
        while start < n:
            end = min(n, start + chunk_size)
            is_last_chunk = end >= n
            ctx_start = max(0, start - context_overlap)
            ctx_end = min(n, end + (1 if end < n else 0))
            chunk_items = items[ctx_start:ctx_end]
            score_local = [g_i - ctx_start for g_i in range(start, end)]
            use_anchor = items[anchor_idx] if (ctx_start > anchor_idx) else None

            parsed, stats = self._call_chunk(
                chunk_items,
                score_local,
                anchor_item=use_anchor,
                resolution=resolution,
                ask_submission_noul=ask_submission_noul,
                ask_match_end_submission=is_last_chunk,
                tag=tag,
                split_v2=split_v2,
            )
            if stats.get("match_end_submission_noul") is not None:
                match_end_sub_noul = float(stats["match_end_submission_noul"])
                match_end_sub_conf = float(stats.get("match_end_submission_confidence") or 0.0)
            for loc_i, ans in parsed.items():
                g_i = ctx_start + loc_i
                preds[g_i] = {
                    "frame_idx": g_i,
                    "t_sec": float(frames_meta[g_i]["t_sec"]),
                    "n_ath": int(frames_meta[g_i]["n_ath"]),
                    "ref_in_crop": bool(frames_meta[g_i]["ref_in_crop"]),
                    "ref_masked": bool(frames_meta[g_i]["ref_masked"]),
                    "ref_iou": float(frames_meta[g_i]["ref_iou"]),
                    **ans,
                }

            tot_in += int(stats["input_tokens"])
            tot_out += int(stats["output_tokens"])
            tot_cost += float(stats["cost_usd"])
            tot_api_ms += float(stats["api_ms"])
            tot_q += int(stats["n_questions"])
            n_chunks += 1
            any_prohibited = any_prohibited or bool(stats["prohibited_fallback"])
            tot_skipped += int(stats["prohibited_skipped"])
            start = end

        return {
            "model": MODEL_NAME,
            "resolution": resolution,
            "chunk_size": chunk_size,
            "n_frames": n,
            "n_chunks": n_chunks,
            "n_questions": tot_q,
            "total_input_tokens": tot_in,
            "total_output_tokens": tot_out,
            "cost_usd": round(tot_cost, 7),
            "api_latency_ms": round(tot_api_ms, 1),
            "prohibited_fallback": any_prohibited,
            "prohibited_skipped": tot_skipped,
            "match_end_submission_noul": match_end_sub_noul,
            "match_end_submission_confidence": match_end_sub_conf,
            "frames": preds,
        }


def _extract_frame_answer(
    answers: dict[str, Any], loc_i: int, *, ask_submission_noul: bool
) -> dict[str, Any]:
    a_pos = answers[f"f_{loc_i}_pos"]
    a_dom = answers[f"f_{loc_i}_dom"]

    pos_probs_raw = a_pos.probabilities or {}
    pos_probs = {k: round(float(pos_probs_raw.get(k, 0.0)), 6) for k in CANONICAL_POSITIONS}
    dom_probs_raw = a_dom.probabilities or {}
    dom_probs = {k: round(float(dom_probs_raw.get(k, 0.0)), 6) for k in DOMINANT_SIDES}

    sub_noul = float(pos_probs.get("submission_attempt", 0.0))
    sub_conf = float(a_pos.confidence)
    if ask_submission_noul and f"f_{loc_i}_sub" in answers:
        a_sub = answers[f"f_{loc_i}_sub"]
        sub_noul = float(a_sub.noul)
        sub_conf = float(a_sub.confidence)

    return {
        "position_choice": str(a_pos.choice),
        "position_confidence": round(float(a_pos.confidence), 5),
        "position_probs": pos_probs,
        "dominant_choice": str(a_dom.choice),
        "dominant_confidence": round(float(a_dom.confidence), 5),
        "dominant_probs": dom_probs,
        "submission_noul": round(sub_noul, 6),
        "submission_noul_confidence": round(sub_conf, 5),
    }


def _uniform_fallback_answer() -> dict[str, Any]:
    u_pos = round(1.0 / len(CANONICAL_POSITIONS), 6)
    u_dom = round(1.0 / len(DOMINANT_SIDES), 6)
    return {
        "position_choice": "scramble_or_reset",
        "position_confidence": 0.0,
        "position_probs": {k: u_pos for k in CANONICAL_POSITIONS},
        "dominant_choice": "neutral_equal",
        "dominant_confidence": 0.0,
        "dominant_probs": {k: u_dom for k in DOMINANT_SIDES},
        "submission_noul": 0.0,
        "submission_noul_confidence": 0.0,
        "safety_skipped": True,
    }
