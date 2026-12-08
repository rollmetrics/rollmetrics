"""Unique per-reel instrumental soundtrack generation powered by Lyria 3.5."""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import uuid
from pathlib import Path
from typing import Any

_LOGGER = logging.getLogger(__name__)

LYRIA_MODEL_ID = "lyria-3.5"

_VIBE_PALETTES: dict[str, list[str]] = {
    "boom_bap": [
        "classic instrumental boom-bap hip-hop beat at 91 BPM with warm electric piano chords, punchy acoustic snare, tight kick drum, deep upright bassline, and subtle vinyl warmth",
        "underground instrumental boom-bap groove at 93 BPM featuring muted jazz trumpet accents, crisp drum break, warm sub bass, and head-nodding pocket",
        "gritty boom-bap instrumental at 89 BPM with soulful chopped minor piano loop, crisp rimshot snare, deep bass groove, and atmospheric vinyl texture",
        "golden-era hip-hop instrumental at 92 BPM combining moody cello riffs, punchy acoustic drum break, fat kick, and subtle jazzy guitar licks",
        "athletic boom-bap instrumental at 94 BPM with warm vintage keys, crunchy breakbeat drums, horn hits on the downbeat, and steady bass bounce",
        "late-night boom-bap beat at 90 BPM with vintage vibraphone chords, crisp hi-hat swing, heavy kick-snare pocket, and deep walking bassline",
        "focused jiu-jitsu highlight boom-bap beat at 92 BPM with mellow jazz flute accents, chunky drums, warm bass guitar, and confident forward momentum",
        "raw instrumental hip-hop at 88 BPM with dark electric piano stabs, booming kick, snappy snare, and hypnotic upright bass motif",
        "smooth soulful boom-bap instrumental at 91 BPM with warm organ chords, muted funk guitar, crisp snare snap, and rolling bassline",
        "cinematic boom-bap instrumental at 95 BPM with plucked harp motif, heavy breakbeat percussion, sub bass pulse, and triumphant brass swells",
        "classic athletic hip-hop instrumental at 90 BPM with staccato orchestral string stabs, punchy live drums, deep bass groove, and steady cadence",
        "confident boom-bap highlight beat at 93 BPM with smoky tenor saxophone phrases, tight rimshot groove, warm electric bass, and crisp vinyl crackle",
    ],
    "gritty_phonk": [
        "dark gritty phonk instrumental at 128 BPM with distorted 808 bass slides, crisp trap hi-hats, moody cowbell melody, and heavy sub punch",
        "underground dark phonk beat at 124 BPM with ominous analog synth lead, booming 808 kicks, metallic percussion, and tense athletic drive",
        "brooding lo-fi phonk instrumental at 120 BPM with eerie minor piano notes, rolling hi-hats, saturated sub bass, and relentless athletic energy",
        "driving drift phonk instrumental at 132 BPM with deep 808 glides, sharp snare hits, dark brass stabs, and hypnotic synth arpeggio",
        "gritty athletic phonk beat at 126 BPM with shadowy pad textures, punching kick drums, subtle distorted bell riff, and heavyweight low-end",
        "modern dark phonk instrumental at 122 BPM with crunchy percussion, resonant bassline, atmospheric dark chords, and driving cadence",
    ],
    "kinetic_drive": [
        "high-energy kinetic electronic sports instrumental at 128 BPM with driving analog synth bass, crisp breakbeat drums, and rising tension",
        "modern athletic highlight instrumental at 124 BPM with pulsing bassline, tight live drums, uplifting synth chords, and clean percussive drop",
        "sleek liquid drum-and-bass sports instrumental at 168 BPM with tight rolling breakbeat, warm sub bass, and glossy atmospheric synth swells",
        "cinematic athletic highlight instrumental at 118 BPM with punchy hybrid percussion, rhythmic staccato strings, gritty electric bass, and triumphant build",
        "energetic funk-electronic groove at 116 BPM with snappy live drum kit, tight bass guitar, brass accents, and confident forward drive",
        "propulsive dark-electro highlight track at 126 BPM with crisp arpeggiated synths, punchy four-on-the-floor kick, and dynamic drop",
    ],
}

_SAFE_FALLBACK_PROMPTS: dict[str, str] = {
    "boom_bap": (
        "Original instrumental hip-hop sports highlight music at 92 BPM with crisp drums, "
        "warm electric piano, and deep bassline. Strictly instrumental only: no vocals or lyrics."
    ),
    "gritty_phonk": (
        "Original dark energetic electronic hip-hop sports highlight music at 126 BPM with "
        "heavy sub bass, crisp percussion, and atmospheric synth. Strictly instrumental only: no vocals or lyrics."
    ),
    "kinetic_drive": (
        "Original energetic electronic sports highlight music at 124 BPM with driving drums, "
        "pulsing synth bass, and uplifting chords. Strictly instrumental only: no vocals or lyrics."
    ),
}

_ENERGY_ARCS: list[str] = [
    "Starts immediately with a punchy groove within the first 2 seconds and builds steady momentum toward a triumphant finish.",
    "Opens with a tight 1-bar drum pickup straight into the main pocket, layering subtle percussion energy in the second half.",
    "Drops straight into a confident, head-nodding groove with clean dynamics and a strong climatic lift near the end.",
    "Begins crisp and locked-in right from bar one, escalating intensity smoothly through the middle and closing cleanly.",
]


def build_soundtrack_prompt(
    music_track: str,
    *,
    target_duration_sec: float = 45.0,
    match_context: dict[str, Any] | None = None,
    variation_seed: str | None = None,
) -> str:
    """Build a varied, strictly instrumental Lyria 3.5 prompt tailored to a match highlight reel."""
    key = (music_track or "boom_bap").strip().lower()
    palettes = _VIBE_PALETTES.get(key) or _VIBE_PALETTES["boom_bap"]
    seed_str = variation_seed or uuid.uuid4().hex
    digest = int(hashlib.sha256(f"{key}:{seed_str}".encode()).hexdigest(), 16)
    palette = palettes[digest % len(palettes)]
    arc = _ENERGY_ARCS[(digest >> 8) % len(_ENERGY_ARCS)]

    ctx = match_context or {}
    belt_label = str(ctx.get("belt_label") or "").strip()
    win_label = str(ctx.get("win_label") or "").strip().upper()
    mood_hint = (
        "high-stakes championship highlight reel"
        if "SUB" in win_label
        else "sharp technical grappling highlight reel"
    )
    if "no-gi" in belt_label.lower() or "nogi" in belt_label.lower():
        mood_hint = "fast-paced no-gi grappling highlight reel"

    dur_hint = max(35, min(95, round(float(target_duration_sec) + 10.0)))
    return (
        f"Compose an original instrumental soundtrack for a {mood_hint}: {palette}. "
        f"{arc} "
        f"Approximately {dur_hint} seconds long. "
        "Strictly instrumental only: no vocals, no singing, no rapping, no spoken words, no vocal chops."
    )


def _extract_audio_bytes_from_interaction(interaction: Any) -> bytes | None:
    audio_obj = getattr(interaction, "output_audio", None)
    data = getattr(audio_obj, "data", None) if audio_obj is not None else None
    if data is None and isinstance(audio_obj, dict):
        data = audio_obj.get("data")
    if data is None:
        steps = getattr(interaction, "steps", None) or []
        for step in reversed(list(steps)):
            content = getattr(step, "content", None) or (
                step.get("content") if isinstance(step, dict) else None
            )
            for part in list(content or []):
                ptype = getattr(part, "type", None) or (
                    part.get("type") if isinstance(part, dict) else None
                )
                if ptype == "audio":
                    pdata = getattr(part, "data", None) or (
                        part.get("data") if isinstance(part, dict) else None
                    )
                    if pdata:
                        data = pdata
                        break
            if data:
                break
    if not data:
        return None
    if isinstance(data, bytes):
        return data
    if isinstance(data, str):
        return base64.b64decode(data)
    return None


def generate_unique_soundtrack(
    output_path: Path,
    *,
    music_track: str,
    target_duration_sec: float = 45.0,
    api_key: str | None = None,
    match_context: dict[str, Any] | None = None,
    variation_seed: str | None = None,
    timeout_sec: float = 120.0,
    allow_in_test: bool = False,
) -> Path | None:
    """Generate a unique MP3 instrumental soundtrack via Lyria 3.5, returning None on fallback."""
    key = (music_track or "none").strip().lower()
    if key == "none":
        return None
    if not allow_in_test and os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    if os.environ.get("ROLLMETRICS_GENERATE_UNIQUE_SOUNDTRACK", "true").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        return None

    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        return None

    prompt = build_soundtrack_prompt(
        key,
        target_duration_sec=target_duration_sec,
        match_context=match_context,
        variation_seed=variation_seed,
    )
    try:
        from google import genai

        client = genai.Client(
            api_key=resolved_key,
            http_options={
                "api_version": "v1beta",
                "timeout": int(max(15.0, timeout_sec) * 1000),
            },
        )
        safe_prompt = _SAFE_FALLBACK_PROMPTS.get(key, _SAFE_FALLBACK_PROMPTS["boom_bap"])
        raw_bytes: bytes | None = None
        for attempt_idx, candidate_prompt in enumerate((prompt, safe_prompt)):
            try:
                interaction = client.interactions.create(
                    model=LYRIA_MODEL_ID,
                    input=candidate_prompt,
                )
                raw_bytes = _extract_audio_bytes_from_interaction(interaction)
                if raw_bytes and len(raw_bytes) >= 8192:
                    break
            except Exception as exc:
                err_txt = str(exc).lower()
                if attempt_idx == 0 and any(
                    tok in err_txt
                    for tok in ("recitation", "copyright", "content_blocked", "blocked", "policy")
                ):
                    _LOGGER.info("Lyria 3.5 prompt blocked by safety check; retrying with clean prompt")
                    continue
                raise
        if not raw_bytes or len(raw_bytes) < 8192:
            _LOGGER.warning("Lyria 3.5 returned empty or tiny audio payload for track=%s", key)
            return None
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(".part.mp3")
        tmp_path.write_bytes(raw_bytes)
        os.replace(tmp_path, output_path)
        return output_path
    except Exception:
        _LOGGER.warning("Lyria 3.5 soundtrack generation failed; falling back to bundled track", exc_info=True)
        return None
