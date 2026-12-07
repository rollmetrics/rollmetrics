"""Cloud Gemini 4 (Hydrogen tracker + Neon adjudicator) and Gemma 4 Interactions API provider."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import time
from pathlib import Path
from typing import Any, Literal

try:
    from google import genai
except ImportError:  # pragma: no cover - optional for pure-CV GPU worker images
    genai = None  # type: ignore[assignment]

from rollmetrics.config import Settings, get_settings
from rollmetrics.providers.base import (
    ADJUDICATION_JSON_SCHEMA,
    FRAME_OBSERVATION_JSON_SCHEMA,
    VIDEO_ANALYSIS_JSON_SCHEMA,
    FrameObservation,
    VideoVisionResult,
    VisionProvider,
    build_division_context_prompt,
    coerce_frame_observation,
    coerce_raw_event,
    parse_json_lenient,
)
from rollmetrics.rules.schema import EventKind, MatchDivisionConfig, RawObservedEvent


def extract_interaction_text(interaction: Any) -> str:
    """Extracts JSON text blocks from a google-genai Interactions API response."""
    if interaction is None:
        return ""
    if isinstance(interaction, dict):
        outputs = interaction.get("outputs") or []
        parts = [
            str(b.get("text", ""))
            for b in outputs
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
        ]
        if parts:
            return "\n".join(parts)
        return str(interaction.get("text") or interaction.get("output_text") or "")

    outputs = getattr(interaction, "outputs", None)
    if outputs:
        parts = []
        for block in outputs:
            b_type = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
            if b_type == "text":
                b_text = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
                if b_text:
                    parts.append(str(b_text))
        if parts:
            return "\n".join(parts)

    for attr in ("text", "output_text"):
        val = getattr(interaction, attr, None)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def extract_interaction_usage(interaction: Any) -> tuple[int, int, int]:
    """Extracts (input_tokens, output_tokens, thought_tokens) from an Interaction response."""
    if interaction is None:
        return 0, 0, 0
    usage = (
        interaction.get("usage") if isinstance(interaction, dict) else getattr(interaction, "usage", None)
    )
    if usage is None:
        return 0, 0, 0

    def _uget(key: str) -> int:
        val = usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)
        return int(val) if isinstance(val, (int, float)) else 0

    in_tok = _uget("total_input_tokens") or _uget("input_tokens") or _uget("prompt_token_count")
    raw_out = _uget("total_output_tokens") or _uget("output_tokens") or _uget("candidates_token_count")
    thought_tok = _uget("total_thought_tokens") or _uget("thought_tokens")
    total_tok = _uget("total_tokens")
    if thought_tok > 0 and total_tok >= (in_tok + raw_out + thought_tok):
        out_tok = raw_out + thought_tok
    else:
        out_tok = raw_out
    return in_tok, out_tok, thought_tok


def _file_state_str(file_obj: Any) -> str:
    state = file_obj.get("state") if isinstance(file_obj, dict) else getattr(file_obj, "state", None)
    if state is None:
        return "ACTIVE"
    for attr in ("name", "value"):
        sub = getattr(state, attr, None)
        if isinstance(sub, str) and sub:
            return sub.upper()
    return str(state).upper()


def _supports_flex_tier(model: str) -> bool:
    m = (model or "").strip().lower()
    return m.startswith("gemini-") and "gemma" not in m


def _is_flex_fallback_error(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    msg = f"{type(exc).__name__}: {exc}".upper()
    return any(
        token in msg
        for token in (
            "503",
            "UNAVAILABLE",
            "429",
            "RESOURCE_EXHAUSTED",
            "DEADLINE_EXCEEDED",
            "OVERLOADED",
            "CAPACITY",
            "SERVICE_TIER",
            "TIMEOUT",
        )
    )


def estimate_gemini_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    service_tier: str = "standard",
) -> float:
    """Estimate USD cost for a Gemini/Gemma Interactions API call from token usage."""
    m = (model or "").strip().lower()
    if "gemma" in m:
        in_rate_per_m, out_rate_per_m = 0.10, 0.30
    elif any(k in m for k in ("neon", "carbon", "-pro")):
        in_rate_per_m, out_rate_per_m = 3.00, 15.00
    else:
        in_rate_per_m, out_rate_per_m = 1.50, 7.50

    tier = (service_tier or "standard").strip().lower()
    if tier in ("flex", "deferred"):
        tier_mult = 0.5
    elif tier == "priority":
        tier_mult = 1.75
    else:
        tier_mult = 1.0

    base_usd = (
        max(0, int(input_tokens)) * in_rate_per_m + max(0, int(output_tokens)) * out_rate_per_m
    ) / 1_000_000.0
    return round(base_usd * tier_mult, 6)


class GeminiCloudProvider(VisionProvider):
    """Gemini 4 Hydrogen fast tracker + Gemini 4 Neon frontier adjudicator via Interactions API."""

    profile_name = "cloud"

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
        use_gemma_api: bool = False,
        model_override: str | None = None,
        poll_interval_sec: float = 1.5,
        max_upload_wait_sec: float = 90.0,
        flex_retry_delay_sec: float | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self.use_gemma_api = use_gemma_api
        self.model_override = (model_override or "").strip() or None
        self.poll_interval_sec = poll_interval_sec
        self.max_upload_wait_sec = max_upload_wait_sec
        self.flex_retry_delay_sec = (
            (0.0 if self.settings.environment == "test" else 1.5)
            if flex_retry_delay_sec is None
            else max(0.0, float(flex_retry_delay_sec))
        )
        self.last_telemetry: dict[str, Any] = {
            "model_id": "",
            "latency_ms": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "thought_tokens": 0,
            "service_tier": "standard",
            "flex_fallback": False,
            "estimated_cost_usd": 0.0,
        }

    @property
    def client(self) -> Any:
        if self._client is None:
            api_key = self.settings.gemini_api_key
            if not api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is missing. Configure GEMINI_API_KEY or switch to 'local' Ollama profile."
                )
            self._client = genai.Client(api_key=api_key, http_options={"timeout": 900000})
        return self._client

    def _live_frame_model_id(self) -> str:
        if self.model_override:
            return self.model_override
        return self.settings.gemma_api_model

    def _tracker_model_id(self) -> str:
        if self.model_override:
            return self.model_override
        return self.settings.gemma_api_model if self.use_gemma_api else self.settings.tracker_model

    def _adjudicator_model_id(self) -> str:
        if self.model_override:
            return self.model_override
        return self.settings.gemma_api_model if self.use_gemma_api else self.settings.adjudicator_model

    async def _create_interaction(
        self,
        model: str,
        input_items: list[dict[str, Any]],
        thinking_level: str | None,
        schema: dict[str, Any],
        service_tier: str | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        kwargs: dict[str, Any] = {
            "model": model,
            "input": input_items,
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": schema,
            },
        }
        if thinking_level and "gemma" not in model.lower():
            kwargs["generation_config"] = {"thinking_level": thinking_level}

        requested_tier = (service_tier or "standard").strip().lower()
        use_flex = requested_tier == "flex" and _supports_flex_tier(model)
        if use_flex:
            kwargs["service_tier"] = "flex"
        elif requested_tier == "priority" and _supports_flex_tier(model):
            kwargs["service_tier"] = "priority"

        actual_tier = str(kwargs.get("service_tier") or "standard")
        flex_fallback = False

        t0 = time.perf_counter()
        if use_flex:
            interaction = None
            for attempt in range(2):
                try:
                    interaction = await asyncio.to_thread(self.client.interactions.create, **kwargs)
                    break
                except Exception as exc:
                    if not _is_flex_fallback_error(exc):
                        raise
                    msg_upper = f"{type(exc).__name__}: {exc}".upper()
                    is_shed_503 = "503" in msg_upper or "UNAVAILABLE" in msg_upper
                    if attempt == 0 and is_shed_503:
                        if self.flex_retry_delay_sec > 0:
                            await asyncio.sleep(self.flex_retry_delay_sec)
                        continue
                    std_kwargs = {k: v for k, v in kwargs.items() if k != "service_tier"}
                    actual_tier = "standard"
                    flex_fallback = True
                    interaction = await asyncio.to_thread(self.client.interactions.create, **std_kwargs)
                    break
        else:
            interaction = await asyncio.to_thread(self.client.interactions.create, **kwargs)

        latency_ms = round(max(0.01, (time.perf_counter() - t0) * 1000.0), 2)
        in_tok, out_tok, thought_tok = extract_interaction_usage(interaction)
        cost_usd = estimate_gemini_cost_usd(model, in_tok, out_tok, actual_tier)
        tel: dict[str, Any] = {
            "model_id": model,
            "latency_ms": latency_ms,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "thought_tokens": thought_tok,
            "service_tier": actual_tier,
            "flex_fallback": flex_fallback,
            "estimated_cost_usd": cost_usd,
        }
        self.last_telemetry = dict(tel)
        return interaction, tel

    async def _wait_for_file_active(self, uploaded_file: Any) -> Any:
        deadline = time.monotonic() + self.max_upload_wait_sec
        current = uploaded_file
        while True:
            state_str = _file_state_str(current)
            if "ACTIVE" in state_str:
                return current
            if "FAILED" in state_str or "ERROR" in state_str:
                name = getattr(current, "name", None) or "uploaded_video"
                raise RuntimeError(f"Gemini File API processing failed for {name} (state={state_str}).")
            if time.monotonic() >= deadline:
                name = getattr(current, "name", None) or "uploaded_video"
                raise TimeoutError(f"Timed out waiting for Gemini File {name} to become ACTIVE.")
            await asyncio.sleep(self.poll_interval_sec)
            file_name = current.get("name") if isinstance(current, dict) else getattr(current, "name", None)
            current = await asyncio.to_thread(self.client.files.get, name=file_name)

    async def analyze_live_frame(
        self,
        jpeg_bytes: bytes,
        division: MatchDivisionConfig,
        elapsed_sec: float = 0.0,
        current_position: str = "Standing",
        audio_transcript: str = "",
    ) -> FrameObservation:
        model = self._live_frame_model_id()
        b64_jpeg = base64.b64encode(jpeg_bytes).decode("ascii")
        audio_note = f"\nMat Audio Transcript: {audio_transcript}" if audio_transcript else ""
        prompt = (
            f"{build_division_context_prompt(division)}\n"
            f"Live Frame Elapsed Time: {elapsed_sec:.1f}s. Prior Position: {current_position}.{audio_note}\n"
            "Compare this frame against Prior Position. Identify the active BJJ position, set "
            "stabilizing_scoring_kind ('takedown', 'sweep', 'knee_on_belly', 'guard_pass', 'mount', "
            "'back_control', or 'none'; use 'guard_pass' for side control or north-south past the legs) "
            "whenever top_or_dominant_actor is establishing or holding scoring control toward 3.0s "
            "in-bounds, track combativeness for stalling detection, emit detected_events (with "
            f"timestamp_sec={elapsed_sec:.1f}) whenever a scoring move, advantage, foul, submission, "
            "or clear positional transition occurs, and give a sharp CTA corner cue for the locked athlete."
        )
        input_items = [
            {
                "type": "image",
                "data": b64_jpeg,
                "mime_type": "image/jpeg",
            },
            {
                "type": "text",
                "text": prompt,
            },
        ]
        try:
            interaction, tel = await self._create_interaction(
                model=model,
                input_items=input_items,
                thinking_level="low",
                schema=FRAME_OBSERVATION_JSON_SCHEMA,
            )
        except Exception:
            fallback_model = self.settings.tracker_model
            if self.model_override or model == fallback_model:
                raise
            model = fallback_model
            interaction, tel = await self._create_interaction(
                model=model,
                input_items=input_items,
                thinking_level="low",
                schema=FRAME_OBSERVATION_JSON_SCHEMA,
            )
        parsed = parse_json_lenient(extract_interaction_text(interaction))
        return coerce_frame_observation(
            parsed,
            elapsed_sec=elapsed_sec,
            model_used=model,
            latency_ms=tel["latency_ms"],
            input_tokens=tel["input_tokens"],
            output_tokens=tel["output_tokens"],
            telemetry=tel,
        )

    async def analyze_video(
        self,
        video_path: Path,
        division: MatchDivisionConfig,
        sample_fps: float = 0.5,
        burst_frames: list[tuple[float, bytes]] | None = None,
        use_sliding_windows: bool = True,
        chunk_sec: float = 40.0,
        overlap_sec: float = 5.0,
    ) -> VideoVisionResult:
        del sample_fps, burst_frames
        import contextlib
        import shutil
        import subprocess
        import tempfile

        from rollmetrics.rules.temporal_smoother import (
            deduplicate_overlapping_raw_events,
            smooth_scoring_events,
        )

        tracker_model = self._tracker_model_id()

        def _find_bin(name: str) -> str | None:
            for cand in (shutil.which(name), f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}"):
                if cand and Path(cand).is_file():
                    return cand
            return None

        def _probe_duration(path: Path) -> float | None:
            ffprobe = _find_bin("ffprobe")
            if not ffprobe or not path.is_file():
                return None
            try:
                proc = subprocess.run(
                    [
                        ffprobe,
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration",
                        "-of",
                        "default=noprint_wrappers=1:nokey=1",
                        str(path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                val = float((proc.stdout or "").strip())
                return val if val > 0 else None
            except (OSError, subprocess.SubprocessError, ValueError):
                return None

        windows: list[tuple[float, float]] = []
        ffmpeg_bin = _find_bin("ffmpeg") if use_sliding_windows else None
        if use_sliding_windows and ffmpeg_bin is not None:
            dur = _probe_duration(video_path)
            if dur is not None and dur > (chunk_sec + 15.0):
                stride = max(10.0, chunk_sec - overlap_sec)
                t_cur = 0.0
                while t_cur < dur:
                    t_end = min(dur, t_cur + chunk_sec)
                    if (t_end - t_cur) >= 8.0 or not windows:
                        windows.append((round(t_cur, 2), round(t_end, 2)))
                    if t_end >= dur:
                        break
                    t_cur += stride

        events: list[RawObservedEvent] = []
        coaching_notes: list[dict[str, Any]] = []
        parsed: dict[str, Any] = {}
        total_latency_ms = 0.0
        total_in_tok = 0
        total_out_tok = 0
        total_cost_usd = 0.0
        flex_fallbacks_count = 0
        tiers_seen: set[str] = set()
        configured_tier = self.settings.gemini_service_tier

        if len(windows) >= 2 and ffmpeg_bin is not None:
            sem = asyncio.Semaphore(4)
            with tempfile.TemporaryDirectory() as tmp_str:
                tmp_dir = Path(tmp_str)
                chunk_specs: list[tuple[int, float, float, Path]] = []
                for idx, (ws, we) in enumerate(windows):
                    cp = tmp_dir / f"chunk_{idx:02d}.mp4"
                    await asyncio.to_thread(
                        subprocess.run,
                        [
                            ffmpeg_bin,
                            "-y",
                            "-ss",
                            f"{ws:.2f}",
                            "-i",
                            str(video_path),
                            "-t",
                            f"{we - ws:.2f}",
                            "-c:v",
                            "libx264",
                            "-preset",
                            "fast",
                            "-crf",
                            "23",
                            "-an",
                            str(cp),
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    chunk_specs.append((idx, ws, we, cp))

                async def _analyze_chunk(
                    spec: tuple[int, float, float, Path],
                ) -> tuple[list[RawObservedEvent], list[dict[str, Any]], float, int, int, float, str, bool]:
                    _idx, ws, we, cp = spec
                    async with sem:
                        up = await asyncio.to_thread(self.client.files.upload, file=str(cp))
                        try:
                            act = await self._wait_for_file_active(up)
                            uri = act.get("uri") if isinstance(act, dict) else getattr(act, "uri", "")
                            c_prompt = (
                                f"{build_division_context_prompt(division)}\n"
                                f"Inspect this {we - ws:.0f}-second BJJ match segment (global time {ws:.0f}s to {we:.0f}s) "
                                "chronologically. Detect EVERY IBJJF scoring transition for BOTH athletes "
                                "(takedown, sweep, knee_on_belly, guard_pass, mount, back_control), exact in-bounds "
                                "stabilization duration in seconds (3.0s threshold), advantages, minor or serious technical "
                                "fouls, and submissions. Emit timestamp_sec relative to the start of THIS segment (0s to "
                                f"{we - ws:.0f}s)."
                            )
                            inter, tel = await self._create_interaction(
                                model=tracker_model,
                                input_items=[
                                    {
                                        "type": "video",
                                        "uri": uri,
                                        "mime_type": "video/mp4",
                                        "processing": "agentic",
                                    },
                                    {"type": "text", "text": c_prompt},
                                ],
                                thinking_level="medium",
                                schema=VIDEO_ANALYSIS_JSON_SCHEMA,
                                service_tier=configured_tier,
                            )
                            c_parsed = parse_json_lenient(extract_interaction_text(inter))
                            c_evs: list[RawObservedEvent] = []
                            for item in c_parsed.get("events", []) or []:
                                ev = coerce_raw_event(item)
                                if ev is not None:
                                    c_evs.append(
                                        ev.model_copy(
                                            update={"timestamp_sec": round(ws + ev.timestamp_sec, 1)}
                                        )
                                    )
                            c_notes = [
                                {
                                    **n,
                                    "timestamp_sec": round(
                                        ws + float(n.get("timestamp_sec", 0.0) or 0.0), 1
                                    ),
                                }
                                for n in (c_parsed.get("coaching_notes") or [])
                                if isinstance(n, dict)
                            ]
                            return (
                                c_evs,
                                c_notes,
                                float(tel["latency_ms"]),
                                int(tel["input_tokens"]),
                                int(tel["output_tokens"]),
                                float(tel.get("estimated_cost_usd", 0.0)),
                                str(tel.get("service_tier", "standard")),
                                bool(tel.get("flex_fallback", False)),
                            )
                        finally:
                            up_name = up.get("name") if isinstance(up, dict) else getattr(up, "name", "")
                            if up_name:
                                with contextlib.suppress(Exception):
                                    await asyncio.to_thread(self.client.files.delete, name=up_name)

                chunk_results = await asyncio.gather(*(_analyze_chunk(spec) for spec in chunk_specs))
                raw_merged: list[RawObservedEvent] = []
                for c_evs, c_notes, c_lat, c_in, c_out, c_cost, c_tier, c_fb in chunk_results:
                    raw_merged.extend(c_evs)
                    coaching_notes.extend(c_notes)
                    total_latency_ms = max(total_latency_ms, c_lat)
                    total_in_tok += c_in
                    total_out_tok += c_out
                    total_cost_usd += c_cost
                    tiers_seen.add(c_tier)
                    if c_fb:
                        flex_fallbacks_count += 1
                deduped = deduplicate_overlapping_raw_events(raw_merged, merge_window_sec=4.0)
                events = smooth_scoring_events(deduped, merge_window_sec=2.0, min_hold_sec=3.0)
                parsed = {
                    "summary": (
                        f"Analyzed video with {tracker_model} across {len(windows)} overlapping "
                        f"{int(chunk_sec)}s/{int(overlap_sec)}s sliding windows."
                    )
                }
        else:
            uploaded = await asyncio.to_thread(self.client.files.upload, file=str(video_path))
            active_file = await self._wait_for_file_active(uploaded)
            file_uri = (
                active_file.get("uri") if isinstance(active_file, dict) else getattr(active_file, "uri", "")
            )

            prompt = (
                f"{build_division_context_prompt(division)}\n"
                "Inspect the full BJJ match video chronologically. Detect every IBJJF scoring transition "
                "(takedown, sweep, knee_on_belly, guard_pass, mount, back_control), exact in-bounds "
                "stabilization duration in seconds (3.0s threshold), advantages, minor or serious technical "
                "fouls with canonical technique_slug, and submissions. Also generate CTA professor "
                "coaching_notes keyed to exact timestamps."
            )
            interaction, tracker_tel = await self._create_interaction(
                model=tracker_model,
                input_items=[
                    {
                        "type": "video",
                        "uri": file_uri,
                        "mime_type": "video/mp4",
                        "processing": "agentic",
                    },
                    {
                        "type": "text",
                        "text": prompt,
                    },
                ],
                thinking_level="medium",
                schema=VIDEO_ANALYSIS_JSON_SCHEMA,
                service_tier=configured_tier,
            )
            parsed = parse_json_lenient(extract_interaction_text(interaction))
            for item in parsed.get("events", []) or []:
                ev = coerce_raw_event(item)
                if ev is not None:
                    events.append(ev)

            coaching_notes = [n for n in (parsed.get("coaching_notes") or []) if isinstance(n, dict)]
            total_latency_ms = float(tracker_tel["latency_ms"])
            total_in_tok = int(tracker_tel["input_tokens"])
            total_out_tok = int(tracker_tel["output_tokens"])
            total_cost_usd = float(tracker_tel.get("estimated_cost_usd", 0.0))
            tiers_seen.add(str(tracker_tel.get("service_tier", "standard")))
            if tracker_tel.get("flex_fallback"):
                flex_fallbacks_count += 1

        ambiguous_indices = [
            idx
            for idx, ev in enumerate(events)
            if ev.occluded
            or ev.confidence < 0.72
            or ev.kind in (EventKind.SERIOUS_FOUL, EventKind.MINOR_FOUL)
            or (2.3 <= ev.hold_duration_sec < 3.4)
        ]
        dispute_rulings: list[dict[str, Any]] = []
        adjudicator_used = ""
        if ambiguous_indices:
            adj_res = await self.adjudicate_dispute_or_synthesize(
                events=events,
                division=division,
                ambiguous_indices=ambiguous_indices,
            )
            adjudicator_used = str(adj_res.get("model_used", self._adjudicator_model_id()))
            total_latency_ms = round(total_latency_ms + float(adj_res.get("latency_ms", 0.0)), 2)
            total_in_tok += int(adj_res.get("input_tokens", 0))
            total_out_tok += int(adj_res.get("output_tokens", 0))
            adj_tel = adj_res.get("telemetry") if isinstance(adj_res.get("telemetry"), dict) else {}
            total_cost_usd += float(adj_tel.get("estimated_cost_usd", 0.0))
            if adj_tel.get("service_tier"):
                tiers_seen.add(str(adj_tel["service_tier"]))
            if adj_tel.get("flex_fallback"):
                flex_fallbacks_count += 1
            dispute_rulings = list(adj_res.get("rulings") or [])
            for ruling in dispute_rulings:
                if not isinstance(ruling, dict):
                    continue
                ev_idx = ruling.get("event_index")
                if isinstance(ev_idx, int) and 0 <= ev_idx < len(events):
                    target = events[ev_idx]
                    upd: dict[str, Any] = {}
                    if "confirmed_kind" in ruling:
                        try:
                            upd["kind"] = EventKind(str(ruling["confirmed_kind"]))
                        except ValueError:
                            pass
                    if "hold_duration_sec" in ruling:
                        upd["hold_duration_sec"] = max(0.0, float(ruling["hold_duration_sec"]))
                    if "in_bounds" in ruling:
                        upd["in_bounds"] = bool(ruling["in_bounds"])
                    if ruling.get("technique_slug"):
                        upd["technique_slug"] = str(ruling["technique_slug"])
                    if "confidence" in ruling:
                        upd["confidence"] = min(1.0, max(0.0, float(ruling["confidence"])))
                    if ruling.get("ruling_note"):
                        upd["summary"] = str(ruling["ruling_note"])
                    if upd:
                        events[ev_idx] = target.model_copy(update=upd)
            for synth in adj_res.get("cta_synthesis") or []:
                if isinstance(synth, dict) and synth.get("headline"):
                    coaching_notes.append(synth)

        effective_tier = (
            "flex"
            if tiers_seen == {"flex"}
            else ("mixed" if len(tiers_seen) > 1 else (next(iter(tiers_seen), "standard")))
        )
        combined_tel = {
            "model_id": tracker_model,
            "adjudicator_model_id": adjudicator_used,
            "latency_ms": total_latency_ms,
            "input_tokens": total_in_tok,
            "output_tokens": total_out_tok,
            "service_tier": effective_tier,
            "flex_fallbacks_count": flex_fallbacks_count,
            "estimated_cost_usd": round(total_cost_usd, 6),
            "sliding_windows_count": len(windows) if len(windows) >= 2 else 1,
            "sliding_window_mode": f"{int(chunk_sec)}s_{int(overlap_sec)}s_overlap"
            if len(windows) >= 2
            else "single_pass",
        }
        self.last_telemetry = dict(combined_tel)
        return VideoVisionResult(
            events=events,
            coaching_notes=coaching_notes,
            dispute_rulings=dispute_rulings,
            model_used=tracker_model,
            model_id=tracker_model,
            adjudicator_model_used=adjudicator_used,
            summary=str(parsed.get("summary", "") or f"Analyzed video with {tracker_model}."),
            latency_ms=total_latency_ms,
            input_tokens=total_in_tok,
            output_tokens=total_out_tok,
            telemetry=combined_tel,
        )

    async def analyze_youtube_url(
        self,
        youtube_url: str,
        division: MatchDivisionConfig,
    ) -> VideoVisionResult:
        """Analyzes a public YouTube URL directly via Gemini Interactions API without yt-dlp."""
        tracker_model = self._tracker_model_id()
        prompt = (
            f"{build_division_context_prompt(division)}\n"
            "Inspect the full BJJ match video chronologically all the way through the final stoppage, "
            "tapout, or referee hand raise. Detect every IBJJF scoring transition "
            "(takedown, sweep, knee_on_belly, guard_pass, mount, back_control), exact in-bounds "
            "stabilization duration in seconds (3.0s threshold), advantages, minor or serious technical "
            "fouls with canonical technique_slug, and match-ending submissions. Pay special attention to "
            "the final 60 seconds for late submissions (armbar, choke, leg lock, kimura) followed by "
            "post-match stand-up, belt re-tying, and referee hand raising, and emit kind='submission' "
            "at the exact tapout or referee stoppage timestamp. Also generate CTA professor "
            "coaching_notes keyed to exact timestamps."
        )
        interaction, tracker_tel = await self._create_interaction(
            model=tracker_model,
            input_items=[
                {"type": "video", "uri": youtube_url},
                {"type": "text", "text": prompt},
            ],
            thinking_level="medium",
            schema=VIDEO_ANALYSIS_JSON_SCHEMA,
            service_tier="standard",
        )
        parsed = parse_json_lenient(extract_interaction_text(interaction))
        events: list[RawObservedEvent] = []
        for item in parsed.get("events", []) or []:
            ev = coerce_raw_event(item)
            if ev is not None:
                events.append(ev)

        coaching_notes = [n for n in (parsed.get("coaching_notes") or []) if isinstance(n, dict)]
        total_latency_ms = float(tracker_tel["latency_ms"])
        total_in_tok = int(tracker_tel["input_tokens"])
        total_out_tok = int(tracker_tel["output_tokens"])
        total_cost_usd = float(tracker_tel.get("estimated_cost_usd", 0.0))
        tiers_seen: set[str] = {str(tracker_tel.get("service_tier", "standard"))}
        flex_fallbacks_count = 1 if tracker_tel.get("flex_fallback") else 0

        ambiguous_indices = [
            idx
            for idx, ev in enumerate(events)
            if ev.occluded
            or ev.confidence < 0.72
            or ev.kind in (EventKind.SERIOUS_FOUL, EventKind.MINOR_FOUL)
            or (2.3 <= ev.hold_duration_sec < 3.4)
        ]
        dispute_rulings: list[dict[str, Any]] = []
        adjudicator_used = ""
        if ambiguous_indices:
            adj_res = await self.adjudicate_dispute_or_synthesize(
                events=events,
                division=division,
                ambiguous_indices=ambiguous_indices,
            )
            adjudicator_used = str(adj_res.get("model_used", self._adjudicator_model_id()))
            total_latency_ms = round(total_latency_ms + float(adj_res.get("latency_ms", 0.0)), 2)
            total_in_tok += int(adj_res.get("input_tokens", 0))
            total_out_tok += int(adj_res.get("output_tokens", 0))
            adj_tel = adj_res.get("telemetry") if isinstance(adj_res.get("telemetry"), dict) else {}
            total_cost_usd += float(adj_tel.get("estimated_cost_usd", 0.0))
            if adj_tel.get("service_tier"):
                tiers_seen.add(str(adj_tel["service_tier"]))
            if adj_tel.get("flex_fallback"):
                flex_fallbacks_count += 1
            dispute_rulings = [r for r in (adj_res.get("rulings") or []) if isinstance(r, dict)]
            for ruling in dispute_rulings:
                ev_idx = ruling.get("event_index")
                if isinstance(ev_idx, int) and 0 <= ev_idx < len(events):
                    target = events[ev_idx]
                    upd: dict[str, Any] = {}
                    if "confirmed_kind" in ruling:
                        with contextlib.suppress(ValueError):
                            upd["kind"] = EventKind(str(ruling["confirmed_kind"]))
                    if "hold_duration_sec" in ruling:
                        upd["hold_duration_sec"] = max(0.0, float(ruling["hold_duration_sec"]))
                    if "in_bounds" in ruling:
                        upd["in_bounds"] = bool(ruling["in_bounds"])
                    if ruling.get("technique_slug"):
                        upd["technique_slug"] = str(ruling["technique_slug"])
                    if "confidence" in ruling:
                        upd["confidence"] = min(1.0, max(0.0, float(ruling["confidence"])))
                    if ruling.get("ruling_note"):
                        upd["summary"] = str(ruling["ruling_note"])
                    if upd:
                        events[ev_idx] = target.model_copy(update=upd)
            for synth in adj_res.get("cta_synthesis") or []:
                if isinstance(synth, dict) and synth.get("headline"):
                    coaching_notes.append(synth)

        effective_tier = (
            "flex"
            if tiers_seen == {"flex"}
            else ("mixed" if len(tiers_seen) > 1 else (next(iter(tiers_seen), "standard")))
        )
        combined_tel = {
            "model_id": tracker_model,
            "adjudicator_model_id": adjudicator_used,
            "latency_ms": total_latency_ms,
            "input_tokens": total_in_tok,
            "output_tokens": total_out_tok,
            "service_tier": effective_tier,
            "flex_fallbacks_count": flex_fallbacks_count,
            "estimated_cost_usd": round(total_cost_usd, 6),
            "sliding_windows_count": 1,
            "sliding_window_mode": "youtube_direct",
        }
        self.last_telemetry = dict(combined_tel)
        return VideoVisionResult(
            events=events,
            coaching_notes=coaching_notes,
            dispute_rulings=dispute_rulings,
            model_used=tracker_model,
            model_id=tracker_model,
            adjudicator_model_used=adjudicator_used,
            summary=str(parsed.get("summary", "") or f"Analyzed YouTube match with {tracker_model}."),
            latency_ms=total_latency_ms,
            input_tokens=total_in_tok,
            output_tokens=total_out_tok,
            telemetry=combined_tel,
        )

    async def analyze_video_motion_pause_me(
        self,
        video_path: Path,
        division: MatchDivisionConfig,
        strategy: Literal["motion_pause_me", "motion_pause_hybrid"] = "motion_pause_me",
    ) -> VideoVisionResult:
        """Runs production Neon Motion-Pause M-E (or Hydrogen+Neon hybrid) full-match scoring."""
        from rollmetrics.video.motion_pause_scorer import score_video_motion_pause_me

        adjudicator_model = self._adjudicator_model_id()
        chunk_model = self._tracker_model_id() if strategy == "motion_pause_hybrid" else adjudicator_model
        mp_out = await asyncio.to_thread(
            score_video_motion_pause_me,
            video_path,
            division,
            chunk_model=chunk_model,
            verifier_model=adjudicator_model,
            prompt_variant="id_locked_v2",
            include_coaching_notes=True,
            genai_client=self._client,
            settings=self.settings,
        )
        tel: dict[str, Any] = {
            "model_id": chunk_model,
            "adjudicator_model_id": adjudicator_model,
            "latency_ms": mp_out.latency_ms,
            "input_tokens": mp_out.input_tokens,
            "output_tokens": mp_out.output_tokens,
            "thought_tokens": mp_out.thought_tokens,
            "service_tier": "standard",
            "estimated_cost_usd": mp_out.cost_usd,
            "sliding_windows_count": len(mp_out.windows),
            "sliding_window_mode": strategy,
            "verified_4pt_candidates": mp_out.verified_4pt_candidates,
            "observed_winner": mp_out.observed_winner,
            "observed_win_method": mp_out.observed_win_method,
        }
        self.last_telemetry = dict(tel)
        return VideoVisionResult(
            events=mp_out.events,
            coaching_notes=mp_out.coaching_notes,
            dispute_rulings=[],
            model_used=chunk_model,
            model_id=chunk_model,
            adjudicator_model_used=adjudicator_model,
            summary=(
                f"Analyzed match with {chunk_model} + {adjudicator_model} Stage-2 verifier across "
                f"{len(mp_out.windows)} motion-pause windows ({strategy})."
            ),
            latency_ms=mp_out.latency_ms,
            input_tokens=mp_out.input_tokens,
            output_tokens=mp_out.output_tokens,
            telemetry=tel,
        )

    async def analyze_video_global_var(
        self,
        video_path: Path,
        division: MatchDivisionConfig,
        identity_anchor: Any | None = None,
    ) -> VideoVisionResult:
        """Runs two-pass Dual-Global Proposal + Zoomed Active-Mat Video VAR full-match scoring."""
        from rollmetrics.video.global_var_scorer import score_video_global_var

        primary_model = self._adjudicator_model_id()
        companion_model = self._tracker_model_id() if not self.model_override else ""
        gv_out = await asyncio.to_thread(
            score_video_global_var,
            video_path,
            division,
            primary_model=primary_model,
            companion_model=companion_model,
            var_model=primary_model,
            prompt_variant="id_locked_v2",
            genai_client=self._client,
            settings=self.settings,
            precomputed_anchor=identity_anchor,
        )
        tel: dict[str, Any] = {
            "model_id": primary_model,
            "companion_model_id": companion_model,
            "adjudicator_model_id": primary_model,
            "latency_ms": gv_out.latency_ms,
            "input_tokens": gv_out.input_tokens,
            "output_tokens": gv_out.output_tokens,
            "thought_tokens": gv_out.thought_tokens,
            "service_tier": "standard",
            "estimated_cost_usd": gv_out.cost_usd,
            "sliding_windows_count": gv_out.var_clusters_inspected,
            "sliding_window_mode": "global_var",
            "tiebreak_leader": gv_out.tiebreak_leader,
        }
        self.last_telemetry = dict(tel)
        return VideoVisionResult(
            events=gv_out.events,
            coaching_notes=[],
            dispute_rulings=[],
            model_used=primary_model,
            model_id=primary_model,
            adjudicator_model_used=primary_model,
            summary=(
                f"Analyzed match with {primary_model} + {companion_model or primary_model} Global-VAR "
                f"across {gv_out.var_clusters_inspected} zoomed Video VAR windows."
            ),
            latency_ms=gv_out.latency_ms,
            input_tokens=gv_out.input_tokens,
            output_tokens=gv_out.output_tokens,
            telemetry=tel,
        )

    async def adjudicate_dispute_or_synthesize(
        self,
        events: list[RawObservedEvent],
        division: MatchDivisionConfig,
        ambiguous_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        model = self._adjudicator_model_id()
        serialized = [e.model_dump(mode="json") for e in events]
        prompt = (
            f"{build_division_context_prompt(division)}\n"
            "You are the IBJJF Head Referee Adjudicator and Senior Private Academy Curriculum "
            "Black Belt Professor.\n"
            f"Observed Match Events: {serialized}\n"
            f"Ambiguous / Boundary Indices to Adjudicate: {ambiguous_indices or []}\n"
            "Verify 3.0s in-bounds stabilization boundaries, belt/age/uniform foul legality, "
            "and synthesize CTA technical study prescriptions (frames, grip geometry, hip angles)."
        )
        interaction, tel = await self._create_interaction(
            model=model,
            input_items=[{"type": "text", "text": prompt}],
            thinking_level="high",
            schema=ADJUDICATION_JSON_SCHEMA,
            service_tier=self.settings.gemini_service_tier,
        )
        parsed = parse_json_lenient(extract_interaction_text(interaction))
        parsed.setdefault("rulings", [])
        parsed.setdefault("cta_synthesis", [])
        parsed["model_used"] = model
        parsed["model_id"] = model
        parsed["latency_ms"] = tel["latency_ms"]
        parsed["input_tokens"] = tel["input_tokens"]
        parsed["output_tokens"] = tel["output_tokens"]
        parsed["telemetry"] = tel
        return parsed

    async def query_gemma_api(
        self,
        prompt: str,
        image_jpeg: bytes | None = None,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Runs open-weight Gemma 4 (`settings.gemma_api_model`) via the Gemini Interactions API."""
        model = self.model_override or self.settings.gemma_api_model
        items: list[dict[str, Any]] = []
        if image_jpeg is not None:
            items.append(
                {
                    "type": "image",
                    "data": base64.b64encode(image_jpeg).decode("ascii"),
                    "mime_type": "image/jpeg",
                }
            )
        items.append({"type": "text", "text": prompt})
        target_schema = schema or {
            "type": "object",
            "properties": {"response": {"type": "string"}},
            "required": ["response"],
        }
        interaction, tel = await self._create_interaction(
            model=model,
            input_items=items,
            thinking_level=None,
            schema=target_schema,
        )
        out = parse_json_lenient(extract_interaction_text(interaction))
        out["model_used"] = model
        out["model_id"] = model
        out["latency_ms"] = tel["latency_ms"]
        out["input_tokens"] = tel["input_tokens"]
        out["output_tokens"] = tel["output_tokens"]
        out["telemetry"] = tel
        return out
