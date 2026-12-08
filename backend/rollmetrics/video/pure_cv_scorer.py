"""Production Pure-CV ($0.00 API cost) BJJ match scoring orchestration.

Wires the fx2 perception extractor (`ActiveMatRoleTracker` + YOLO26-seg + SAM 2.1 + RTMPose-17 +
RTMW-133 + MediaPipe + hand student) with the pure-NumPy CPU post-vision scorer
(`SoftIBJJFStateGraph` + `NumpyTemporalEpisodeClassifier` + Exact DP Bayes-L1 Match Decoder).

Key production guarantees:
  - $0.00 match-time LLM/VLM API cost (`api_cost_usd == 0.0` always).
  - Zero PyTorch runtime import on cached `features.npz` scoring (~30 ms CPU inference).
  - Graceful fallback to `score_from_cache(bf)` when no `.npz` temporal checkpoint exists on disk.
  - Clean conversion to `CascadedMatchTally` and IBJJF `RawObservedEvent` streams for `MatchAnalyzer`.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from rollmetrics.config import REPO_ROOT, get_settings
from rollmetrics.rules.schema import AthleteId, EventKind, RawObservedEvent
from rollmetrics.video.cv_referee_cascade import CascadedMatchTally, CascadedRefEvent
from rollmetrics.video.feature_cache import (
    BoutFeatures,
    CachedScorerSettings,
    score_from_cache,
)
from rollmetrics.video.temporal_match_decoder import (
    DEFAULT_TEMPORAL_MODEL_REL,
    NumpyTemporalEpisodeClassifier,
    TemporalDecoderSettings,
    score_bout_with_temporal_decoder,
)

ENV_TEMPORAL_DECODER_PATH = "ROLLMETRICS_TEMPORAL_DECODER_PATH"

ScorerMode = Literal["temporal_state_graph_v2", "heuristic_cache_fallback"]

_CLASSIFIER_CACHE: dict[tuple[str, int, int], NumpyTemporalEpisodeClassifier] = {}

_EVENT_NAME_TO_KIND: dict[str, EventKind] = {
    "TAKEDOWN": EventKind.TAKEDOWN,
    "SWEEP": EventKind.SWEEP,
    "KNEE_ON_BELLY": EventKind.KNEE_ON_BELLY,
    "STABILIZED_KNEE_ON_BELLY": EventKind.KNEE_ON_BELLY,
    "STABILIZED_GUARD": EventKind.SWEEP,
    "GUARD_PASS": EventKind.GUARD_PASS,
    "STABILIZED_SIDE_CONTROL": EventKind.GUARD_PASS,
    "MOUNT": EventKind.MOUNT,
    "STABILIZED_MOUNT": EventKind.MOUNT,
    "BACK_CONTROL": EventKind.BACK_CONTROL,
    "STABILIZED_BACK_CONTROL": EventKind.BACK_CONTROL,
    "ADVANTAGE": EventKind.ADVANTAGE,
    "PENALTY_WARNING": EventKind.MINOR_FOUL,
}


class PureCVMatchResult(BaseModel):
    """Typed output of pure-CV IBJJF match scoring ($0.00 API cost)."""

    match_id: str = ""
    pts_right: int = 0
    pts_left: int = 0
    adv_right: int = 0
    adv_left: int = 0
    pen_right: int = 0
    pen_left: int = 0
    dq: bool = False
    parou_count: int = 0
    deduction_count: int = 0
    ref_visible_pct: float = 0.0
    frames_processed: int = 0
    events: list[dict[str, Any]] = Field(default_factory=list)
    state_transitions: list[dict[str, Any]] = Field(default_factory=list)
    api_cost_usd: float = 0.0
    wall_sec: float = 0.0
    extraction_sec: float = 0.0
    decoder_sec: float = 0.0
    scorer_mode: ScorerMode = "temporal_state_graph_v2"
    model_path: str | None = None
    model_meta: dict[str, Any] = Field(default_factory=dict)
    decoder_extras: dict[str, Any] = Field(default_factory=dict)

    def to_cascaded_tally(self) -> CascadedMatchTally:
        """Converts this result back into a `CascadedMatchTally` for downstream reconciliation."""
        parsed_events = [CascadedRefEvent.model_validate(ev) for ev in self.events]
        return CascadedMatchTally(
            pts_right=self.pts_right,
            pts_left=self.pts_left,
            adv_right=self.adv_right,
            adv_left=self.adv_left,
            pen_right=self.pen_right,
            pen_left=self.pen_left,
            dq=self.dq,
            parou_count=self.parou_count,
            deduction_count=self.deduction_count,
            ref_visible_pct=self.ref_visible_pct,
            frames_processed=self.frames_processed,
            events=parsed_events,
            state_transitions=list(self.state_transitions),
        )


def resolve_temporal_decoder_path(model_path: Path | str | None = None) -> Path | None:
    """Resolves the `.npz` temporal decoder checkpoint path, returning `None` if absent on disk."""
    if model_path is not None:
        candidate = Path(model_path).expanduser()
        return candidate if candidate.is_file() else None

    env_override = os.environ.get(ENV_TEMPORAL_DECODER_PATH, "").strip()
    if env_override:
        candidate = Path(env_override).expanduser()
        return candidate if candidate.is_file() else None

    candidates = [
        REPO_ROOT / DEFAULT_TEMPORAL_MODEL_REL,
        get_settings().runtime_dir / "models" / "temporal_decoder_v1" / "temporal_decoder_v1.npz",
        Path(DEFAULT_TEMPORAL_MODEL_REL),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _load_cached_classifier(path: Path) -> NumpyTemporalEpisodeClassifier:
    """Loads a pure-NumPy checkpoint with `(resolved_path, mtime_ns, size)` invalidation caching."""
    resolved = path.resolve()
    st = resolved.stat()
    key = (str(resolved), int(st.st_mtime_ns), int(st.st_size))
    cached = _CLASSIFIER_CACHE.get(key)
    if cached is not None:
        return cached
    clf = NumpyTemporalEpisodeClassifier.load(resolved)
    # Keep cache bounded in long-lived worker processes
    if len(_CLASSIFIER_CACHE) >= 8:
        _CLASSIFIER_CACHE.clear()
    _CLASSIFIER_CACHE[key] = clf
    return clf


def clear_temporal_classifier_cache() -> None:
    """Clears the in-process checkpoint cache (useful for tests or hot model reloads)."""
    _CLASSIFIER_CACHE.clear()


def _detect_compute_device(requested: str = "auto") -> str:
    """Selects compute device for fx2 video feature extraction without hard-requiring PyTorch."""
    choice = (requested or "auto").strip().lower()
    if choice != "auto":
        return choice
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def score_bout_features_pure_cv(
    bf: BoutFeatures,
    model_path: Path | str | None = None,
    settings: TemporalDecoderSettings | None = None,
    *,
    cache_settings: CachedScorerSettings | None = None,
) -> PureCVMatchResult:
    """Scores a `BoutFeatures` cache in CPU milliseconds at $0.00 API cost (zero PyTorch import).

    Uses `SoftIBJJFStateGraph` + `NumpyTemporalEpisodeClassifier` + Exact DP Bayes-L1 decoder when
    a `.npz` temporal checkpoint exists. Gracefully falls back to `score_from_cache(bf)` when no
    checkpoint is present on disk.
    """
    t0 = time.perf_counter()
    resolved_ckpt = resolve_temporal_decoder_path(model_path)
    match_id = str(bf.meta.get("match_id") or "")

    if resolved_ckpt is not None:
        classifier = _load_cached_classifier(resolved_ckpt)
        tally, extras = score_bout_with_temporal_decoder(bf, classifier, settings=settings)
        scorer_mode: ScorerMode = "temporal_state_graph_v2"
        model_meta = dict(classifier.meta)
        used_model_path: str | None = str(resolved_ckpt)
    else:
        tally, extras = score_from_cache(bf, settings=cache_settings)
        scorer_mode = "heuristic_cache_fallback"
        model_meta = {"fallback_reason": "temporal_checkpoint_missing"}
        used_model_path = None

    decoder_sec = time.perf_counter() - t0
    return PureCVMatchResult(
        match_id=match_id,
        pts_right=int(tally.pts_right),
        pts_left=int(tally.pts_left),
        adv_right=int(tally.adv_right),
        adv_left=int(tally.adv_left),
        pen_right=int(tally.pen_right),
        pen_left=int(tally.pen_left),
        dq=bool(tally.dq),
        parou_count=int(tally.parou_count),
        deduction_count=int(tally.deduction_count),
        ref_visible_pct=float(tally.ref_visible_pct),
        frames_processed=int(tally.frames_processed),
        events=[ev.model_dump(mode="json") for ev in tally.events],
        state_transitions=list(tally.state_transitions),
        api_cost_usd=0.0,
        wall_sec=round(decoder_sec, 4),
        extraction_sec=0.0,
        decoder_sec=round(decoder_sec, 4),
        scorer_mode=scorer_mode,
        model_path=used_model_path,
        model_meta=model_meta,
        decoder_extras=dict(extras),
    )


def score_video_pure_cv(
    video_path: Path | str,
    *,
    model_path: Path | str | None = None,
    settings: TemporalDecoderSettings | None = None,
    cache_settings: CachedScorerSettings | None = None,
    device: str = "auto",
    target_fps: float = 6.0,
    model_dir: Path | str | None = None,
    rtmw_mode: str = "performance",
    use_sam2: bool = True,
    use_student: bool = True,
    match_id: str | None = None,
    mask_version: str | None = None,
    save_cache_path: Path | str | None = None,
    models: Any | None = None,
) -> PureCVMatchResult:
    """Scores either a pre-extracted `features.npz` cache or a raw/masked match video at $0.00 cost.

    Passing a `.npz` feature cache runs purely on CPU with NumPy in ~30 ms (zero PyTorch import).
    Passing an MP4/MOV video runs the fx2 perception extractor (`extract_bout_features`) first and
    then scores the extracted `BoutFeatures` through `score_bout_features_pure_cv`.
    """
    target = Path(video_path).expanduser()
    if not target.is_file():
        raise FileNotFoundError(f"Pure-CV input file not found: {target}")

    t_wall0 = time.perf_counter()
    if target.suffix.lower() == ".npz":
        bf = BoutFeatures.load(target)
        res = score_bout_features_pure_cv(
            bf,
            model_path=model_path,
            settings=settings,
            cache_settings=cache_settings,
        )
        total_wall = time.perf_counter() - t_wall0
        resolved_match_id = match_id or res.match_id or target.parent.name or target.stem
        return res.model_copy(
            update={
                "match_id": resolved_match_id,
                "wall_sec": round(total_wall, 4),
                "api_cost_usd": 0.0,
            }
        )

    # Lazy-import heavy vision extractor only for raw/masked video inputs
    from rollmetrics.video.feature_extractor import (
        ExtractorModels,
        extract_bout_features,
        mask_version_for_uri,
    )

    t_ext0 = time.perf_counter()
    resolved_models = models
    if resolved_models is None:
        resolved_device = _detect_compute_device(device)
        resolved_model_dir = (
            Path(model_dir).expanduser()
            if model_dir is not None
            else (get_settings().runtime_dir / "models")
        )
        resolved_models = ExtractorModels(
            resolved_model_dir,
            resolved_device,
            rtmw_mode=rtmw_mode,
            use_sam2=use_sam2,
            student=use_student,
        )

    resolved_match_id = match_id or target.stem
    resolved_mask = mask_version or mask_version_for_uri(str(target))
    bf, extract_timing = extract_bout_features(
        target,
        resolved_models,
        match_id=resolved_match_id,
        mask_version=resolved_mask,
        target_fps=target_fps,
    )
    if save_cache_path is not None:
        bf.save(Path(save_cache_path))
    extraction_sec = time.perf_counter() - t_ext0

    res = score_bout_features_pure_cv(
        bf,
        model_path=model_path,
        settings=settings,
        cache_settings=cache_settings,
    )
    total_wall = time.perf_counter() - t_wall0
    merged_extras = dict(res.decoder_extras)
    merged_extras["extraction_timing"] = extract_timing
    return res.model_copy(
        update={
            "match_id": resolved_match_id,
            "wall_sec": round(total_wall, 4),
            "extraction_sec": round(extraction_sec, 4),
            "decoder_extras": merged_extras,
            "api_cost_usd": 0.0,
        }
    )


def pure_cv_result_to_raw_events(
    result: PureCVMatchResult,
    *,
    wristband_athlete_a_arm: str = "right",
) -> list[RawObservedEvent]:
    """Maps pure-CV IBJJF state transitions into deterministic `RawObservedEvent` records."""
    wb_arm = "left" if wristband_athlete_a_arm == "left" else "right"
    events: list[RawObservedEvent] = []

    for tr in result.state_transitions:
        ev_name = str(tr.get("event") or "").strip().upper()
        if not ev_name or ev_name == "PAROU":
            continue

        kind = _EVENT_NAME_TO_KIND.get(ev_name)
        if kind is None:
            if ev_name.startswith("NEAR_") and ev_name.endswith("_ADVANTAGE"):
                kind = EventKind.ADVANTAGE
            elif ev_name.startswith("PENALTY_"):
                kind = EventKind.MINOR_FOUL
            else:
                continue

        arm = str(tr.get("arm") or "right").strip().lower()
        if arm not in ("right", "left"):
            continue
        actor = AthleteId.ATHLETE_A if arm == wb_arm else AthleteId.ATHLETE_B
        t_sec = max(0.0, float(tr.get("t_sec", 0.0)))
        conf = float(tr.get("confidence", 0.85))
        conf = max(0.0, min(1.0, conf))
        stab_sec = float(tr.get("stabilization_sec", 3.0))
        hold_sec = max(3.0, stab_sec) if kind not in (EventKind.ADVANTAGE, EventKind.MINOR_FOUL) else max(0.0, stab_sec)
        to_state = str(tr.get("to_state") or "").replace("_", " ").title()
        rule_article = str(tr.get("rule_article") or "")
        summary = f"Pure-CV {ev_name.replace('_', ' ').title()} ({arm} arm)"
        if rule_article:
            summary = f"{summary}: {rule_article}"

        events.append(
            RawObservedEvent(
                timestamp_sec=round(t_sec, 2),
                actor=actor,
                kind=kind,
                hold_duration_sec=round(hold_sec, 2),
                in_bounds=True,
                confidence=round(conf, 3),
                position_after=to_state,
                summary=summary,
                identity_evidence=f"referee_{arm}_arm",
                identity_confidence="high" if conf >= 0.70 else "medium",
            )
        )

    events.sort(key=lambda item: item.timestamp_sec)
    return events


def format_pure_cv_summary(result: PureCVMatchResult) -> str:
    """Formats a crisp CLI match tally table, IBJJF state-graph summary, and $0.00 cost badge."""
    wall_ms = result.wall_sec * 1000.0
    timing_str = f"{wall_ms:.1f} ms" if result.wall_sec < 1.0 else f"{result.wall_sec:.2f} s"
    lines = [
        f"RollMetrics Pure-CV Scorer | API Cost: ${result.api_cost_usd:.2f} | Mode: {result.scorer_mode}",
        (
            f"Match: {result.match_id or 'unnamed'} | Frames: {result.frames_processed} | "
            f"Ref Visible: {result.ref_visible_pct:.1f}% | Wall: {timing_str}"
        ),
        "",
        "+----------+--------+------------+-----------+",
        "| Athlete  | Points | Advantages | Penalties |",
        "+----------+--------+------------+-----------+",
        f"| Right    | {result.pts_right:6d} | {result.adv_right:10d} | {result.pen_right:9d} |",
        f"| Left     | {result.pts_left:6d} | {result.adv_left:10d} | {result.pen_left:9d} |",
        "+----------+--------+------------+-----------+",
        f"Parou Stoppages: {result.parou_count} | DQ: {'Yes' if result.dq else 'No'}",
    ]

    if result.state_transitions:
        lines.append("")
        lines.append(f"IBJJF State-Graph Transitions ({len(result.state_transitions)}):")
        for tr in result.state_transitions:
            t_sec = float(tr.get("t_sec", 0.0))
            from_st = str(tr.get("from_state", "?"))
            to_st = str(tr.get("to_state", "?"))
            ev = str(tr.get("event", "EVENT"))
            arm = str(tr.get("arm", "none"))
            detail_parts = [arm]
            if "pts" in tr and int(tr["pts"]) > 0:
                detail_parts.insert(0, f"+{int(tr['pts'])} pts")
            elif "adv" in tr and int(tr["adv"]) > 0:
                detail_parts.insert(0, f"+{int(tr['adv'])} adv")
            elif "pen" in tr and int(tr["pen"]) > 0:
                detail_parts.insert(0, f"+{int(tr['pen'])} pen")
            if "confidence" in tr:
                detail_parts.append(f"conf={float(tr['confidence']):.2f}")
            article = str(tr.get("rule_article") or "")
            suffix = f" | {article}" if article else ""
            lines.append(f"  [{t_sec:6.2f}s] {from_st} -> {to_st} | {ev} ({', '.join(detail_parts)}){suffix}")
    else:
        lines.append("")
        lines.append("IBJJF State-Graph Transitions (0): none detected.")

    return "\n".join(lines)
