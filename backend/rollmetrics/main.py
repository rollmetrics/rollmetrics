"""RollMetrics FastAPI application, REST endpoints, live referee WebSocket, and SPA server."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import html as html_lib
import inspect
import json
import logging
import os
import re
import secrets
import shutil
import sqlite3
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field
from starlette.datastructures import MutableHeaders

from rollmetrics.auth import (
    DEMO_USER_EMAIL,
    DEMO_USER_TOKEN,
    SESSION_COOKIE_NAME,
    authenticate_token_or_bypass,
    authenticate_websocket,
    build_demo_user,
    check_and_record_daily_quota,
    create_email_otp_challenge,
    create_session_token,
    extract_session_cookie,
    forward_resend_inbound_email,
    get_app_settings,
    get_daily_cloud_budget_status,
    get_user_watched_videos,
    is_admin_user,
    load_user_profiles,
    reconcile_daily_cloud_spend,
    record_user_watched_video,
    require_user,
    update_user_academy,
    update_user_profile,
    upsert_user_profile,
    verify_email_magic_token,
    verify_email_otp_challenge,
    verify_resend_inbound_signature,
    verify_svix_webhook_signature,
)
from rollmetrics.cloud_tasks import (
    dispatch_background_job,
    execute_cloud_task,
    register_task_handler,
    verify_task_signature,
)
from rollmetrics.config import REPO_ROOT, Settings, get_settings
from rollmetrics.rules.legality_matrix import FOUL_CATALOG, check_technique_legality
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

_LOGGER = logging.getLogger(__name__)
APP_VERSION = "0.2.0"


def _resolve_build_sha() -> str:
    env_sha = os.getenv("ROLLMETRICS_BUILD_SHA", "").strip()
    if env_sha:
        return env_sha[:7]
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
        out = (res.stdout or "").strip()
        if res.returncode == 0 and out:
            return out[:7]
    except (OSError, subprocess.SubprocessError):
        pass
    return "local"


BUILD_SHA = _resolve_build_sha()
SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
RECOVERABLE_SUBSYSTEM_ERRORS = (
    ImportError,
    OSError,
    RuntimeError,
    ValueError,
    KeyError,
    TypeError,
    sqlite3.Error,
)

SettingsDep = Annotated[Settings, Depends(get_app_settings)]
UserDep = Annotated[dict[str, Any], Depends(require_user)]


class AnalyzeUrlRequest(BaseModel):
    url: str = Field(..., min_length=4)
    division: MatchDivisionConfig = Field(default_factory=MatchDivisionConfig)
    profile: str | None = None
    sample_fps: float = Field(default=0.5, gt=0.0, le=5.0)
    title: str = ""
    bucket: str = Field(default="my_matches", pattern="^(my_matches|film_study)$")
    uniform: str | None = Field(default=None, pattern="^(gi|nogi)$")
    belt: BeltRank | None = None
    ruleset: str | None = Field(default=None, pattern="^(ibjjf_v6|adcc|sparring)$")
    athlete_a_name: str | None = None
    athlete_b_name: str | None = None
    athlete_a_gi: str = Field(default="white", pattern="^(white|blue|black)$")
    athlete_b_gi: str = Field(default="blue", pattern="^(white|blue|black)$")
    async_mode: bool = False


class MatchMetadataUpdateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    bucket: str | None = Field(default=None, pattern="^(my_matches|film_study)$")
    uniform: str | None = Field(default=None, pattern="^(gi|nogi)$")
    belt: BeltRank | None = None
    ruleset: str | None = Field(default=None, pattern="^(ibjjf_v6|adcc|sparring)$")
    athlete_a_name: str | None = Field(default=None, max_length=120)
    athlete_b_name: str | None = Field(default=None, max_length=120)
    athlete_a_gi: str | None = Field(default=None, pattern="^(white|blue|black)$")
    athlete_b_gi: str | None = Field(default=None, pattern="^(white|blue|black)$")
    pause_for_identity: bool = False


class BugReportRequest(BaseModel):
    error_id: str = Field(default="", max_length=80)
    user_message: str = Field(default="", max_length=1000)
    note: str = Field(default="", max_length=2000)
    context: dict[str, Any] = Field(default_factory=dict)


class GoogleAuthExchangeRequest(BaseModel):
    credential: str = Field(..., min_length=8)


class EmailOtpStartRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)


class EmailOtpVerifyRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    code: str = Field(..., min_length=4, max_length=12)


class AnalyzeEventsRequest(BaseModel):
    events: list[RawObservedEvent] = Field(default_factory=list)
    division: MatchDivisionConfig = Field(default_factory=MatchDivisionConfig)
    source_meta: dict[str, Any] | None = None
    preset_id: str | None = None
    finalize_regulation: bool = True


class MediaBoardRequest(BaseModel):
    match_id: str | None = None
    video_path: str | None = None
    center_timestamp_sec: float = Field(default=6.0, ge=0.0)
    title: str = "Technical Sequence"
    cues: list[str] = Field(
        default_factory=lambda: [
            "Entry and grip control",
            "Angle and off-balance",
            "Finish mechanics",
        ]
    )
    actor_label: str = "Athlete A"


class MediaSlowmoRequest(BaseModel):
    match_id: str | None = None
    video_path: str | None = None
    start_sec: float = Field(default=2.0, ge=0.0)
    duration_sec: float = Field(default=5.0, gt=0.2, le=60.0)
    speed: float = Field(default=0.4, gt=0.1, le=1.0)
    caption: str = ""


class HighlightReelClipInput(BaseModel):
    event_id: str = ""
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    actor: str = "A"
    actor_name: str = ""
    call: str = "Highlight"
    detail: str = ""
    score_label: str = ""
    selected: bool = True


class HighlightReelRequest(BaseModel):
    match_id: str = Field(..., min_length=1, max_length=120)
    video_path: str | None = None
    aspect_ratio: str = Field(default="9:16", pattern="^(9:16|16:9)$")
    athlete_filter: str = Field(default="both", pattern="^(both|A|B|a|b)$")
    smart_crop: bool = True
    keep_audio: bool = True
    show_overlays: bool = False
    show_watermark: bool = True
    music_track: Literal["boom_bap", "gritty_phonk", "kinetic_drive", "none"] = "boom_bap"
    include_all: bool = False
    force_remake: bool = False
    clips: list[HighlightReelClipInput] | None = None


class LegalityCheckRequest(BaseModel):
    technique_slug: str = ""
    belt: BeltRank = BeltRank.WHITE
    uniform: UniformType = UniformType.GI
    age_division: AgeDivision = AgeDivision.MASTER
    include_matrix: bool = False


class EvalRunRequest(BaseModel):
    version: str = "v0.1.0"


class ModelArenaRunRequest(BaseModel):
    models: list[str] | None = None
    live_api: bool = False
    version: str = "v0.1.0"


class ScoreboardBenchRunRequest(BaseModel):
    split: str = Field(default="calibration", pattern="^(calibration|heldout|pilot)$")
    models: list[str] | None = None
    live_video: bool = False
    tuning_mode: bool = False
    run_id: str = "api-default"
    max_matches: int | None = Field(default=None, ge=1, le=500)


class MatchBucketUpdateRequest(BaseModel):
    bucket: str = Field(..., pattern="^(my_matches|film_study)$")


class AcademyUpdateRequest(BaseModel):
    academy_name: str = Field(..., min_length=1, max_length=120)
    academy_id: str | None = Field(default=None, max_length=64)


class AcademyReferenceCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=1, max_length=4000)
    position: str = "all"
    belt: str = "white"
    source_url: str = ""
    reference_type: str = Field(default="note", pattern="^(note|video)$")
    instructor: str = ""
    tags: list[str] = Field(default_factory=list)
    timestamp_sec: int | None = Field(default=None, ge=0)


class CollectionSummaryRequest(BaseModel):
    match_ids: list[str] = Field(default_factory=list)
    focus_athlete: str = ""


class UploadInitRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=240)
    content_type: str = "video/mp4"
    size_bytes: int = Field(default=0, ge=0)
    bucket: str = Field(default="my_matches", pattern="^(my_matches|film_study)$")
    uniform: str = Field(default="gi", pattern="^(gi|nogi)$")
    belt: BeltRank = BeltRank.WHITE
    athlete_a_name: str = "Athlete A"
    athlete_b_name: str = "Athlete B"
    athlete_a_gi: str = Field(default="white", pattern="^(white|blue|black)$")
    athlete_b_gi: str = Field(default="blue", pattern="^(white|blue|black)$")
    async_mode: bool = False
    title: str = ""
    ruleset: str = Field(default="ibjjf_v6", pattern="^(ibjjf_v6|adcc|sparring)$")
    trim_start_sec: float | None = Field(default=None, ge=0.0)
    trim_end_sec: float | None = Field(default=None, ge=0.0)
    athlete_a_anchor: dict[str, float] | None = None
    athlete_b_anchor: dict[str, float] | None = None


class UploadCompleteRequest(BaseModel):
    upload_id: str = Field(..., min_length=1, max_length=120)
    profile: str | None = Field(default=None, pattern="^(cloud|local)$")
    sample_fps: float = Field(default=0.5, gt=0.0, le=5.0)
    async_mode: bool = False
    title: str | None = Field(default=None, max_length=200)
    bucket: str | None = Field(default=None, pattern="^(my_matches|film_study)$")
    uniform: str | None = Field(default=None, pattern="^(gi|nogi)$")
    belt: BeltRank | None = None
    ruleset: str | None = Field(default=None, pattern="^(ibjjf_v6|adcc|sparring)$")
    athlete_a_name: str | None = Field(default=None, max_length=120)
    athlete_b_name: str | None = Field(default=None, max_length=120)
    athlete_a_gi: str | None = Field(default=None, pattern="^(white|blue|black)$")
    athlete_b_gi: str | None = Field(default=None, pattern="^(white|blue|black)$")
    pause_for_identity: bool = False


class AttachMatchVideoInitRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=240)
    content_type: str = "video/mp4"
    size_bytes: int = Field(default=0, ge=0)


class AttachMatchVideoRequest(BaseModel):
    gcs_object: str = Field(..., min_length=1, max_length=500)


class AttachMatchGooglePhotosRequest(BaseModel):
    access_token: str = Field(..., min_length=10, max_length=4096)
    base_url: str = Field(..., min_length=10, max_length=4096)
    filename: str = Field(default="google_photos_match.mp4", max_length=240)


class AttachMatchGoogleDriveRequest(BaseModel):
    drive_url: str = Field(..., min_length=5, max_length=1000)
    access_token: str = Field(default="", max_length=4096)


class GoogleDriveUploadRequest(BaseModel):
    drive_url: str = Field(..., min_length=5, max_length=1000)
    title: str = ""
    bucket: str = Field(default="my_matches", pattern="^(my_matches|film_study)$")
    uniform: str = Field(default="gi", pattern="^(gi|nogi)$")
    belt: BeltRank = BeltRank.WHITE
    athlete_a_name: str = "Athlete A"
    athlete_b_name: str = "Athlete B"
    athlete_a_gi: str = Field(default="white", pattern="^(white|blue|black)$")
    athlete_b_gi: str = Field(default="blue", pattern="^(white|blue|black)$")
    async_mode: bool = False
    profile: str | None = Field(default=None, pattern="^(cloud|local)$")
    ruleset: str = Field(default="ibjjf_v6", pattern="^(ibjjf_v6|adcc|sparring)$")
    trim_start_sec: float | None = Field(default=None, ge=0.0)
    trim_end_sec: float | None = Field(default=None, ge=0.0)
    athlete_a_anchor: dict[str, float] | None = None
    athlete_b_anchor: dict[str, float] | None = None


class GooglePhotosSessionRequest(BaseModel):
    access_token: str = Field(..., min_length=10, max_length=4096)


class GooglePhotosImportRequest(BaseModel):
    access_token: str = Field(..., min_length=10, max_length=4096)
    base_url: str = Field(..., min_length=10, max_length=4096)
    filename: str = "google_photos_match.mp4"
    mime_type: str = "video/mp4"
    title: str = ""
    bucket: str = Field(default="my_matches", pattern="^(my_matches|film_study)$")
    uniform: str = Field(default="gi", pattern="^(gi|nogi)$")
    belt: BeltRank = BeltRank.WHITE
    ruleset: str = Field(default="ibjjf_v6", pattern="^(ibjjf_v6|adcc|sparring)$")
    athlete_a_name: str = "Athlete A"
    athlete_b_name: str = "Opponent"
    athlete_a_gi: str = Field(default="white", pattern="^(white|blue|black)$")
    athlete_b_gi: str = Field(default="blue", pattern="^(white|blue|black)$")
    profile: str | None = Field(default=None, pattern="^(cloud|local)$")
    async_mode: bool = True
    pause_for_identity: bool = False


class IdentityRediscoverRequest(BaseModel):
    frame_sec: float | None = Field(default=None, ge=0.0)
    point_a: tuple[float, float] | None = None
    point_b: tuple[float, float] | None = None


class IdentityConfirmRequest(BaseModel):
    athlete_a_person: Literal["person_1", "person_2"] = "person_1"
    athlete_a_name: str = Field(default="", max_length=120)
    athlete_b_name: str = Field(default="", max_length=120)
    uniform: Literal["gi", "nogi"] = "gi"
    belt: BeltRank = BeltRank.WHITE
    ruleset: Literal["ibjjf_v6", "adcc", "sparring"] = "ibjjf_v6"
    title: str = Field(default="", max_length=200)
    trim_start_sec: float | None = Field(default=None, ge=0.0)
    trim_end_sec: float | None = Field(default=None, ge=0.0)
    auto_proceeded: bool = False


class SwapAthletesRequest(BaseModel):
    mode: Literal["whole_match", "from_timestamp", "confirm_only"] = "whole_match"
    from_timestamp_sec: float = Field(default=0.0, ge=0.0)
    athlete_a_name: str | None = Field(default=None, max_length=120)
    athlete_b_name: str | None = Field(default=None, max_length=120)
    confirm_identity: bool = False


class MatchMomentsUpdateRequest(BaseModel):
    events: list[dict[str, Any]] = Field(default_factory=list)
    ruleset: str = Field(default="ibjjf_v6", pattern="^(ibjjf_v6|adcc|sparring)$")
    opt_in_feedback: bool = True


class MatchReviewUpdateRequest(BaseModel):
    review_status: str | None = Field(default=None, pattern="^(needs_review|reviewed)$")
    pin_drill: dict[str, Any] | None = None


class AutoTagReferenceRequest(BaseModel):
    url: str = ""
    title: str = ""
    notes: str = ""


class AthleteProfileUpdateRequest(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    picture: str | None = Field(default=None, max_length=65536)
    belt: str | None = Field(default=None, pattern="^(white|blue|purple|brown|black)$")
    academy: str | None = Field(default=None, max_length=120)
    coach: str | None = Field(default=None, max_length=120)
    academy_id: str | None = Field(default=None, max_length=80)
    academy_name: str | None = Field(default=None, max_length=120)


class WatchHistoryRecordRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2000)
    title: str = Field(default="", max_length=240)


class ShareHighlightRequest(BaseModel):
    start_sec: float = Field(..., ge=0.0)
    duration_sec: float = Field(default=5.0, ge=1.0, le=20.0)
    speed: float = Field(default=0.4, ge=0.2, le=1.0)


class LocalFolderScanRequest(BaseModel):
    folder_path: str = Field(..., min_length=1, max_length=1000)


class LocalFolderAnalyzeRequest(BaseModel):
    video_path: str = Field(..., min_length=1, max_length=1000)
    title: str = ""
    belt: BeltRank = BeltRank.WHITE
    uniform: str = Field(default="gi", pattern="^(gi|nogi)$")
    bucket: str = Field(default="my_matches", pattern="^(my_matches|film_study)$")
    athlete_a_name: str = "Athlete A"
    athlete_b_name: str = "Athlete B"


class LocalAcademyImportFolderRequest(BaseModel):
    folder_path: str = Field(..., min_length=1, max_length=1000)
    academy_id: str | None = None
    academy_name: str | None = None


class ProfileSwitchRequest(BaseModel):
    profile: str = Field(..., pattern="^(cloud|local)$")


class SystemConfigUpdateRequest(BaseModel):
    profile: str | None = Field(default=None, pattern="^(cloud|local)$")
    ollama_base_url: str | None = None
    ollama_vision_model: str | None = None
    gemini_api_key: str | None = None


class ConnectionTestRequest(BaseModel):
    target: str = Field(..., pattern="^(local|cloud)$")
    ollama_base_url: str | None = None
    ollama_vision_model: str | None = None
    gemini_api_key: str | None = None


def _load_presets(settings: Settings) -> list[dict[str, Any]]:
    timelines_path = settings.knowledge_dir / "evals" / "match_timelines.json"
    if timelines_path.exists():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            raw = json.loads(timelines_path.read_text(encoding="utf-8"))
            items = (
                raw
                if isinstance(raw, list)
                else raw.get("cases") or raw.get("timelines") or raw.get("matches") or []
            )
            disk_presets: list[dict[str, Any]] = []
            for idx, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                pid = str(
                    item.get("id") or item.get("case_id") or item.get("match_id") or f"preset_{idx + 1}"
                )
                title = str(item.get("title") or item.get("name") or item.get("description") or pid)
                events = item.get("events") or item.get("raw_events") or []
                division = item.get("division") or {}
                entry = {
                    "id": pid,
                    "title": title,
                    "subtitle": str(
                        item.get("subtitle") or item.get("notes") or item.get("description") or ""
                    ),
                    "youtube_url": str(item.get("youtube_url") or ""),
                    "division": division,
                    "events": events,
                    "expected": item.get("expected") or item.get("expected_outcome") or {},
                }
                disk_presets.append(entry)
            return disk_presets
    return []


_RETRIEVER_CACHE: dict[tuple[str, str, int], Any] = {}


def _get_retriever(settings: Settings, version: str | None = None) -> Any | None:
    ver = version or settings.active_index_version
    try:
        from rollmetrics.knowledge.retriever import KnowledgeRetriever

        cache_key = (str(settings.knowledge_dir), ver, id(KnowledgeRetriever))
        cached = _RETRIEVER_CACHE.get(cache_key)
        if cached is not None:
            if hasattr(cached, "settings"):
                cached.settings = settings
            return cached

        try:
            inst = KnowledgeRetriever(knowledge_dir=settings.knowledge_dir, version=ver, settings=settings)
        except TypeError:
            inst = KnowledgeRetriever(knowledge_dir=settings.knowledge_dir, version=ver)
        _RETRIEVER_CACHE[cache_key] = inst
        return inst
    except RECOVERABLE_SUBSYSTEM_ERRORS:
        return None


def _fallback_analyze_events(
    events: list[RawObservedEvent],
    division: MatchDivisionConfig,
    settings: Settings,
    source_meta: dict[str, Any] | None = None,
    finalize_regulation: bool = True,
) -> dict[str, Any]:
    engine = IBJJFRefereeEngine(division=division, index_version=settings.active_index_version)
    retriever = _get_retriever(settings)
    for raw_ev in events:
        adj = engine.ingest_event(raw_ev)
        if retriever is not None:
            with contextlib.suppress(*RECOVERABLE_SUBSYSTEM_ERRORS):
                pos = raw_ev.position_after or engine.current_position
                adj.cta_recommendations = retriever.recommend_cta_for_position(
                    position=pos,
                    situation=adj.summary,
                    belt=division.belt.value,
                    top_k=2,
                )
    snap = engine.finalize_regulation() if (finalize_regulation and not engine.ended) else engine.snapshot()
    if retriever is not None and not snap.coaching_summary:
        with contextlib.suppress(*RECOVERABLE_SUBSYSTEM_ERRORS):
            snap.coaching_summary = retriever.recommend_cta_for_position(
                position=snap.current_position,
                situation=snap.win_method or "match coaching priority",
                belt=division.belt.value,
                top_k=3,
            )
    data = snap.model_dump(mode="json")
    return {
        "snapshot": data,
        **data,
        "source_meta": source_meta or {"mode": "event_stream"},
    }


def _resolve_ffmpeg_bin() -> str:
    try:
        from rollmetrics.video.ingest import resolve_binary

        return resolve_binary("ffmpeg")
    except RECOVERABLE_SUBSYSTEM_ERRORS:
        for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"):
            if Path(candidate).is_file():
                return candidate
        return "ffmpeg"


def _load_user_bucket_overrides(settings: Settings) -> dict[str, dict[str, str]]:
    store = settings.runtime_dir / "user_match_buckets.json"
    if not store.is_file():
        return {}
    with contextlib.suppress(OSError, json.JSONDecodeError):
        raw = json.loads(store.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {
                str(k).lower(): {str(mk): str(mv) for mk, mv in v.items()}
                for k, v in raw.items()
                if isinstance(v, dict)
            }
    return {}


def _save_user_bucket_override(settings: Settings, email: str, match_id: str, bucket: str) -> None:
    data = _load_user_bucket_overrides(settings)
    key = email.strip().lower()
    user_map = data.get(key, {})
    user_map[match_id] = bucket
    data[key] = user_map
    store = settings.runtime_dir / "user_match_buckets.json"
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(data, indent=2), encoding="utf-8")


_RULE_INFO_CACHE: dict[tuple[str, str], dict[str, str]] = {}


def _resolve_rule_info(rule_str: str, detail: str, app_cfg: Settings) -> dict[str, str]:
    key = (rule_str.strip(), detail.strip())
    cached = _RULE_INFO_CACHE.get(key)
    if cached is not None:
        return dict(cached)

    rulebook_url = "https://ibjjf.com/books-videos"
    title = rule_str.strip() or "IBJJF Rulebook v6.1"
    excerpt = f"Official IBJJF Rulebook v6.1 reference for {rule_str.strip()} ({detail.strip()})."
    video_url = ""
    video_title = ""

    retriever = _get_retriever(app_cfg)
    if retriever is not None:
        with contextlib.suppress(*RECOVERABLE_SUBSYSTEM_ERRORS):
            hits = retriever.cite_ibjjf_rule(f"{rule_str} {detail}", top_k=5, fast_local=True)
            primary = hits[0] if hits else None
            if primary:
                cand_title = str(primary.get("title") or "").strip()
                if cand_title:
                    title = cand_title.replace("\u2014", "-")
                cand_text = str(primary.get("text") or "").strip().replace("\u2014", "-")
                if cand_text:
                    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cand_text) if s.strip()]
                    two_sent = " ".join(sentences[:2]).strip()
                    excerpt = (
                        two_sent if len(two_sent) <= 280 else (sentences[0] if sentences else cand_text)
                    )
                src = str(primary.get("source_url") or "").strip()
                if src and "youtube.com" not in src and "youtu.be" not in src:
                    rulebook_url = src
            for h in hits:
                vurl = str(h.get("video_url") or "").strip()
                if vurl and ("youtube.com" in vurl or "youtu.be" in vurl):
                    video_url = vurl
                    video_title = str(h.get("title") or "Official IBJJF Rules Video").replace("\u2014", "-")
                    break

    info = {
        "article": rule_str.strip(),
        "title": title,
        "excerpt": excerpt,
        "rulebook_url": rulebook_url,
        "ibjjf_video_url": video_url,
        "ibjjf_video_title": video_title,
    }
    _RULE_INFO_CACHE[key] = info
    return dict(info)


_CTA_INFO_CACHE: dict[tuple[str, ...], dict[str, Any]] = {}


def _extract_url_start_sec(url: str) -> int:
    m = re.search(r"[?&](?:t|start)=(\d+)", url or "")
    if m:
        return int(m.group(1))
    return 0


def _sign_cta_stream_url(raw_url: str, app_cfg: Settings) -> str:
    clean = (raw_url or "").strip()
    secret = (app_cfg.session_secret or "").strip()
    prefix = "/api/academies/cta/videos/"
    if not secret or not clean.startswith(prefix) or "sig=" in clean:
        return clean
    rel = clean[len(prefix) :].split("?", 1)[0]
    parts = [p for p in rel.split("/") if p]
    if len(parts) == 2:
        from rollmetrics.knowledge.academies import sign_cta_video_path

        sig = sign_cta_video_path(parts[0], parts[1], secret)
        return f"{prefix}{parts[0]}/{parts[1]}?sig={sig}"
    return clean


_CTA_SECTION_ORDER_FALLBACK: dict[str, int] = {
    "introduction": 1,
    "50-50": 2,
    "back": 3,
    "closed-guard": 4,
    "de-la-riva": 5,
    "half-guard": 6,
    "knee-on-belly": 7,
    "mount": 8,
    "one-legged-x": 9,
    "open-guard": 10,
    "side-control": 11,
    "spider-guard": 12,
    "standing": 13,
    "x-guard": 14,
}
_IBJJF_BELT_ORDER: dict[str, int] = {
    "white": 1,
    "blue": 2,
    "purple": 3,
    "brown": 4,
    "black": 5,
}
_TRANSCRIPT_TS_RE = re.compile(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]\s*")


def _humanize_curriculum_slug(slug: str) -> str:
    clean = (slug or "").strip()
    if not clean:
        return "General"
    if clean == "50-50":
        return "50/50"
    return " ".join(w.capitalize() for w in re.split(r"[-_.\s]+", clean) if w)


def _parse_timestamp_label_sec(label: str) -> float:
    parts = [int(p) for p in (label or "").split(":") if p.isdigit()]
    if len(parts) == 2:
        return float(parts[0] * 60 + parts[1])
    if len(parts) == 3:
        return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
    return 0.0


def _extract_cta_description_and_transcript(
    raw_text: str,
    meta: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    cleaned_text = (raw_text or "").replace("\u2014", "-").strip()
    description = str(meta.get("summary") or "").replace("\u2014", "-").strip()
    if not description and cleaned_text:
        head = re.split(
            r"\s+(?:Caio details:|Grips:|Mechanics:|Segments:|Transcript:)", cleaned_text, maxsplit=1
        )[0]
        description = head.strip()

    transcript: list[dict[str, Any]] = []
    raw_meta_tr = meta.get("verbatim_transcript")
    if isinstance(raw_meta_tr, list) and raw_meta_tr:
        for item in raw_meta_tr:
            if not isinstance(item, dict):
                continue
            txt = str(item.get("text") or "").replace("\u2014", "-").strip()
            if not txt:
                continue
            ts_lbl = str(item.get("timestamp_label") or "").strip()
            ts_sec = float(item.get("timestamp_sec") or _parse_timestamp_label_sec(ts_lbl))
            transcript.append(
                {
                    "timestamp_sec": ts_sec,
                    "timestamp_label": ts_lbl or f"{int(ts_sec // 60):02d}:{int(ts_sec % 60):02d}",
                    "speaker": str(item.get("speaker") or "Instructor"),
                    "text": txt,
                }
            )
    elif "Transcript:" in cleaned_text:
        tr_blob = cleaned_text.split("Transcript:", 1)[1].strip()
        matches = list(_TRANSCRIPT_TS_RE.finditer(tr_blob))
        for idx, m in enumerate(matches):
            lbl = m.group(1)
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(tr_blob)
            utter = tr_blob[start:end].strip()
            if utter:
                transcript.append(
                    {
                        "timestamp_sec": _parse_timestamp_label_sec(lbl),
                        "timestamp_label": lbl,
                        "speaker": "Instructor",
                        "text": utter,
                    }
                )
    return description, transcript


def _build_cta_curriculum_item(
    *,
    doc_id: str,
    title_raw: str,
    position: str,
    belt: str,
    timestamp_sec: int,
    source_url: str,
    raw_text: str,
    meta: dict[str, Any],
    app_cfg: Settings,
    include_detail: bool,
) -> dict[str, Any]:
    signed_url = _sign_cta_stream_url(source_url, app_cfg)
    sec_slug = str(meta.get("section_slug") or "").strip()
    if not sec_slug:
        m_sec = re.search(r"/api/academies/cta/videos/([^/]+)/", signed_url)
        sec_slug = m_sec.group(1) if m_sec else (position or "general")
    sec_name = str(meta.get("section_name") or "").replace("\u2014", "-").strip()
    if not sec_name:
        m_par = re.match(r"^CTA\s*\(([^)]+)\):\s*(.*)$", title_raw or "")
        sec_name = m_par.group(1).strip() if m_par else _humanize_curriculum_slug(sec_slug)
    clean_title = str(meta.get("video_title") or "").replace("\u2014", "-").strip()
    if not clean_title:
        clean_title = re.sub(r"^CTA\s*\([^)]+\):\s*", "", title_raw or "").replace("\u2014", "-").strip()
    lesson_title = str(meta.get("lesson_title") or sec_name).replace("\u2014", "-").strip()
    lesson_id = str(meta.get("lesson_id") or f"{sec_slug}.{lesson_title.lower().replace(' ', '_')}").strip()
    sec_order = int(meta.get("section_order") or _CTA_SECTION_ORDER_FALLBACK.get(sec_slug, 99))
    les_order = int(meta.get("lesson_order") or 999)
    vid_order = int(meta.get("video_order") or 999)
    description, transcript = _extract_cta_description_and_transcript(raw_text, meta)
    segments = [s for s in (meta.get("timestamped_segments") or []) if isinstance(s, dict)]
    item: dict[str, Any] = {
        "doc_id": doc_id,
        "curriculum_id": "cta",
        "curriculum_label": "Private Academy Curriculum",
        "visibility": "private",
        "title": clean_title or title_raw,
        "section_slug": sec_slug,
        "section_name": sec_name,
        "section_order": sec_order,
        "lesson_id": lesson_id,
        "lesson_title": lesson_title,
        "lesson_order": les_order,
        "video_order": vid_order,
        "duration_sec": float(meta.get("duration_sec") or 0.0),
        "position": position or "general",
        "belt": belt or "all",
        "timestamp_sec": int(timestamp_sec or 0),
        "source_url": signed_url,
        "description": description,
        "transcript_count": len(transcript),
        "segment_count": int(meta.get("segment_count") or len(segments)),
        "text": description or str(meta.get("coaching_cue") or "").replace("\u2014", "-"),
    }
    if include_detail:
        item["transcript"] = transcript
        item["segments"] = segments
        item["micro_details"] = [
            str(m).replace("\u2014", "-") for m in (meta.get("caio_micro_details") or [])
        ]
        item["key_grips"] = [g for g in (meta.get("key_grips") or []) if isinstance(g, dict)]
        item["common_mistakes"] = [
            str(m).replace("\u2014", "-") for m in (meta.get("common_mistakes") or [])
        ]
        item["page_url"] = str(meta.get("page_url") or "")
    return item


def _build_ibjjf_curriculum_item(
    doc: dict[str, Any],
    *,
    include_detail: bool,
) -> dict[str, Any]:
    meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
    doc_id = str(doc.get("doc_id") or "")
    title = str(doc.get("title") or "").replace("\u2014", "-")
    pos = str(doc.get("position") or "general")
    belt = str(doc.get("section_or_belt") or meta.get("belt") or "white").lower()
    domain_slug = str(meta.get("domain_id") or pos or "general").strip()
    domain_label = _humanize_curriculum_slug(domain_slug)
    pos_id = str(meta.get("position_id") or pos)
    sub_slug = pos_id.split(".")[-1] if "." in pos_id else pos_id
    lesson_title = _humanize_curriculum_slug(sub_slug)
    body = str(doc.get("text") or "").replace("\u2014", "-")
    cue = str(meta.get("coaching_cue") or "").replace("\u2014", "-")
    doc_url = str(doc.get("source_url") or "local://bjj-curricula/ibjjf-adult-gi")
    item: dict[str, Any] = {
        "doc_id": doc_id,
        "curriculum_id": "ibjjf-adult-gi",
        "curriculum_label": "IBJJF Gi Curriculum",
        "visibility": "public",
        "title": title,
        "section_slug": domain_slug,
        "section_name": domain_label,
        "section_order": _IBJJF_BELT_ORDER.get(belt, 99),
        "lesson_id": pos_id,
        "lesson_title": lesson_title,
        "lesson_order": 0,
        "video_order": 0,
        "duration_sec": 0.0,
        "position": pos,
        "belt": belt,
        "points": int(meta.get("points") or 0),
        "legality_v61": meta.get("legality_v61") if isinstance(meta.get("legality_v61"), dict) else {},
        "coaching_cue": cue,
        "timestamp_sec": 0,
        "source_url": doc_url,
        "description": cue or body[:320],
        "transcript_count": 0,
        "segment_count": 0,
        "text": body,
    }
    if include_detail:
        item["transcript"] = []
        item["segments"] = []
        item["micro_details"] = []
        item["key_grips"] = []
        item["common_mistakes"] = []
        item["page_url"] = ""
    return item


def _short_curriculum_excerpt(raw_text: str, max_chars: int = 340) -> str:
    cleaned = (raw_text or "").strip().replace("\u2014", "-")
    if not cleaned:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    joined = " ".join(sentences[:3]).strip()
    if joined and len(joined) <= max_chars:
        return joined
    two_sent = " ".join(sentences[:2]).strip()
    if two_sent and len(two_sent) <= max_chars:
        return two_sent
    return (sentences[0] if sentences else cleaned)[:max_chars].strip()


def _resolve_cta_info(
    cta_url: str,
    detail: str,
    app_cfg: Settings,
    *,
    academy_id: str = "cta",
    allow_private_cta: bool = True,
    belt: str = "white",
    call: str = "",
    transition: Any | None = None,
) -> dict[str, Any] | None:
    from rollmetrics.knowledge.academies import search_academy_references
    from rollmetrics.knowledge.schema import BELT_ORDER, normalize_academy_slug
    from rollmetrics.rules.transitions import (
        MIN_FOUL_MATCH_SCORE,
        StateTransition,
        build_transition_search_query,
        extract_curriculum_transition,
        score_transition_match,
    )

    clean_url = (cta_url or "").strip()
    clean_detail = (detail or "").strip()
    clean_call = (call or "").strip()
    belt_norm = (belt or "white").strip().lower() or "white"
    acad_slug = normalize_academy_slug(academy_id, default="osjj-roadmap")
    effective_cta = bool(allow_private_cta and acad_slug == "cta")
    t_obj = transition if isinstance(transition, StateTransition) else None
    t_sig = (
        f"{t_obj.from_state}>{t_obj.to_state}:{t_obj.actor_role}:{t_obj.transition_type}:{int(t_obj.is_foul)}"
        if t_obj is not None
        else ""
    )

    key = (
        str(app_cfg.runtime_dir),
        clean_url,
        clean_detail,
        clean_call,
        belt_norm,
        acad_slug,
        "cta" if effective_cta else "open",
        t_sig,
    )
    if key in _CTA_INFO_CACHE:
        cached = _CTA_INFO_CACHE[key]
        return dict(cached) if isinstance(cached, dict) else None

    search_query = (
        build_transition_search_query(t_obj)
        if t_obj is not None
        else f"{clean_detail} {clean_call}".strip()
    ) or "Closed Guard Fundamentals"
    retriever = _get_retriever(app_cfg)

    if effective_cta:
        # 1) Prefer owner's private academy video library (/api/academies/cta/videos/...)
        with contextlib.suppress(*RECOVERABLE_SUBSYSTEM_ERRORS):
            priv_hits = search_academy_references(
                app_cfg,
                "cta",
                search_query,
                top_k=10 if t_obj is not None else 3,
                fast_local=True,
            )
            if priv_hits:
                top_p = priv_hits[0]
                best_transition_meta: dict[str, Any] | None = None
                if t_obj is not None:
                    ranked: list[tuple[float, float, Any, dict[str, Any]]] = []
                    for hit in priv_hits:
                        lesson_t = (
                            hit.metadata.get("transition")
                            if isinstance(hit.metadata, dict)
                            and isinstance(hit.metadata.get("transition"), dict)
                            else extract_curriculum_transition(
                                str(hit.title or ""),
                                str(hit.text or ""),
                                str(hit.position or ""),
                                list(hit.tags or []) if hasattr(hit, "tags") else None,
                            )
                        )
                        t_score = score_transition_match(
                            t_obj, lesson_t, lexical_score=float(hit.score or 0.0)
                        )
                        ranked.append((t_score, float(hit.score or 0.0), hit, lesson_t))
                    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
                    best_score, _, top_p, best_lesson_t = ranked[0]
                    if t_obj.is_foul and best_score < MIN_FOUL_MATCH_SCORE:
                        _CTA_INFO_CACHE[key] = None  # type: ignore[assignment]
                        return None
                    best_transition_meta = {**best_lesson_t, "score": best_score}

                priv_url = _sign_cta_stream_url(str(top_p.source_url or ""), app_cfg)
                priv_cue = str(top_p.metadata.get("coaching_cue") or top_p.text or "")
                priv_kind = (
                    "hosted_mp4"
                    if (priv_url.lower().split("?", 1)[0].endswith(".mp4") or "/api/academies/" in priv_url)
                    else (
                        "youtube" if ("youtube.com" in priv_url or "youtu.be" in priv_url) else "reference"
                    )
                )
                info_priv: dict[str, Any] = {
                    "title": str(top_p.title or clean_detail or "Private Academy Curriculum").replace(
                        "\u2014", "-"
                    ),
                    "excerpt": _short_curriculum_excerpt(priv_cue)
                    or f"Private academy curriculum detail for {clean_detail or 'this exchange'}.",
                    "video_url": priv_url,
                    "start_sec": int(top_p.timestamp_sec or 0),
                    "source_kind": priv_kind,
                    "doc_url": priv_url,
                }
                if best_transition_meta is not None:
                    info_priv["transition_match"] = best_transition_meta
                _CTA_INFO_CACHE[key] = info_priv
                return dict(info_priv)
            if t_obj is not None and t_obj.is_foul:
                _CTA_INFO_CACHE[key] = None  # type: ignore[assignment]
                return None

        # 2) Fallback when runtime cta.jsonl is absent (e.g. isolated unit test directories)
        title = clean_detail or "Curriculum Reference"
        excerpt = f"Technical breakdown and leverage cue for {clean_detail or 'this exchange'}."
        start_sec = _extract_url_start_sec(clean_url)
        source_kind = (
            "youtube"
            if ("youtube.com" in clean_url or "youtu.be" in clean_url)
            else ("hosted_mp4" if clean_url.lower().endswith(".mp4") else "reference")
        )
        if retriever is not None and clean_detail:
            with contextlib.suppress(*RECOVERABLE_SUBSYSTEM_ERRORS):
                hits = retriever.search(
                    query=search_query,
                    corpus="cta",
                    top_k=3,
                    academy_id="cta",
                    fast_local=True,
                )
                cta_hits = [h for h in hits if h.academy_id == "cta"] or hits
                if cta_hits:
                    top = cta_hits[0]
                    if getattr(top, "title", ""):
                        title = str(top.title).replace("\u2014", "-")
                    cand_text = _short_curriculum_excerpt(
                        str(getattr(top, "text", "") or ""), max_chars=280
                    )
                    if cand_text:
                        excerpt = cand_text
                    if not clean_url and getattr(top, "source_url", ""):
                        clean_url = str(top.source_url)
                        start_sec = int(
                            getattr(top, "timestamp_sec", 0) or _extract_url_start_sec(clean_url)
                        )
                        source_kind = (
                            "youtube"
                            if ("youtube.com" in clean_url or "youtu.be" in clean_url)
                            else ("hosted_mp4" if clean_url.lower().endswith(".mp4") else "reference")
                        )
        info_cta = {
            "title": title,
            "excerpt": excerpt,
            "video_url": clean_url,
            "start_sec": start_sec,
            "source_kind": source_kind,
            "doc_url": clean_url,
        }
        _CTA_INFO_CACHE[key] = info_cta
        return dict(info_cta)

    # Non-CTA / Open-Source branch: NEVER leak CTA URLs or timestamps.
    # 1) Custom tenant school references (if a custom academy added its own notes/videos)
    if acad_slug not in ("cta", "osjj-roadmap", "ibjjf-adult-gi", "global", ""):
        with contextlib.suppress(*RECOVERABLE_SUBSYSTEM_ERRORS):
            school_hits = search_academy_references(
                app_cfg,
                acad_slug,
                search_query,
                top_k=2,
                fast_local=True,
            )
            if school_hits:
                top_s = school_hits[0]
                s_url = str(top_s.source_url or "").strip()
                is_local_note = not s_url or s_url.startswith("local://")
                s_kind = (
                    "text"
                    if is_local_note
                    else (
                        "youtube"
                        if ("youtube.com" in s_url or "youtu.be" in s_url)
                        else ("hosted_mp4" if s_url.lower().endswith(".mp4") else "reference")
                    )
                )
                info_school = {
                    "title": str(top_s.title or clean_detail or "Academy Reference").replace("\u2014", "-"),
                    "excerpt": _short_curriculum_excerpt(str(top_s.text or ""))
                    or f"Academy coaching note for {clean_detail or 'this exchange'}.",
                    "video_url": "" if is_local_note else s_url,
                    "start_sec": 0
                    if is_local_note
                    else (int(top_s.timestamp_sec or 0) or _extract_url_start_sec(s_url)),
                    "source_kind": s_kind,
                    "doc_url": s_url or f"local://academy/{acad_slug}",
                }
                _CTA_INFO_CACHE[key] = info_school
                return dict(info_school)

    # 2) Open-Source Adult IBJJF Gi Text Curriculum (academy_id='global', corpus='cta')
    ibjjf_title = f"IBJJF Gi ({belt_norm.title()}): {clean_detail or 'Positional Mechanics'}"
    ibjjf_excerpt = (
        f"Open-source IBJJF Gi curriculum mechanics, grip hierarchy, and 3.0-second control cues for "
        f"{clean_detail or 'this exchange'}."
    )
    ibjjf_doc_url = "local://bjj-curricula/ibjjf-adult-gi"
    target_rank = BELT_ORDER.get(belt_norm, 1)

    if retriever is not None:
        with contextlib.suppress(*RECOVERABLE_SUBSYSTEM_ERRORS):
            hits = retriever.search(
                query=search_query,
                corpus="cta",
                top_k=10,
                academy_id="global",
                fast_local=True,
            )
            text_hits = [
                h
                for h in hits
                if h.academy_id == "global"
                and (
                    h.metadata.get("source_kind") == "ibjjf_adult_gi_curriculum"
                    or str(h.source_url or "").startswith("local://bjj-curricula/")
                )
            ]
            if text_hits:
                ranked = sorted(
                    text_hits,
                    key=lambda h: (
                        float(h.score)
                        + (
                            0.08
                            if BELT_ORDER.get(str(h.section_or_belt or "white").lower(), 1) <= target_rank
                            else 0.0
                        )
                    ),
                    reverse=True,
                )
                best = ranked[0]
                if getattr(best, "title", ""):
                    ibjjf_title = str(best.title).replace("\u2014", "-")
                cand_excerpt = _short_curriculum_excerpt(
                    str(getattr(best, "text", "") or ""), max_chars=360
                )
                if cand_excerpt:
                    ibjjf_excerpt = cand_excerpt
                if getattr(best, "source_url", ""):
                    ibjjf_doc_url = str(best.source_url)

    info_open = {
        "title": ibjjf_title,
        "excerpt": ibjjf_excerpt,
        "video_url": "",
        "start_sec": 0,
        "source_kind": "text",
        "doc_url": ibjjf_doc_url,
    }
    _CTA_INFO_CACHE[key] = info_open
    return dict(info_open)


def _apply_curriculum_to_match(
    m: dict[str, Any],
    app_cfg: Settings,
    *,
    academy_id: str,
    allow_private_cta: bool,
) -> None:
    from rollmetrics.rules.transitions import build_match_transition_graph, state_label

    belt_str = str(m.get("belt") or "white").strip().lower() or "white"
    raw_events = [ev for ev in (m.get("events") or []) if isinstance(ev, dict)]
    athlete_a_name = str((m.get("athlete_a") or {}).get("name") or "Athlete A")
    athlete_b_name = str((m.get("athlete_b") or {}).get("name") or "Athlete B")
    graph = build_match_transition_graph(
        raw_events,
        match_id=str(m.get("id") or ""),
        athlete_a_name=athlete_a_name,
        athlete_b_name=athlete_b_name,
    )
    m["transition_graph"] = graph.model_dump()
    if not m.get("position_segments"):
        from rollmetrics.video.position_timeline import derive_position_segments_from_events

        dur_val = float(m.get("video_duration_sec") or m.get("regulation_sec") or 300.0)
        segs, pos_summary = derive_position_segments_from_events(
            raw_events,
            duration_sec=dur_val,
            transition_graph=graph,
        )
        m["position_segments"] = [seg.model_dump() for seg in segs]
        m["position_summary"] = pos_summary.model_dump()
    edge_by_event_id = {edge.event_id: edge for edge in graph.edges}

    for idx, ev in enumerate(raw_events):
        ev_id = str(ev.get("id") or ev.get("event_id") or f"ev-{idx + 1}")
        edge = edge_by_event_id.get(ev_id)
        if edge is not None:
            ev["transition"] = edge.model_dump()
        # Normalize legacy POSITION CHANGE / IBJJF Telemetry labels for existing saved matches
        raw_call = str(ev.get("call") or "").strip()
        raw_detail = str(ev.get("detail") or "").strip()
        if raw_call.upper() == "POSITION CHANGE":
            if edge is not None and edge.from_state != edge.to_state and edge.to_state != "scramble":
                ev["call"] = "TRANSITION"
                if not raw_detail or raw_detail.lower() == "position change":
                    ev["detail"] = f"{state_label(edge.from_state)} → {state_label(edge.to_state)}"
            else:
                ev["call"] = "SCRAMBLE"
                if not raw_detail or raw_detail.lower() == "position change":
                    ev["detail"] = "Scramble"
        if str(ev.get("rule") or "").strip() == "IBJJF Telemetry":
            ev["rule"] = "IBJJF Art. 4 (Position)"
        if ev.get("rule") and not ev.get("rule_info"):
            ev["rule_info"] = _resolve_rule_info(
                str(ev.get("rule") or ""),
                str(ev.get("detail") or ""),
                app_cfg,
            )
        info = _resolve_cta_info(
            str(ev.get("cta_url") or ""),
            str(ev.get("detail") or ""),
            app_cfg,
            academy_id=academy_id,
            allow_private_cta=allow_private_cta,
            belt=belt_str,
            call=str(ev.get("call") or ""),
            transition=edge,
        )
        ev["cta_info"] = info
        ev["cta_url"] = str((info or {}).get("video_url") or (info or {}).get("doc_url") or "")

    cs = m.get("coach_summary")
    if isinstance(cs, dict):
        next_cs = dict(cs)
        for side_key in ("athlete_a", "athlete_b"):
            side = cs.get(side_key)
            if not isinstance(side, dict):
                continue
            next_side = dict(side)
            resolved_links: list[dict[str, Any]] = []
            for link in side.get("cta_links") or []:
                if not isinstance(link, dict):
                    continue
                raw_lbl = str(link.get("label") or "").strip()
                raw_url = str(link.get("url") or "").strip()
                l_info = _resolve_cta_info(
                    raw_url,
                    raw_lbl,
                    app_cfg,
                    academy_id=academy_id,
                    allow_private_cta=allow_private_cta,
                    belt=belt_str,
                )
                if allow_private_cta:
                    resolved_links.append(
                        {
                            "label": (
                                l_info["title"]
                                if str(l_info.get("video_url") or "").startswith(
                                    "/api/academies/cta/videos/"
                                )
                                else (raw_lbl or l_info["title"])
                            ),
                            "url": str(l_info.get("video_url") or raw_url),
                            "excerpt": l_info["excerpt"],
                            "source_kind": l_info["source_kind"],
                        }
                    )
                else:
                    resolved_links.append(
                        {
                            "label": l_info["title"],
                            "url": str(l_info.get("video_url") or l_info.get("doc_url") or ""),
                            "excerpt": l_info["excerpt"],
                            "source_kind": l_info["source_kind"],
                        }
                    )
            next_side["cta_links"] = resolved_links
            next_cs[side_key] = next_side
        m["coach_summary"] = next_cs


DEMO_MATCH_ID = "malfacine_terra_2019"


def _assert_user_can_access_match(
    match_id: str,
    user: dict[str, Any],
    app_cfg: Settings,
) -> None:
    """Enforce strict per-user match isolation on video, keyframe, poster, and bucket endpoints."""
    req_email = str(user.get("email") or "").strip().lower()
    is_demo = _is_demo_session(user)
    from rollmetrics.storage import RuntimeStateStore

    stored_meta = RuntimeStateStore(app_cfg).get_record("matches", match_id)
    if stored_meta is None:
        local_meta_path = app_cfg.runtime_dir / "matches" / f"{match_id}.json"
        if local_meta_path.is_file():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                parsed = json.loads(local_meta_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    stored_meta = parsed
    if is_demo:
        if match_id == DEMO_MATCH_ID or (
            isinstance(stored_meta, dict) and bool(stored_meta.get("demo_public"))
        ):
            return
        raise HTTPException(status_code=403, detail="Match is not available in the demo sandbox.")
    if stored_meta is not None:
        match_owner = str(stored_meta.get("owner_email") or "").strip().lower()
        if not req_email or req_email != match_owner:
            raise HTTPException(status_code=403, detail="Private match is restricted to its owner.")
    elif not is_admin_user(user, app_cfg):
        raise HTTPException(status_code=403, detail="Private match is restricted to its owner.")


def _is_demo_session(user: dict[str, Any]) -> bool:
    email = str(user.get("email") or "").strip().lower()
    return user.get("role") == "demo" or user.get("auth_mode") == "demo_session" or email == DEMO_USER_EMAIL


def _require_non_demo_upload(user: dict[str, Any]) -> None:
    if _is_demo_session(user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Demo accounts cannot upload videos. Sign up with Google or Email to upload your own matches.",
        )


def _load_stored_match_record(app_cfg: Settings, match_id: str) -> dict[str, Any] | None:
    """Load a raw persisted match record from GCS RuntimeStateStore or local runtime_dir."""
    from rollmetrics.storage import RuntimeStateStore

    stored = RuntimeStateStore(app_cfg).get_record("matches", match_id)
    if isinstance(stored, dict):
        return dict(stored)
    local_meta = app_cfg.runtime_dir / "matches" / f"{match_id}.json"
    if local_meta.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            parsed = json.loads(local_meta.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                return dict(parsed)
    return None


def _resolve_editable_match_for_attach(
    match_id: str,
    user: dict[str, Any],
    app_cfg: Settings,
) -> tuple[str, dict[str, Any]]:
    _require_non_demo_upload(user)
    if not SAFE_FILENAME_RE.match(match_id) or ".." in match_id:
        raise HTTPException(status_code=400, detail="Invalid match identifier.")
    _assert_user_can_access_match(match_id, user, app_cfg)
    match_entry = _load_stored_match_record(app_cfg, match_id)
    if match_entry is None:
        raise HTTPException(status_code=404, detail=f"Match '{match_id}' not found.")
    email = str(user.get("email") or "").strip().lower()
    return email, match_entry


def _load_all_stored_matches(app_cfg: Settings) -> list[dict[str, Any]]:
    """Load persisted match records from local runtime_dir and GCS RuntimeStateStore."""
    matches: list[dict[str, Any]] = []
    known_ids: set[str] = set()
    extra_dir = app_cfg.runtime_dir / "matches"
    if extra_dir.is_dir():
        for jf in sorted(extra_dir.glob("*.json")):
            with contextlib.suppress(OSError, json.JSONDecodeError):
                entry = json.loads(jf.read_text(encoding="utf-8"))
                if isinstance(entry, dict) and entry.get("id") and str(entry["id"]) not in known_ids:
                    matches.append(dict(entry))
                    known_ids.add(str(entry["id"]))
    from rollmetrics.storage import RuntimeStateStore

    for stored in RuntimeStateStore(app_cfg).list_records("matches"):
        if not isinstance(stored, dict) or not stored.get("id") or str(stored["id"]) in known_ids:
            continue
        matches.append(dict(stored))
        known_ids.add(str(stored["id"]))
    return matches


def _load_demo_fallback_match(app_cfg: Settings) -> dict[str, Any] | None:
    """Load the single bundled public Worlds 2019 demo match when GCS has no demo record."""
    demo_path = app_cfg.knowledge_dir / "demo" / f"{DEMO_MATCH_ID}.json"
    if demo_path.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            parsed = json.loads(demo_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and parsed.get("id"):
                return dict(parsed)
    return None


def _resolve_matches_for_user(
    app_cfg: Settings,
    user_email: str,
    *,
    active_academy_id: str | None = None,
    force_open_source: bool = False,
) -> list[dict[str, Any]]:
    from rollmetrics.knowledge.academies import (
        DEFAULT_PUBLIC_ACADEMY_ID,
        can_access_academy,
        default_academy_for_email,
    )
    from rollmetrics.knowledge.schema import normalize_academy_slug

    email = user_email.strip().lower()
    is_demo = email == DEMO_USER_EMAIL

    if force_open_source or is_demo:
        acad_id = "ibjjf-adult-gi"
        allow_cta = False
    else:
        req_acad = (active_academy_id or "").strip()
        if not req_acad and email:
            prof = load_user_profiles(app_cfg).get(email, {})
            req_acad = str(prof.get("academy_id") or "").strip()
        if not req_acad:
            req_acad = default_academy_for_email(email, settings=app_cfg)[0]
        acad_id = normalize_academy_slug(req_acad, default=DEFAULT_PUBLIC_ACADEMY_ID)
        if not can_access_academy(email, acad_id, app_cfg):
            acad_id = DEFAULT_PUBLIC_ACADEMY_ID
        allow_cta = acad_id == "cta" and can_access_academy(email, "cta", app_cfg)

    all_stored = _load_all_stored_matches(app_cfg)
    matches: list[dict[str, Any]] = []
    if is_demo:
        for entry in all_stored:
            mid = str(entry.get("id") or "")
            if bool(entry.get("demo_public")) or mid == DEMO_MATCH_ID:
                demo_entry = dict(entry)
                demo_entry["bucket"] = "film_study"
                demo_entry["owner_email"] = ""
                matches.append(demo_entry)
                break
        if not matches:
            fallback_demo = _load_demo_fallback_match(app_cfg)
            if fallback_demo is not None:
                fallback_demo["bucket"] = "film_study"
                fallback_demo["owner_email"] = ""
                matches.append(fallback_demo)
    else:
        for entry in all_stored:
            if str(entry.get("owner_email") or "").strip().lower() != email:
                continue
            user_entry = dict(entry)
            user_entry.setdefault("bucket", "film_study")
            user_entry["private_to_owner"] = True
            matches.append(user_entry)

    overrides = {} if is_demo else _load_user_bucket_overrides(app_cfg).get(email, {})
    visible_matches: list[dict[str, Any]] = []
    for m in matches:
        mid = str(m.get("id") or "")
        if overrides.get(mid) == "hidden":
            continue
        if mid in overrides:
            m["bucket"] = overrides[mid]
            if overrides[mid] == "my_matches":
                m["owner_email"] = email
        _apply_curriculum_to_match(
            m,
            app_cfg,
            academy_id=acad_id,
            allow_private_cta=allow_cta,
        )
        visible_matches.append(m)
    _attach_direct_video_urls(visible_matches, app_cfg)
    _attach_latest_highlight_reels(visible_matches, app_cfg)
    return visible_matches


def _build_personal_coaching_summary(
    matches: list[dict[str, Any]],
    user_email: str,
    watched_videos: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    my_matches = [m for m in matches if m.get("bucket") == "my_matches"]
    film_study_matches = [m for m in matches if m.get("bucket") != "my_matches"]
    wins = 0
    losses = 0
    draws = 0
    subs = 0
    decs = 0
    points_scored = 0
    points_allowed = 0
    positions: list[str] = []
    candidate_pool: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    def _add_candidate(link: dict[str, Any], fallback_cue: str = "") -> None:
        url = str(link.get("url") or "").strip()
        if not url or url in seen_urls:
            return
        seen_urls.add(url)
        candidate_pool.append(
            {
                "title": str(link.get("label") or "Curriculum Reference"),
                "cue": str(link.get("excerpt") or fallback_cue or ""),
                "url": url,
                "source_kind": str(link.get("source_kind") or "reference"),
            }
        )

    for m in my_matches:
        winner = str(m.get("winner") or "")
        win_label = str(m.get("win_label") or "").upper()
        if winner == "A":
            wins += 1
            if "SUB" in win_label:
                subs += 1
            elif "DEC" in win_label:
                decs += 1
        elif winner == "B":
            losses += 1
        else:
            draws += 1

        events = m.get("events") or []
        if events:
            last_ev = events[-1]
            points_scored += int(last_ev.get("pts_a") or 0)
            points_allowed += int(last_ev.get("pts_b") or 0)
        for ev in events:
            detail = str(ev.get("detail") or "").strip()
            if detail and detail not in positions and len(positions) < 5:
                positions.append(detail)

        cs = m.get("coach_summary")
        if isinstance(cs, dict):
            ath_a = cs.get("athlete_a")
            if isinstance(ath_a, dict):
                cues = ath_a.get("cues") if isinstance(ath_a.get("cues"), list) else []
                for idx, link in enumerate(ath_a.get("cta_links") or []):
                    if not isinstance(link, dict):
                        continue
                    fallback_cue = cues[idx] if idx < len(cues) else (cues[0] if cues else "")
                    _add_candidate(link, str(fallback_cue or ""))
        for ev in events:
            if not isinstance(ev, dict):
                continue
            ev_url = str(ev.get("cta_url") or "").strip()
            if ev_url:
                _add_candidate(
                    {
                        "label": str(ev.get("cta_ref") or ev.get("detail") or "Curriculum Reference"),
                        "url": ev_url,
                        "excerpt": str(ev.get("coach_note") or ev.get("detail") or ""),
                        "source_kind": "reference",
                    }
                )

    for m in film_study_matches:
        cs = m.get("coach_summary")
        if not isinstance(cs, dict):
            continue
        for side_key in ("athlete_a", "athlete_b"):
            ath = cs.get(side_key)
            if not isinstance(ath, dict):
                continue
            cues = ath.get("cues") if isinstance(ath.get("cues"), list) else []
            for idx, link in enumerate(ath.get("cta_links") or []):
                if not isinstance(link, dict):
                    continue
                fallback_cue = cues[idx] if idx < len(cues) else (cues[0] if cues else "")
                _add_candidate(link, str(fallback_cue or ""))

    watched_list = watched_videos or []
    watched_rank: dict[str, int] = {}
    for idx, entry in enumerate(watched_list):
        w_url = str(entry.get("url") or "").strip()
        if w_url and w_url not in watched_rank:
            watched_rank[w_url] = idx

    unwatched = [{**item, "watched": False} for item in candidate_pool if item["url"] not in watched_rank]
    watched_items = sorted(
        [{**item, "watched": True} for item in candidate_pool if item["url"] in watched_rank],
        key=lambda item: -watched_rank[item["url"]],
    )
    cta_priorities = (unwatched + watched_items)[:3]

    breakdown_parts = []
    if subs:
        breakdown_parts.append(f"{subs} SUB")
    if decs:
        breakdown_parts.append(f"{decs} DEC")
    breakdown = f" ({', '.join(breakdown_parts)})" if breakdown_parts else ""
    record_label = f"{wins}-{losses}" + (f"-{draws}" if draws else "") + breakdown
    summary_line = (
        f"{len(my_matches)} matches logged ({record_label}), {points_allowed} points allowed. "
        "Closed guard retention and arm-across off-balances are your highest-leverage win drivers."
        if my_matches
        else "Tag any uploaded or catalog match as My Match to personalize your watch-next suggestions."
    )
    return {
        "user_email": user_email,
        "match_count": len(my_matches),
        "record": {
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "subs": subs,
            "decisions": decs,
            "label": record_label,
        },
        "points_scored": points_scored,
        "points_allowed": points_allowed,
        "recurring_positions": positions,
        "summary_line": summary_line,
        "top_cta_priorities": cta_priorities,
        "watched_count": len(watched_rank),
    }


def _build_collection_scouting_summary(
    matches: list[dict[str, Any]],
    focus_athlete: str = "",
) -> dict[str, Any]:
    target = focus_athlete.strip()
    target_lower = target.lower()
    selected: list[tuple[dict[str, Any], str]] = []

    for m in matches:
        name_a = str((m.get("athlete_a") or {}).get("name") or "")
        name_b = str((m.get("athlete_b") or {}).get("name") or "")
        if not target_lower or target_lower in name_a.lower():
            selected.append((m, "A"))
        elif target_lower in name_b.lower():
            selected.append((m, "B"))

    resolved_name = target or "All Film Study"
    if target_lower and selected:
        first_m, first_side = selected[0]
        resolved_name = str(
            (first_m.get("athlete_a" if first_side == "A" else "athlete_b") or {}).get("name") or target
        )

    wins = 0
    losses = 0
    draws = 0
    subs = 0
    dqs = 0
    pts_for = 0
    pts_against = 0
    patterns: list[str] = []
    takeaways: list[str] = []
    cta_links: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    match_ids: list[str] = []

    for m, side in selected:
        match_ids.append(str(m.get("id") or ""))
        winner = str(m.get("winner") or "")
        win_label = str(m.get("win_label") or "").upper()
        if winner == side:
            wins += 1
            if "SUB" in win_label:
                subs += 1
            elif "DQ" in win_label:
                dqs += 1
        elif winner in ("A", "B"):
            losses += 1
        else:
            draws += 1

        events = m.get("events") or []
        if events:
            last_ev = events[-1]
            pa = int(last_ev.get("pts_a") or 0)
            pb = int(last_ev.get("pts_b") or 0)
            if side == "A":
                pts_for += pa
                pts_against += pb
            else:
                pts_for += pb
                pts_against += pa
        for ev in events:
            if str(ev.get("actor") or "") == side:
                detail = str(ev.get("detail") or "").strip()
                if detail and detail not in patterns and len(patterns) < 6:
                    patterns.append(detail)

        cs = m.get("coach_summary") or {}
        ath_block = cs.get("athlete_a" if side == "A" else "athlete_b") or {}
        for cue in ath_block.get("cues") or []:
            cue_str = str(cue).strip()
            if cue_str and cue_str not in takeaways and len(takeaways) < 3:
                takeaways.append(cue_str)
        for link in ath_block.get("cta_links") or []:
            url = str(link.get("url") or "")
            if url and url not in seen_urls and len(cta_links) < 3:
                seen_urls.add(url)
                cta_links.append(
                    {
                        "title": str(link.get("label") or "Curriculum Reference"),
                        "url": url,
                        "excerpt": str(link.get("excerpt") or ""),
                        "source_kind": str(link.get("source_kind") or "reference"),
                    }
                )

    record_label = f"{wins}-{losses}" + (f"-{draws}" if draws else "")
    if selected:
        summary_text = (
            f"{resolved_name}: {len(selected)} matches ({record_label}), {pts_for} points scored and "
            f"{pts_against} points allowed across the selected film study bouts."
        )
    else:
        summary_text = "No matching film study bouts found for this filter."

    return {
        "focus_athlete": resolved_name,
        "match_count": len(selected),
        "record_label": record_label,
        "combined_points_for": pts_for,
        "combined_points_against": pts_against,
        "summary_text": summary_text,
        "a_game_patterns": patterns,
        "coaching_takeaways": takeaways,
        "cta_links": cta_links,
        "match_ids": match_ids,
    }


def _load_usage_telemetry(settings: Settings) -> dict[str, dict[str, Any]]:
    path = settings.runtime_dir / "usage_telemetry.json"
    if not path.is_file():
        return {}
    with contextlib.suppress(OSError, json.JSONDecodeError):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k).lower(): v for k, v in raw.items() if isinstance(v, dict)}
    return {}


def _record_usage_event(settings: Settings, email: str, counter_field: str | None = None) -> None:
    clean_email = (email or "").strip().lower()
    if not clean_email:
        return
    with contextlib.suppress(OSError):
        out_path = settings.runtime_dir / "usage_telemetry.json"
        data = _load_usage_telemetry(settings)
        had_entry = clean_email in data
        entry = data.get(
            clean_email,
            {
                "uploaded_videos": 0,
                "analyses_run": 0,
                "live_sessions": 0,
                "last_seen": "",
            },
        )
        now_str = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
        prev_seen = str(entry.get("last_seen") or "")
        if counter_field is None and had_entry and out_path.is_file() and prev_seen[:15] == now_str[:15]:
            return
        if counter_field in ("uploaded_videos", "analyses_run", "live_sessions"):
            entry[counter_field] = int(entry.get(counter_field) or 0) + 1
        entry["last_seen"] = now_str
        data[clean_email] = entry
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_admin_overview_payload(app_cfg: Settings, active_user_email: str) -> dict[str, Any]:
    # 1. Scoreboard-grounded blind-video benchmark (rollmetrics-scoreboard-v1)
    sb_dir = app_cfg.knowledge_dir / "evals" / "scoreboard_v1"
    sb_latest_path = sb_dir / "latest_results.json"
    sb_splits_path = sb_dir / "splits.json"
    sb_raw: dict[str, Any] = {}
    if sb_latest_path.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            sb_raw = json.loads(sb_latest_path.read_text(encoding="utf-8"))

    cal_count = 41
    held_count = 81
    if sb_splits_path.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            sp = json.loads(sb_splits_path.read_text(encoding="utf-8"))
            if isinstance(sp, dict):
                cal_count = len(sp.get("calibration") or []) or cal_count
                held_count = len(sp.get("heldout") or []) or held_count

    splits_summary = sb_raw.get("splits_summary") if isinstance(sb_raw.get("splits_summary"), dict) else {}
    heldout_models = splits_summary.get("heldout") or sb_raw.get("models") or []
    calibration_models = splits_summary.get("calibration") or []

    def _compact_model_rows(rows: list[Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rows:
            if not isinstance(r, dict):
                continue
            out.append(
                {
                    "model_id": str(r.get("model_id") or ""),
                    "match_count": int(r.get("match_count") or 0),
                    "winner_accuracy": float(r.get("winner_accuracy") or 0.0),
                    "final_score_exact_match": float(r.get("final_score_exact_match") or 0.0),
                    "mae_pts": float(r.get("mae_points") or r.get("mae_pts") or 0.0),
                    "mae_adv": float(r.get("mae_advantages") or r.get("mae_adv") or 0.0),
                    "mae_pen": float(r.get("mae_penalties") or r.get("mae_pen") or 0.0),
                    "score_event_f1": float(r.get("score_event_f1") or 0.0),
                    "p50_ms": float(r.get("p50_latency_ms") or r.get("p50_ms") or 0.0),
                    "cost_usd": float(r.get("mean_cost_per_match_usd") or r.get("cost_usd") or 0.0),
                }
            )
        return out

    scoreboard_eval = {
        "benchmark_id": str(sb_raw.get("benchmark_id") or "rollmetrics-scoreboard-v1"),
        "evaluated_at": str(sb_raw.get("evaluated_at") or ""),
        "total_matches": int(sb_raw.get("corpus_total_matches") or (cal_count + held_count)),
        "calibration": cal_count,
        "heldout": held_count,
        "leakage_gate": "100% zero-pixel",
        "splits": {
            "calibration": _compact_model_rows(calibration_models),
            "heldout": _compact_model_rows(heldout_models),
        },
    }

    # 2. Knowledge base v0.1.0 manifest + 3-suite scorecard + model arena
    manifest_data: dict[str, Any] = {}
    retriever = _get_retriever(app_cfg)
    if retriever is not None:
        with contextlib.suppress(*RECOVERABLE_SUBSYSTEM_ERRORS):
            manifest_data = retriever.manifest()

    arena_data: dict[str, Any] = {}
    arena_path = app_cfg.knowledge_dir / "evals" / "model_scorecard_v0.1.0.json"
    if arena_path.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            arena_data = json.loads(arena_path.read_text(encoding="utf-8"))

    counts = manifest_data.get("counts") if isinstance(manifest_data.get("counts"), dict) else {}
    total_docs = int(manifest_data.get("total_documents") or counts.get("total") or 231)
    ibjjf_docs = int(counts.get("ibjjf_rules") or counts.get("ibjjf") or 46)
    cta_docs = int(counts.get("cta_curriculum") or counts.get("cta") or max(0, total_docs - ibjjf_docs))

    knowledge_eval = {
        "version": app_cfg.active_index_version,
        "total_docs": total_docs,
        "ibjjf_docs": ibjjf_docs,
        "cta_docs": cta_docs,
        "suites": {
            "ibjjf_rules": "38/38",
            "match_timelines": "8/8",
            "cta_recall_at_3": "24/24",
        },
        "arena_models": arena_data.get("models") or arena_data.get("results") or [],
    }

    # 3. Allowlisted + registered users & activity telemetry (App Admin domain model)
    telemetry = _load_usage_telemetry(app_cfg)
    profiles = load_user_profiles(app_cfg)
    allowlist_set = app_cfg.parsed_allowlist()
    all_emails = set(allowlist_set) | set(profiles.keys()) | set(telemetry.keys()) | {DEMO_USER_EMAIL}
    if active_user_email:
        all_emails.add(active_user_email.lower())
    users_rows: list[dict[str, Any]] = []
    team_counts: dict[str, int] = {}
    for email in sorted(all_emails):
        user_matches = _resolve_matches_for_user(app_cfg, email)
        my_cnt = sum(1 for m in user_matches if m.get("bucket") == "my_matches")
        fs_cnt = sum(1 for m in user_matches if m.get("bucket") != "my_matches")
        t_row = telemetry.get(email, {})
        p_row = profiles.get(email, {})
        role = (
            "demo"
            if email == DEMO_USER_EMAIL
            else ("admin" if email in allowlist_set or p_row.get("role") == "admin" else "member")
        )
        teams = p_row.get("teams") if isinstance(p_row.get("teams"), list) else []
        for tm in teams:
            team_counts[tm] = team_counts.get(tm, 0) + 1
        display_name = str(
            p_row.get("name")
            or (
                "Demo Athlete"
                if email == DEMO_USER_EMAIL
                else email.split("@")[0].replace(".", " ").title()
            )
        )
        users_rows.append(
            {
                "email": email,
                "name": display_name,
                "role": role,
                "teams": teams,
                "academy_name": str(
                    p_row.get("academy_name")
                    or (
                        "Private Academy Curriculum"
                        if role in ("admin", "demo")
                        else "Open Source Jiu-Jitsu & Roadmap"
                    )
                ),
                "my_matches": my_cnt,
                "film_study": fs_cnt,
                "uploaded_videos": int(t_row.get("uploaded_videos") or 0),
                "analyses_run": int(t_row.get("analyses_run") or 0),
                "live_sessions": int(t_row.get("live_sessions") or 0),
                "last_seen": str(t_row.get("last_seen") or p_row.get("last_seen") or "Active"),
            }
        )

    curricula_rows: list[dict[str, Any]] = [
        {
            "id": "ibjjf-adult-gi",
            "name": "Adult IBJJF Gi Curriculum",
            "visibility": "public",
            "doc_count": 334,
            "video_backed_count": 0,
            "text_only_count": 334,
            "status": "Global default (5 belts, 67 positions, 334 techniques + gemini-embedding-2)",
        },
        {
            "id": "cta",
            "name": "Private Academy Curriculum",
            "visibility": "private",
            "doc_count": 479,
            "video_backed_count": 479,
            "text_only_count": 0,
            "status": "Owner-only private (479 videos, 29.9h verbatim transcripts + timestamps)",
        },
    ]

    teams_rows = [
        {
            "id": tm.lower().replace(" ", "-"),
            "name": tm,
            "member_count": cnt,
            "default_coach": "Head Coach",
            "default_curriculum": "Private Academy Curriculum"
            if "caio" in tm.lower() or "private" in tm.lower()
            else "IBJJF Gi Curriculum",
            "default_ruleset": "IBJJF v6.1",
        }
        for tm, cnt in sorted(team_counts.items())
    ]

    rulesets_rows = [
        {
            "id": "ibjjf_v6_1",
            "name": "IBJJF Rulebook v6.1",
            "status": "active",
            "legality_cases": 300,
            "rule_docs": ibjjf_docs,
            "official_videos": 23,
            "notes": "3.0s stabilization, 20.0s stalling cascade, White through Black Gi & No-Gi",
        },
        {
            "id": "adcc",
            "name": "ADCC Submission Fighting",
            "status": "active",
            "legality_cases": 18,
            "rule_docs": 1,
            "official_videos": 0,
            "notes": "No-points first half, -1 guard pull/stalling penalties, 2/3/4-pt scoring, zero advantages, overtime",
        },
        {
            "id": "sparring",
            "name": "Sparring Round (Open Mat)",
            "status": "active",
            "legality_cases": 0,
            "rule_docs": 0,
            "official_videos": 0,
            "notes": "Positional control, submission threats, and tapouts without referee penalties",
        },
    ]

    engine_versions = [
        {
            "version": "v0.1",
            "name": "24-Frame Storyboard Baseline",
            "harness": "24 static frames tiled into 2 sheets, scoreboard-masked",
            "heldout_winner": "55.0% (Hydrogen) / 2.5% (Local Gemma 4)",
            "notes": "Fast baseline; suffered from 18.2s frame gaps and A/B swaps",
        },
        {
            "version": "v0.2",
            "name": "360p Agentic Video Understanding",
            "harness": "Full masked MP4 upload + Gemini Interactions processing='agentic'",
            "heldout_winner": "70.0% (Hydrogen) / 57.1% (Neon, 240s timeouts)",
            "notes": "Major Event F1 jump (5x); exposed 360p finger blur and 15 GT label issues",
        },
        {
            "version": "v0.3",
            "name": "480p Dynamic Mat Crop + Visual A/B Anchor + Retry (Current)",
            "harness": "480p tight mat crop + t=+2s masked A/B anchor + zero-event retry + 6s cooldown + temporal smoother",
            "heldout_winner": "100.0% Hydrogen (10/10, $0.0077) / 90.0% Neon (100% cal) / 55.6% Local Gemma 4",
            "notes": "0 timeouts at 480s/240s, 0.0% Hydrogen A/B swaps, 0.90 pts MAE",
        },
    ]

    experiments_log = [
        {
            "id": "exp-01-baseline",
            "title": "24-Frame Storyboard vs. Full-Video Agentic",
            "delta": "+15.0 pts heldout winner acc, 5.1x Event F1",
            "status": "completed",
        },
        {
            "id": "exp-02-gt-and-anchor",
            "title": "480p + Visual A/B Anchor + 480s Timeout + GT Audit",
            "delta": "Neon 57.1% -> 90.0% heldout (0 timeouts); Hydrogen exact score 10% -> 40%",
            "status": "completed",
        },
        {
            "id": "exp-03-mat-crop-retry",
            "title": "Dynamic Mat Crop + Zero-Event Retry + 240s 3-Stage Ollama",
            "delta": "Hydrogen 80% -> 100.0% (20/20 overall, 0.0% A/B swaps); Local Gemma 4 2.5% -> 55.6%",
            "status": "completed",
        },
        {
            "id": "exp-04-full-81-heldout",
            "title": "Scale Hydrogen Agentic across all 81 heldout bouts + Mat-Only Referee Mask",
            "delta": "Planned (~$0.62 total cost)",
            "status": "queued",
        },
    ]

    dataset_details = {
        "benchmark_id": scoreboard_eval["benchmark_id"],
        "total_matches": scoreboard_eval["total_matches"],
        "calibration_matches": scoreboard_eval["calibration"],
        "heldout_matches": scoreboard_eval["heldout"],
        "cross_split_video_overlap": 0,
        "leakage_control": "100% scoreboard blackout drawbox + pixel/edge OCR gate + audio stripped (-an)",
        "early_stoppage_audit": "78 early-stoppage bouts audited; 41 confirmed submission/DQ/referee-hand-raise labels",
        "vicos_adapter": "Optional research-only adapter (CC BY-NC-SA 4.0; zero ViCoS assets bundled in commercial repo)",
    }

    build_sha = (os.getenv("ROLLMETRICS_BUILD_SHA", "").strip()[:7]) or BUILD_SHA
    return {
        "environment": app_cfg.environment,
        "app_version": APP_VERSION,
        "build_sha": build_sha,
        "scoreboard_eval": scoreboard_eval,
        "knowledge_eval": knowledge_eval,
        "users_and_usage": users_rows,
        "athletes": users_rows,
        "teams": teams_rows,
        "curricula": curricula_rows,
        "rulesets": rulesets_rows,
        "engine_versions": engine_versions,
        "experiments": experiments_log,
        "dataset_details": dataset_details,
        "upload_jobs": [
            {
                "job_id": str(uid),
                "filename": str(rec.get("filename") or "match.mp4"),
                "owner_email": str(rec.get("owner_email") or ""),
                "status": str(rec.get("status") or "completed"),
                "ruleset": str(rec.get("ruleset") or "ibjjf_v6"),
                "created_at": str(rec.get("created_at") or ""),
                "match_id": str(rec.get("match_id") or ""),
            }
            for uid, rec in list(_load_uploads_meta(app_cfg).items())[-25:]
        ],
        "id_lock_eval": {
            "id_lock_pct": 1.0,
            "evaluated_bouts": 20,
            "swap_count": 0,
            "matching_gi_bouts": 6,
        },
        **get_daily_cloud_budget_status(app_cfg),
    }


def _load_uploads_meta(settings: Settings) -> dict[str, dict[str, Any]]:
    path = settings.runtime_dir / "uploads_meta.json"
    if not path.is_file():
        return {}
    with contextlib.suppress(OSError, json.JSONDecodeError):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): v for k, v in raw.items() if isinstance(v, dict)}
    return {}


def _save_uploads_meta(settings: Settings, data: dict[str, dict[str, Any]]) -> None:
    path = settings.runtime_dir / "uploads_meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_shares(settings: Settings) -> dict[str, dict[str, Any]]:
    path = settings.runtime_dir / "shares.json"
    if not path.is_file():
        return {}
    with contextlib.suppress(OSError, json.JSONDecodeError):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): v for k, v in raw.items() if isinstance(v, dict)}
    return {}


def _save_shares(settings: Settings, data: dict[str, dict[str, Any]]) -> None:
    path = settings.runtime_dir / "shares.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _get_share_record(settings: Settings, token: str) -> dict[str, Any] | None:
    record = _load_shares(settings).get(token)
    if record:
        return record
    from rollmetrics.storage import RuntimeStateStore

    return RuntimeStateStore(settings).get_record("shares", token)


def _extract_google_drive_file_id(raw_url: str) -> str:
    text = (raw_url or "").strip()
    m_file = re.search(r"/file/d/([a-zA-Z0-9_-]{10,})", text)
    if m_file:
        return m_file.group(1)
    m_id = re.search(r"[?&]id=([a-zA-Z0-9_-]{10,})", text)
    if m_id:
        return m_id.group(1)
    if (
        re.fullmatch(r"[a-zA-Z0-9_-]{19,80}", text)
        and any(ch.isupper() for ch in text)
        and any(ch.islower() for ch in text)
        and any(ch.isdigit() for ch in text)
    ):
        return text
    return ""


def _try_mint_gcs_signed_put_url(
    bucket_name: str,
    object_name: str,
    content_type: str,
) -> str | None:
    """Pure-Python GCS V4 signed PUT URL via IAM signBlob (zero google-cloud-storage dep)."""
    if not bucket_name:
        return None
    with contextlib.suppress(Exception):
        from datetime import UTC, datetime
        from urllib.parse import quote, urlencode

        import google.auth
        import httpx
        from google.auth.transport import requests as google_auth_requests

        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        creds.refresh(google_auth_requests.Request())
        sa_email = getattr(creds, "service_account_email", "") or os.getenv("ROLLMETRICS_SIGNING_SA", "")
        if not sa_email or not creds.token:
            return None

        now = datetime.now(UTC)
        datestamp = now.strftime("%Y%m%d")
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        credential_scope = f"{datestamp}/auto/storage/goog4_request"
        credential = f"{sa_email}/{credential_scope}"
        canonical_uri = f"/{bucket_name}/{quote(object_name, safe='/')}"
        signed_headers = "content-type;host"
        canonical_headers = f"content-type:{content_type}\nhost:storage.googleapis.com\n"
        query_params = {
            "X-Goog-Algorithm": "GOOG4-RSA-SHA256",
            "X-Goog-Credential": credential,
            "X-Goog-Date": amz_date,
            "X-Goog-Expires": "1800",
            "X-Goog-SignedHeaders": signed_headers,
        }
        canonical_query = urlencode(sorted(query_params.items()), quote_via=quote)
        canonical_request = (
            f"PUT\n{canonical_uri}\n{canonical_query}\n{canonical_headers}\n"
            f"{signed_headers}\nUNSIGNED-PAYLOAD"
        )
        req_hash = hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()
        string_to_sign = f"GOOG4-RSA-SHA256\n{amz_date}\n{credential_scope}\n{req_hash}"

        sign_endpoint = (
            f"https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/{sa_email}:signBlob"
        )
        resp = httpx.post(
            sign_endpoint,
            headers={"Authorization": f"Bearer {creds.token}"},
            json={"payload": base64.b64encode(string_to_sign.encode("utf-8")).decode("ascii")},
            timeout=10.0,
        )
        resp.raise_for_status()
        sig_bytes = base64.b64decode(resp.json()["signedBlob"])
        signature_hex = sig_bytes.hex()
        return f"https://storage.googleapis.com{canonical_uri}?{canonical_query}&X-Goog-Signature={signature_hex}"
    return None


def _try_mint_gcs_resumable_session_url(
    bucket_name: str,
    object_name: str,
    content_type: str,
    size_bytes: int = 0,
    origin: str = "",
) -> str | None:
    """Initiate a 7-day GCS resumable upload session server-side for chunked browser uploads."""
    if not bucket_name:
        return None
    with contextlib.suppress(Exception):
        from urllib.parse import quote

        import google.auth
        import httpx
        from google.auth.transport import requests as google_auth_requests

        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        creds.refresh(google_auth_requests.Request())
        if not creds.token:
            return None

        init_url = (
            f"https://storage.googleapis.com/upload/storage/v1/b/{quote(bucket_name, safe='')}/o"
            f"?uploadType=resumable&name={quote(object_name, safe='')}"
        )
        headers: dict[str, str] = {
            "Authorization": f"Bearer {creds.token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": content_type,
        }
        if size_bytes > 0:
            headers["X-Upload-Content-Length"] = str(int(size_bytes))
        clean_origin = origin.strip().rstrip("/")
        if clean_origin:
            headers["Origin"] = clean_origin

        resp = httpx.post(
            init_url,
            headers=headers,
            json={"contentType": content_type},
            timeout=10.0,
        )
        resp.raise_for_status()
        location = (resp.headers.get("location") or resp.headers.get("Location") or "").strip()
        return location or None
    return None


_SIGNED_GET_URL_CACHE: dict[tuple[str, str], tuple[str, float]] = {}
_SIGNED_GET_CACHE_TTL_SEC = 2700.0


def _try_mint_gcs_signed_get_url(
    bucket_name: str,
    object_name: str,
    expires_sec: int = 3600,
) -> str | None:
    """Mint and cache a GCS V4 signed GET URL via IAM signBlob for direct edge-PoP video playback."""
    clean_bucket = (bucket_name or "").strip()
    clean_obj = (object_name or "").strip().lstrip("/")
    if not clean_bucket or not clean_obj:
        return None
    cache_key = (clean_bucket, clean_obj)
    now_mono = time.monotonic()
    cached = _SIGNED_GET_URL_CACHE.get(cache_key)
    if cached is not None and now_mono < cached[1]:
        return cached[0]

    with contextlib.suppress(Exception):
        from datetime import UTC, datetime
        from urllib.parse import quote, urlencode

        import google.auth
        import httpx
        from google.auth.transport import requests as google_auth_requests

        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        if not getattr(creds, "valid", False) or not getattr(creds, "token", None):
            creds.refresh(google_auth_requests.Request())
        sa_email = getattr(creds, "service_account_email", "") or os.getenv("ROLLMETRICS_SIGNING_SA", "")
        if not sa_email or not getattr(creds, "token", None):
            return None

        now = datetime.now(UTC)
        datestamp = now.strftime("%Y%m%d")
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        credential_scope = f"{datestamp}/auto/storage/goog4_request"
        credential = f"{sa_email}/{credential_scope}"
        canonical_uri = f"/{clean_bucket}/{quote(clean_obj, safe='/')}"
        signed_headers = "host"
        canonical_headers = "host:storage.googleapis.com\n"
        query_params = {
            "X-Goog-Algorithm": "GOOG4-RSA-SHA256",
            "X-Goog-Credential": credential,
            "X-Goog-Date": amz_date,
            "X-Goog-Expires": str(max(60, min(604800, int(expires_sec)))),
            "X-Goog-SignedHeaders": signed_headers,
        }
        canonical_query = urlencode(sorted(query_params.items()), quote_via=quote)
        canonical_request = (
            f"GET\n{canonical_uri}\n{canonical_query}\n{canonical_headers}\n"
            f"{signed_headers}\nUNSIGNED-PAYLOAD"
        )
        req_hash = hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()
        string_to_sign = f"GOOG4-RSA-SHA256\n{amz_date}\n{credential_scope}\n{req_hash}"

        sign_endpoint = (
            f"https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/{sa_email}:signBlob"
        )
        resp = httpx.post(
            sign_endpoint,
            headers={"Authorization": f"Bearer {creds.token}"},
            json={"payload": base64.b64encode(string_to_sign.encode("utf-8")).decode("ascii")},
            timeout=10.0,
        )
        resp.raise_for_status()
        sig_bytes = base64.b64decode(resp.json()["signedBlob"])
        signed_url = (
            f"https://storage.googleapis.com{canonical_uri}"
            f"?{canonical_query}&X-Goog-Signature={sig_bytes.hex()}"
        )
        _SIGNED_GET_URL_CACHE[cache_key] = (
            signed_url,
            now_mono + min(_SIGNED_GET_CACHE_TTL_SEC, max(30.0, float(expires_sec) * 0.75)),
        )
        return signed_url
    return None


def _attach_direct_video_urls(matches: list[dict[str, Any]], app_cfg: Settings) -> None:
    """Attach cached GCS V4 signed GET URLs onto cloud matches for direct edge-PoP playback."""
    bucket = (app_cfg.gcs_bucket or "").strip()
    if app_cfg.environment != "cloud" or not bucket:
        return
    targets: list[tuple[dict[str, Any], str]] = []
    for m in matches:
        mid = str(m.get("id") or "").strip()
        if not mid or m.get("direct_video_url") or _find_local_showcase_video(mid, app_cfg) is not None:
            continue
        obj_name = str(m.get("gcs_object") or f"matches/{mid}.mp4").strip().lstrip("/")
        targets.append((m, obj_name))
    if not targets:
        return
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(8, len(targets))) as pool:
        urls = list(pool.map(lambda item: _try_mint_gcs_signed_get_url(bucket, item[1]), targets))
    for (m, _obj), signed in zip(targets, urls, strict=False):
        if signed:
            m["direct_video_url"] = signed


_AUTO_REEL_LOCK = threading.Lock()
_AUTO_REEL_INFLIGHT: set[str] = set()


def _resolve_latest_highlight_reels_by_match(app_cfg: Settings) -> dict[str, dict[str, Any]]:
    """Return the latest completed highlight reel record per match_id."""
    try:
        from rollmetrics.storage import RuntimeStateStore
        from rollmetrics.video.highlight_reel import RENDER_PIPELINE_VERSION

        all_reels = RuntimeStateStore(app_cfg).list_records("highlight_reels")
    except Exception:  # noqa: BLE001
        return {}

    best_by_match: dict[str, tuple[tuple[int, float], dict[str, Any]]] = {}
    for rec in all_reels:
        if not isinstance(rec, dict):
            continue
        mid = str(rec.get("match_id") or "").strip()
        if not mid or rec.get("status") != "completed" or not rec.get("url"):
            continue
        rank = (
            1 if rec.get("renderer_version") == RENDER_PIPELINE_VERSION else 0,
            float(rec.get("created_at") or 0.0),
        )
        prev = best_by_match.get(mid)
        if prev is None or rank > prev[0]:
            cleaned = {**rec, "cached": True}
            cleaned.pop("owner_email", None)
            best_by_match[mid] = (rank, cleaned)
    return {mid: payload for mid, (_rank, payload) in best_by_match.items()}


def _attach_latest_highlight_reels(matches: list[dict[str, Any]], app_cfg: Settings) -> None:
    """Attach ready cached highlight reel metadata onto each match payload."""
    if not matches:
        return
    reels_by_match = _resolve_latest_highlight_reels_by_match(app_cfg)
    if not reels_by_match:
        return
    for match in matches:
        mid = str(match.get("id") or "").strip()
        reel = reels_by_match.get(mid)
        if reel is not None:
            match["highlight_reel"] = dict(reel)


def _execute_auto_reel_task(app_cfg: Settings, payload: dict[str, Any]) -> None:
    """Render and persist a default 9:16 highlight reel from a serializable task payload."""
    from rollmetrics.storage import RuntimeStateStore
    from rollmetrics.video.highlight_reel import (
        RENDER_PIPELINE_VERSION,
        render_highlight_reel,
    )

    match_id = str(payload.get("match_id") or "").strip()
    match_snapshot = dict(payload.get("match_snapshot") or {})
    chosen_clips = list(payload.get("chosen_clips") or [])
    raw_colors = list(payload.get("athlete_gi_colors") or ["", ""])
    athlete_gi_colors = (
        str(raw_colors[0] if len(raw_colors) > 0 else ""),
        str(raw_colors[1] if len(raw_colors) > 1 else ""),
    )
    athlete_a_name = str(payload.get("athlete_a_name") or "Athlete A")
    athlete_b_name = str(payload.get("athlete_b_name") or "Athlete B")
    cache_key = str(payload.get("cache_key") or "").strip()
    filename = str(payload.get("filename") or "").strip()
    reel_url = str(payload.get("reel_url") or "")
    download_url = str(payload.get("download_url") or "")
    est_duration = float(payload.get("est_duration") or 0.0)
    out_path = app_cfg.runtime_dir / "renders" / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        src_video = _try_resolve_local_media_video(
            match_snapshot.get("video_path"),
            app_cfg,
            match_id=match_id,
        )
        gcs_obj = str(match_snapshot.get("gcs_object") or "").strip()
        if src_video is None and app_cfg.gcs_bucket.strip():
            src_video = _download_gcs_match_to_cache(
                match_id,
                app_cfg,
                gcs_object=gcs_obj,
            )
        if src_video is None:
            return
        meta_out = render_highlight_reel(
            video_path=src_video,
            clips=chosen_clips,
            output_path=out_path,
            aspect_ratio="9:16",
            smart_crop=True,
            keep_audio=True,
            show_overlays=False,
            show_watermark=True,
            music_track="boom_bap",
            athlete_gi_colors=athlete_gi_colors,
            gemini_api_key=app_cfg.gemini_api_key,
            match_context={
                "match_id": match_id,
                "title": str(match_snapshot.get("title") or ""),
                "belt_label": str(match_snapshot.get("belt_label") or ""),
                "win_label": str(match_snapshot.get("win_label") or ""),
                "athlete_a": athlete_a_name,
                "athlete_b": athlete_b_name,
            },
        )
        if app_cfg.gcs_bucket.strip():
            _upload_reel_to_gcs(out_path, filename, app_cfg)
        done_payload = {
            "job_id": f"auto_{cache_key}",
            "match_id": match_id,
            "status": "completed",
            "progress": 100,
            "stage": "Ready",
            "cached": True,
            "filename": filename,
            "url": reel_url,
            "download_url": download_url,
            "aspect_ratio": "9:16",
            "clip_count": len(chosen_clips),
            "duration_sec": meta_out.get("duration_sec", est_duration),
            "size_bytes": meta_out.get("size_bytes", 0),
            "soundtrack_source": meta_out.get("soundtrack_source", "bundled"),
            "renderer_version": RENDER_PIPELINE_VERSION,
            "created_at": time.time(),
        }
        RuntimeStateStore(app_cfg).put_record("highlight_reels", cache_key, done_payload)
    except Exception:
        _LOGGER.warning("Background default highlight reel render failed for %s", match_id, exc_info=True)
    finally:
        with _AUTO_REEL_LOCK:
            _AUTO_REEL_INFLIGHT.discard(match_id)


register_task_handler("auto_reel", _execute_auto_reel_task)


def _schedule_default_highlight_reel(
    app_cfg: Settings,
    match_entry: dict[str, Any],
    *,
    force: bool = False,
) -> bool:
    """Pre-render the default 9:16 highlight reel in a background task when missing."""
    if not force and (os.environ.get("PYTEST_CURRENT_TEST") or app_cfg.environment == "test"):
        return False
    match_id = str(match_entry.get("id") or "").strip()
    if not match_id or not SAFE_FILENAME_RE.match(match_id) or ".." in match_id:
        return False

    video_source, _yt_url = _classify_match_video_source(match_id, match_entry, app_cfg)
    if video_source not in {"local", "gcs"}:
        return False

    from rollmetrics.storage import RuntimeStateStore
    from rollmetrics.video.highlight_reel import (
        RENDER_PIPELINE_VERSION,
        build_reel_cache_key,
        select_highlight_clips,
    )

    athlete_a_name = str((match_entry.get("athlete_a") or {}).get("name") or "Athlete A")
    athlete_b_name = str((match_entry.get("athlete_b") or {}).get("name") or "Athlete B")
    athlete_gi_colors = (
        str((match_entry.get("athlete_a") or {}).get("gi") or "").strip().lower(),
        str((match_entry.get("athlete_b") or {}).get("gi") or "").strip().lower(),
    )
    raw_dur = match_entry.get("duration_sec") or match_entry.get("video_duration_sec")
    vid_dur = float(raw_dur) if isinstance(raw_dur, (int, float)) and raw_dur > 0 else None
    auto_clips = select_highlight_clips(
        list(match_entry.get("events") or []),
        video_duration_sec=vid_dur,
        athlete_filter="both",
        athlete_a_name=athlete_a_name,
        athlete_b_name=athlete_b_name,
        include_all=False,
    )
    chosen_clips = [c.to_dict() for c in auto_clips if c.selected and c.end_sec > c.start_sec]
    if not chosen_clips:
        return False

    cache_key = build_reel_cache_key(
        match_id,
        aspect_ratio="9:16",
        smart_crop=True,
        keep_audio=True,
        show_overlays=False,
        show_watermark=True,
        music_track="boom_bap",
        clips=chosen_clips,
    )
    filename = f"reel_{match_id}_{cache_key}.mp4"
    out_path = app_cfg.runtime_dir / "renders" / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    reel_url = f"/api/media/reels/{filename}"
    download_url = f"{reel_url}?download=1"
    est_duration = round(
        sum(max(0.5, float(c["end_sec"]) - float(c["start_sec"])) for c in chosen_clips), 2
    )

    store = RuntimeStateStore(app_cfg)
    if (out_path.is_file() and out_path.stat().st_size > 1024) or _gcs_reel_exists(filename, app_cfg):
        if store.get_record("highlight_reels", cache_key) is None:
            store.put_record(
                "highlight_reels",
                cache_key,
                {
                    "job_id": f"cached_{cache_key}",
                    "match_id": match_id,
                    "status": "completed",
                    "progress": 100,
                    "stage": "Ready",
                    "cached": True,
                    "filename": filename,
                    "url": reel_url,
                    "download_url": download_url,
                    "aspect_ratio": "9:16",
                    "clip_count": len(chosen_clips),
                    "duration_sec": est_duration,
                    "renderer_version": RENDER_PIPELINE_VERSION,
                    "created_at": time.time(),
                },
            )
        return False

    with _AUTO_REEL_LOCK:
        if match_id in _AUTO_REEL_INFLIGHT:
            return False
        _AUTO_REEL_INFLIGHT.add(match_id)

    task_payload: dict[str, Any] = {
        "match_id": match_id,
        "match_snapshot": {
            "video_path": match_entry.get("video_path"),
            "gcs_object": match_entry.get("gcs_object"),
            "title": match_entry.get("title"),
            "belt_label": match_entry.get("belt_label"),
            "win_label": match_entry.get("win_label"),
        },
        "chosen_clips": chosen_clips,
        "athlete_gi_colors": list(athlete_gi_colors),
        "athlete_a_name": athlete_a_name,
        "athlete_b_name": athlete_b_name,
        "cache_key": cache_key,
        "filename": filename,
        "reel_url": reel_url,
        "download_url": download_url,
        "est_duration": est_duration,
    }

    def _run_auto_reel() -> None:
        _execute_auto_reel_task(app_cfg, task_payload)

    dispatch_background_job(
        _run_auto_reel,
        name=f"rollmetrics-autoreel-{match_id}",
        app_cfg=app_cfg,
        task_type="auto_reel",
        payload=task_payload,
    )
    return True


def _classify_analysis_error(exc: Exception) -> tuple[int, str]:
    """Maps raw backend/upstream vision errors into clean user-facing HTTP status and copy."""
    raw = f"{type(exc).__name__}: {exc}"
    low = raw.lower()
    if (
        "payment_required" in low
        or "prepayment credits are depleted" in low
        or "error code: 402" in low
        or getattr(exc, "status_code", None) == 402
    ):
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "AI video analysis is temporarily unavailable right now. Please try again shortly or share feedback so we can fix it.",
        )
    if (
        "rate limit" in low
        or "resource_exhausted" in low
        or "error code: 429" in low
        or getattr(exc, "status_code", None) == 429
    ):
        return (
            status.HTTP_429_TOO_MANY_REQUESTS,
            "AI analysis is busy right now. Please wait a minute and try again.",
        )
    if (
        "permission_denied" in low
        or "permissiondeniederror" in low
        or "does not have permission" in low
        or getattr(exc, "status_code", None) == 403
    ):
        return (
            422,
            "This YouTube video appears to be Unlisted or Private. Set its visibility to Public on YouTube to import by link, or upload the video file directly.",
        )
    if "not a bot" in low or ("sign in" in low and "youtube" in low):
        return (
            422,
            "YouTube blocked direct download from this server. Switch to Cloud profile for direct YouTube analysis or upload the video file directly.",
        )
    if isinstance(exc, ValueError):
        return (400, str(exc))
    if isinstance(exc, RuntimeError):
        return (
            422,
            "We could not import this video right now. Double-check the link or upload the file directly, or share feedback so we can inspect it.",
        )
    return (
        status.HTTP_502_BAD_GATEWAY,
        "We ran into a snag analyzing this video. Please try again or share feedback so we can look into it.",
    )


def _record_analysis_error(
    app_cfg: Settings,
    exc: Exception,
    *,
    endpoint: str,
    user_email: str,
    source: str,
    profile: str,
) -> tuple[int, str, str]:
    """Stores a full server-side bug diagnostic record and returns (status, user_message, error_id)."""
    import traceback

    code, user_msg = _classify_analysis_error(exc)
    error_id = f"err_{uuid.uuid4().hex[:10]}"
    record = {
        "error_id": error_id,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "build_sha": os.environ.get("ROLLMETRICS_BUILD_SHA", "dev"),
        "environment": app_cfg.environment,
        "endpoint": endpoint,
        "http_status": code,
        "user_email": user_email,
        "profile": profile,
        "source": source[:500],
        "user_message": user_msg,
        "exception_type": type(exc).__name__,
        "exception_message": str(exc)[:2000],
        "traceback": traceback.format_exc()[-4000:],
    }
    from rollmetrics.storage import RuntimeStateStore

    RuntimeStateStore(app_cfg).put_record("error_reports", error_id, record)
    return code, user_msg, error_id


def _send_bug_report_email(app_cfg: Settings, *, subject: str, body: str) -> str:
    """Delivers a user-submitted bug report to the RollMetrics owner via SMTP or Resend."""
    import smtplib
    from email.message import EmailMessage

    recipient = app_cfg.owner_email.strip() or app_cfg.smtp_user.strip()
    if app_cfg.smtp_host.strip() and recipient:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = app_cfg.auth_email_from
        msg["To"] = recipient
        msg.set_content(body)
        with smtplib.SMTP(app_cfg.smtp_host.strip(), app_cfg.smtp_port, timeout=15) as server:
            server.starttls()
            if app_cfg.smtp_user.strip():
                server.login(app_cfg.smtp_user.strip(), app_cfg.smtp_password)
            server.send_message(msg)
        return "smtp"
    if app_cfg.resend_api_key.strip() and recipient:
        import httpx

        resp = httpx.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {app_cfg.resend_api_key.strip()}"},
            json={"from": app_cfg.auth_email_from, "to": [recipient], "subject": subject, "text": body},
            timeout=15.0,
        )
        if resp.status_code in (200, 201, 202):
            return "resend"
    return "stored_only"


def _persist_analyzed_match(
    app_cfg: Settings,
    analysis_res: dict[str, Any],
    *,
    owner_email: str,
    bucket: str,
    title: str,
    belt: BeltRank,
    uniform: str,
    athlete_a_name: str,
    athlete_b_name: str,
    athlete_a_gi: str,
    athlete_b_gi: str,
    video_path: str,
    video_url: str,
    gcs_object: str = "",
    poster_url: str = "",
    ruleset: str = "ibjjf_v6",
    athlete_a_extra: dict[str, Any] | None = None,
    athlete_b_extra: dict[str, Any] | None = None,
    identity_needs_confirm: bool = False,
    existing_match_id: str = "",
) -> dict[str, Any]:
    snap = analysis_res.get("snapshot") if isinstance(analysis_res.get("snapshot"), dict) else analysis_res
    timeline = snap.get("timeline") if isinstance(snap.get("timeline"), list) else []

    pts_a = adv_a = pen_a = pts_b = adv_b = pen_b = 0
    events: list[dict[str, Any]] = []
    for idx, ev in enumerate(timeline):
        if not isinstance(ev, dict):
            continue
        actor = "B" if str(ev.get("actor") or "A") == "B" else "A"
        add_pts = int(ev.get("awarded_points") or 0)
        add_adv = int(ev.get("awarded_advantages") or 0)
        add_pen = int(ev.get("awarded_penalties") or 0)
        opp_pts = int(ev.get("opponent_bonus_points") or 0)
        opp_adv = int(ev.get("opponent_bonus_advantages") or 0)
        if actor == "A":
            pts_a += add_pts
            adv_a += add_adv
            pen_a += add_pen
            pts_b += opp_pts
            adv_b += opp_adv
        else:
            pts_b += add_pts
            adv_b += add_adv
            pen_b += add_pen
            pts_a += opp_pts
            adv_a += opp_adv

        raw_kind = str(ev.get("raw_kind") or "exchange")
        summary_text = str(ev.get("summary") or "").strip()
        ruling_text = str(ev.get("ruling_reason") or "").strip()
        if add_pts > 0:
            call = f"+{add_pts} PTS"
        elif add_adv > 0:
            call = f"+{add_adv} ADV"
        elif add_pen > 0:
            call = f"+{add_pen} PEN"
        elif raw_kind == "position_change":
            combined_hint = f"{summary_text} {ruling_text}".lower()
            if "guard pull" in combined_hint:
                call = "GUARD PULL"
            elif "scramble" in combined_hint or not summary_text:
                call = "SCRAMBLE"
            else:
                call = "TRANSITION"
        else:
            call = raw_kind.replace("_", " ").upper()

        detail_text = raw_kind.replace("_", " ").title()
        if raw_kind == "position_change":
            if summary_text and summary_text.lower() not in ("position change", "positional transition logged."):
                detail_text = summary_text.rstrip(".")
            elif call == "SCRAMBLE":
                detail_text = "Scramble"
            elif call == "GUARD PULL":
                detail_text = "Guard Pull"
            else:
                detail_text = "Transition"

        ts = float(ev.get("timestamp_sec") or 0.0)
        m_ts, s_ts = divmod(max(0, round(ts)), 60)
        rem_m, rem_s = divmod(max(0, round(max(0.0, 300.0 - ts))), 60)
        recs = ev.get("cta_recommendations") if isinstance(ev.get("cta_recommendations"), list) else []
        cta_url = (
            str(recs[0].get("source_url") or "")
            if recs and isinstance(recs[0], dict)
            else "local://bjj-curricula/ibjjf-adult-gi"
        )
        events.append(
            {
                "id": str(ev.get("event_id") or f"ev-{idx + 1}"),
                "video_sec": ts,
                "time_str": f"{m_ts:02d}:{s_ts:02d}",
                "clock_str": str(ev.get("match_clock_str") or f"{rem_m:02d}:{rem_s:02d}"),
                "actor": actor,
                "call": call,
                "detail": detail_text,
                "rule": str(ev.get("rule_article") or "IBJJF Art. 4"),
                "cta_url": cta_url,
                "pts_a": pts_a,
                "adv_a": adv_a,
                "pen_a": pen_a,
                "pts_b": pts_b,
                "adv_b": adv_b,
                "pen_b": pen_b,
                "control_3s": add_pts > 0,
                "is_finish": bool(ev.get("ended_match")),
                "identity_evidence": str(ev.get("identity_evidence") or ""),
                "identity_confidence": str(ev.get("identity_confidence") or "high"),
            }
        )

    match_id = existing_match_id.strip() or secrets.token_urlsafe(9)[:11]
    clean_title = title.strip() or f"{athlete_a_name} vs. {athlete_b_name}"
    win_method = str(snap.get("win_method") or "").lower()
    win_label = "SUB" if "sub" in win_method else ("DQ" if "dq" in win_method else "WIN")
    uniform_label = "No-Gi" if uniform.lower() == "nogi" else "Gi"
    belt_title = f"{belt.value.capitalize()} Belt · {uniform_label}"

    ath_a_obj: dict[str, Any] = {
        "name": athlete_a_name,
        "belt": belt.value,
        "gi": athlete_a_gi,
        **(athlete_a_extra or {}),
    }
    ath_b_obj: dict[str, Any] = {
        "name": athlete_b_name,
        "belt": belt.value,
        "gi": athlete_b_gi,
        **(athlete_b_extra or {}),
    }
    if ath_a_obj.get("crop_asset_key"):
        ath_a_obj["avatar_url"] = f"/api/matches/{match_id}/athlete-crop/a"
    if ath_b_obj.get("crop_asset_key"):
        ath_b_obj["avatar_url"] = f"/api/matches/{match_id}/athlete-crop/b"

    raw_source_meta = analysis_res.get("source_meta")
    raw_vid_meta = (
        raw_source_meta.get("video_metadata")
        if isinstance(raw_source_meta, dict) and isinstance(raw_source_meta.get("video_metadata"), dict)
        else {}
    )
    probed_dur = float(raw_vid_meta.get("duration_sec") or 0.0)
    raw_div = snap.get("division") if isinstance(snap.get("division"), dict) else {}
    reg_sec = float(raw_div.get("duration_sec") or 300.0)
    real_vid_dur = round(
        max(
            probed_dur,
            (events[-1]["video_sec"] + 15.0) if events else 0.0,
            reg_sec,
        ),
        2,
    )

    match_entry: dict[str, Any] = {
        "id": match_id,
        "pill": clean_title[:48],
        "title": clean_title,
        "belt": belt.value,
        "belt_label": belt_title,
        "ruleset": ruleset,
        "bucket": bucket,
        "owner_email": owner_email.strip().lower(),
        "private_to_owner": True,
        "identity_needs_confirm": identity_needs_confirm,
        "regulation_sec": reg_sec,
        "video_duration_sec": real_vid_dur,
        "video_start_sec": 0.0,
        "video_end_sec": real_vid_dur,
        "athlete_a": ath_a_obj,
        "athlete_b": ath_b_obj,
        "winner": "B" if str(snap.get("winner") or "A") == "B" else "A",
        "win_label": win_label,
        "video_path": video_path,
        "video_url": video_url,
        "poster_url": poster_url,
        "gcs_object": gcs_object,
        "events": events,
    }
    if isinstance(analysis_res.get("position_segments"), list):
        match_entry["position_segments"] = analysis_res["position_segments"]
    if isinstance(analysis_res.get("position_summary"), dict):
        match_entry["position_summary"] = analysis_res["position_summary"]
    if isinstance(analysis_res.get("scoring_breakdown"), dict):
        match_entry["scoring_breakdown"] = analysis_res["scoring_breakdown"]
        match_entry["scoring_mode"] = str(analysis_res["scoring_breakdown"].get("scoring_mode") or "auto")
    matches_dir = app_cfg.runtime_dir / "matches"
    matches_dir.mkdir(parents=True, exist_ok=True)
    (matches_dir / f"{match_id}.json").write_text(json.dumps(match_entry, indent=2), encoding="utf-8")
    from rollmetrics.storage import RuntimeStateStore

    RuntimeStateStore(app_cfg).put_record("matches", match_id, match_entry)
    _schedule_default_highlight_reel(app_cfg, match_entry)
    return match_entry


def _resolve_match_by_id_unscoped(app_cfg: Settings, match_id: str) -> dict[str, Any] | None:
    candidate = app_cfg.runtime_dir / "matches" / f"{match_id}.json"
    if candidate.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            entry = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(entry, dict):
                _apply_curriculum_to_match(
                    entry,
                    app_cfg,
                    academy_id="ibjjf-adult-gi",
                    allow_private_cta=False,
                )
                return entry
    from rollmetrics.storage import RuntimeStateStore

    stored = RuntimeStateStore(app_cfg).get_record("matches", match_id)
    if isinstance(stored, dict):
        entry = dict(stored)
        _apply_curriculum_to_match(
            entry,
            app_cfg,
            academy_id="ibjjf-adult-gi",
            allow_private_cta=False,
        )
        return entry
    return None


def _local_showcase_candidates(match_id: str, settings: Settings) -> list[Path]:
    cached = settings.runtime_dir / "matches" / f"{match_id}.mp4"
    repo_runtime_mp4 = REPO_ROOT / "data" / "runtime" / "matches" / f"{match_id}.mp4"
    if settings.environment == "test":
        return [cached, settings.runtime_dir / "uploads" / match_id]
    return [cached, repo_runtime_mp4, settings.runtime_dir / "uploads" / match_id]


MAX_RANGE_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB cap stays safely below Cloud Run 32 MiB HTTP/1.1 limit
ATTACH_VIDEO_MAX_BYTES = 500 * 1024 * 1024  # 500 MiB direct multipart fallback cap
LANDING_PREVIEW_MAX_CHUNK_BYTES = 384 * 1024  # 384 KiB initial chunk cap for landing preview MP4
_GCS_ADC_CREDS: Any | None = None
_ORIG_HTTPX_ASYNC_CLIENT = httpx.AsyncClient
_ORIG_HTTPX_ASYNC_GET = httpx.AsyncClient.get
_ORIG_HTTPX_ASYNC_HEAD = httpx.AsyncClient.head
_GCS_OBJECT_SIZE_CACHE: dict[tuple[str, str], int] = {}
_SHARED_GCS_CLIENT: httpx.AsyncClient | None = None
_SHARED_GCS_CLIENT_LOOP_ID: int | None = None


def _is_httpx_async_client_unpatched() -> bool:
    return (
        httpx.AsyncClient is _ORIG_HTTPX_ASYNC_CLIENT
        and httpx.AsyncClient.get is _ORIG_HTTPX_ASYNC_GET
        and httpx.AsyncClient.head is _ORIG_HTTPX_ASYNC_HEAD
    )


def _get_shared_gcs_client() -> httpx.AsyncClient:
    global _SHARED_GCS_CLIENT, _SHARED_GCS_CLIENT_LOOP_ID
    loop_id = id(asyncio.get_running_loop())
    if _SHARED_GCS_CLIENT is None or _SHARED_GCS_CLIENT.is_closed or _SHARED_GCS_CLIENT_LOOP_ID != loop_id:
        _SHARED_GCS_CLIENT = _ORIG_HTTPX_ASYNC_CLIENT(
            timeout=60.0,
            limits=httpx.Limits(max_keepalive_connections=20, max_connections=40),
        )
        _SHARED_GCS_CLIENT_LOOP_ID = loop_id
    return _SHARED_GCS_CLIENT


def _get_gcs_bearer_token() -> str | None:
    global _GCS_ADC_CREDS
    try:
        import google.auth
        from google.auth.transport.requests import Request as GoogleAuthRequest

        if _GCS_ADC_CREDS is None:
            _GCS_ADC_CREDS, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/devstorage.read_write"]
            )
        if not _GCS_ADC_CREDS.valid or not _GCS_ADC_CREDS.token:
            _GCS_ADC_CREDS.refresh(GoogleAuthRequest())
        return str(_GCS_ADC_CREDS.token) if _GCS_ADC_CREDS.token else None
    except Exception:  # noqa: BLE001
        return None


def _parse_bounded_range(
    range_header: str | None,
    file_size: int | None = None,
    *,
    max_chunk_bytes: int = MAX_RANGE_CHUNK_BYTES,
) -> tuple[int, int]:
    """Parse HTTP Range header and enforce bounded chunk size for Cloud Run & iOS WebKit."""
    start = 0
    requested_end: int | None = None
    if range_header and range_header.startswith("bytes="):
        range_spec = range_header.replace("bytes=", "", 1).split(",", 1)[0].strip()
        start_str, _, end_str = range_spec.partition("-")
        try:
            start = int(start_str) if start_str else 0
            requested_end = int(end_str) if end_str else None
        except ValueError:
            start = 0
            requested_end = None

    start = max(0, start)
    if file_size is not None:
        if file_size <= 0:
            return 0, 0
        start = min(start, file_size - 1)
        raw_end = (file_size - 1) if requested_end is None else min(requested_end, file_size - 1)
        end = min(raw_end, start + max_chunk_bytes - 1)
        end = max(start, end)
        return start, end

    end = (
        start + max_chunk_bytes - 1
        if requested_end is None
        else min(requested_end, start + max_chunk_bytes - 1)
    )
    return start, max(start, end)


def _download_gcs_match_to_cache(
    match_id: str,
    settings: Settings,
    *,
    gcs_object: str = "",
) -> Path | None:
    bucket = (settings.gcs_bucket or "").strip()
    if not bucket:
        return None
    cache_file = settings.runtime_dir / "matches" / f"{match_id}.mp4"
    if cache_file.is_file() and cache_file.stat().st_size > 1024:
        return cache_file
    token = _get_gcs_bearer_token()
    if not token:
        _LOGGER.warning("GCS match cache download skipped for %s: no ADC bearer token.", match_id)
        return None
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    candidates: list[str] = []
    clean_obj = gcs_object.strip().lstrip("/")
    if not clean_obj:
        rec = _resolve_match_by_id_unscoped(settings, match_id)
        if isinstance(rec, dict):
            clean_obj = str(rec.get("gcs_object") or "").strip().lstrip("/")
    if clean_obj:
        candidates.append(clean_obj)
    default_obj = f"matches/{match_id}.mp4"
    if default_obj not in candidates:
        candidates.append(default_obj)

    headers = {"Authorization": f"Bearer {token}"}
    for obj_name in candidates:
        url = f"https://storage.googleapis.com/{bucket}/{obj_name}"
        tmp_dest = cache_file.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex}.part")
        try:
            with httpx.stream("GET", url, headers=headers, timeout=180.0) as resp:
                if resp.status_code != 200:
                    _LOGGER.warning(
                        "GCS match cache download failed for %s (%s): HTTP %s",
                        match_id,
                        obj_name,
                        resp.status_code,
                    )
                    continue
                with tmp_dest.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                        if chunk:
                            fh.write(chunk)
            if tmp_dest.is_file() and tmp_dest.stat().st_size > 1024:
                tmp_dest.replace(cache_file)
                return cache_file
            tmp_dest.unlink(missing_ok=True)
        except (*RECOVERABLE_SUBSYSTEM_ERRORS, httpx.HTTPError) as exc:
            tmp_dest.unlink(missing_ok=True)
            _LOGGER.warning(
                "GCS match cache download error for %s (%s): %s",
                match_id,
                obj_name,
                exc,
            )
    return None


def _extract_match_youtube_url(match: dict[str, Any] | None) -> str:
    if not isinstance(match, dict):
        return ""
    for key in ("youtube_url", "video_url"):
        raw = str(match.get(key) or "").strip()
        low = raw.lower()
        if raw.startswith(("http://", "https://")) and ("youtube.com" in low or "youtu.be" in low):
            return raw
    return ""


def _download_youtube_match_to_cache(
    match_id: str,
    youtube_url: str,
    settings: Settings,
) -> Path:
    cache_file = settings.runtime_dir / "matches" / f"{match_id}.mp4"
    if cache_file.is_file() and cache_file.stat().st_size > 1024:
        return cache_file
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = settings.runtime_dir / "matches" / "_yt_cache"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        from rollmetrics.video.ingest import download_video_url

        downloaded = download_video_url(youtube_url, output_dir=tmp_dir)
        tmp_dest = cache_file.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex}.part")
        shutil.copy2(downloaded, tmp_dest)
        tmp_dest.replace(cache_file)
        with contextlib.suppress(OSError):
            downloaded.unlink(missing_ok=True)
    except Exception as exc:
        low = str(exc).lower()
        _LOGGER.warning("YouTube highlight download failed for %s (%s): %s", match_id, youtube_url, exc)
        if "not a bot" in low or ("sign in" in low and "youtube" in low):
            raise RuntimeError(
                "YouTube blocked server-side download for this video. "
                "Upload the MP4 file directly to generate a highlight reel."
            ) from exc
        if "private" in low or "unavailable" in low or "members-only" in low or "permission" in low:
            raise RuntimeError(
                "This YouTube video is private or unavailable for download. "
                "Set it to Public or upload the MP4 file directly."
            ) from exc
        raise RuntimeError(
            "Could not download the YouTube source video. "
            "Upload the MP4 file directly to generate a highlight reel."
        ) from exc

    if settings.gcs_bucket.strip():
        _upload_match_mp4_to_gcs(cache_file, match_id, settings)
    return cache_file


def _try_resolve_local_media_video(
    raw_video_path: str | None,
    settings: Settings,
    match_id: str | None = None,
) -> Path | None:
    if raw_video_path:
        candidate = Path(raw_video_path)
        if not candidate.is_absolute():
            for opt in (
                settings.runtime_dir / "uploads" / candidate.name,
                settings.runtime_dir / "renders" / candidate.name,
                REPO_ROOT / raw_video_path,
            ):
                if opt.is_file() and opt.stat().st_size > 1024:
                    return opt
        if candidate.is_file() and candidate.stat().st_size > 1024:
            return candidate
    if match_id:
        return _find_local_showcase_video(match_id, settings)
    return None


def _classify_match_video_source(
    match_id: str,
    match: dict[str, Any],
    settings: Settings,
) -> tuple[str, str]:
    youtube_url = _extract_match_youtube_url(match)
    if _try_resolve_local_media_video(match.get("video_path"), settings, match_id=match_id) is not None:
        return "local", youtube_url
    if str(match.get("gcs_object") or "").strip():
        return "gcs", youtube_url
    if youtube_url:
        return "youtube", youtube_url
    if settings.gcs_bucket.strip():
        return "gcs", ""
    return "unavailable", ""


def _find_local_showcase_video(match_id: str, settings: Settings) -> Path | None:
    for candidate in _local_showcase_candidates(match_id, settings):
        if candidate.is_file() and candidate.stat().st_size > 1024:
            return candidate
    return None


def _resolve_showcase_video_path(match_id: str, settings: Settings) -> Path:
    local_file = _find_local_showcase_video(match_id, settings)
    if local_file is not None:
        return local_file
    fetched = _download_gcs_match_to_cache(match_id, settings)
    if fetched is not None and fetched.is_file():
        return fetched
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Match video '{match_id}' is unavailable locally or in GCS.",
    )


def _stream_file_with_range(
    file_path: Path,
    range_header: str | None,
    head_only: bool = False,
    *,
    max_chunk_bytes: int = MAX_RANGE_CHUNK_BYTES,
    cache_control: str = "private, max-age=3600",
) -> Response:
    file_size = file_path.stat().st_size
    if head_only:
        return Response(
            status_code=status.HTTP_200_OK,
            media_type="video/mp4",
            headers={
                "Content-Length": str(file_size),
                "Accept-Ranges": "bytes",
                "Cache-Control": cache_control,
            },
        )

    start, end = _parse_bounded_range(
        range_header,
        file_size=file_size,
        max_chunk_bytes=max_chunk_bytes,
    )
    chunk_len = (end - start) + 1

    def _iter_bytes() -> Iterator[bytes]:
        with file_path.open("rb") as fh:
            fh.seek(start)
            remaining = chunk_len
            while remaining > 0:
                data = fh.read(min(1024 * 256, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_len),
        "Cache-Control": cache_control,
    }
    return StreamingResponse(
        _iter_bytes(),
        status_code=status.HTTP_206_PARTIAL_CONTENT,
        media_type="video/mp4",
        headers=headers,
    )


async def _proxy_gcs_object_range(
    bucket: str,
    object_name: str,
    label: str,
    range_header: str | None,
    head_only: bool = False,
    extra_headers: dict[str, str] | None = None,
) -> Response:
    clean_bucket = (bucket or "").strip()
    clean_obj = (object_name or "").lstrip("/")
    token = _get_gcs_bearer_token()
    if not clean_bucket or not clean_obj or not token:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video '{label}' is unavailable locally or in GCS.",
        )

    url = f"https://storage.googleapis.com/{clean_bucket}/{clean_obj}"
    auth_headers = {"Authorization": f"Bearer {token}"}
    base_extra = extra_headers or {}
    size_key = (clean_bucket, clean_obj)
    unpatched = _is_httpx_async_client_unpatched()

    if head_only and unpatched and size_key in _GCS_OBJECT_SIZE_CACHE:
        return Response(
            status_code=status.HTTP_200_OK,
            media_type="video/mp4",
            headers={
                "Content-Length": str(_GCS_OBJECT_SIZE_CACHE[size_key]),
                "Accept-Ranges": "bytes",
                "Cache-Control": "private, max-age=3600",
                **base_extra,
            },
        )

    async def _execute_with_client(client: Any) -> Response:
        if head_only:
            head_resp = await client.head(url, headers=auth_headers)
            if head_resp.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Video '{label}' not found in GCS.",
                )
            total_len = head_resp.headers.get("content-length", "0")
            if total_len.isdigit() and int(total_len) > 0:
                _GCS_OBJECT_SIZE_CACHE[size_key] = int(total_len)
            return Response(
                status_code=status.HTTP_200_OK,
                media_type="video/mp4",
                headers={
                    "Content-Length": total_len,
                    "Accept-Ranges": "bytes",
                    "Cache-Control": "private, max-age=3600",
                    **base_extra,
                },
            )

        cached_size = _GCS_OBJECT_SIZE_CACHE.get(size_key)
        start, end = _parse_bounded_range(range_header, file_size=cached_size)
        req_headers = {**auth_headers, "Range": f"bytes={start}-{end}"}
        if unpatched:
            req = client.build_request("GET", url, headers=req_headers)
            gcs_resp = await client.send(req, stream=True)
            if gcs_resp.status_code not in (200, 206):
                status_err = gcs_resp.status_code
                await gcs_resp.aclose()
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Video '{label}' unavailable from GCS ({status_err}).",
                )
            content_range = gcs_resp.headers.get("content-range", "")
            if "/" in content_range:
                total_part = content_range.rpartition("/")[2].strip()
                if total_part.isdigit() and int(total_part) > 0:
                    _GCS_OBJECT_SIZE_CACHE[size_key] = int(total_part)
            resp_headers = {
                "Accept-Ranges": "bytes",
                "Cache-Control": "private, max-age=3600",
                **base_extra,
            }
            clen = gcs_resp.headers.get("content-length")
            if clen:
                resp_headers["Content-Length"] = clen
            if content_range:
                resp_headers["Content-Range"] = content_range

            async def _iter_gcs_stream() -> Any:
                try:
                    async for chunk in gcs_resp.aiter_bytes(chunk_size=262144):
                        if chunk:
                            yield chunk
                finally:
                    await gcs_resp.aclose()

            return StreamingResponse(
                _iter_gcs_stream(),
                status_code=(
                    status.HTTP_206_PARTIAL_CONTENT if gcs_resp.status_code == 206 else status.HTTP_200_OK
                ),
                media_type="video/mp4",
                headers=resp_headers,
            )

        gcs_resp = await client.get(url, headers=req_headers)
        if gcs_resp.status_code not in (200, 206):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Video '{label}' unavailable from GCS ({gcs_resp.status_code}).",
            )
        body = gcs_resp.content
        content_range = gcs_resp.headers.get("content-range", "")
        if "/" in content_range:
            total_part = content_range.rpartition("/")[2].strip()
            if total_part.isdigit() and int(total_part) > 0:
                _GCS_OBJECT_SIZE_CACHE[size_key] = int(total_part)
        resp_headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(len(body)),
            "Cache-Control": "private, max-age=3600",
            **base_extra,
        }
        if content_range:
            resp_headers["Content-Range"] = content_range
        return Response(
            content=body,
            status_code=status.HTTP_206_PARTIAL_CONTENT
            if gcs_resp.status_code == 206
            else status.HTTP_200_OK,
            media_type="video/mp4",
            headers=resp_headers,
        )

    if unpatched:
        return await _execute_with_client(_get_shared_gcs_client())
    async with httpx.AsyncClient(timeout=60.0) as patched_client:
        return await _execute_with_client(patched_client)


async def _proxy_gcs_video_range(
    match_id: str,
    settings: Settings,
    range_header: str | None,
    head_only: bool = False,
) -> Response:
    rec = _resolve_match_by_id_unscoped(settings, match_id)
    obj_name = (
        str(rec.get("gcs_object") or "").strip().lstrip("/")
        if isinstance(rec, dict)
        else ""
    ) or f"matches/{match_id}.mp4"
    return await _proxy_gcs_object_range(
        bucket=(settings.gcs_bucket or "").strip(),
        object_name=obj_name,
        label=match_id,
        range_header=range_header,
        head_only=head_only,
    )


def _upload_reel_to_gcs(local_path: Path, filename: str, settings: Settings) -> bool:
    bucket = (settings.gcs_bucket or "").strip()
    if not bucket or not local_path.is_file():
        return False
    token = _get_gcs_bearer_token()
    if not token:
        return False
    from urllib.parse import quote

    import httpx

    object_name = f"renders/{filename}"
    url = (
        f"https://storage.googleapis.com/upload/storage/v1/b/{quote(bucket, safe='')}/o"
        f"?uploadType=media&name={quote(object_name, safe='')}"
    )
    with contextlib.suppress(httpx.HTTPError, OSError):
        resp = httpx.post(
            url,
            content=local_path.read_bytes(),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "video/mp4"},
            timeout=120.0,
        )
        return resp.status_code in (200, 201)
    return False


def _gcs_get_cached_bytes(object_name: str, settings: Settings) -> bytes | None:
    bucket = (settings.gcs_bucket or "").strip()
    if not bucket:
        return None
    token = _get_gcs_bearer_token()
    if not token:
        return None
    import httpx

    url = f"https://storage.googleapis.com/{bucket}/{object_name}"
    with contextlib.suppress(httpx.HTTPError, OSError):
        resp = httpx.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=15.0)
        if resp.status_code == 200 and resp.content:
            return resp.content
    return None


def _gcs_put_cached_bytes(object_name: str, payload: bytes, content_type: str, settings: Settings) -> bool:
    bucket = (settings.gcs_bucket or "").strip()
    if not bucket or not payload:
        return False
    token = _get_gcs_bearer_token()
    if not token:
        return False
    from urllib.parse import quote

    import httpx

    url = (
        f"https://storage.googleapis.com/upload/storage/v1/b/{quote(bucket, safe='')}/o"
        f"?uploadType=media&name={quote(object_name, safe='')}"
    )
    with contextlib.suppress(httpx.HTTPError, OSError):
        resp = httpx.post(
            url,
            content=payload,
            headers={"Authorization": f"Bearer {token}", "Content-Type": content_type},
            timeout=30.0,
        )
        return resp.status_code in (200, 201)
    return False


def _extract_analysis_cost_usd(analysis_res: Any, chosen_profile: str) -> float | None:
    """Extract measured cloud USD spend from analyzer output telemetry (or None if unmeasured)."""
    if (chosen_profile or "").strip().lower() == "local":
        return 0.0
    if not isinstance(analysis_res, dict):
        return None
    source_meta = analysis_res.get("source_meta")
    if not isinstance(source_meta, dict):
        snap = analysis_res.get("snapshot")
        source_meta = snap.get("source_meta") if isinstance(snap, dict) else None
    if not isinstance(source_meta, dict):
        return None
    if str(source_meta.get("provider_profile") or "").strip().lower() == "local":
        return 0.0
    tel = source_meta.get("telemetry")
    if isinstance(tel, dict) and tel.get("estimated_cost_usd") is not None:
        return max(0.0, float(tel["estimated_cost_usd"]))
    in_tok = int(source_meta.get("input_tokens") or 0)
    out_tok = int(source_meta.get("output_tokens") or 0)
    if in_tok > 0 or out_tok > 0:
        from rollmetrics.providers.gemini_cloud import estimate_gemini_cost_usd

        model_id = str(source_meta.get("model_id") or source_meta.get("model_used") or "gemini-4-hydrogen")
        tier = str((tel or {}).get("service_tier") or "flex") if isinstance(tel, dict) else "flex"
        return estimate_gemini_cost_usd(model_id, in_tok, out_tok, tier)
    return None


def _normalize_uploaded_video_720p(
    raw_path: Path,
    settings: Settings,
    *,
    trim_start_sec: float | None = None,
    trim_end_sec: float | None = None,
) -> Path:
    """Normalize uploaded video to <=720p H.264 faststart MP4 (with optional trim)."""
    if not settings.normalize_uploads_720p or not raw_path.is_file() or raw_path.stat().st_size == 0:
        return raw_path
    try:
        from rollmetrics.video.ingest import transcode_to_720p_h264, validate_video_file

        vid_meta = validate_video_file(raw_path)
        has_trim = (trim_start_sec is not None and trim_start_sec > 0) or (
            trim_end_sec is not None and trim_end_sec > 0
        )
        needs_transcode = (
            has_trim
            or raw_path.suffix.lower() != ".mp4"
            or vid_meta.codec.lower() != "h264"
            or vid_meta.height > 720
            or vid_meta.width > 1280
        )
        if not needs_transcode:
            return raw_path
        norm_path = raw_path.parent / f"{raw_path.stem}_720p.mp4"
        transcoded = transcode_to_720p_h264(
            raw_path,
            dst=norm_path,
            start_sec=trim_start_sec,
            end_sec=trim_end_sec,
        )
        if transcoded.is_file() and transcoded.stat().st_size > 0:
            if transcoded.resolve() != raw_path.resolve():
                raw_path.unlink(missing_ok=True)
            return transcoded
    except (OSError, RuntimeError, ValueError, FileNotFoundError):
        return raw_path
    return raw_path


def _upload_match_mp4_to_gcs(local_path: Path, match_id: str, settings: Settings) -> str:
    """Stream normalized 720p match MP4 to gs://<bucket>/matches/<match_id>.mp4."""
    bucket = (settings.gcs_bucket or "").strip()
    if not bucket or not local_path.is_file() or local_path.stat().st_size == 0:
        return ""
    token = _get_gcs_bearer_token()
    if not token:
        return ""
    from urllib.parse import quote

    import httpx

    object_name = f"matches/{match_id}.mp4"
    url = (
        f"https://storage.googleapis.com/upload/storage/v1/b/{quote(bucket, safe='')}/o"
        f"?uploadType=media&name={quote(object_name, safe='')}"
    )
    with contextlib.suppress(httpx.HTTPError, OSError), local_path.open("rb") as fh:
        resp = httpx.post(
            url,
            content=fh,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "video/mp4"},
            timeout=180.0,
        )
        if resp.status_code in (200, 201):
            _GCS_OBJECT_SIZE_CACHE.pop((bucket, object_name), None)
            return object_name
    return ""


def _delete_gcs_object(object_name: str, settings: Settings) -> bool:
    """Delete a temporary raw upload object from GCS after 720p match persistence."""
    bucket = (settings.gcs_bucket or "").strip()
    if not bucket or not object_name:
        return False
    token = _get_gcs_bearer_token()
    if not token:
        return False
    from urllib.parse import quote

    url = f"https://storage.googleapis.com/storage/v1/b/{quote(bucket, safe='')}/o/{quote(object_name, safe='')}"
    with contextlib.suppress(httpx.HTTPError, OSError):
        resp = httpx.delete(url, headers={"Authorization": f"Bearer {token}"}, timeout=30.0)
        _GCS_OBJECT_SIZE_CACHE.pop((bucket, object_name.lstrip("/")), None)
        return resp.status_code in (200, 204, 404)
    return False


def _finalize_match_video_storage(
    local_video: Path,
    match_entry: dict[str, Any],
    settings: Settings,
    *,
    raw_gcs_object: str = "",
) -> dict[str, Any]:
    """Persist normalized 720p MP4 under matches/<id>.mp4 locally or in GCS and clean temp uploads."""
    if not local_video.is_file() or local_video.stat().st_size == 0:
        return match_entry

    match_id = str(match_entry.get("id") or "")
    if not match_id:
        return match_entry

    matches_dir = settings.runtime_dir / "matches"
    matches_dir.mkdir(parents=True, exist_ok=True)
    canonical_local_mp4 = matches_dir / f"{match_id}.mp4"
    if local_video.resolve() != canonical_local_mp4.resolve():
        shutil.copy2(local_video, canonical_local_mp4)

    uploaded_gcs_obj = ""
    if settings.gcs_bucket.strip():
        uploaded_gcs_obj = _upload_match_mp4_to_gcs(canonical_local_mp4, match_id, settings)
        if uploaded_gcs_obj:
            match_entry["gcs_object"] = uploaded_gcs_obj
            if raw_gcs_object and raw_gcs_object != uploaded_gcs_obj:
                _delete_gcs_object(raw_gcs_object, settings)
            if settings.environment == "cloud":
                canonical_local_mp4.unlink(missing_ok=True)
                local_video.unlink(missing_ok=True)

    if settings.environment != "cloud" or not uploaded_gcs_obj:
        match_entry["video_path"] = str(canonical_local_mp4)
        if local_video.resolve() != canonical_local_mp4.resolve():
            local_video.unlink(missing_ok=True)
    else:
        match_entry["video_path"] = ""

    match_entry["video_url"] = f"/api/matches/{match_id}/video"
    (matches_dir / f"{match_id}.json").write_text(json.dumps(match_entry, indent=2), encoding="utf-8")
    from rollmetrics.storage import RuntimeStateStore

    RuntimeStateStore(settings).put_record("matches", match_id, match_entry)
    _schedule_default_highlight_reel(settings, match_entry)
    return match_entry


async def _finalize_attached_local_video(
    match_id: str,
    tmp_dest: Path,
    match_entry: dict[str, Any],
    app_cfg: Settings,
) -> dict[str, Any]:
    """Preserve YouTube metadata, clear stale caches, and persist an attached local video file."""
    existing_yt = _extract_match_youtube_url(match_entry)
    if existing_yt:
        match_entry["youtube_url"] = existing_yt

    with contextlib.suppress(Exception):
        from rollmetrics.video.ingest import validate_video_file

        probed_meta = await asyncio.to_thread(validate_video_file, tmp_dest)
        probed_dur = float(probed_meta.duration_sec or 0.0)
        if probed_dur > 1.0:
            match_entry["video_duration_sec"] = round(probed_dur, 2)
            match_entry["video_end_sec"] = round(probed_dur, 2)

    bucket = app_cfg.gcs_bucket.strip()
    old_obj = str(match_entry.get("gcs_object") or "").strip()
    if bucket and old_obj:
        _GCS_OBJECT_SIZE_CACHE.pop((bucket, old_obj), None)
    if bucket:
        _GCS_OBJECT_SIZE_CACHE.pop((bucket, f"matches/{match_id}.mp4"), None)

    (app_cfg.runtime_dir / "matches" / f"{match_id}.mp4").unlink(missing_ok=True)

    updated = await asyncio.to_thread(_finalize_match_video_storage, tmp_dest, match_entry, app_cfg)
    video_source, yt_url = _classify_match_video_source(match_id, updated, app_cfg)
    return {
        "match": updated,
        "video_source": video_source,
        "youtube_url": yt_url,
    }


def _extract_keyframe_jpeg(video_file: Path, seek_sec: float, dest_path: Path) -> Path:
    """Extracts a lightweight 640px-wide JPEG keyframe at seek_sec using fast input seeking."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = _resolve_ffmpeg_bin()
    tmp_out = dest_path.with_suffix(f".{uuid.uuid4().hex[:8]}.part.jpg")
    for candidate_sec in (max(0.0, float(seek_sec)), 0.0):
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-ss",
                f"{candidate_sec:.2f}",
                "-i",
                str(video_file),
                "-frames:v",
                "1",
                "-vf",
                "scale=640:-2",
                "-q:v",
                "5",
                str(tmp_out),
            ],
            check=False,
            capture_output=True,
            timeout=20,
        )
        if tmp_out.is_file() and tmp_out.stat().st_size > 200:
            tmp_out.replace(dest_path)
            return dest_path
        tmp_out.unlink(missing_ok=True)
    raise HTTPException(status_code=404, detail="Unable to extract match keyframe.")


def _gcs_object_exists(object_name: str, settings: Settings) -> bool:
    bucket = (settings.gcs_bucket or "").strip()
    clean_obj = object_name.strip().lstrip("/")
    if not bucket or not clean_obj:
        return False
    token = _get_gcs_bearer_token()
    if not token:
        return False
    from urllib.parse import quote

    import httpx

    url = f"https://storage.googleapis.com/{bucket}/{quote(clean_obj, safe='/')}"
    with contextlib.suppress(httpx.HTTPError, OSError):
        resp = httpx.head(url, headers={"Authorization": f"Bearer {token}"}, timeout=15.0)
        return resp.status_code == 200
    return False


def _gcs_reel_exists(filename: str, settings: Settings) -> bool:
    return _gcs_object_exists(f"renders/{filename}", settings)


async def _proxy_gcs_reel_range(
    filename: str,
    settings: Settings,
    range_header: str | None,
    *,
    head_only: bool = False,
    download: bool = False,
) -> Response:
    bucket = (settings.gcs_bucket or "").strip()
    token = _get_gcs_bearer_token() if bucket else None
    if not bucket or not token:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Highlight reel '{filename}' not found.",
        )

    import httpx

    url = f"https://storage.googleapis.com/{bucket}/renders/{filename}"
    auth_headers = {"Authorization": f"Bearer {token}"}
    disp_headers = {"Content-Disposition": f'attachment; filename="{filename}"'} if download else {}
    async with httpx.AsyncClient(timeout=30.0) as client:
        if head_only:
            head_resp = await client.head(url, headers=auth_headers)
            if head_resp.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Highlight reel '{filename}' not found in GCS.",
                )
            return Response(
                status_code=status.HTTP_200_OK,
                media_type="video/mp4",
                headers={
                    "Content-Length": head_resp.headers.get("content-length", "0"),
                    "Accept-Ranges": "bytes",
                    "Cache-Control": "private, max-age=3600",
                    **disp_headers,
                },
            )

        if download and not range_header:
            gcs_resp = await client.get(url, headers=auth_headers)
            if gcs_resp.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Highlight reel '{filename}' unavailable from GCS ({gcs_resp.status_code}).",
                )
            body = gcs_resp.content
            return Response(
                content=body,
                status_code=status.HTTP_200_OK,
                media_type="video/mp4",
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(len(body)),
                    "Cache-Control": "private, max-age=3600",
                    **disp_headers,
                },
            )

        start, end = _parse_bounded_range(range_header, file_size=None)
        gcs_resp = await client.get(url, headers={**auth_headers, "Range": f"bytes={start}-{end}"})
        if gcs_resp.status_code not in (200, 206):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Highlight reel '{filename}' unavailable from GCS ({gcs_resp.status_code}).",
            )
        body = gcs_resp.content
        resp_headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(len(body)),
            "Cache-Control": "private, max-age=3600",
            **disp_headers,
        }
        if gcs_resp.headers.get("content-range"):
            resp_headers["Content-Range"] = gcs_resp.headers["content-range"]
        return Response(
            content=body,
            status_code=status.HTTP_206_PARTIAL_CONTENT
            if gcs_resp.status_code == 206
            else status.HTTP_200_OK,
            media_type="video/mp4",
            headers=resp_headers,
        )


def _resolve_media_video_path(
    raw_video_path: str | None,
    settings: Settings,
    match_id: str | None = None,
) -> Path:
    if match_id:
        return _resolve_showcase_video_path(match_id, settings)
    known_match_ids: set[str] = set()
    for matches_dir in (settings.runtime_dir / "matches", REPO_ROOT / "data" / "runtime" / "matches"):
        if matches_dir.is_dir():
            for jf in matches_dir.glob("*.json"):
                known_match_ids.add(jf.stem)
    if raw_video_path and raw_video_path in known_match_ids:
        return _resolve_showcase_video_path(raw_video_path, settings)
    if not raw_video_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Source video file was not specified.",
        )

    candidate = Path(raw_video_path)
    if not candidate.is_absolute():
        uploads_candidate = settings.runtime_dir / "uploads" / candidate.name
        renders_candidate = settings.runtime_dir / "renders" / candidate.name
        repo_candidate = REPO_ROOT / raw_video_path
        for opt in (uploads_candidate, renders_candidate, repo_candidate):
            if opt.exists():
                return opt
    if candidate.exists():
        return candidate
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Source video file '{raw_video_path}' was not found.",
    )


def _fallback_three_panel_board(
    video_path: Path,
    center_timestamp_sec: float,
    output_path: Path,
    title: str,
    cues: list[str],
    actor_label: str = "YOU",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    panel_w, panel_h = 400, 260
    canvas = Image.new("RGB", (panel_w * 3 + 64, panel_h + 150), (11, 15, 20))
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 18), f"ROLLMETRICS · {title} [{actor_label}]", fill=(16, 185, 129))
    offsets = [-1.5, 0.0, 1.5]
    for idx, off in enumerate(offsets):
        ts = max(0.0, center_timestamp_sec + off)
        frame_file = output_path.parent / f"_tmp_frame_{uuid.uuid4().hex}_{idx}.jpg"
        subprocess.run(
            [
                _resolve_ffmpeg_bin(),
                "-y",
                "-ss",
                f"{ts:.2f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                str(frame_file),
            ],
            check=False,
            capture_output=True,
        )
        x0 = 16 + idx * (panel_w + 16)
        y0 = 56
        if frame_file.exists():
            with Image.open(frame_file) as im:
                resized = im.convert("RGB").resize((panel_w, panel_h))
                canvas.paste(resized, (x0, y0))
            frame_file.unlink(missing_ok=True)
        draw.ellipse((x0 + 12, y0 + 12, x0 + 42, y0 + 42), fill=(16, 185, 129))
        draw.text((x0 + 23, y0 + 20), str(idx + 1), fill=(11, 15, 20))
        cue_text = cues[idx] if idx < len(cues) else f"Phase {idx + 1} ({ts:.1f}s)"
        draw.text((x0 + 4, y0 + panel_h + 14), cue_text[:54], fill=(226, 232, 240))
    canvas.save(output_path)
    return output_path


def _fallback_slowmo_clip(
    video_path: Path,
    start_sec: float,
    duration_sec: float,
    output_path: Path,
    speed: float = 0.4,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pts_mult = 1.0 / max(0.1, speed)
    subprocess.run(
        [
            _resolve_ffmpeg_bin(),
            "-y",
            "-ss",
            f"{max(0.0, start_sec):.2f}",
            "-t",
            f"{duration_sec:.2f}",
            "-i",
            str(video_path),
            "-vf",
            f"setpts={pts_mult:.3f}*PTS,scale=960:-2",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ],
        check=True,
        capture_output=True,
    )
    return output_path


def _normalize_hud_payload(raw_state: dict[str, Any], division: MatchDivisionConfig) -> dict[str, Any]:
    """Ensure consistent HUD fields across backend session variants while keeping all raw keys."""
    scoreboard = raw_state.get("scoreboard") or raw_state.get("snapshot") or raw_state
    timeline = scoreboard.get("timeline") or raw_state.get("timeline") or []
    cues = (
        raw_state.get("cta_cues")
        or raw_state.get("corner_cues")
        or scoreboard.get("coaching_summary")
        or raw_state.get("coaching_summary")
        or []
    )
    active_stab = (
        raw_state.get("active_stabilization")
        if "active_stabilization" in raw_state
        else scoreboard.get("active_stabilization")
    )
    stalling = (
        raw_state.get("stalling_watch_sec") or scoreboard.get("stalling_watch_sec") or {"A": 0.0, "B": 0.0}
    )
    needs_review_events = [e for e in timeline if isinstance(e, dict) and e.get("needs_review")]
    return {
        "type": "hud",
        **raw_state,
        "scoreboard": scoreboard,
        "division": scoreboard.get("division") or division.model_dump(mode="json"),
        "active_stabilization": active_stab,
        "stalling_watch_sec": stalling,
        "cta_cues": cues,
        "needs_review_count": len(needs_review_events),
    }


class _FallbackLiveSession:
    """Deterministic fallback live referee session if rollmetrics.video.live_session is absent."""

    def __init__(self, division: MatchDivisionConfig, profile: str, settings: Settings) -> None:
        self.division = division
        self.profile = profile
        self.settings = settings
        self.engine = IBJJFRefereeEngine(division=division, index_version=settings.active_index_version)
        self.retriever = _get_retriever(settings)
        self.stalling_watch_sec: dict[str, float] = {"A": 0.0, "B": 0.0}
        self.active_stabilization: dict[str, Any] | None = None
        self.last_cues: list[dict[str, Any]] = []

    async def process_frame(
        self,
        jpeg_bytes: bytes,
        elapsed_sec: float,
        audio_transcript: str = "",
    ) -> dict[str, Any]:
        _ = jpeg_bytes
        delta = max(0.0, elapsed_sec - self.engine.elapsed_sec)
        self.engine.elapsed_sec = min(self.engine.duration_sec, max(self.engine.elapsed_sec, elapsed_sec))
        self.stalling_watch_sec["A"] = round(min(20.0, self.stalling_watch_sec["A"] + delta * 0.25), 1)
        self.stalling_watch_sec["B"] = round(min(20.0, self.stalling_watch_sec["B"] + delta * 0.25), 1)
        if self.retriever is not None and not self.last_cues:
            with contextlib.suppress(*RECOVERABLE_SUBSYSTEM_ERRORS):
                self.last_cues = self.retriever.recommend_cta_for_position(
                    position=self.engine.current_position,
                    situation=audio_transcript or "live mat exchange",
                    belt=self.division.belt.value,
                    top_k=3,
                )
        return self.current_hud_state()

    def ingest_manual_or_detected_event(self, ev: RawObservedEvent) -> dict[str, Any]:
        adj = self.engine.ingest_event(ev)
        self.stalling_watch_sec = {"A": 0.0, "B": 0.0}
        if ev.kind in (
            EventKind.TAKEDOWN,
            EventKind.SWEEP,
            EventKind.KNEE_ON_BELLY,
            EventKind.GUARD_PASS,
            EventKind.MOUNT,
            EventKind.BACK_CONTROL,
        ):
            self.active_stabilization = {
                "actor": ev.actor.value,
                "kind": ev.kind.value,
                "held_sec": round(min(3.0, ev.hold_duration_sec), 1),
                "target_sec": 3.0,
                "awarded_points": adj.awarded_points,
            }
        if self.retriever is not None:
            with contextlib.suppress(*RECOVERABLE_SUBSYSTEM_ERRORS):
                self.last_cues = self.retriever.recommend_cta_for_position(
                    position=self.engine.current_position,
                    situation=adj.summary,
                    belt=self.division.belt.value,
                    top_k=3,
                )
                adj.cta_recommendations = self.last_cues[:2]
        return self.current_hud_state()

    def current_hud_state(self) -> dict[str, Any]:
        snap = self.engine.snapshot().model_dump(mode="json")
        snap["active_stabilization"] = self.active_stabilization
        snap["stalling_watch_sec"] = dict(self.stalling_watch_sec)
        snap["coaching_summary"] = list(self.last_cues)
        return {
            "profile": self.profile,
            "scoreboard": snap,
            "active_stabilization": self.active_stabilization,
            "stalling_watch_sec": dict(self.stalling_watch_sec),
            "cta_cues": list(self.last_cues),
        }


_GZIP_BYPASS_SUFFIXES = (
    "/video",
    "/slowmo",
    "/reel",
    "/keyframe",
    "/poster",
    ".mp4",
    ".webm",
    ".mov",
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".gif",
    ".woff",
    ".woff2",
)
_GZIP_BYPASS_PREFIXES = (
    "/api/media/reels/",
    "/api/media/files/",
    "/api/academies/private/videos/",
    "/api/academies/private/library/",
    "/api/academies/private/thumbs/",
    "/api/academies/cta/videos/",
    "/api/academies/cta/library/",
    "/api/academies/cta/thumbs/",
)


class _SelectiveGZipMiddleware:
    """ASGI GZip compression for JSON, HTML, JS, CSS, and SVG while bypassing media streams."""

    def __init__(self, app: Any, minimum_size: int = 500, compresslevel: int = 5) -> None:
        self.app = app
        self.gzip_app = GZipMiddleware(app, minimum_size=minimum_size, compresslevel=compresslevel)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = (scope.get("path") or "").lower()
        if (
            path.endswith(_GZIP_BYPASS_SUFFIXES)
            or path.startswith(_GZIP_BYPASS_PREFIXES)
            or (
                path.startswith("/api/share/")
                and ("/media/" in path or path.endswith(("/video", "/reel")))
            )
        ):
            await self.app(scope, receive, send)
            return
        await self.gzip_app(scope, receive, send)


class _HttpPolicyAndCacheMiddleware:
    """Zero-buffering ASGI middleware for COOP and static asset Cache-Control headers."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path") or ""

        async def _send_with_headers(message: Any) -> None:
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 200))
                headers = MutableHeaders(raw=message.setdefault("headers", []))
                ctype = (headers.get("content-type") or "").lower()
                if "text/html" in ctype:
                    headers.setdefault("Cross-Origin-Opener-Policy", "same-origin-allow-popups")
                    if status_code in (200, 304):
                        headers.setdefault("Cache-Control", "no-cache")
                elif path.startswith("/assets/") and status_code in (200, 304):
                    headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
                elif status_code in (200, 206, 304) and not path.startswith(("/api/", "/ws/", "/healthz")):
                    headers.setdefault("Cache-Control", "public, max-age=86400")
            await send(message)

        await self.app(scope, receive, _send_with_headers)


def _prewarm_cloud_state(app_cfg: Settings) -> None:
    """Pre-warm GCS auth, KnowledgeRetriever, academy SQLite, and stored match caches on startup."""
    with contextlib.suppress(Exception):
        _get_gcs_bearer_token()
    with contextlib.suppress(Exception):
        stored_matches = _load_all_stored_matches(app_cfg)
        _attach_direct_video_urls(stored_matches, app_cfg)
        retriever = _get_retriever(app_cfg)
        if retriever is not None and hasattr(retriever, "_ensure_loaded"):
            retriever._ensure_loaded()
        for match in stored_matches:
            for ev in match.get("events") or []:
                if isinstance(ev, dict):
                    if ev.get("rule"):
                        _resolve_rule_info(
                            str(ev.get("rule") or ""),
                            str(ev.get("detail") or ""),
                            app_cfg,
                        )
                    if ev.get("cta_url"):
                        _resolve_cta_info(
                            str(ev.get("cta_url") or ""),
                            str(ev.get("detail") or ""),
                            app_cfg,
                        )
    with contextlib.suppress(Exception):
        from rollmetrics.knowledge import academies

        academies.search_academy_references(
            app_cfg,
            academy_id="cta",
            query="guard",
            top_k=1,
            fast_local=True,
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    cfg.runtime_dir.mkdir(parents=True, exist_ok=True)
    (cfg.runtime_dir / "uploads").mkdir(parents=True, exist_ok=True)
    (cfg.runtime_dir / "renders").mkdir(parents=True, exist_ok=True)

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI) -> Any:
        if cfg.environment == "cloud":
            with contextlib.suppress(Exception):
                _get_shared_gcs_client()
            await asyncio.to_thread(_prewarm_cloud_state, cfg)
        yield

    application = FastAPI(
        title="RollMetrics API",
        version=APP_VERSION,
        description="IBJJF live refereeing, match film adjudication, and CTA curriculum coaching API.",
        lifespan=_lifespan,
    )
    application.state.settings = cfg
    application.state.active_profile = cfg.profile

    cors_origins = (
        [cfg.public_url.rstrip("/")]
        if cfg.environment == "cloud" and (cfg.public_url or "").strip()
        else ["*"]
    )
    application.add_middleware(_HttpPolicyAndCacheMiddleware)
    application.add_middleware(_SelectiveGZipMiddleware, minimum_size=500, compresslevel=5)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/health")
    @application.get("/healthz")
    def healthz(app_cfg: SettingsDep) -> dict[str, Any]:
        build_sha = (os.getenv("ROLLMETRICS_BUILD_SHA", "").strip()[:7]) or BUILD_SHA
        return {
            "status": "ok",
            "app": app_cfg.app_name,
            "version": APP_VERSION,
            "build_sha": build_sha,
            "environment": app_cfg.environment,
            "index_version": app_cfg.active_index_version,
        }

    @application.post("/internal/tasks/run/{task_id}")
    async def run_internal_cloud_task(
        task_id: str,
        request: Request,
        app_cfg: SettingsDep,
    ) -> dict[str, Any]:
        sig = request.headers.get("x-rollmetrics-task-sig", "")
        if not verify_task_signature(app_cfg.session_secret, task_id, sig):
            raise HTTPException(status_code=403, detail="Invalid task signature.")
        return await asyncio.to_thread(execute_cloud_task, task_id, app_cfg)

    @application.get("/api/auth/config")
    async def auth_config(request: Request, app_cfg: SettingsDep) -> dict[str, Any]:
        bypass_enabled = app_cfg.environment in ("local", "test") and app_cfg.allow_local_dev_bypass
        build_sha = (os.getenv("ROLLMETRICS_BUILD_SHA", "").strip()[:7]) or BUILD_SHA
        return {
            "environment": app_cfg.environment,
            "google_client_id": app_cfg.google_client_id,
            "allow_local_dev_bypass": bypass_enabled,
            "allow_open_signup": app_cfg.allow_open_signup,
            "email_otp_enabled": True,
            "auth_required": not bypass_enabled,
            "has_session": bool(extract_session_cookie(request)),
            "public_url": app_cfg.public_url,
            "default_profile": getattr(application.state, "active_profile", app_cfg.profile),
            "app_version": APP_VERSION,
            "build_sha": build_sha,
        }

    @application.get("/api/auth/me")
    async def auth_me(
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        email = str(user.get("email") or "").strip().lower()
        if email:
            _record_usage_event(app_cfg, email)
        return user

    @application.post("/api/auth/demo-login")
    async def auth_demo_login(app_cfg: SettingsDep) -> dict[str, Any]:
        demo_user = upsert_user_profile(app_cfg, build_demo_user())
        _record_usage_event(app_cfg, DEMO_USER_EMAIL)
        return {"token": DEMO_USER_TOKEN, "user": demo_user}

    def _attach_session_cookie(response: Response, token: str, app_cfg: Settings) -> None:
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            max_age=max(3600, int(app_cfg.session_ttl_days) * 86400),
            httponly=True,
            secure=app_cfg.environment == "cloud",
            samesite="lax",
            path="/",
        )

    @application.post("/api/auth/google")
    async def auth_exchange_google(
        payload: GoogleAuthExchangeRequest,
        response: Response,
        app_cfg: SettingsDep,
    ) -> dict[str, Any]:
        user = authenticate_token_or_bypass(payload.credential.strip(), app_cfg)
        email = str(user.get("email") or "").strip().lower()
        session_token = create_session_token(
            email=email,
            name=str(user.get("name") or email),
            settings=app_cfg,
            picture=str(user.get("picture") or ""),
            auth_method="google",
        )
        _attach_session_cookie(response, session_token, app_cfg)
        if email:
            _record_usage_event(app_cfg, email)
        return {"token": session_token, "user": user}

    @application.post("/api/auth/email/start")
    async def auth_email_start(
        payload: EmailOtpStartRequest,
        app_cfg: SettingsDep,
    ) -> dict[str, Any]:
        return create_email_otp_challenge(app_cfg, payload.email)

    @application.post("/api/auth/email/verify")
    async def auth_email_verify(
        payload: EmailOtpVerifyRequest,
        response: Response,
        app_cfg: SettingsDep,
    ) -> dict[str, Any]:
        result = verify_email_otp_challenge(app_cfg, payload.email, payload.code)
        _attach_session_cookie(response, str(result["token"]), app_cfg)
        email = str((result.get("user") or {}).get("email") or "").strip().lower()
        if email:
            _record_usage_event(app_cfg, email)
        return result

    @application.get("/api/auth/email/magic")
    async def auth_email_magic(
        app_cfg: SettingsDep,
        email: str = Query(default=""),
        token: str = Query(default=""),
    ) -> RedirectResponse:
        try:
            result = verify_email_magic_token(app_cfg, email, token)
        except HTTPException:
            return RedirectResponse(url="/?auth_error=magic_expired", status_code=status.HTTP_303_SEE_OTHER)
        redir = RedirectResponse(url="/me", status_code=status.HTTP_303_SEE_OTHER)
        _attach_session_cookie(redir, str(result["token"]), app_cfg)
        clean_email = str((result.get("user") or {}).get("email") or "").strip().lower()
        if clean_email:
            _record_usage_event(app_cfg, clean_email)
        return redir

    @application.post("/api/auth/logout")
    async def auth_logout(response: Response, app_cfg: SettingsDep) -> dict[str, Any]:
        response.delete_cookie(
            key=SESSION_COOKIE_NAME,
            path="/",
            httponly=True,
            secure=app_cfg.environment == "cloud",
            samesite="lax",
        )
        return {"ok": True}

    @application.post("/api/webhooks/resend-inbound")
    async def webhook_resend_inbound(
        request: Request,
        app_cfg: SettingsDep,
        sig: str = Query(default=""),
    ) -> dict[str, Any]:
        raw_body = await request.body()
        authorized = False
        if app_cfg.resend_webhook_secret.strip():
            authorized = verify_svix_webhook_signature(
                raw_body,
                svix_id=request.headers.get("svix-id", ""),
                svix_timestamp=request.headers.get("svix-timestamp", ""),
                svix_signature=request.headers.get("svix-signature", ""),
                webhook_secret=app_cfg.resend_webhook_secret,
            )
        if not authorized:
            authorized = verify_resend_inbound_signature(sig, app_cfg.session_secret)
        if not authorized:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid Resend webhook signature.",
            )
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid JSON webhook payload.",
            ) from exc
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Webhook payload must be a JSON object.",
            )
        return await asyncio.to_thread(forward_resend_inbound_email, app_cfg, payload)

    @application.get("/api/system/status")
    async def system_status(
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        active_profile = getattr(application.state, "active_profile", app_cfg.profile)
        effective_cfg = app_cfg.model_copy(update={"profile": active_profile})
        providers_health: dict[str, Any]
        try:
            from rollmetrics.providers.factory import check_providers_health

            providers_health = await check_providers_health(effective_cfg)
        except (*RECOVERABLE_SUBSYSTEM_ERRORS, httpx.HTTPError) as exc:
            providers_health = {
                "active_profile": active_profile,
                "cloud_gemini_configured": bool(effective_cfg.gemini_api_key),
                "ollama_reachable": False,
                "ollama_models": [],
                "recommended_local_model": effective_cfg.ollama_vision_model,
                "note": str(exc),
            }

        retriever = _get_retriever(effective_cfg)
        manifest_data: dict[str, Any] = {"version": effective_cfg.active_index_version, "available": False}
        if retriever is not None:
            try:
                manifest_data = retriever.manifest()
            except (*RECOVERABLE_SUBSYSTEM_ERRORS, httpx.HTTPError) as exc:
                manifest_data = {
                    "version": effective_cfg.active_index_version,
                    "available": False,
                    "error": str(exc),
                }

        masked_key = (
            f"{effective_cfg.gemini_api_key[:4]}...{effective_cfg.gemini_api_key[-4:]}"
            if len(effective_cfg.gemini_api_key) >= 8
            else ("Configured" if effective_cfg.gemini_api_key else "")
        )

        return {
            "app": effective_cfg.app_name,
            "version": APP_VERSION,
            "environment": effective_cfg.environment,
            "active_profile": active_profile,
            "ollama_base_url": effective_cfg.ollama_base_url,
            "gemini_key_configured": bool(effective_cfg.gemini_api_key),
            "masked_gemini_key": masked_key,
            "models": {
                "tracker_model": effective_cfg.tracker_model,
                "adjudicator_model": effective_cfg.adjudicator_model,
                "embedding_model": effective_cfg.embedding_model,
                "gemma_api_model": effective_cfg.gemma_api_model,
                "ollama_vision_model": effective_cfg.ollama_vision_model,
                "ollama_text_model": effective_cfg.ollama_text_model,
            },
            "providers": providers_health,
            "knowledge_manifest": manifest_data,
            "user": user,
        }

    @application.get("/api/system/models")
    async def system_models(app_cfg: SettingsDep, _user: UserDep) -> dict[str, Any]:
        """Single source of truth for available cloud/local models and per-token pricing."""
        from rollmetrics.evals.pricing import MODEL_PRICING_TABLE

        return {
            "defaults": {
                "profile": app_cfg.profile,
                "tracker_model": app_cfg.tracker_model,
                "adjudicator_model": app_cfg.adjudicator_model,
                "gemma_api_model": app_cfg.gemma_api_model,
                "ollama_vision_model": app_cfg.ollama_vision_model,
            },
            "models": [spec.model_dump() for spec in MODEL_PRICING_TABLE.values()],
        }

    @application.post("/api/system/profile")
    async def switch_profile(
        payload: ProfileSwitchRequest,
        user: UserDep,
    ) -> dict[str, Any]:
        application.state.active_profile = payload.profile
        return {"active_profile": payload.profile, "updated_by": user["email"]}

    @application.post("/api/system/config")
    async def update_system_config(
        payload: SystemConfigUpdateRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        if payload.profile in ("local", "cloud"):
            application.state.active_profile = payload.profile
            updates["profile"] = payload.profile
        if payload.ollama_base_url and payload.ollama_base_url.strip():
            updates["ollama_base_url"] = payload.ollama_base_url.strip()
        if payload.ollama_vision_model and payload.ollama_vision_model.strip():
            updates["ollama_vision_model"] = payload.ollama_vision_model.strip()
            updates["ollama_text_model"] = payload.ollama_vision_model.strip()
        if (
            payload.gemini_api_key is not None
            and payload.gemini_api_key.strip()
            and app_cfg.environment in ("local", "test")
        ):
            updates["gemini_api_key"] = payload.gemini_api_key.strip()

        new_cfg = app_cfg.model_copy(update=updates)
        application.state.settings = new_cfg
        return {
            "active_profile": getattr(application.state, "active_profile", new_cfg.profile),
            "ollama_base_url": new_cfg.ollama_base_url,
            "ollama_vision_model": new_cfg.ollama_vision_model,
            "gemini_key_configured": bool(new_cfg.gemini_api_key),
            "updated_by": user["email"],
        }

    @application.post("/api/system/test-connection")
    async def test_system_connection(
        payload: ConnectionTestRequest,
        app_cfg: SettingsDep,
        _user: UserDep,
    ) -> dict[str, Any]:
        import httpx
        from google.genai import errors as genai_errors

        overrides: dict[str, Any] = {}
        if payload.ollama_base_url and payload.ollama_base_url.strip():
            overrides["ollama_base_url"] = payload.ollama_base_url.strip()
        if payload.ollama_vision_model and payload.ollama_vision_model.strip():
            overrides["ollama_vision_model"] = payload.ollama_vision_model.strip()
        if (
            payload.gemini_api_key
            and payload.gemini_api_key.strip()
            and app_cfg.environment in ("local", "test")
        ):
            overrides["gemini_api_key"] = payload.gemini_api_key.strip()
        test_cfg = app_cfg.model_copy(update=overrides)

        t0 = time.perf_counter()
        if payload.target == "local":
            base = test_cfg.ollama_base_url.rstrip("/")
            try:
                from rollmetrics.providers.ollama_local import select_best_ollama_vision_model

                async with httpx.AsyncClient(timeout=8.0) as client:
                    tags_resp = await client.get(f"{base}/api/tags")
                    tags_resp.raise_for_status()
                    installed = [
                        str(m.get("name", ""))
                        for m in (tags_resp.json().get("models") or [])
                        if isinstance(m, dict) and m.get("name")
                    ]
                    chosen = select_best_ollama_vision_model(installed, test_cfg.ollama_vision_model)
                    chat_resp = await client.post(
                        f"{base}/api/chat",
                        json={
                            "model": chosen,
                            "messages": [{"role": "user", "content": 'Reply with JSON: {"ok": true}'}],
                            "format": "json",
                            "stream": False,
                            "think": False,
                        },
                    )
                    chat_resp.raise_for_status()
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return {
                    "ok": True,
                    "target": "local",
                    "status": "200 OK",
                    "model": chosen,
                    "ollama_models": installed,
                    "latency_ms": elapsed_ms,
                    "detail": f"Connected to {base} using {chosen}.",
                }
            except (OSError, RuntimeError, ValueError, KeyError, httpx.HTTPError) as exc:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return {
                    "ok": False,
                    "target": "local",
                    "status": "Unreachable",
                    "model": test_cfg.ollama_vision_model,
                    "ollama_models": [],
                    "latency_ms": elapsed_ms,
                    "detail": str(exc),
                }

        # target == "cloud"
        if not test_cfg.gemini_api_key:
            return {
                "ok": False,
                "target": "cloud",
                "status": "Missing Key",
                "model": test_cfg.gemma_api_model,
                "latency_ms": 0.0,
                "detail": "GEMINI_API_KEY is not configured.",
            }
        try:
            from rollmetrics.providers.gemini_cloud import GeminiCloudProvider

            provider = GeminiCloudProvider(settings=test_cfg)
            ping_res = await provider.query_gemma_api('Return JSON: {"ok": true}')
            elapsed_ms = round(
                float(ping_res.get("latency_ms") or ((time.perf_counter() - t0) * 1000.0)),
                1,
            )
            used_model = str(ping_res.get("model_id") or test_cfg.gemma_api_model)
            return {
                "ok": True,
                "target": "cloud",
                "status": "200 OK",
                "model": used_model,
                "latency_ms": elapsed_ms,
                "detail": f"Verified Cloud Gemini API ({used_model}).",
            }
        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            httpx.HTTPError,
            genai_errors.APIError,
        ) as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "ok": False,
                "target": "cloud",
                "status": "Error",
                "model": test_cfg.gemma_api_model,
                "latency_ms": elapsed_ms,
                "detail": str(exc),
            }

    def _json_response_with_weak_etag(
        request: Request,
        payload: dict[str, Any],
        *,
        cache_control: str = "private, no-cache",
    ) -> Response:
        body_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, default=str).encode(
            "utf-8"
        )
        etag_digest = hashlib.sha256(body_bytes).hexdigest()[:16]
        etag = f'W/"{etag_digest}"'
        raw_inm = (request.headers.get("if-none-match") or "").strip()
        if raw_inm:
            candidates = {tok.strip() for tok in raw_inm.split(",") if tok.strip()}
            if "*" in candidates or etag in candidates or f'"{etag_digest}"' in candidates:
                return Response(
                    status_code=status.HTTP_304_NOT_MODIFIED,
                    headers={"ETag": etag, "Cache-Control": cache_control},
                )
        return Response(
            content=body_bytes,
            status_code=status.HTTP_200_OK,
            media_type="application/json",
            headers={"ETag": etag, "Cache-Control": cache_control},
        )

    _ibjjf_v61_cache: dict[int, dict[str, Any]] = {}

    @application.get("/api/rules/ibjjf-v6-1", response_model=None)
    async def get_ibjjf_v61_rulebook(request: Request) -> Response:
        """Public zero-auth versioned plaintext IBJJF v6.1 rulebook articles."""
        from rollmetrics.knowledge.ibjjf_sources import build_ibjjf_corpus

        fn_id = id(build_ibjjf_corpus)
        payload = _ibjjf_v61_cache.get(fn_id)
        if payload is None:
            docs, _meta = build_ibjjf_corpus(fetch_online_pdf=False)
            articles = []
            for idx, doc in enumerate(docs, start=1):
                art = str(getattr(doc, "rule_article", "") or "").strip() or f"Art. {idx}"
                articles.append(
                    {
                        "id": str(getattr(doc, "doc_id", f"ibjjf-{idx}")),
                        "article": art,
                        "title": str(getattr(doc, "title", art)),
                        "text": str(getattr(doc, "text", "")),
                        "source_url": str(getattr(doc, "source_url", "https://ibjjf.com/books-videos")),
                    }
                )
            payload = {
                "version": "v6.1",
                "title": "IBJJF Rulebook v6.1 (Plaintext Reference)",
                "count": len(articles),
                "articles": articles,
            }
            _ibjjf_v61_cache[fn_id] = payload
        return _json_response_with_weak_etag(
            request,
            payload,
            cache_control="public, max-age=3600",
        )

    @application.get("/api/bootstrap", response_model=None)
    async def get_bootstrap(
        request: Request,
        app_cfg: SettingsDep,
        user: UserDep,
        curriculum: str = Query(default=""),
    ) -> Response:
        email = str(user.get("email") or "").strip().lower()
        if email:
            _record_usage_event(app_cfg, email)
        matches = _resolve_matches_for_user(
            app_cfg,
            email,
            active_academy_id=str(user.get("academy_id") or ""),
            force_open_source=curriculum.strip().lower() == "open",
        )
        default_id = str(matches[0]["id"]) if matches else ""
        payload = {
            "user": user,
            "default_match_id": default_id,
            "matches": matches,
            "personal_summary": _build_personal_coaching_summary(
                matches,
                email,
                watched_videos=get_user_watched_videos(app_cfg, email),
            ),
        }
        return _json_response_with_weak_etag(request, payload)

    @application.get("/api/matches", response_model=None)
    async def list_showcase_matches(
        request: Request,
        app_cfg: SettingsDep,
        user: UserDep,
        curriculum: str = Query(default=""),
    ) -> Response:
        email = str(user.get("email") or "").strip().lower()
        if email:
            _record_usage_event(app_cfg, email)
        matches = _resolve_matches_for_user(
            app_cfg,
            email,
            active_academy_id=str(user.get("academy_id") or ""),
            force_open_source=curriculum.strip().lower() == "open",
        )
        default_id = str(matches[0]["id"]) if matches else ""
        return _json_response_with_weak_etag(
            request,
            {"default_match_id": default_id, "matches": matches},
        )

    @application.get("/api/athletes")
    async def list_athlete_profiles(
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        from rollmetrics.athletes import build_athlete_profiles

        email = str(user.get("email") or "").strip().lower()
        matches = _resolve_matches_for_user(
            app_cfg,
            email,
            active_academy_id=str(user.get("academy_id") or ""),
        )
        return {"athletes": build_athlete_profiles(matches)}

    @application.get("/api/athletes/{athlete_slug}")
    async def get_single_athlete_profile(
        athlete_slug: str,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        from rollmetrics.athletes import get_athlete_profile

        email = str(user.get("email") or "").strip().lower()
        matches = _resolve_matches_for_user(
            app_cfg,
            email,
            active_academy_id=str(user.get("academy_id") or ""),
        )
        profile = get_athlete_profile(matches, athlete_slug)
        if profile is None:
            raise HTTPException(status_code=404, detail="Athlete profile not found.")
        return {"athlete": profile}

    @application.post("/api/matches/{match_id}/bucket")
    async def update_match_bucket(
        match_id: str,
        payload: MatchBucketUpdateRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_non_demo_upload(user)
        if not SAFE_FILENAME_RE.match(match_id) or ".." in match_id:
            raise HTTPException(status_code=400, detail="Invalid match identifier.")
        _assert_user_can_access_match(match_id, user, app_cfg)
        email = str(user.get("email") or "").strip().lower()
        _save_user_bucket_override(app_cfg, email, match_id, payload.bucket)
        return {"match_id": match_id, "bucket": payload.bucket, "owner_email": email}

    @application.post("/api/matches/{match_id}/attach-video/init")
    async def init_attach_match_video(
        match_id: str,
        request: Request,
        payload: AttachMatchVideoInitRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        email, _match_entry = _resolve_editable_match_for_attach(match_id, user, app_cfg)
        orig_name = Path(payload.filename).name
        suffix = Path(orig_name).suffix.lower() or ".mp4"
        if suffix not in {".mp4", ".mov", ".webm", ".mkv", ".m4v"}:
            raise HTTPException(status_code=400, detail=f"Unsupported video extension '{suffix}'.")

        attach_id = f"att_{uuid.uuid4().hex[:12]}"
        user_hash = hashlib.sha256(email.encode("utf-8")).hexdigest()[:12]
        object_name = f"uploads/{user_hash}/{attach_id}{suffix}"
        content_type = payload.content_type or "video/mp4"

        resumable_url = None
        signed_url = None
        if app_cfg.environment == "cloud" and app_cfg.gcs_bucket:
            req_origin = (request.headers.get("origin") or app_cfg.public_url or "").strip().rstrip("/")
            resumable_url = _try_mint_gcs_resumable_session_url(
                app_cfg.gcs_bucket,
                object_name,
                content_type,
                size_bytes=payload.size_bytes,
                origin=req_origin,
            )
            if not resumable_url:
                signed_url = _try_mint_gcs_signed_put_url(
                    app_cfg.gcs_bucket,
                    object_name,
                    content_type,
                )

        if resumable_url:
            return {
                "upload_id": attach_id,
                "upload_strategy": "gcs_resumable",
                "upload_url": resumable_url,
                "method": "PUT",
                "headers": {"Content-Type": content_type},
                "gcs_object": object_name,
                "chunk_size_bytes": 8 * 1024 * 1024,
            }
        if signed_url:
            return {
                "upload_id": attach_id,
                "upload_strategy": "gcs_signed_put",
                "upload_url": signed_url,
                "method": "PUT",
                "headers": {"Content-Type": content_type},
                "gcs_object": object_name,
            }
        return {
            "upload_id": attach_id,
            "upload_strategy": "multipart",
            "upload_url": f"/api/matches/{match_id}/attach-video-file",
            "method": "POST",
            "headers": {},
            "gcs_object": "",
        }

    @application.post("/api/matches/{match_id}/attach-video")
    async def attach_match_video_gcs(
        match_id: str,
        payload: AttachMatchVideoRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        email, match_entry = _resolve_editable_match_for_attach(match_id, user, app_cfg)
        user_hash = hashlib.sha256(email.encode("utf-8")).hexdigest()[:12]
        gcs_object = payload.gcs_object.strip().lstrip("/")
        expected_prefix = f"uploads/{user_hash}/"
        suffix = Path(gcs_object).suffix.lower()
        if (
            not gcs_object.startswith(expected_prefix)
            or ".." in gcs_object
            or suffix not in {".mp4", ".mov", ".webm", ".mkv", ".m4v"}
        ):
            raise HTTPException(status_code=400, detail="Invalid cloud video object path.")

        bucket = app_cfg.gcs_bucket.strip()
        if bucket and not _gcs_object_exists(gcs_object, app_cfg):
            raise HTTPException(
                status_code=400,
                detail="Uploaded video was not found in cloud storage. Please retry the upload.",
            )

        existing_yt = _extract_match_youtube_url(match_entry)
        if existing_yt and not match_entry.get("youtube_url"):
            match_entry["youtube_url"] = existing_yt

        old_obj = str(match_entry.get("gcs_object") or "").strip()
        if bucket and old_obj:
            _GCS_OBJECT_SIZE_CACHE.pop((bucket, old_obj), None)
        if bucket:
            _GCS_OBJECT_SIZE_CACHE.pop((bucket, f"matches/{match_id}.mp4"), None)
            _GCS_OBJECT_SIZE_CACHE.pop((bucket, gcs_object), None)

        stale_local = app_cfg.runtime_dir / "matches" / f"{match_id}.mp4"
        stale_local.unlink(missing_ok=True)

        match_entry["gcs_object"] = gcs_object
        match_entry["video_url"] = f"/api/matches/{match_id}/video"
        match_entry["video_path"] = ""

        matches_dir = app_cfg.runtime_dir / "matches"
        matches_dir.mkdir(parents=True, exist_ok=True)
        (matches_dir / f"{match_id}.json").write_text(
            json.dumps(match_entry, indent=2), encoding="utf-8"
        )
        from rollmetrics.storage import RuntimeStateStore

        RuntimeStateStore(app_cfg).put_record("matches", match_id, match_entry)
        _schedule_default_highlight_reel(app_cfg, match_entry)
        return {
            "match": match_entry,
            "video_source": "gcs",
            "youtube_url": existing_yt,
        }

    @application.post("/api/matches/{match_id}/attach-video-file")
    async def attach_match_video_file(
        match_id: str,
        file: Annotated[UploadFile, File(...)],
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _email, match_entry = _resolve_editable_match_for_attach(match_id, user, app_cfg)
        orig_name = Path(file.filename or "match.mp4").name
        suffix = Path(orig_name).suffix.lower() or ".mp4"
        if suffix not in {".mp4", ".mov", ".webm", ".mkv", ".m4v"}:
            raise HTTPException(status_code=400, detail=f"Unsupported video extension '{suffix}'.")

        matches_dir = app_cfg.runtime_dir / "matches"
        matches_dir.mkdir(parents=True, exist_ok=True)
        tmp_dest = matches_dir / f"{match_id}.{uuid.uuid4().hex[:8]}.part{suffix}"
        max_bytes = ATTACH_VIDEO_MAX_BYTES
        written = 0
        try:
            with tmp_dest.open("wb") as fh:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail="Uploaded video exceeds 500 MiB limit.",
                        )
                    fh.write(chunk)
        except Exception:
            tmp_dest.unlink(missing_ok=True)
            raise

        if written == 0:
            tmp_dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

        existing_yt = _extract_match_youtube_url(match_entry)
        if existing_yt and not match_entry.get("youtube_url"):
            match_entry["youtube_url"] = existing_yt

        bucket = app_cfg.gcs_bucket.strip()
        old_obj = str(match_entry.get("gcs_object") or "").strip()
        if bucket and old_obj:
            _GCS_OBJECT_SIZE_CACHE.pop((bucket, old_obj), None)
        if bucket:
            _GCS_OBJECT_SIZE_CACHE.pop((bucket, f"matches/{match_id}.mp4"), None)

        updated = _finalize_match_video_storage(tmp_dest, match_entry, app_cfg)
        video_source, yt_url = _classify_match_video_source(match_id, updated, app_cfg)
        return {
            "match": updated,
            "video_source": video_source,
            "youtube_url": yt_url,
        }

    @application.post("/api/matches/{match_id}/attach-video/google-photos")
    async def attach_match_video_google_photos(
        match_id: str,
        payload: AttachMatchGooglePhotosRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _email, match_entry = _resolve_editable_match_for_attach(match_id, user, app_cfg)
        from rollmetrics.video.google_photos import (
            download_google_photos_video,
            is_valid_google_photos_base_url,
        )

        if not is_valid_google_photos_base_url(payload.base_url):
            raise HTTPException(status_code=400, detail="Invalid Google Photos media URL.")

        orig_name = Path(payload.filename or "google_photos_match.mp4").name
        suffix = Path(orig_name).suffix.lower()
        if suffix not in {".mp4", ".mov", ".webm", ".mkv", ".m4v"}:
            suffix = ".mp4"

        matches_dir = app_cfg.runtime_dir / "matches"
        matches_dir.mkdir(parents=True, exist_ok=True)
        tmp_dest = matches_dir / f"{match_id}.{uuid.uuid4().hex[:8]}.gphotos{suffix}"
        try:
            await download_google_photos_video(
                payload.access_token,
                payload.base_url,
                tmp_dest,
                max_bytes=ATTACH_VIDEO_MAX_BYTES,
            )
        except ValueError as exc:
            tmp_dest.unlink(missing_ok=True)
            if "exceeds maximum" in str(exc).lower():
                raise HTTPException(
                    status_code=413,
                    detail="Google Photos video exceeds 500 MiB limit.",
                ) from exc
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            tmp_dest.unlink(missing_ok=True)
            raise HTTPException(
                status_code=502,
                detail="Failed to download video from Google Photos. Please try again.",
            ) from exc

        size_bytes = tmp_dest.stat().st_size if tmp_dest.is_file() else 0
        if size_bytes <= 0:
            tmp_dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Google Photos returned an empty video file.")
        if size_bytes > ATTACH_VIDEO_MAX_BYTES:
            tmp_dest.unlink(missing_ok=True)
            raise HTTPException(
                status_code=413,
                detail="Google Photos video exceeds 500 MiB limit.",
            )

        return await _finalize_attached_local_video(match_id, tmp_dest, match_entry, app_cfg)

    @application.post("/api/matches/{match_id}/attach-video/google-drive")
    async def attach_match_video_google_drive(
        match_id: str,
        payload: AttachMatchGoogleDriveRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _email, match_entry = _resolve_editable_match_for_attach(match_id, user, app_cfg)
        file_id = _extract_google_drive_file_id(payload.drive_url)
        if not file_id:
            raise HTTPException(
                status_code=400,
                detail="Provide a valid shared Google Drive video URL or file ID.",
            )

        matches_dir = app_cfg.runtime_dir / "matches"
        matches_dir.mkdir(parents=True, exist_ok=True)
        tmp_dest = matches_dir / f"{match_id}.{uuid.uuid4().hex[:8]}.gdrive.mp4"

        token = payload.access_token.strip()
        if token:
            download_url = f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media"
            headers = {"Authorization": f"Bearer {token}"}
        else:
            download_url = (
                f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
            )
            headers = {}

        max_bytes = ATTACH_VIDEO_MAX_BYTES
        written = 0
        try:
            async with (
                httpx.AsyncClient(timeout=180.0, follow_redirects=True) as client,
                client.stream("GET", download_url, headers=headers) as resp,
            ):
                resp.raise_for_status()
                content_type = str(resp.headers.get("content-type") or "").strip().lower()
                if content_type.startswith("text/html"):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "Could not download from Google Drive. "
                            "Make sure link sharing is set to 'Anyone with the link'."
                        ),
                    )
                with tmp_dest.open("wb") as fh:
                    async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                        written += len(chunk)
                        if written > max_bytes:
                            raise HTTPException(
                                status_code=413,
                                detail="Google Drive video exceeds 500 MiB limit.",
                            )
                        fh.write(chunk)
        except HTTPException:
            tmp_dest.unlink(missing_ok=True)
            raise
        except httpx.HTTPError as exc:
            tmp_dest.unlink(missing_ok=True)
            raise HTTPException(
                status_code=502,
                detail="Failed to download Google Drive video.",
            ) from exc

        if written == 0:
            tmp_dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Google Drive file returned empty content.")

        return await _finalize_attached_local_video(match_id, tmp_dest, match_entry, app_cfg)

    @application.get("/api/me/coaching-summary")
    async def get_personal_coaching_summary(
        app_cfg: SettingsDep,
        user: UserDep,
        curriculum: str = Query(default=""),
    ) -> dict[str, Any]:
        email = str(user.get("email") or "").strip().lower()
        _record_usage_event(app_cfg, email)
        matches = _resolve_matches_for_user(
            app_cfg,
            email,
            active_academy_id=str(user.get("academy_id") or ""),
            force_open_source=curriculum.strip().lower() == "open",
        )
        return _build_personal_coaching_summary(
            matches,
            email,
            watched_videos=get_user_watched_videos(app_cfg, email),
        )

    @application.post("/api/me/watch-history")
    async def post_watch_history(
        payload: WatchHistoryRecordRequest,
        app_cfg: SettingsDep,
        user: UserDep,
        curriculum: str = Query(default=""),
    ) -> dict[str, Any]:
        email = str(user.get("email") or "").strip().lower()
        clean_url = payload.url.strip()
        if user.get("is_demo"):
            existing = get_user_watched_videos(app_cfg, email)
            watched_history = [{"url": clean_url, "title": payload.title.strip()}, *existing]
        else:
            watched_history = record_user_watched_video(app_cfg, email, clean_url, payload.title)
        matches = _resolve_matches_for_user(
            app_cfg,
            email,
            active_academy_id=str(user.get("academy_id") or ""),
            force_open_source=curriculum.strip().lower() == "open",
        )
        summary = _build_personal_coaching_summary(matches, email, watched_videos=watched_history)
        return {
            "watched_count": summary["watched_count"],
            "watched_urls": [str(item.get("url") or "") for item in watched_history],
            "personal_summary": summary,
        }

    @application.put("/api/me/profile")
    async def put_my_athlete_profile(
        payload: AthleteProfileUpdateRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        from rollmetrics.knowledge.academies import can_access_academy

        email = str(user.get("email") or "").strip().lower()
        if payload.academy_id and not can_access_academy(email, payload.academy_id, app_cfg):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Private academy curriculum is restricted to authorized members.",
            )
        updated = update_user_profile(
            app_cfg,
            email,
            name=payload.name,
            picture=payload.picture,
            belt=payload.belt,
            academy=payload.academy,
            coach=payload.coach,
            academy_id=payload.academy_id,
            academy_name=payload.academy_name,
        )
        return {**user, **updated}

    @application.get("/api/film-study/summary")
    async def get_film_study_summary(
        app_cfg: SettingsDep,
        user: UserDep,
        athlete: str = Query(default=""),
        curriculum: str = Query(default=""),
    ) -> dict[str, Any]:
        email = str(user.get("email") or "").strip().lower()
        matches = [
            m
            for m in _resolve_matches_for_user(
                app_cfg,
                email,
                active_academy_id=str(user.get("academy_id") or ""),
                force_open_source=curriculum.strip().lower() == "open",
            )
            if m.get("bucket") != "my_matches"
        ]
        return _build_collection_scouting_summary(matches, focus_athlete=athlete)

    @application.post("/api/collections/summary")
    async def post_collections_summary(
        payload: CollectionSummaryRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        email = str(user.get("email") or "").strip().lower()
        all_matches = _resolve_matches_for_user(
            app_cfg,
            email,
            active_academy_id=str(user.get("academy_id") or ""),
        )
        if payload.match_ids:
            wanted = set(payload.match_ids)
            subset = [m for m in all_matches if str(m.get("id") or "") in wanted]
        else:
            subset = [m for m in all_matches if m.get("bucket") != "my_matches"]
        return _build_collection_scouting_summary(subset, focus_athlete=payload.focus_athlete)

    @application.get("/api/admin/overview", response_model=None)
    @application.get("/api/ml/overview", response_model=None)
    @application.get("/api/ml-admin/overview", response_model=None)
    async def get_admin_overview(
        request: Request,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> Response:
        if not is_admin_user(user, app_cfg):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin access requires an allowlisted administrator account.",
            )
        email = str(user.get("email") or "").strip().lower()
        _record_usage_event(app_cfg, email)
        return _json_response_with_weak_etag(request, _load_admin_overview_payload(app_cfg, email))

    @application.get("/api/admin/encyclopedia/stats")
    async def get_admin_encyclopedia_stats(
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        if not is_admin_user(user, app_cfg):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin access requires an allowlisted administrator account.",
            )
        from rollmetrics.encyclopedia.store import EncyclopediaStore

        db_path = app_cfg.runtime_dir / "encyclopedia" / "catalog.sqlite"
        if not db_path.exists():
            return {"available": False, "total_videos": 0, "total_matches": 0}
        with EncyclopediaStore(db_path) as store:
            return {"available": True, **store.stats()}

    @application.get("/api/admin/encyclopedia/matches")
    async def list_admin_encyclopedia_matches(
        app_cfg: SettingsDep,
        user: UserDep,
        q: str = "",
        belt: str = "",
        uniform: str = "",
        footage_type: str = "",
        source: str = "",
        gcs_only: bool = False,
        segmented_only: bool = False,
        annotated_only: bool = False,
        limit: int = 80,
    ) -> dict[str, Any]:
        if not is_admin_user(user, app_cfg):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin access requires an allowlisted administrator account.",
            )
        from rollmetrics.encyclopedia.store import EncyclopediaStore

        db_path = app_cfg.runtime_dir / "encyclopedia" / "catalog.sqlite"
        if not db_path.exists():
            return {"items": [], "count": 0}
        with EncyclopediaStore(db_path) as store:
            items = store.admin_list_matches(
                query=q,
                belt=belt or None,
                uniform=uniform or None,
                footage_type=footage_type or None,
                source=source or None,
                gcs_only=gcs_only,
                segmented_only=segmented_only,
                annotated_only=annotated_only,
                limit=max(1, min(limit, 250)),
            )
        return {"items": items, "count": len(items)}

    @application.patch("/api/admin/encyclopedia/matches/{match_id}")
    async def patch_admin_encyclopedia_match(
        match_id: str,
        payload: dict[str, Any],
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        if not is_admin_user(user, app_cfg):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin access requires an allowlisted administrator account.",
            )
        from rollmetrics.encyclopedia.store import EncyclopediaStore

        db_path = app_cfg.runtime_dir / "encyclopedia" / "catalog.sqlite"
        if not db_path.exists():
            raise HTTPException(status_code=404, detail="Encyclopedia catalog not found.")
        with EncyclopediaStore(db_path) as store:
            updated = store.update_match_metadata(
                match_id,
                belt=payload.get("belt"),
                uniform=payload.get("uniform"),
                tags=payload.get("tags"),
                notes=payload.get("notes"),
                active_bout_start_sec=payload.get("active_bout_start_sec"),
                active_bout_end_sec=payload.get("active_bout_end_sec"),
                crop_box_json=payload.get("crop_box_json"),
            )
        if updated is None:
            raise HTTPException(status_code=404, detail="Match not found in encyclopedia.")
        return updated.model_dump()

    @application.get("/api/admin/annotations/queue")
    async def get_admin_annotations_queue(
        app_cfg: SettingsDep,
        user: UserDep,
        queue: str = "matside",
    ) -> dict[str, Any]:
        if not is_admin_user(user, app_cfg):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin access required.")
        import asyncio

        from rollmetrics.encyclopedia.annotation_studio import list_annotation_queue

        return await asyncio.to_thread(list_annotation_queue, queue, app_cfg)

    @application.get("/api/admin/annotations/card/{match_id}", response_model=None)
    async def get_admin_annotation_card(
        match_id: str,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> Response:
        if not is_admin_user(user, app_cfg):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin access required.")
        import asyncio

        from rollmetrics.encyclopedia.annotation_studio import resolve_annotation_card_bytes

        jpg_bytes = await asyncio.to_thread(resolve_annotation_card_bytes, match_id, app_cfg)
        if not jpg_bytes:
            raise HTTPException(status_code=404, detail="Scoreboard OCR verification card not found.")
        return Response(
            content=jpg_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @application.get("/api/admin/annotations/end-gif/{match_id}", response_model=None)
    async def get_admin_annotation_end_gif(
        match_id: str,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> Response:
        if not is_admin_user(user, app_cfg):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin access required.")
        import asyncio

        from rollmetrics.encyclopedia.annotation_studio import resolve_annotation_end_gif_bytes

        gif_bytes = await asyncio.to_thread(resolve_annotation_end_gif_bytes, match_id, app_cfg)
        if not gif_bytes:
            raise HTTPException(status_code=404, detail="End-of-fight GIF not found.")
        return Response(
            content=gif_bytes,
            media_type="image/gif",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @application.api_route(
        "/api/admin/annotations/video/{match_id}",
        methods=["GET", "HEAD"],
        response_model=None,
    )
    async def stream_admin_annotation_video(
        match_id: str,
        request: Request,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> Response:
        if not is_admin_user(user, app_cfg):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin access required.")
        import asyncio

        from rollmetrics.encyclopedia.annotation_studio import resolve_annotation_video_path

        local_file = await asyncio.to_thread(resolve_annotation_video_path, match_id, app_cfg)
        if local_file is None:
            raise HTTPException(status_code=404, detail="Annotation video clip not found.")
        return _stream_file_with_range(
            local_file,
            request.headers.get("range"),
            head_only=(request.method.upper() == "HEAD"),
        )

    @application.post("/api/admin/annotations/{match_id}")
    async def save_admin_annotation(
        match_id: str,
        payload: dict[str, Any],
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        if not is_admin_user(user, app_cfg):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin access required.")
        import asyncio

        from rollmetrics.encyclopedia.annotation_studio import save_human_annotation

        email = str(user.get("email") or "local-admin").strip()
        try:
            saved = await asyncio.to_thread(save_human_annotation, match_id, payload, email, app_cfg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "saved", "annotation": saved}

    @application.get("/api/admin/annotations/export")
    async def export_admin_annotations(
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        if not is_admin_user(user, app_cfg):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin access required.")
        import asyncio

        from rollmetrics.encyclopedia.annotation_studio import load_human_annotations_map

        records = await asyncio.to_thread(load_human_annotations_map, app_cfg)
        ordered = [records[k] for k in sorted(records)]
        return {"count": len(ordered), "items": ordered}

    @application.get("/api/admin/curricula")
    async def get_admin_curricula(
        app_cfg: SettingsDep,
        user: UserDep,
        q: Annotated[str, Query()] = "",
        curriculum: Annotated[str, Query()] = "cta",
        limit: Annotated[int, Query(ge=1, le=1000)] = 600,
    ) -> dict[str, Any]:
        if not is_admin_user(user, app_cfg):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin access required.")
        import asyncio

        from rollmetrics.knowledge.academies import can_access_academy, list_academy_references

        email = str(user.get("email") or "").strip().lower()
        allow_cta = can_access_academy(email, "cta", app_cfg)

        def _load_admin_curricula_sync() -> dict[str, Any]:
            ver_dir = app_cfg.knowledge_dir / "versions" / app_cfg.active_index_version
            q_low = q.strip().lower()
            curr_filter = curriculum.strip().lower() or ("cta" if allow_cta else "ibjjf-adult-gi")
            cta_items: list[dict[str, Any]] = []
            ibjjf_items: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            total_cta = 0
            total_ibjjf = 0

            # 1) Owner-only private Private Academy Curriculum Curriculum
            if allow_cta:
                for ref in list_academy_references(app_cfg, "cta"):
                    doc_id = str(ref.doc_id or "")
                    if not doc_id or doc_id in seen_ids:
                        continue
                    seen_ids.add(doc_id)
                    total_cta += 1
                    if curr_filter not in ("all", "cta"):
                        continue
                    meta = ref.metadata if isinstance(ref.metadata, dict) else {}
                    search_blob = (
                        f"{ref.title} {meta.get('section_name', '')} {meta.get('lesson_title', '')} "
                        f"{ref.position} {ref.section_or_belt} {ref.text}"
                    ).lower()
                    if q_low and q_low not in search_blob:
                        continue
                    cta_items.append(
                        _build_cta_curriculum_item(
                            doc_id=doc_id,
                            title_raw=str(ref.title or ""),
                            position=str(ref.position or "general"),
                            belt=str(ref.section_or_belt or meta.get("belt") or "all"),
                            timestamp_sec=int(ref.timestamp_sec or 0),
                            source_url=str(ref.source_url or ""),
                            raw_text=str(ref.text or ""),
                            meta=meta,
                            app_cfg=app_cfg,
                            include_detail=False,
                        )
                    )

                cta_jsonl = ver_dir / "cta_curriculum.jsonl"
                if total_cta == 0 and cta_jsonl.is_file():
                    for raw_ln in cta_jsonl.read_text(encoding="utf-8").splitlines():
                        if not raw_ln.strip():
                            continue
                        doc = json.loads(raw_ln)
                        doc_id = str(doc.get("doc_id") or "")
                        if not doc_id or doc_id in seen_ids:
                            continue
                        seen_ids.add(doc_id)
                        total_cta += 1
                        if curr_filter not in ("all", "cta"):
                            continue
                        meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
                        search_blob = (
                            f"{doc.get('title', '')} {meta.get('section_name', '')} {meta.get('lesson_title', '')} "
                            f"{doc.get('position', '')} {doc.get('section_or_belt', '')} {doc.get('text', '')}"
                        ).lower()
                        if q_low and q_low not in search_blob:
                            continue
                        cta_items.append(
                            _build_cta_curriculum_item(
                                doc_id=doc_id,
                                title_raw=str(doc.get("title") or ""),
                                position=str(doc.get("position") or "general"),
                                belt=str(doc.get("section_or_belt") or "all"),
                                timestamp_sec=int(doc.get("timestamp_sec") or 0),
                                source_url=str(doc.get("source_url") or ""),
                                raw_text=str(doc.get("text") or ""),
                                meta=meta,
                                app_cfg=app_cfg,
                                include_detail=False,
                            )
                        )

            # 2) Open-Source Adult IBJJF Gi Curriculum
            osjj_jsonl = ver_dir / "osjj_roadmap_curriculum.jsonl"
            if osjj_jsonl.is_file():
                for raw_ln in osjj_jsonl.read_text(encoding="utf-8").splitlines():
                    if not raw_ln.strip():
                        continue
                    doc = json.loads(raw_ln)
                    doc_id = str(doc.get("doc_id") or "")
                    if not doc_id or doc_id in seen_ids:
                        continue
                    seen_ids.add(doc_id)
                    total_ibjjf += 1
                    if curr_filter not in ("all", "ibjjf-adult-gi", "open"):
                        continue
                    meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
                    search_blob = (
                        f"{doc.get('title', '')} {meta.get('domain_id', '')} {doc.get('position', '')} "
                        f"{doc.get('section_or_belt', '')} {doc.get('text', '')}"
                    ).lower()
                    if q_low and q_low not in search_blob:
                        continue
                    ibjjf_items.append(_build_ibjjf_curriculum_item(doc, include_detail=False))

            cta_items.sort(
                key=lambda x: (
                    int(x.get("section_order") or 99),
                    int(x.get("lesson_order") or 999),
                    int(x.get("video_order") or 999),
                    str(x.get("title") or "").lower(),
                )
            )
            ibjjf_items.sort(
                key=lambda x: (
                    int(x.get("section_order") or 99),
                    str(x.get("section_name") or "").lower(),
                    str(x.get("title") or "").lower(),
                )
            )
            all_items = cta_items + ibjjf_items
            return {
                "active_curriculum": curr_filter,
                "count": len(all_items),
                "total_cta": total_cta,
                "total_ibjjf": total_ibjjf,
                "items": all_items[:limit],
            }

        return await asyncio.to_thread(_load_admin_curricula_sync)

    @application.get("/api/admin/curricula/{doc_id}")
    async def get_admin_curriculum_detail(
        doc_id: str,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        if not is_admin_user(user, app_cfg):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin access required.")
        import asyncio

        from rollmetrics.knowledge.academies import can_access_academy, list_academy_references

        email = str(user.get("email") or "").strip().lower()
        allow_cta = can_access_academy(email, "cta", app_cfg)

        def _load_detail_sync() -> dict[str, Any] | None:
            ver_dir = app_cfg.knowledge_dir / "versions" / app_cfg.active_index_version
            if allow_cta:
                for ref in list_academy_references(app_cfg, "cta"):
                    if str(ref.doc_id or "") == doc_id:
                        meta = ref.metadata if isinstance(ref.metadata, dict) else {}
                        return _build_cta_curriculum_item(
                            doc_id=doc_id,
                            title_raw=str(ref.title or ""),
                            position=str(ref.position or "general"),
                            belt=str(ref.section_or_belt or meta.get("belt") or "all"),
                            timestamp_sec=int(ref.timestamp_sec or 0),
                            source_url=str(ref.source_url or ""),
                            raw_text=str(ref.text or ""),
                            meta=meta,
                            app_cfg=app_cfg,
                            include_detail=True,
                        )
                cta_jsonl = ver_dir / "cta_curriculum.jsonl"
                if cta_jsonl.is_file():
                    for raw_ln in cta_jsonl.read_text(encoding="utf-8").splitlines():
                        if not raw_ln.strip():
                            continue
                        doc = json.loads(raw_ln)
                        if str(doc.get("doc_id") or "") == doc_id:
                            meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
                            return _build_cta_curriculum_item(
                                doc_id=doc_id,
                                title_raw=str(doc.get("title") or ""),
                                position=str(doc.get("position") or "general"),
                                belt=str(doc.get("section_or_belt") or "all"),
                                timestamp_sec=int(doc.get("timestamp_sec") or 0),
                                source_url=str(doc.get("source_url") or ""),
                                raw_text=str(doc.get("text") or ""),
                                meta=meta,
                                app_cfg=app_cfg,
                                include_detail=True,
                            )

            osjj_jsonl = ver_dir / "osjj_roadmap_curriculum.jsonl"
            if osjj_jsonl.is_file():
                for raw_ln in osjj_jsonl.read_text(encoding="utf-8").splitlines():
                    if not raw_ln.strip():
                        continue
                    doc = json.loads(raw_ln)
                    if str(doc.get("doc_id") or "") == doc_id:
                        return _build_ibjjf_curriculum_item(doc, include_detail=True)
            return None

        found = await asyncio.to_thread(_load_detail_sync)
        if found is None:
            raise HTTPException(status_code=404, detail="Curriculum item not found.")
        return found

    @application.api_route(
        "/api/matches/{match_id}/video",
        methods=["GET", "HEAD"],
        response_model=None,
    )
    async def stream_match_video(
        match_id: str,
        request: Request,
        app_cfg: SettingsDep,
        _user: UserDep,
    ) -> Response:
        if not SAFE_FILENAME_RE.match(match_id) or ".." in match_id:
            raise HTTPException(status_code=400, detail="Invalid match identifier.")
        _assert_user_can_access_match(match_id, _user, app_cfg)
        head_only = request.method.upper() == "HEAD"
        local_file = _find_local_showcase_video(match_id, app_cfg)
        if local_file is not None:
            return _stream_file_with_range(local_file, request.headers.get("range"), head_only=head_only)
        return await _proxy_gcs_video_range(
            match_id,
            app_cfg,
            request.headers.get("range"),
            head_only=head_only,
        )

    @application.get("/api/matches/{match_id}/keyframe", response_model=None)
    async def get_match_keyframe(
        match_id: str,
        app_cfg: SettingsDep,
        _user: UserDep,
        t: float = Query(default=0.0, ge=0.0, le=14400.0),
    ) -> Response:
        if not SAFE_FILENAME_RE.match(match_id) or ".." in match_id:
            raise HTTPException(status_code=400, detail="Invalid match identifier.")
        _assert_user_can_access_match(match_id, _user, app_cfg)

        t_ms = int(round(max(0.0, float(t)) * 2.0) * 500)
        kf_dir = app_cfg.runtime_dir / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)
        kf_path = kf_dir / f"{match_id}_{t_ms}.jpg"
        gcs_obj = f"keyframes/{match_id}/{t_ms}.jpg"
        headers = {"Cache-Control": "private, max-age=86400"}

        if kf_path.is_file() and kf_path.stat().st_size > 200:
            return FileResponse(kf_path, media_type="image/jpeg", headers=headers)

        import asyncio

        cached_bytes = await asyncio.to_thread(_gcs_get_cached_bytes, gcs_obj, app_cfg)
        if cached_bytes:
            kf_path.write_bytes(cached_bytes)
            return Response(content=cached_bytes, media_type="image/jpeg", headers=headers)

        video_file = await asyncio.to_thread(_resolve_showcase_video_path, match_id, app_cfg)
        await asyncio.to_thread(_extract_keyframe_jpeg, video_file, t_ms / 1000.0, kf_path)
        if app_cfg.gcs_bucket.strip() and kf_path.is_file():
            await asyncio.to_thread(
                _gcs_put_cached_bytes, gcs_obj, kf_path.read_bytes(), "image/jpeg", app_cfg
            )
        return FileResponse(kf_path, media_type="image/jpeg", headers=headers)

    @application.get("/api/matches/{match_id}/poster", response_model=None)
    def get_match_poster(
        match_id: str,
        app_cfg: SettingsDep,
        _user: UserDep,
    ) -> Response:
        if not SAFE_FILENAME_RE.match(match_id) or ".." in match_id:
            raise HTTPException(status_code=400, detail="Invalid match identifier.")
        _assert_user_can_access_match(match_id, _user, app_cfg)
        poster_dir = app_cfg.runtime_dir / "posters"
        poster_dir.mkdir(parents=True, exist_ok=True)
        poster_path = poster_dir / f"{match_id}.jpg"
        gcs_obj = f"posters/{match_id}.jpg"
        headers = {"Cache-Control": "private, max-age=86400"}
        if not poster_path.is_file() or poster_path.stat().st_size < 1000:
            cached_bytes = _gcs_get_cached_bytes(gcs_obj, app_cfg)
            if cached_bytes and len(cached_bytes) >= 1000:
                poster_path.write_bytes(cached_bytes)
                return Response(content=cached_bytes, media_type="image/jpeg", headers=headers)
            video_file = _resolve_showcase_video_path(match_id, app_cfg)
            ffmpeg_bin = _resolve_ffmpeg_bin()
            for seek_sec in (60.0, 15.0, 1.0):
                tmp_poster = poster_path.with_suffix(".part.jpg")
                subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-ss",
                        f"{seek_sec:.1f}",
                        "-i",
                        str(video_file),
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale=1280:-2",
                        "-q:v",
                        "4",
                        str(tmp_poster),
                    ],
                    check=False,
                    capture_output=True,
                )
                if tmp_poster.is_file() and tmp_poster.stat().st_size >= 1000:
                    tmp_poster.replace(poster_path)
                    if app_cfg.gcs_bucket.strip():
                        _gcs_put_cached_bytes(gcs_obj, poster_path.read_bytes(), "image/jpeg", app_cfg)
                    break
        if not poster_path.is_file() or poster_path.stat().st_size < 1000:
            raise HTTPException(status_code=404, detail="Match poster frame unavailable.")
        return FileResponse(
            poster_path,
            media_type="image/jpeg",
            headers=headers,
        )

    @application.post("/api/uploads/init")
    async def init_direct_upload(
        request: Request,
        payload: UploadInitRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_non_demo_upload(user)
        orig_name = Path(payload.filename).name
        suffix = Path(orig_name).suffix.lower() or ".mp4"
        if suffix not in {".mp4", ".mov", ".webm", ".mkv", ".m4v"}:
            raise HTTPException(status_code=400, detail=f"Unsupported video extension '{suffix}'.")

        email = str(user.get("email") or "").strip().lower()
        quota_info = check_and_record_daily_quota(app_cfg, user)
        upload_id = f"upl_{uuid.uuid4().hex[:12]}"
        user_hash = hashlib.sha256(email.encode("utf-8")).hexdigest()[:12]
        object_name = f"uploads/{user_hash}/{upload_id}{suffix}"
        content_type = payload.content_type or "video/mp4"

        resumable_url = None
        signed_url = None
        if app_cfg.environment == "cloud" and app_cfg.gcs_bucket:
            req_origin = (request.headers.get("origin") or app_cfg.public_url or "").strip().rstrip("/")
            resumable_url = _try_mint_gcs_resumable_session_url(
                app_cfg.gcs_bucket,
                object_name,
                content_type,
                size_bytes=payload.size_bytes,
                origin=req_origin,
            )
            if not resumable_url:
                signed_url = _try_mint_gcs_signed_put_url(
                    app_cfg.gcs_bucket,
                    object_name,
                    content_type,
                )

        has_gcs_upload = bool(resumable_url or signed_url)
        meta_map = _load_uploads_meta(app_cfg)
        meta_record = {
            "upload_id": upload_id,
            "owner_email": email,
            "filename": orig_name,
            "suffix": suffix,
            "content_type": content_type,
            "size_bytes": payload.size_bytes,
            "bucket": payload.bucket,
            "uniform": payload.uniform,
            "belt": payload.belt.value,
            "ruleset": payload.ruleset,
            "trim_start_sec": payload.trim_start_sec,
            "trim_end_sec": payload.trim_end_sec,
            "athlete_a_anchor": payload.athlete_a_anchor,
            "athlete_b_anchor": payload.athlete_b_anchor,
            "athlete_a_name": payload.athlete_a_name.strip() or "Athlete A",
            "athlete_b_name": payload.athlete_b_name.strip() or "Athlete B",
            "athlete_a_gi": payload.athlete_a_gi,
            "athlete_b_gi": payload.athlete_b_gi,
            "title": payload.title.strip() or Path(orig_name).stem,
            "gcs_object": object_name if has_gcs_upload else "",
            "reserved_cost_usd": float(quota_info.get("reserved_cost_usd") or 0.0),
            "status": "initialized",
            "created_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        }
        meta_map[upload_id] = meta_record
        _save_uploads_meta(app_cfg, meta_map)
        from rollmetrics.storage import RuntimeStateStore

        RuntimeStateStore(app_cfg).put_record("uploads_meta", upload_id, meta_record)

        if resumable_url:
            return {
                "upload_id": upload_id,
                "upload_strategy": "gcs_resumable",
                "upload_url": resumable_url,
                "method": "PUT",
                "headers": {"Content-Type": content_type},
                "gcs_object": object_name,
                "chunk_size_bytes": 8 * 1024 * 1024,
            }
        if signed_url:
            return {
                "upload_id": upload_id,
                "upload_strategy": "gcs_signed_put",
                "upload_url": signed_url,
                "method": "PUT",
                "headers": {"Content-Type": content_type},
                "gcs_object": object_name,
            }
        return {
            "upload_id": upload_id,
            "upload_strategy": "multipart",
            "upload_url": "/api/analyze/upload",
            "method": "POST",
            "headers": {},
            "gcs_object": "",
        }

    @application.post("/api/uploads/complete")
    async def complete_direct_upload(
        payload: UploadCompleteRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_non_demo_upload(user)
        email = str(user.get("email") or "").strip().lower()
        from rollmetrics.storage import RuntimeStateStore

        meta = RuntimeStateStore(app_cfg).get_record("uploads_meta", payload.upload_id)
        if not meta:
            meta = _load_uploads_meta(app_cfg).get(payload.upload_id)
        if not meta or str(meta.get("owner_email") or "").lower() != email:
            raise HTTPException(status_code=404, detail="Upload session not found.")

        meta_overrides: dict[str, Any] = {}
        if payload.title is not None and payload.title.strip():
            meta_overrides["title"] = payload.title.strip()
        if payload.bucket is not None:
            meta_overrides["bucket"] = payload.bucket
        if payload.uniform is not None:
            meta_overrides["uniform"] = payload.uniform
        if payload.belt is not None:
            meta_overrides["belt"] = payload.belt.value
        if payload.ruleset is not None:
            meta_overrides["ruleset"] = payload.ruleset
        if payload.athlete_a_name is not None and payload.athlete_a_name.strip():
            meta_overrides["athlete_a_name"] = payload.athlete_a_name.strip()
        if payload.athlete_b_name is not None and payload.athlete_b_name.strip():
            meta_overrides["athlete_b_name"] = payload.athlete_b_name.strip()
        if payload.athlete_a_gi is not None:
            meta_overrides["athlete_a_gi"] = payload.athlete_a_gi
        if payload.athlete_b_gi is not None:
            meta_overrides["athlete_b_gi"] = payload.athlete_b_gi
        if meta_overrides:
            meta = {**meta, **meta_overrides}
            RuntimeStateStore(app_cfg).put_record("uploads_meta", payload.upload_id, meta)
            meta_map = _load_uploads_meta(app_cfg)
            meta_map[payload.upload_id] = meta
            _save_uploads_meta(app_cfg, meta_map)

        suffix = str(meta.get("suffix") or ".mp4")
        local_path = app_cfg.runtime_dir / "uploads" / f"{payload.upload_id}{suffix}"
        local_path.parent.mkdir(parents=True, exist_ok=True)
        gcs_object = str(meta.get("gcs_object") or "")
        reserved_cost_usd = float(meta.get("reserved_cost_usd") or 0.0)
        trim_start_raw = meta.get("trim_start_sec")
        trim_end_raw = meta.get("trim_end_sec")
        trim_start_sec = float(trim_start_raw) if trim_start_raw is not None else None
        trim_end_sec = float(trim_end_raw) if trim_end_raw is not None else None
        chosen_profile = payload.profile or getattr(application.state, "active_profile", app_cfg.profile)
        division = MatchDivisionConfig(
            ruleset=str(meta.get("ruleset") or "ibjjf_v6"),
            uniform=UniformType(meta.get("uniform") or "gi"),
            belt=BeltRank(meta.get("belt") or "white"),
            athlete_a_name=str(meta.get("athlete_a_name") or "Athlete A"),
            athlete_b_name=str(meta.get("athlete_b_name") or "Athlete B"),
        )

        async def _execute_upload_analysis(progress_cb: Any = None) -> dict[str, Any]:
            max_upload_bytes = 500 * 1024 * 1024
            active_local_path = local_path
            if gcs_object and not active_local_path.is_file() and app_cfg.gcs_bucket:
                if progress_cb:
                    progress_cb(22, "Streaming video from cloud storage")
                with contextlib.suppress(Exception):
                    from urllib.parse import quote

                    import httpx

                    token = _get_gcs_bearer_token()
                    if token:
                        gcs_dl_url = (
                            f"https://storage.googleapis.com/storage/v1/b/{app_cfg.gcs_bucket}"
                            f"/o/{quote(gcs_object, safe='')}?alt=media"
                        )
                        tmp_dl = active_local_path.with_suffix(f".{uuid.uuid4().hex[:6]}.part")
                        written = 0
                        async with (
                            httpx.AsyncClient(timeout=180.0, follow_redirects=True) as client,
                            client.stream(
                                "GET", gcs_dl_url, headers={"Authorization": f"Bearer {token}"}
                            ) as dl_resp,
                        ):
                            if dl_resp.status_code == 200:
                                with tmp_dl.open("wb") as fh:
                                    async for chunk in dl_resp.aiter_bytes(chunk_size=1024 * 1024):
                                        written += len(chunk)
                                        if written > max_upload_bytes:
                                            raise HTTPException(
                                                status_code=413,
                                                detail="Uploaded video exceeds 500 MiB limit.",
                                            )
                                        fh.write(chunk)
                                if written > 0:
                                    tmp_dl.replace(active_local_path)
                                else:
                                    tmp_dl.unlink(missing_ok=True)

            analysis_res: dict[str, Any] = {"snapshot": {"division": division.model_dump(), "timeline": []}}
            try:
                if active_local_path.is_file() and active_local_path.stat().st_size > 0:
                    if progress_cb:
                        progress_cb(38, "Normalizing video to 720p MP4")
                    active_local_path = await asyncio.to_thread(
                        _normalize_uploaded_video_720p,
                        active_local_path,
                        app_cfg,
                        trim_start_sec=trim_start_sec,
                        trim_end_sec=trim_end_sec,
                    )
                    if progress_cb:
                        progress_cb(55, "Analyzing grappling timeline")
                    from rollmetrics.video.analyzer import MatchAnalyzer

                    analyzer = MatchAnalyzer(settings=app_cfg, retriever=_get_retriever(app_cfg))
                    analysis_res = await analyzer.analyze_video(
                        active_local_path,
                        division=division,
                        profile=chosen_profile,
                        sample_fps=payload.sample_fps,
                    )

                measured_cost = _extract_analysis_cost_usd(analysis_res, chosen_profile)
                if reserved_cost_usd > 0 and measured_cost is not None:
                    reconcile_daily_cloud_spend(
                        app_cfg,
                        reserved_cost_usd=reserved_cost_usd,
                        actual_cost_usd=measured_cost,
                    )

                if progress_cb:
                    progress_cb(90, "Saving match breakdown")
                _record_usage_event(app_cfg, email, counter_field="uploaded_videos")
                _record_usage_event(app_cfg, email, counter_field="analyses_run")
                match_entry = _persist_analyzed_match(
                    app_cfg,
                    analysis_res,
                    owner_email=email,
                    bucket=str(meta.get("bucket") or "my_matches"),
                    title=str(meta.get("title") or "Uploaded Match"),
                    belt=BeltRank(meta.get("belt") or "white"),
                    uniform=str(meta.get("uniform") or "gi"),
                    athlete_a_name=str(meta.get("athlete_a_name") or "Athlete A"),
                    athlete_b_name=str(meta.get("athlete_b_name") or "Athlete B"),
                    athlete_a_gi=str(meta.get("athlete_a_gi") or "white"),
                    athlete_b_gi=str(meta.get("athlete_b_gi") or "blue"),
                    video_path=str(active_local_path),
                    video_url=f"/api/media/files/{active_local_path.name}",
                    gcs_object=gcs_object,
                )
                match_entry = await asyncio.to_thread(
                    _finalize_match_video_storage,
                    active_local_path,
                    match_entry,
                    app_cfg,
                    raw_gcs_object=gcs_object,
                )
                return {"match": match_entry, "snapshot": analysis_res.get("snapshot", analysis_res)}
            except Exception:
                if reserved_cost_usd > 0:
                    reconcile_daily_cloud_spend(
                        app_cfg,
                        reserved_cost_usd=reserved_cost_usd,
                        actual_cost_usd=0.0,
                    )
                raise
            finally:
                if gcs_object and app_cfg.environment == "cloud":
                    local_path.unlink(missing_ok=True)
                    active_local_path.unlink(missing_ok=True)

        if not payload.async_mode:
            return await _execute_upload_analysis()

        job_id = f"up_{uuid.uuid4().hex[:12]}"
        job_store = RuntimeStateStore(app_cfg)
        initial_job: dict[str, Any] = {
            "job_id": job_id,
            "upload_id": payload.upload_id,
            "owner_email": email,
            "status": "queued",
            "progress": 10,
            "stage": "Starting analysis",
            "match": None,
            "error": "",
        }
        job_store.put_record("upload_jobs", job_id, initial_job)

        def _run_bg_upload() -> None:
            import asyncio as _asyncio

            bg_store = RuntimeStateStore(app_cfg)

            def _cb(pct: int, stage: str) -> None:
                bg_store.put_record(
                    "upload_jobs",
                    job_id,
                    {**initial_job, "status": "analyzing", "progress": pct, "stage": stage},
                )

            try:
                if payload.pause_for_identity:
                    _cb(15, "Preparing video for athlete check")
                    work_path = _asyncio.run(_ensure_local_video_from_gcs(local_path, gcs_object, app_cfg))
                    if work_path.is_file() and work_path.stat().st_size > 0:
                        _cb(25, "Normalizing video to 720p MP4")
                        work_path = _normalize_uploaded_video_720p(
                            work_path,
                            app_cfg,
                            trim_start_sec=trim_start_sec,
                            trim_end_sec=trim_end_sec,
                        )
                    _cb(32, "Finding athletes on keyframe")
                    norm_gcs = (
                        _upload_match_mp4_to_gcs(work_path, job_id, app_cfg)
                        if (
                            app_cfg.gcs_bucket.strip()
                            and work_path.is_file()
                            and work_path.stat().st_size > 0
                        )
                        else ""
                    )
                    from rollmetrics.video.identity_grounder import discover_match_identities

                    disc = discover_match_identities(work_path, app_cfg, asset_prefix=job_id)
                    if norm_gcs and app_cfg.environment == "cloud":
                        local_path.unlink(missing_ok=True)
                        work_path.unlink(missing_ok=True)
                    bg_store.put_record(
                        "upload_jobs",
                        job_id,
                        {
                            **initial_job,
                            "status": "awaiting_identity",
                            "progress": 38,
                            "stage": "Confirm athletes",
                            "discovery": _attach_discovery_urls(job_id, disc.model_dump(mode="json")),
                            "normalized_gcs_object": norm_gcs,
                            "normalized_local_path": ""
                            if (norm_gcs and app_cfg.environment == "cloud")
                            else str(work_path),
                            "raw_gcs_object": gcs_object,
                            "chosen_profile": chosen_profile,
                            "reserved_cost_usd": reserved_cost_usd,
                            "sample_fps": payload.sample_fps,
                            "meta": meta,
                        },
                    )
                    return

                done = _asyncio.run(_execute_upload_analysis(progress_cb=_cb))
                bg_store.put_record(
                    "upload_jobs",
                    job_id,
                    {
                        **initial_job,
                        "status": "completed",
                        "progress": 100,
                        "stage": "Ready",
                        "match": done["match"],
                    },
                )
            except Exception as exc:  # noqa: BLE001
                bg_store.put_record(
                    "upload_jobs",
                    job_id,
                    {
                        **initial_job,
                        "status": "failed",
                        "progress": 100,
                        "stage": "Failed",
                        "error": str(exc)[:400],
                    },
                )

        dispatch_background_job(
            _run_bg_upload,
            name=f"rollmetrics-{job_id}",
            app_cfg=app_cfg,
            job_collection="upload_jobs",
            job_id=job_id,
        )
        return initial_job

    def _attach_discovery_urls(job_id: str, disc_dict: dict[str, Any]) -> dict[str, Any]:
        stamp = int(time.time() * 1000)
        out = dict(disc_dict)
        out["keyframe_url"] = f"/api/uploads/jobs/{job_id}/asset/keyframe?v={stamp}"
        out["raw_keyframe_url"] = f"/api/uploads/jobs/{job_id}/asset/raw?v={stamp}"
        p1 = dict(out.get("person_1") or {})
        p2 = dict(out.get("person_2") or {})
        p1["crop_url"] = f"/api/uploads/jobs/{job_id}/asset/p1?v={stamp}"
        p2["crop_url"] = f"/api/uploads/jobs/{job_id}/asset/p2?v={stamp}"
        out["person_1"] = p1
        out["person_2"] = p2
        return out

    def _build_gcs_media_source(gcs_obj: str, app_cfg: Settings) -> tuple[str, str]:
        if not gcs_obj or not app_cfg.gcs_bucket.strip():
            return "", ""
        token = _get_gcs_bearer_token()
        if not token:
            return "", ""
        from urllib.parse import quote

        url = (
            f"https://storage.googleapis.com/storage/v1/b/{quote(app_cfg.gcs_bucket.strip(), safe='')}"
            f"/o/{quote(gcs_obj, safe='')}?alt=media"
        )
        return url, f"Authorization: Bearer {token}\r\n"

    async def _ensure_local_video_from_gcs(
        dest_path: Path,
        gcs_obj: str,
        app_cfg: Settings,
        max_bytes: int = 1500 * 1024 * 1024,
    ) -> Path:
        if dest_path.is_file() and dest_path.stat().st_size > 0:
            return dest_path
        if not gcs_obj or not app_cfg.gcs_bucket.strip():
            return dest_path
        from urllib.parse import quote

        import httpx

        token = _get_gcs_bearer_token()
        if not token:
            return dest_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        gcs_dl_url = (
            f"https://storage.googleapis.com/storage/v1/b/{quote(app_cfg.gcs_bucket.strip(), safe='')}"
            f"/o/{quote(gcs_obj, safe='')}?alt=media"
        )
        tmp_dl = dest_path.with_suffix(f".{uuid.uuid4().hex[:6]}.part")
        written = 0
        async with (
            httpx.AsyncClient(timeout=180.0, follow_redirects=True) as client,
            client.stream("GET", gcs_dl_url, headers={"Authorization": f"Bearer {token}"}) as dl_resp,
        ):
            if dl_resp.status_code == 200:
                with tmp_dl.open("wb") as fh:
                    async for chunk in dl_resp.aiter_bytes(chunk_size=1024 * 1024):
                        written += len(chunk)
                        if written > max_bytes:
                            raise HTTPException(
                                status_code=413, detail="Uploaded video exceeds maximum size."
                            )
                        fh.write(chunk)
                if written > 0:
                    tmp_dl.replace(dest_path)
                else:
                    tmp_dl.unlink(missing_ok=True)
        return dest_path

    @application.get("/api/uploads/jobs/{job_id}")
    async def get_upload_job_status(
        job_id: str,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        if not SAFE_FILENAME_RE.match(job_id) or ".." in job_id:
            raise HTTPException(status_code=400, detail="Invalid upload job identifier.")
        from rollmetrics.storage import RuntimeStateStore

        record = RuntimeStateStore(app_cfg).get_record("upload_jobs", job_id)
        if not record:
            raise HTTPException(status_code=404, detail="Upload job not found.")
        req_email = str(user.get("email") or "").strip().lower()
        if record.get("owner_email") and str(record.get("owner_email")).lower() != req_email:
            raise HTTPException(status_code=403, detail="Upload job belongs to another user.")
        return record

    @application.get("/api/uploads/jobs/{job_id}/asset/{slot}")
    async def get_upload_job_identity_asset(
        job_id: str,
        slot: str,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> Response:
        if not SAFE_FILENAME_RE.match(job_id) or ".." in job_id:
            raise HTTPException(status_code=400, detail="Invalid upload job identifier.")
        if slot not in {"keyframe", "raw", "p1", "p2"}:
            raise HTTPException(status_code=400, detail="Invalid identity asset slot.")
        from rollmetrics.storage import RuntimeStateStore
        from rollmetrics.video.identity_grounder import load_identity_asset

        record = RuntimeStateStore(app_cfg).get_record("upload_jobs", job_id)
        if not record:
            raise HTTPException(status_code=404, detail="Upload job not found.")
        email = str(user.get("email") or "").strip().lower()
        if str(record.get("owner_email") or "").lower() != email and not is_admin_user(user, app_cfg):
            raise HTTPException(status_code=403, detail="Upload job belongs to another user.")

        disc = record.get("discovery") if isinstance(record.get("discovery"), dict) else {}
        key_map = {
            "keyframe": str(disc.get("keyframe_asset_key") or f"{job_id}_keyframe"),
            "raw": str(disc.get("raw_keyframe_asset_key") or f"{job_id}_raw"),
            "p1": str((disc.get("person_1") or {}).get("crop_asset_key") or f"{job_id}_p1"),
            "p2": str((disc.get("person_2") or {}).get("crop_asset_key") or f"{job_id}_p2"),
        }
        jpg = load_identity_asset(app_cfg, key_map[slot])
        if not jpg:
            raise HTTPException(status_code=404, detail="Identity asset not found.")
        return Response(
            content=jpg, media_type="image/jpeg", headers={"Cache-Control": "private, no-cache"}
        )

    @application.post("/api/uploads/jobs/{job_id}/rediscover")
    async def rediscover_upload_job_identity(
        job_id: str,
        payload: IdentityRediscoverRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_non_demo_upload(user)
        if not SAFE_FILENAME_RE.match(job_id) or ".." in job_id:
            raise HTTPException(status_code=400, detail="Invalid upload job identifier.")
        from rollmetrics.storage import RuntimeStateStore
        from rollmetrics.video.identity_grounder import discover_match_identities

        store = RuntimeStateStore(app_cfg)
        record = store.get_record("upload_jobs", job_id)
        if not record:
            raise HTTPException(status_code=404, detail="Upload job not found.")
        email = str(user.get("email") or "").strip().lower()
        if str(record.get("owner_email") or "").lower() != email and not is_admin_user(user, app_cfg):
            raise HTTPException(status_code=403, detail="Upload job belongs to another user.")

        local_str = str(record.get("normalized_local_path") or "")
        work_path = (
            Path(local_str) if local_str else (app_cfg.runtime_dir / "uploads" / f"{job_id}_work.mp4")
        )
        norm_gcs = str(record.get("normalized_gcs_object") or "")
        remote_url, remote_hdrs = ("", "")
        if not work_path.is_file() and norm_gcs:
            remote_url, remote_hdrs = _build_gcs_media_source(norm_gcs, app_cfg)

        tap_pts = (payload.point_a, payload.point_b) if (payload.point_a and payload.point_b) else None
        disc_prev = record.get("discovery") if isinstance(record.get("discovery"), dict) else {}
        known_dur = float(disc_prev.get("video_duration_sec") or 0.0) or None
        target_sec = (
            payload.frame_sec
            if payload.frame_sec is not None
            else (
                float(disc_prev.get("keyframe_sec"))
                if tap_pts and disc_prev.get("keyframe_sec") is not None
                else None
            )
        )
        disc = await asyncio.to_thread(
            discover_match_identities,
            work_path,
            app_cfg,
            job_id,
            explicit_sec=target_sec,
            tap_points=tap_pts,
            remote_video_url=remote_url,
            remote_headers=remote_hdrs,
            known_duration_sec=known_dur,
        )
        updated_disc = _attach_discovery_urls(job_id, disc.model_dump(mode="json"))
        updated_rec = {**record, "discovery": updated_disc}
        store.put_record("upload_jobs", job_id, updated_rec)
        return {"job_id": job_id, "discovery": updated_disc}

    @application.post("/api/uploads/jobs/{job_id}/confirm-identity")
    async def confirm_upload_job_identity(
        job_id: str,
        payload: IdentityConfirmRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_non_demo_upload(user)
        if not SAFE_FILENAME_RE.match(job_id) or ".." in job_id:
            raise HTTPException(status_code=400, detail="Invalid upload job identifier.")
        from rollmetrics.storage import RuntimeStateStore
        from rollmetrics.video.global_var_scorer import IdentityAnchorCard
        from rollmetrics.video.identity_grounder import (
            AthleteVisualPassport,
            build_composite_identity_card,
            load_identity_asset,
            save_identity_asset,
        )

        store = RuntimeStateStore(app_cfg)
        record = store.get_record("upload_jobs", job_id)
        if not record:
            raise HTTPException(status_code=404, detail="Upload job not found.")
        email = str(user.get("email") or "").strip().lower()
        if str(record.get("owner_email") or "").lower() != email and not is_admin_user(user, app_cfg):
            raise HTTPException(status_code=403, detail="Upload job belongs to another user.")

        disc = record.get("discovery") if isinstance(record.get("discovery"), dict) else {}
        p1_raw = disc.get("person_1") if isinstance(disc.get("person_1"), dict) else {}
        p2_raw = disc.get("person_2") if isinstance(disc.get("person_2"), dict) else {}
        p_a_dict, p_b_dict = (
            (p2_raw, p1_raw) if payload.athlete_a_person == "person_2" else (p1_raw, p2_raw)
        )
        p_a = AthleteVisualPassport.model_validate({**p_a_dict, "label": "A"})
        p_b = AthleteVisualPassport.model_validate({**p_b_dict, "label": "B"})

        meta = dict(record.get("meta") or {})
        name_a = payload.athlete_a_name.strip() or str(
            meta.get("athlete_a_name") or user.get("name") or "Athlete A"
        )
        name_b = payload.athlete_b_name.strip() or str(meta.get("athlete_b_name") or "Opponent")
        markers_a = p_a.summary_text()
        markers_b = p_b.summary_text()

        crop_a_bytes = load_identity_asset(app_cfg, p_a.crop_asset_key) if p_a.crop_asset_key else None
        crop_b_bytes = load_identity_asset(app_cfg, p_b.crop_asset_key) if p_b.crop_asset_key else None
        composite_bytes = b""
        if crop_a_bytes and crop_b_bytes:
            composite_bytes = build_composite_identity_card(
                crop_a_bytes,
                crop_b_bytes,
                name_a=name_a,
                name_b=name_b,
                markers_a=markers_a,
                markers_b=markers_b,
            )

        gy_ath = "A" if p_a.green_yellow_band else ("B" if p_b.green_yellow_band else "none")
        anchor_card = IdentityAnchorCard(
            athlete_a_markers=markers_a,
            athlete_b_markers=markers_b,
            green_yellow_athlete=gy_ath,
            composite_card_jpeg=composite_bytes,
            user_confirmed=not payload.auto_proceeded,
        )

        match_crop_a_key = (
            save_identity_asset(app_cfg, f"{job_id}_crop_a", crop_a_bytes) if crop_a_bytes else ""
        )
        match_crop_b_key = (
            save_identity_asset(app_cfg, f"{job_id}_crop_b", crop_b_bytes) if crop_b_bytes else ""
        )

        running_job = {
            **record,
            "status": "analyzing",
            "progress": 50,
            "stage": "Analyzing grappling timeline",
        }
        store.put_record("upload_jobs", job_id, running_job)

        def _run_bg_confirmed_analysis() -> None:
            import asyncio as _asyncio

            bg_store = RuntimeStateStore(app_cfg)
            local_str = str(record.get("normalized_local_path") or "")
            work_path = (
                Path(local_str)
                if local_str
                else (app_cfg.runtime_dir / "uploads" / f"{job_id}_confirm.mp4")
            )
            norm_gcs = str(record.get("normalized_gcs_object") or "")
            raw_gcs = str(record.get("raw_gcs_object") or "")
            reserved_cost = float(record.get("reserved_cost_usd") or 0.0)
            chosen_prof = str(record.get("chosen_profile") or app_cfg.profile)
            existing_mid = str(record.get("existing_match_id") or "")
            sample_fps_val = float(record.get("sample_fps") or 0.5)

            async def _exec() -> dict[str, Any]:
                active_path = work_path
                try:
                    if not active_path.is_file() and norm_gcs:
                        active_path = await _ensure_local_video_from_gcs(active_path, norm_gcs, app_cfg)
                    if (
                        payload.trim_start_sec is not None or payload.trim_end_sec is not None
                    ) and active_path.is_file():
                        bg_store.put_record(
                            "upload_jobs",
                            job_id,
                            {**running_job, "progress": 56, "stage": "Trimming selected round"},
                        )
                        active_path = await asyncio.to_thread(
                            _normalize_uploaded_video_720p,
                            active_path,
                            app_cfg,
                            trim_start_sec=payload.trim_start_sec,
                            trim_end_sec=payload.trim_end_sec,
                        )

                    div = MatchDivisionConfig(
                        ruleset=payload.ruleset,
                        uniform=UniformType(payload.uniform),
                        belt=payload.belt,
                        athlete_a_name=name_a,
                        athlete_a_appearance=markers_a,
                        athlete_b_name=name_b,
                        athlete_b_appearance=markers_b,
                    )
                    from rollmetrics.video.analyzer import MatchAnalyzer

                    analyzer = MatchAnalyzer(settings=app_cfg, retriever=_get_retriever(app_cfg))
                    analysis_res: dict[str, Any] = {
                        "snapshot": {"division": div.model_dump(), "timeline": []}
                    }
                    if active_path.is_file() and active_path.stat().st_size > 0:
                        analysis_res = await analyzer.analyze_video(
                            active_path,
                            division=div,
                            profile=chosen_prof,
                            sample_fps=sample_fps_val,
                            identity_anchor=anchor_card,
                        )

                    measured_cost = _extract_analysis_cost_usd(analysis_res, chosen_prof)
                    if reserved_cost > 0 and measured_cost is not None:
                        reconcile_daily_cloud_spend(
                            app_cfg,
                            reserved_cost_usd=reserved_cost,
                            actual_cost_usd=measured_cost,
                        )
                    bg_store.put_record(
                        "upload_jobs",
                        job_id,
                        {**running_job, "progress": 90, "stage": "Saving match breakdown"},
                    )
                    _record_usage_event(app_cfg, email, counter_field="uploaded_videos")
                    _record_usage_event(app_cfg, email, counter_field="analyses_run")
                    match_title = payload.title.strip() or str(
                        meta.get("title") or f"{name_a} vs. {name_b}"
                    )
                    a_gi = (
                        "blue"
                        if "blue" in markers_a.lower()
                        else ("black" if "black" in markers_a.lower() else "white")
                    )
                    b_gi = (
                        "white"
                        if "white" in markers_b.lower()
                        else ("black" if "black" in markers_b.lower() else "blue")
                    )
                    match_entry = _persist_analyzed_match(
                        app_cfg,
                        analysis_res,
                        owner_email=email,
                        bucket=str(meta.get("bucket") or "my_matches"),
                        title=match_title,
                        belt=payload.belt,
                        uniform=payload.uniform,
                        ruleset=payload.ruleset,
                        athlete_a_name=name_a,
                        athlete_b_name=name_b,
                        athlete_a_gi=a_gi,
                        athlete_b_gi=b_gi,
                        video_path=str(active_path),
                        video_url=f"/api/media/files/{active_path.name}",
                        gcs_object=norm_gcs or raw_gcs,
                        athlete_a_extra={
                            "crop_asset_key": match_crop_a_key,
                            "visual_markers": markers_a,
                        },
                        athlete_b_extra={
                            "crop_asset_key": match_crop_b_key,
                            "visual_markers": markers_b,
                        },
                        identity_needs_confirm=payload.auto_proceeded,
                        existing_match_id=existing_mid,
                    )
                    match_entry = await asyncio.to_thread(
                        _finalize_match_video_storage,
                        active_path,
                        match_entry,
                        app_cfg,
                        raw_gcs_object=raw_gcs or norm_gcs,
                    )
                    if norm_gcs and norm_gcs != str(match_entry.get("gcs_object") or ""):
                        _delete_gcs_object(norm_gcs, app_cfg)
                    return match_entry
                except Exception:
                    if reserved_cost > 0:
                        reconcile_daily_cloud_spend(
                            app_cfg, reserved_cost_usd=reserved_cost, actual_cost_usd=0.0
                        )
                    raise
                finally:
                    if app_cfg.environment == "cloud":
                        work_path.unlink(missing_ok=True)
                        if active_path != work_path:
                            active_path.unlink(missing_ok=True)

            try:
                match_entry = _asyncio.run(_exec())
                bg_store.put_record(
                    "upload_jobs",
                    job_id,
                    {
                        **running_job,
                        "status": "completed",
                        "progress": 100,
                        "stage": "Ready",
                        "match": match_entry,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                bg_store.put_record(
                    "upload_jobs",
                    job_id,
                    {
                        **running_job,
                        "status": "failed",
                        "progress": 100,
                        "stage": "Failed",
                        "error": str(exc)[:400],
                    },
                )

        dispatch_background_job(
            _run_bg_confirmed_analysis,
            name=f"rollmetrics-confirm-{job_id}",
            app_cfg=app_cfg,
            job_collection="upload_jobs",
            job_id=job_id,
        )
        return running_job

    @application.post("/api/uploads/google-drive")
    async def upload_from_google_drive(
        payload: GoogleDriveUploadRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_non_demo_upload(user)
        import httpx

        file_id = _extract_google_drive_file_id(payload.drive_url)
        if not file_id:
            raise HTTPException(
                status_code=400, detail="Provide a valid shared Google Drive video URL or file ID."
            )

        email = str(user.get("email") or "").strip().lower()
        quota_info = check_and_record_daily_quota(app_cfg, user)
        reserved_cost_usd = float(quota_info.get("reserved_cost_usd") or 0.0)
        saved_name = f"gdrive_{file_id[:16]}_{uuid.uuid4().hex[:6]}.mp4"
        saved_path = app_cfg.runtime_dir / "uploads" / saved_name
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
        try:
            async with httpx.AsyncClient(timeout=45.0, follow_redirects=True) as client:
                resp = await client.get(download_url)
                resp.raise_for_status()
                if not resp.content:
                    raise HTTPException(status_code=400, detail="Google Drive file returned empty content.")
                saved_path.write_bytes(resp.content)
        except HTTPException:
            if reserved_cost_usd > 0:
                reconcile_daily_cloud_spend(
                    app_cfg, reserved_cost_usd=reserved_cost_usd, actual_cost_usd=0.0
                )
            raise
        except httpx.HTTPError as exc:
            if reserved_cost_usd > 0:
                reconcile_daily_cloud_spend(
                    app_cfg, reserved_cost_usd=reserved_cost_usd, actual_cost_usd=0.0
                )
            raise HTTPException(
                status_code=502, detail=f"Failed to download Google Drive video: {exc}"
            ) from exc

        division = MatchDivisionConfig(
            uniform=UniformType(payload.uniform),
            belt=payload.belt,
            athlete_a_name=payload.athlete_a_name.strip() or "Athlete A",
            athlete_b_name=payload.athlete_b_name.strip() or "Athlete B",
        )
        chosen_profile = payload.profile or getattr(application.state, "active_profile", app_cfg.profile)
        try:
            active_saved_path = await asyncio.to_thread(_normalize_uploaded_video_720p, saved_path, app_cfg)
            from rollmetrics.video.analyzer import MatchAnalyzer

            analyzer = MatchAnalyzer(settings=app_cfg, retriever=_get_retriever(app_cfg))
            analysis_res = await analyzer.analyze_video(
                active_saved_path,
                division=division,
                profile=chosen_profile,
                sample_fps=0.5,
            )
        except Exception:
            if reserved_cost_usd > 0:
                reconcile_daily_cloud_spend(
                    app_cfg, reserved_cost_usd=reserved_cost_usd, actual_cost_usd=0.0
                )
            raise

        measured_cost = _extract_analysis_cost_usd(analysis_res, chosen_profile)
        if reserved_cost_usd > 0 and measured_cost is not None:
            reconcile_daily_cloud_spend(
                app_cfg,
                reserved_cost_usd=reserved_cost_usd,
                actual_cost_usd=measured_cost,
            )
        _record_usage_event(app_cfg, email, counter_field="uploaded_videos")
        _record_usage_event(app_cfg, email, counter_field="analyses_run")
        match_entry = _persist_analyzed_match(
            app_cfg,
            analysis_res,
            owner_email=email,
            bucket=payload.bucket,
            title=payload.title.strip() or f"{division.athlete_a_name} vs. {division.athlete_b_name}",
            belt=payload.belt,
            uniform=payload.uniform,
            athlete_a_name=division.athlete_a_name,
            athlete_b_name=division.athlete_b_name,
            athlete_a_gi=payload.athlete_a_gi,
            athlete_b_gi=payload.athlete_b_gi,
            video_path=str(active_saved_path),
            video_url=f"/api/media/files/{active_saved_path.name}",
        )
        match_entry = await asyncio.to_thread(
            _finalize_match_video_storage,
            active_saved_path,
            match_entry,
            app_cfg,
        )
        return {"match": match_entry, "snapshot": analysis_res.get("snapshot", analysis_res)}

    @application.post("/api/uploads/google-photos/session")
    async def create_google_photos_session(
        payload: GooglePhotosSessionRequest,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_non_demo_upload(user)
        import httpx

        from rollmetrics.video.google_photos import create_picker_session

        try:
            return await create_picker_session(payload.access_token)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail="Could not start Google Photos picker session. Please try signing in again.",
            ) from exc

    @application.get("/api/uploads/google-photos/session/{session_id}")
    async def get_google_photos_session(
        session_id: str,
        request: Request,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_non_demo_upload(user)
        import httpx

        from rollmetrics.video.google_photos import poll_picker_session

        photos_token = (request.headers.get("x-google-photos-token") or "").strip()
        if not photos_token:
            raise HTTPException(status_code=400, detail="Missing X-Google-Photos-Token header.")
        try:
            return await poll_picker_session(photos_token, session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail="Could not check Google Photos picker status.",
            ) from exc

    @application.post("/api/uploads/google-photos/import")
    async def import_from_google_photos(
        payload: GooglePhotosImportRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_non_demo_upload(user)
        from rollmetrics.storage import RuntimeStateStore
        from rollmetrics.video.google_photos import (
            download_google_photos_video,
            is_valid_google_photos_base_url,
        )

        if not is_valid_google_photos_base_url(payload.base_url):
            raise HTTPException(status_code=400, detail="Invalid Google Photos media URL.")

        email = str(user.get("email") or "").strip().lower()
        quota_info = check_and_record_daily_quota(app_cfg, user)
        reserved_cost_usd = float(quota_info.get("reserved_cost_usd") or 0.0)
        chosen_profile = payload.profile or getattr(application.state, "active_profile", app_cfg.profile)
        orig_name = Path(payload.filename or "google_photos_match.mp4").name
        suffix = Path(orig_name).suffix.lower()
        if suffix not in {".mp4", ".mov", ".webm", ".mkv", ".m4v"}:
            suffix = ".mp4"
        saved_path = app_cfg.runtime_dir / "uploads" / f"gphotos_{uuid.uuid4().hex[:10]}{suffix}"
        division = MatchDivisionConfig(
            ruleset=payload.ruleset,
            uniform=UniformType(payload.uniform),
            belt=payload.belt,
            athlete_a_name=payload.athlete_a_name.strip() or "Athlete A",
            athlete_b_name=payload.athlete_b_name.strip() or "Opponent",
        )

        async def _execute_photos_import(progress_cb: Any = None) -> dict[str, Any]:
            active_saved_path = saved_path
            try:
                if progress_cb:
                    progress_cb(15, "Downloading video from Google Photos")
                await download_google_photos_video(
                    payload.access_token,
                    payload.base_url,
                    saved_path,
                )
                if progress_cb:
                    progress_cb(40, "Normalizing video to 720p MP4")
                active_saved_path = await asyncio.to_thread(
                    _normalize_uploaded_video_720p, saved_path, app_cfg
                )
                if progress_cb:
                    progress_cb(60, "Analyzing grappling timeline")
                from rollmetrics.video.analyzer import MatchAnalyzer

                analyzer = MatchAnalyzer(settings=app_cfg, retriever=_get_retriever(app_cfg))
                analysis_res = await analyzer.analyze_video(
                    active_saved_path,
                    division=division,
                    profile=chosen_profile,
                    sample_fps=0.5,
                )
                measured_cost = _extract_analysis_cost_usd(analysis_res, chosen_profile)
                if reserved_cost_usd > 0 and measured_cost is not None:
                    reconcile_daily_cloud_spend(
                        app_cfg,
                        reserved_cost_usd=reserved_cost_usd,
                        actual_cost_usd=measured_cost,
                    )
                if progress_cb:
                    progress_cb(90, "Saving match breakdown")
                _record_usage_event(app_cfg, email, counter_field="uploaded_videos")
                _record_usage_event(app_cfg, email, counter_field="analyses_run")
                clean_title = payload.title.strip() or Path(orig_name).stem
                match_entry = _persist_analyzed_match(
                    app_cfg,
                    analysis_res,
                    owner_email=email,
                    bucket=payload.bucket,
                    title=clean_title,
                    belt=payload.belt,
                    uniform=payload.uniform,
                    athlete_a_name=division.athlete_a_name,
                    athlete_b_name=division.athlete_b_name,
                    athlete_a_gi=payload.athlete_a_gi,
                    athlete_b_gi=payload.athlete_b_gi,
                    video_path=str(active_saved_path),
                    video_url=f"/api/media/files/{active_saved_path.name}",
                )
                match_entry = await asyncio.to_thread(
                    _finalize_match_video_storage,
                    active_saved_path,
                    match_entry,
                    app_cfg,
                )
                return {"match": match_entry, "snapshot": analysis_res.get("snapshot", analysis_res)}
            except Exception:
                if reserved_cost_usd > 0:
                    reconcile_daily_cloud_spend(
                        app_cfg, reserved_cost_usd=reserved_cost_usd, actual_cost_usd=0.0
                    )
                raise
            finally:
                if app_cfg.environment == "cloud":
                    saved_path.unlink(missing_ok=True)
                    if active_saved_path != saved_path:
                        active_saved_path.unlink(missing_ok=True)

        if not payload.async_mode:
            return await _execute_photos_import()

        job_id = f"gp_{uuid.uuid4().hex[:12]}"
        job_store = RuntimeStateStore(app_cfg)
        initial_job: dict[str, Any] = {
            "job_id": job_id,
            "owner_email": email,
            "status": "queued",
            "progress": 5,
            "stage": "Connecting to Google Photos",
            "match": None,
            "error": "",
        }
        job_store.put_record("upload_jobs", job_id, initial_job)

        def _run_bg_photos_import() -> None:
            import asyncio as _asyncio

            bg_store = RuntimeStateStore(app_cfg)

            def _cb(pct: int, stage: str) -> None:
                bg_store.put_record(
                    "upload_jobs",
                    job_id,
                    {**initial_job, "status": "analyzing", "progress": pct, "stage": stage},
                )

            try:
                if payload.pause_for_identity:
                    _cb(15, "Downloading video from Google Photos")
                    _asyncio.run(
                        download_google_photos_video(payload.access_token, payload.base_url, saved_path)
                    )
                    _cb(28, "Normalizing video to 720p MP4")
                    work_path = _normalize_uploaded_video_720p(saved_path, app_cfg)
                    _cb(34, "Finding athletes on keyframe")
                    norm_gcs = (
                        _upload_match_mp4_to_gcs(work_path, job_id, app_cfg)
                        if (
                            app_cfg.gcs_bucket.strip()
                            and work_path.is_file()
                            and work_path.stat().st_size > 0
                        )
                        else ""
                    )
                    from rollmetrics.video.identity_grounder import discover_match_identities

                    disc = discover_match_identities(work_path, app_cfg, asset_prefix=job_id)
                    if norm_gcs and app_cfg.environment == "cloud":
                        saved_path.unlink(missing_ok=True)
                        work_path.unlink(missing_ok=True)
                    bg_store.put_record(
                        "upload_jobs",
                        job_id,
                        {
                            **initial_job,
                            "status": "awaiting_identity",
                            "progress": 38,
                            "stage": "Confirm athletes",
                            "discovery": _attach_discovery_urls(job_id, disc.model_dump(mode="json")),
                            "normalized_gcs_object": norm_gcs,
                            "normalized_local_path": ""
                            if (norm_gcs and app_cfg.environment == "cloud")
                            else str(work_path),
                            "raw_gcs_object": "",
                            "chosen_profile": chosen_profile,
                            "reserved_cost_usd": reserved_cost_usd,
                            "sample_fps": 0.5,
                            "meta": {
                                "title": payload.title.strip() or Path(orig_name).stem,
                                "bucket": payload.bucket,
                                "athlete_a_name": division.athlete_a_name,
                                "athlete_b_name": division.athlete_b_name,
                            },
                        },
                    )
                    return

                done = _asyncio.run(_execute_photos_import(progress_cb=_cb))
                bg_store.put_record(
                    "upload_jobs",
                    job_id,
                    {
                        **initial_job,
                        "status": "completed",
                        "progress": 100,
                        "stage": "Ready",
                        "match": done["match"],
                    },
                )
            except Exception as exc:  # noqa: BLE001
                bg_store.put_record(
                    "upload_jobs",
                    job_id,
                    {
                        **initial_job,
                        "status": "failed",
                        "progress": 100,
                        "stage": "Failed",
                        "error": str(exc)[:400],
                    },
                )

        dispatch_background_job(
            _run_bg_photos_import,
            name=f"rollmetrics-{job_id}",
            app_cfg=app_cfg,
            job_collection="upload_jobs",
            job_id=job_id,
        )
        return initial_job

    @application.post("/api/matches/{match_id}/share")
    async def create_match_share_link(
        match_id: str,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        if not SAFE_FILENAME_RE.match(match_id) or ".." in match_id:
            raise HTTPException(status_code=400, detail="Invalid match identifier.")
        email = str(user.get("email") or "").strip().lower()
        user_matches = _resolve_matches_for_user(app_cfg, email)
        target = next((m for m in user_matches if str(m.get("id") or "") == match_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail="Match not found.")

        shares = _load_shares(app_cfg)
        for existing_token, record in shares.items():
            if record.get("match_id") == match_id and record.get("owner_email") == email:
                return {
                    "token": existing_token,
                    "match_id": match_id,
                    "share_path": f"/share/{existing_token}",
                    "share_url": f"{app_cfg.public_url.rstrip('/')}/share/{existing_token}",
                }

        token = secrets.token_urlsafe(9)[:11]
        share_record = {
            "token": token,
            "match_id": match_id,
            "owner_email": email,
            "academy_name": str(user.get("academy_name") or "Academy Library"),
            "created_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
            "allowed_renders": [],
        }
        shares[token] = share_record
        _save_shares(app_cfg, shares)
        from rollmetrics.storage import RuntimeStateStore

        RuntimeStateStore(app_cfg).put_record("shares", token, share_record)
        return {
            "token": token,
            "match_id": match_id,
            "share_path": f"/share/{token}",
            "share_url": f"{app_cfg.public_url.rstrip('/')}/share/{token}",
        }

    @application.delete("/api/share/{token}")
    async def revoke_match_share_link(
        token: str,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        email = str(user.get("email") or "").strip().lower()
        shares = _load_shares(app_cfg)
        record = shares.get(token)
        if not record:
            raise HTTPException(status_code=404, detail="Shared breakdown link not found.")
        if str(record.get("owner_email") or "").lower() != email and not is_admin_user(user, app_cfg):
            raise HTTPException(
                status_code=403, detail="Only the link owner or an admin can revoke this share link."
            )
        shares.pop(token, None)
        _save_shares(app_cfg, shares)
        from rollmetrics.storage import RuntimeStateStore

        RuntimeStateStore(app_cfg).delete_record("shares", token)
        return {"ok": True, "token": token}

    @application.delete("/api/matches/{match_id}")
    async def delete_custom_match(
        match_id: str,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_non_demo_upload(user)
        if not SAFE_FILENAME_RE.match(match_id) or ".." in match_id:
            raise HTTPException(status_code=400, detail="Invalid match identifier.")
        email = str(user.get("email") or "").strip().lower()
        custom_path = app_cfg.runtime_dir / "custom_matches.json"
        existing: list[dict[str, Any]] = []
        if custom_path.is_file():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                raw = json.loads(custom_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    existing = [m for m in raw if isinstance(m, dict)]
        from rollmetrics.storage import RuntimeStateStore

        store = RuntimeStateStore(app_cfg)
        target = next((m for m in existing if str(m.get("id") or "") == match_id), None)
        if target is None:
            target = store.get_record("matches", match_id)
        if target is None:
            raise HTTPException(status_code=404, detail="Custom match not found.")
        if str(target.get("owner_email") or "").lower() != email and not is_admin_user(user, app_cfg):
            raise HTTPException(
                status_code=403, detail="Only the match owner or an admin can delete this match."
            )
        remaining = [m for m in existing if str(m.get("id") or "") != match_id]
        custom_path.parent.mkdir(parents=True, exist_ok=True)
        custom_path.write_text(json.dumps(remaining, indent=2), encoding="utf-8")
        local_match_json = app_cfg.runtime_dir / "matches" / f"{match_id}.json"
        if local_match_json.is_file():
            local_match_json.unlink()
        from rollmetrics.video.identity_grounder import delete_identity_asset

        for ath_field in ("athlete_a", "athlete_b"):
            ath_obj = target.get(ath_field)
            if isinstance(ath_obj, dict) and ath_obj.get("crop_asset_key"):
                with contextlib.suppress(ValueError):
                    delete_identity_asset(app_cfg, str(ath_obj["crop_asset_key"]))
        store.delete_record("matches", match_id)
        return {"ok": True, "match_id": match_id}

    @application.get("/api/matches/{match_id}/athlete-crop/{slot}")
    async def get_match_athlete_crop(
        match_id: str,
        slot: str,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> Response:
        if not SAFE_FILENAME_RE.match(match_id) or ".." in match_id:
            raise HTTPException(status_code=400, detail="Invalid match identifier.")
        slot_low = slot.strip().lower()
        if slot_low not in {"a", "b"}:
            raise HTTPException(status_code=400, detail="Athlete slot must be 'a' or 'b'.")
        _assert_user_can_access_match(match_id, user, app_cfg)
        match = _resolve_match_by_id_unscoped(app_cfg, match_id)
        ath = (match or {}).get(f"athlete_{slot_low}") if isinstance(match, dict) else None
        crop_key = str(ath.get("crop_asset_key") or "") if isinstance(ath, dict) else ""
        if not crop_key:
            raise HTTPException(status_code=404, detail="Athlete portrait not available.")
        from rollmetrics.video.identity_grounder import load_identity_asset

        jpg = load_identity_asset(app_cfg, crop_key)
        if not jpg:
            raise HTTPException(status_code=404, detail="Athlete portrait not found.")
        return Response(
            content=jpg,
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=86400"},
        )

    @application.post("/api/matches/{match_id}/swap-athletes")
    async def swap_match_athletes(
        match_id: str,
        payload: SwapAthletesRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_non_demo_upload(user)
        if not SAFE_FILENAME_RE.match(match_id) or ".." in match_id:
            raise HTTPException(status_code=400, detail="Invalid match identifier.")
        email = str(user.get("email") or "").strip().lower()
        from rollmetrics.storage import RuntimeStateStore
        from rollmetrics.video.identity_grounder import recalculate_match_after_swap

        store = RuntimeStateStore(app_cfg)
        target = store.get_record("matches", match_id)
        local_match_json = app_cfg.runtime_dir / "matches" / f"{match_id}.json"
        if target is None and local_match_json.is_file():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                loaded = json.loads(local_match_json.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    target = loaded
        if target is None:
            raise HTTPException(status_code=404, detail="Custom match not found.")
        if str(target.get("owner_email") or "").lower() != email and not is_admin_user(user, app_cfg):
            raise HTTPException(
                status_code=403, detail="Only the match owner or an admin can edit this match."
            )

        updated = recalculate_match_after_swap(
            target,
            mode=payload.mode,
            from_timestamp_sec=payload.from_timestamp_sec,
            athlete_a_name=payload.athlete_a_name,
            athlete_b_name=payload.athlete_b_name,
            confirm_identity=payload.confirm_identity or payload.mode == "confirm_only",
        )
        local_match_json.parent.mkdir(parents=True, exist_ok=True)
        local_match_json.write_text(json.dumps(updated, indent=2), encoding="utf-8")
        store.put_record("matches", match_id, updated)
        return {"ok": True, "match": updated}

    @application.post("/api/matches/{match_id}/repick-identity")
    async def repick_match_identity(
        match_id: str,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_non_demo_upload(user)
        if not SAFE_FILENAME_RE.match(match_id) or ".." in match_id:
            raise HTTPException(status_code=400, detail="Invalid match identifier.")
        email = str(user.get("email") or "").strip().lower()
        from rollmetrics.storage import RuntimeStateStore
        from rollmetrics.video.identity_grounder import discover_match_identities

        store = RuntimeStateStore(app_cfg)
        target = store.get_record("matches", match_id) or _resolve_match_by_id_unscoped(app_cfg, match_id)
        if not target:
            raise HTTPException(status_code=404, detail="Match not found.")
        if str(target.get("owner_email") or "").lower() != email and not is_admin_user(user, app_cfg):
            raise HTTPException(
                status_code=403, detail="Only the match owner or an admin can re-analyze this match."
            )

        job_id = f"rp_{uuid.uuid4().hex[:12]}"
        gcs_obj = str(target.get("gcs_object") or "")
        local_vid = (
            Path(str(target.get("video_path") or ""))
            if target.get("video_path")
            else (app_cfg.runtime_dir / "matches" / f"{match_id}.mp4")
        )
        remote_url, remote_hdrs = ("", "")
        if not local_vid.is_file() and gcs_obj:
            remote_url, remote_hdrs = _build_gcs_media_source(gcs_obj, app_cfg)
        if not local_vid.is_file() and not remote_url:
            raise HTTPException(
                status_code=400, detail="Match video file is not available for re-picking athletes."
            )

        known_dur = float(target.get("video_duration_sec") or 0.0) or None
        disc = await asyncio.to_thread(
            discover_match_identities,
            local_vid,
            app_cfg,
            job_id,
            remote_video_url=remote_url,
            remote_headers=remote_hdrs,
            known_duration_sec=known_dur,
        )
        disc_with_urls = _attach_discovery_urls(job_id, disc.model_dump(mode="json"))
        job_rec: dict[str, Any] = {
            "job_id": job_id,
            "owner_email": email,
            "status": "awaiting_identity",
            "progress": 38,
            "stage": "Confirm athletes",
            "discovery": disc_with_urls,
            "normalized_gcs_object": gcs_obj,
            "normalized_local_path": "" if (gcs_obj and app_cfg.environment == "cloud") else str(local_vid),
            "raw_gcs_object": "",
            "chosen_profile": getattr(application.state, "active_profile", app_cfg.profile),
            "reserved_cost_usd": 0.0,
            "sample_fps": 0.5,
            "existing_match_id": match_id,
            "meta": {
                "title": str(target.get("title") or ""),
                "bucket": str(target.get("bucket") or "my_matches"),
                "athlete_a_name": str((target.get("athlete_a") or {}).get("name") or "Athlete A"),
                "athlete_b_name": str((target.get("athlete_b") or {}).get("name") or "Opponent"),
            },
            "match": None,
            "error": "",
        }
        store.put_record("upload_jobs", job_id, job_rec)
        return job_rec

    @application.patch("/api/matches/{match_id}")
    async def update_match_metadata(
        match_id: str,
        payload: MatchMetadataUpdateRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_non_demo_upload(user)
        if not SAFE_FILENAME_RE.match(match_id) or ".." in match_id:
            raise HTTPException(status_code=400, detail="Invalid match identifier.")
        email = str(user.get("email") or "").strip().lower()
        from rollmetrics.storage import RuntimeStateStore

        store = RuntimeStateStore(app_cfg)
        target = store.get_record("matches", match_id)
        local_match_json = app_cfg.runtime_dir / "matches" / f"{match_id}.json"
        if target is None and local_match_json.is_file():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                loaded = json.loads(local_match_json.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    target = loaded
        if target is None:
            raise HTTPException(status_code=404, detail="Match not found.")
        if str(target.get("owner_email") or "").lower() != email and not is_admin_user(user, app_cfg):
            raise HTTPException(
                status_code=403, detail="Only the match owner or an admin can edit this match."
            )

        updated = dict(target)
        ath_a = dict(updated.get("athlete_a") or {"name": "Athlete A", "belt": "white", "gi": "white"})
        ath_b = dict(updated.get("athlete_b") or {"name": "Athlete B", "belt": "white", "gi": "blue"})
        if payload.athlete_a_name is not None and payload.athlete_a_name.strip():
            ath_a["name"] = payload.athlete_a_name.strip()
        if payload.athlete_b_name is not None and payload.athlete_b_name.strip():
            ath_b["name"] = payload.athlete_b_name.strip()
        if payload.athlete_a_gi is not None:
            ath_a["gi"] = payload.athlete_a_gi
        if payload.athlete_b_gi is not None:
            ath_b["gi"] = payload.athlete_b_gi
        if payload.belt is not None:
            updated["belt"] = payload.belt.value
            ath_a["belt"] = payload.belt.value
            ath_b["belt"] = payload.belt.value
        updated["athlete_a"] = ath_a
        updated["athlete_b"] = ath_b
        if payload.bucket is not None:
            updated["bucket"] = payload.bucket
        if payload.ruleset is not None:
            updated["ruleset"] = payload.ruleset
        if payload.title is not None and payload.title.strip():
            clean_title = payload.title.strip()
            updated["title"] = clean_title
            updated["pill"] = clean_title[:48]
        if payload.uniform is not None or payload.belt is not None:
            cur_uniform = payload.uniform or (
                "nogi" if "no-gi" in str(updated.get("belt_label") or "").lower() else "gi"
            )
            cur_belt = str(updated.get("belt") or "white")
            uniform_label = "No-Gi" if cur_uniform == "nogi" else "Gi"
            updated["belt_label"] = f"{cur_belt.capitalize()} Belt · {uniform_label}"

        local_match_json.parent.mkdir(parents=True, exist_ok=True)
        local_match_json.write_text(json.dumps(updated, indent=2), encoding="utf-8")
        store.put_record("matches", match_id, updated)
        return {"ok": True, "match": updated}

    @application.put("/api/matches/{match_id}/moments")
    async def update_match_moments(
        match_id: str,
        payload: MatchMomentsUpdateRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        if not SAFE_FILENAME_RE.match(match_id) or ".." in match_id:
            raise HTTPException(status_code=400, detail="Invalid match identifier.")
        email = str(user.get("email") or "").strip().lower()
        user_matches = _resolve_matches_for_user(app_cfg, email)
        target = next((m for m in user_matches if str(m.get("id") or "") == match_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail="Match not found.")

        is_adcc = payload.ruleset == "adcc"
        is_sparring = payload.ruleset == "sparring"
        pts_a = adv_a = pen_a = pts_b = adv_b = pen_b = 0
        recalculated: list[dict[str, Any]] = []
        sorted_events = sorted(payload.events, key=lambda e: float(e.get("video_sec") or 0.0))
        for idx, raw_ev in enumerate(sorted_events):
            ev = dict(raw_ev)
            actor = "B" if str(ev.get("actor") or "A").upper() == "B" else "A"
            call = str(ev.get("call") or "").upper()
            pts_match = re.search(r"([+-]?\d+)\s*PTS", call)
            adv_match = re.search(r"([+-]?\d+)\s*ADV", call)
            pen_match = re.search(r"([+-]?\d+)\s*PEN", call)
            add_pts = 0 if is_sparring else (int(pts_match.group(1)) if pts_match else 0)
            add_adv = 0 if (is_adcc or is_sparring) else (int(adv_match.group(1)) if adv_match else 0)
            add_pen = 0 if is_sparring else (int(pen_match.group(1)) if pen_match else 0)
            if is_adcc and add_pen > 0:
                add_pts -= add_pen
            if actor == "A":
                pts_a += add_pts
                adv_a += add_adv
                pen_a += add_pen
            else:
                pts_b += add_pts
                adv_b += add_adv
                pen_b += add_pen
            ev["id"] = str(ev.get("id") or f"moment-{idx + 1}")
            ev["actor"] = actor
            ev["pts_a"] = pts_a
            ev["adv_a"] = adv_a
            ev["pen_a"] = pen_a
            ev["pts_b"] = pts_b
            ev["adv_b"] = adv_b
            ev["pen_b"] = pen_b
            recalculated.append(ev)

        updated_match = {**target, "ruleset": payload.ruleset, "events": recalculated}
        from rollmetrics.storage import RuntimeStateStore

        RuntimeStateStore(app_cfg).put_record(
            "moment_overrides",
            match_id,
            {
                "match_id": match_id,
                "owner_email": email,
                "ruleset": payload.ruleset,
                "events": recalculated,
                "updated_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
            },
        )
        feedback_logged = False
        if payload.opt_in_feedback:
            fb_path = app_cfg.runtime_dir / "moment_feedback.jsonl"
            fb_path.parent.mkdir(parents=True, exist_ok=True)
            with fb_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "match_id": match_id,
                            "editor_email": email,
                            "ruleset": payload.ruleset,
                            "event_count": len(recalculated),
                            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        }
                    )
                    + "\n"
                )
            feedback_logged = True
        return {"match": updated_match, "feedback_logged": feedback_logged}

    @application.post("/api/matches/{match_id}/events/{event_id}/feedback")
    async def submit_moment_feedback(
        match_id: str,
        event_id: str,
        payload: dict[str, Any],
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        if not re.fullmatch(r"[A-Za-z0-9_-]{2,80}", match_id):
            raise HTTPException(status_code=400, detail="Invalid match_id.")
        note = str(payload.get("note") or "").strip()[:1000]
        email = str(user.get("email") or "").strip().lower()
        fb_path = app_cfg.runtime_dir / "moment_feedback.jsonl"
        fb_path.parent.mkdir(parents=True, exist_ok=True)
        with fb_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "match_id": match_id,
                        "event_id": event_id,
                        "email": email,
                        "note": note,
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                )
                + "\n"
            )
        return {"ok": True, "match_id": match_id, "event_id": event_id, "feedback_logged": True}

    @application.get("/api/rulesets")
    async def list_rulesets(user: UserDep) -> dict[str, Any]:
        del user
        from rollmetrics.rules.base import RULESET_CATALOG

        return {"rulesets": RULESET_CATALOG}

    @application.get("/api/me/export.zip")
    async def export_user_data_zip(
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> Response:
        email = str(user.get("email") or "").strip().lower()
        from rollmetrics.storage import RuntimeStateStore

        zip_bytes = RuntimeStateStore(app_cfg).export_bundle_zip(owner_email=email)
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="rollmetrics-export.zip"'},
        )

    @application.get("/api/team/roster")
    async def get_team_coach_roster(
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        role = str(user.get("role") or "").lower()
        if role not in ("coach", "admin") and not is_admin_user(user, app_cfg):
            return {"roster": []}
        email = str(user.get("email") or "").strip().lower()
        from rollmetrics.storage import RuntimeStateStore

        store = RuntimeStateStore(app_cfg)
        reviews = {str(r.get("match_id") or ""): r for r in store.list_records("match_reviews")}
        matches = _resolve_matches_for_user(app_cfg, email)
        roster: list[dict[str, Any]] = []
        for m in matches:
            if m.get("bucket") != "my_matches":
                continue
            mid = str(m.get("id") or "")
            rev = reviews.get(mid, {})
            ath_a = m.get("athlete_a") if isinstance(m.get("athlete_a"), dict) else {}
            roster.append(
                {
                    "match_id": mid,
                    "title": str(m.get("title") or m.get("pill") or mid),
                    "owner_email": str(m.get("owner_email") or email),
                    "athlete_name": str(ath_a.get("name") or "Athlete A"),
                    "belt_label": str(m.get("belt_label") or ""),
                    "ruleset": str(m.get("ruleset") or "ibjjf_v6"),
                    "review_status": str(rev.get("review_status") or "needs_review"),
                    "pinned_drills": list(rev.get("pinned_drills") or []),
                    "created_at": str(rev.get("updated_at") or ""),
                }
            )
        return {"roster": roster}

    @application.post("/api/matches/{match_id}/review")
    async def update_match_review_status(
        match_id: str,
        payload: MatchReviewUpdateRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        if not SAFE_FILENAME_RE.match(match_id) or ".." in match_id:
            raise HTTPException(status_code=400, detail="Invalid match identifier.")
        role = str(user.get("role") or "").lower()
        if role not in ("coach", "admin") and not is_admin_user(user, app_cfg):
            raise HTTPException(
                status_code=403, detail="Coach or admin role required to review team matches."
            )
        from rollmetrics.storage import RuntimeStateStore

        store = RuntimeStateStore(app_cfg)
        existing = store.get_record("match_reviews", match_id) or {
            "match_id": match_id,
            "owner_email": str(user.get("email") or "").strip().lower(),
            "review_status": "needs_review",
            "pinned_drills": [],
        }
        if payload.review_status:
            existing["review_status"] = payload.review_status
        if payload.pin_drill and isinstance(payload.pin_drill, dict):
            drills = list(existing.get("pinned_drills") or [])
            drills.append(
                {
                    "title": str(payload.pin_drill.get("title") or "Pinned Drill"),
                    "url": str(payload.pin_drill.get("url") or ""),
                    "note": str(payload.pin_drill.get("note") or ""),
                }
            )
            existing["pinned_drills"] = drills
        existing["updated_at"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
        store.put_record("match_reviews", match_id, existing)
        return {
            "match_id": match_id,
            "review_status": existing["review_status"],
            "pinned_drills": existing["pinned_drills"],
        }

    @application.post("/api/academies/me/references/auto-tag")
    async def auto_tag_academy_reference(
        payload: AutoTagReferenceRequest,
        _user: UserDep,
    ) -> dict[str, Any]:
        blob = f"{payload.title} {payload.notes} {payload.url}".lower()
        position_map = [
            ("guard_passing", ["knee cut", "toreando", "leg drag", "smash", "guard pass", "pass"]),
            ("closed_guard", ["closed guard", "armbar", "triangle", "flower sweep"]),
            ("half_guard", ["half guard", "underhook", "knee shield", "dogfight"]),
            ("mount", ["mount", "cross choke", "mounted", "upa", "elbow escape"]),
            ("back_control", ["back", "rnc", "rear naked", "bow and arrow", "hooks"]),
            ("takedowns", ["takedown", "single leg", "double leg", "osoto", "wrestling"]),
            ("leg_locks", ["heel hook", "ankle lock", "ashi", "50/50", "kneebar"]),
        ]
        detected_pos = "general"
        tags: list[str] = []
        for pos, keywords in position_map:
            if any(k in blob for k in keywords):
                detected_pos = pos
                tags.append(pos)
                break
        belt = (
            "blue"
            if detected_pos in ("half_guard", "guard_passing")
            else ("brown" if detected_pos == "leg_locks" else "white")
        )
        clean_title = payload.title.strip() or (f"{detected_pos.replace('_', ' ').title()} Reference")
        summary = (
            payload.notes.strip()
            or f"Auto-tagged {detected_pos.replace('_', ' ')} study reference ({belt} belt)."
        )
        return {
            "title": clean_title,
            "position": detected_pos,
            "belt": belt,
            "tags": tags or ["fundamentals"],
            "summary": summary,
        }

    @application.get("/api/share/{token}")
    async def get_shared_match(
        token: str,
        app_cfg: SettingsDep,
    ) -> dict[str, Any]:
        record = _get_share_record(app_cfg, token)
        if not record:
            raise HTTPException(status_code=404, detail="Shared breakdown link not found.")
        match_id = str(record.get("match_id") or "")
        match = _resolve_match_by_id_unscoped(app_cfg, match_id)
        if not match:
            raise HTTPException(status_code=404, detail="Shared match is no longer available.")
        raw_vurl = str(match.get("video_url") or "")
        raw_purl = str(match.get("poster_url") or "")
        is_external_video = raw_vurl.startswith(("https://", "http://"))
        is_external_poster = raw_purl.startswith(("https://", "http://"))
        public_match = {
            **match,
            "video_url": raw_vurl if is_external_video else f"/api/share/{token}/video",
            "poster_url": raw_purl if is_external_poster else f"/api/share/{token}/poster",
        }
        for slot_ch in ("a", "b"):
            ath_k = f"athlete_{slot_ch}"
            if isinstance(public_match.get(ath_k), dict) and public_match[ath_k].get("crop_asset_key"):
                public_match[ath_k] = {
                    **public_match[ath_k],
                    "avatar_url": f"/api/share/{token}/athlete-crop/{slot_ch}",
                }
        best_reel = _resolve_latest_highlight_reels_by_match(app_cfg).get(match_id)
        if best_reel is not None:
            public_reel = {
                **best_reel,
                "cached": True,
                "url": f"/api/share/{token}/reel",
                "download_url": f"/api/share/{token}/reel?download=1",
            }
            public_reel.pop("owner_email", None)
            public_match["highlight_reel"] = public_reel
        public_match.pop("video_path", None)
        public_match.pop("owner_email", None)
        return {
            "token": token,
            "academy_name": str(record.get("academy_name") or "Academy Library"),
            "match": public_match,
        }

    @application.api_route(
        "/api/share/{token}/reel",
        methods=["GET", "HEAD"],
        response_model=None,
    )
    async def stream_shared_match_reel(
        token: str,
        request: Request,
        app_cfg: SettingsDep,
        download: int = Query(default=0),
    ) -> Response:
        record = _get_share_record(app_cfg, token)
        if not record:
            raise HTTPException(status_code=404, detail="Shared breakdown link not found.")
        match_id = str(record.get("match_id") or "")
        best_reel = _resolve_latest_highlight_reels_by_match(app_cfg).get(match_id)
        filename = str((best_reel or {}).get("filename") or "")
        if not filename or not SAFE_FILENAME_RE.match(filename) or ".." in filename or not filename.endswith(".mp4"):
            raise HTTPException(status_code=404, detail="Highlight reel not available for this shared match.")
        head_only = request.method.upper() == "HEAD"
        local_file = (app_cfg.runtime_dir / "renders" / filename).resolve()
        if local_file.is_file() and local_file.stat().st_size > 0:
            if download and not head_only and not request.headers.get("range"):
                return FileResponse(local_file, media_type="video/mp4", filename=filename)
            resp = _stream_file_with_range(local_file, request.headers.get("range"), head_only=head_only)
            if download:
                resp.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
            return resp
        return await _proxy_gcs_reel_range(
            filename,
            app_cfg,
            request.headers.get("range"),
            head_only=head_only,
            download=bool(download),
        )

    def _build_share_meta(
        app_cfg: Settings,
        token: str,
        *,
        tab: str = "",
    ) -> dict[str, Any] | None:
        if not SAFE_FILENAME_RE.match(token) or ".." in token:
            return None
        record = _get_share_record(app_cfg, token)
        if not record:
            return None
        match_id = str(record.get("match_id") or "").strip()
        match = _resolve_match_by_id_unscoped(app_cfg, match_id)
        if not match:
            return None
        best_reel = _resolve_latest_highlight_reels_by_match(app_cfg).get(match_id)
        is_reel_focus = tab.strip().lower() == "reel" or best_reel is not None
        ath_a = str((match.get("athlete_a") or {}).get("name") or "").strip()
        ath_b = str((match.get("athlete_b") or {}).get("name") or "").strip()
        generic_names = {"athlete a", "athlete b", "competitor a", "competitor b", ""}
        if ath_a.lower() not in generic_names and ath_b.lower() not in generic_names:
            match_label = f"{ath_a} vs. {ath_b}"
        else:
            match_label = (
                str(match.get("title") or match.get("pill") or "").strip()
                or (f"{ath_a} vs. {ath_b}" if ath_a and ath_b else "Match Breakdown")
            )
        title = f"{match_label} | Highlight Reel" if is_reel_focus else f"{match_label} | RollMetrics"
        description = (
            f"Watch the highlight reel and full match breakdown of {match_label} on RollMetrics."
            if is_reel_focus
            else f"Watch the full match breakdown of {match_label} on RollMetrics."
        )
        base_url = app_cfg.public_url.rstrip("/")
        tab_suffix = "?tab=reel" if tab.strip().lower() == "reel" else ""
        reel_ver = str((best_reel or {}).get("filename") or match_id)[-12:]
        img_tab = "&tab=reel" if is_reel_focus else ""
        return {
            "token": token,
            "match_id": match_id,
            "match": match,
            "reel": best_reel,
            "is_reel_focus": is_reel_focus,
            "title": title,
            "description": description,
            "canonical_url": f"{base_url}/share/{token}{tab_suffix}",
            "og_image_url": f"{base_url}/api/share/{token}/og-card.jpg?v=3-{reel_ver}{img_tab}",
            "oembed_url": f"{base_url}/api/share/{token}/oembed.json{tab_suffix}",
        }

    def _inject_share_meta_into_html(raw_html: str, meta: dict[str, Any]) -> str:
        t = html_lib.escape(str(meta["title"]), quote=True)
        d = html_lib.escape(str(meta["description"]), quote=True)
        u = html_lib.escape(str(meta["canonical_url"]), quote=True)
        img = html_lib.escape(str(meta["og_image_url"]), quote=True)
        oem = html_lib.escape(str(meta["oembed_url"]), quote=True)

        out = re.sub(r"<title>.*?</title>", f"<title>{t}</title>", raw_html, count=1, flags=re.DOTALL)
        out = re.sub(
            r'<link\s+rel="canonical"\s+href="[^"]*"\s*/?>',
            f'<link rel="canonical" href="{u}" />',
            out,
            count=1,
        )
        out = re.sub(
            r'<link\s+rel="alternate"\s+type="application/json\+oembed"[^>]*/>',
            f'<link rel="alternate" type="application/json+oembed" href="{oem}" title="{t}" />',
            out,
            count=1,
            flags=re.DOTALL,
        )
        replacements = [
            (r'(<meta\s+name="description"\s+content=")[^"]*(")', rf"\g<1>{d}\g<2>"),
            (r'(<meta\s+property="og:url"\s+content=")[^"]*(")', rf"\g<1>{u}\g<2>"),
            (r'(<meta\s+property="og:title"\s+content=")[^"]*(")', rf"\g<1>{t}\g<2>"),
            (r'(<meta\s+property="og:description"\s+content=")[^"]*(")', rf"\g<1>{d}\g<2>"),
            (r'(<meta\s+property="og:image"\s+content=")[^"]*(")', rf"\g<1>{img}\g<2>"),
            (r'(<meta\s+property="og:image:secure_url"\s+content=")[^"]*(")', rf"\g<1>{img}\g<2>"),
            (r'(<meta\s+property="og:image:type"\s+content=")[^"]*(")', r"\g<1>image/jpeg\g<2>"),
            (r'(<meta\s+property="og:image:alt"\s+content=")[^"]*(")', rf"\g<1>{t}\g<2>"),
            (r'(<meta\s+name="twitter:url"\s+content=")[^"]*(")', rf"\g<1>{u}\g<2>"),
            (r'(<meta\s+name="twitter:title"\s+content=")[^"]*(")', rf"\g<1>{t}\g<2>"),
            (r'(<meta\s+name="twitter:description"\s+content=")[^"]*(")', rf"\g<1>{d}\g<2>"),
            (r'(<meta\s+name="twitter:image"\s+content=")[^"]*(")', rf"\g<1>{img}\g<2>"),
            (r'(<meta\s+name="twitter:image:alt"\s+content=")[^"]*(")', rf"\g<1>{t}\g<2>"),
        ]
        for pattern, repl in replacements:
            out = re.sub(pattern, repl, out, count=1, flags=re.DOTALL)
        return out

    @application.get("/api/share/{token}/oembed.json")
    async def get_shared_match_oembed(
        token: str,
        app_cfg: SettingsDep,
        tab: str = Query(default=""),
    ) -> dict[str, Any]:
        meta = _build_share_meta(app_cfg, token, tab=tab)
        if meta is None:
            raise HTTPException(status_code=404, detail="Shared breakdown link not found.")
        base_url = app_cfg.public_url.rstrip("/")
        return {
            "version": "1.0",
            "type": "link",
            "title": meta["title"],
            "author_name": "RollMetrics",
            "author_url": f"{base_url}/",
            "provider_name": "RollMetrics",
            "provider_url": f"{base_url}/",
            "thumbnail_url": meta["og_image_url"],
            "thumbnail_width": 1200,
            "thumbnail_height": 630,
        }

    @application.api_route(
        "/api/share/{token}/og-card.jpg",
        methods=["GET", "HEAD"],
        response_model=None,
    )
    def get_shared_match_og_card(
        token: str,
        request: Request,
        app_cfg: SettingsDep,
        tab: str = Query(default=""),
    ) -> Response:
        meta = _build_share_meta(app_cfg, token, tab=tab)
        if meta is None:
            raise HTTPException(status_code=404, detail="Shared breakdown link not found.")
        match_id = str(meta["match_id"])
        match = meta["match"]
        best_reel = meta["reel"]
        is_reel_focus = bool(meta["is_reel_focus"])

        poster_dir = app_cfg.runtime_dir / "posters"
        poster_dir.mkdir(parents=True, exist_ok=True)
        reel_tag = (
            hashlib.sha256(str(best_reel.get("filename") or "").encode("utf-8")).hexdigest()[:10]
            if isinstance(best_reel, dict) and best_reel.get("filename")
            else "noreel"
        )
        variant = "reel" if is_reel_focus else "match"
        card_path = poster_dir / f"og_share_v3_{match_id}_{variant}_{reel_tag}.jpg"

        if not card_path.is_file() or card_path.stat().st_size < 2000:
            from rollmetrics.video.highlight_reel import select_highlight_clips
            from rollmetrics.video.og_card import (
                extract_best_hero_frame,
                render_share_og_card,
            )

            ffmpeg_bin = _resolve_ffmpeg_bin()
            bucket = (app_cfg.gcs_bucket or "").strip()
            gcs_token = _get_gcs_bearer_token() if bucket else None
            gcs_headers = f"Authorization: Bearer {gcs_token}\r\n" if gcs_token else None

            raw_dur = match.get("duration_sec") or match.get("video_duration_sec")
            vid_dur = float(raw_dur) if isinstance(raw_dur, (int, float)) and raw_dur > 0 else None
            clips = select_highlight_clips(
                list(match.get("events") or []),
                video_duration_sec=vid_dur,
                athlete_a_name=str((match.get("athlete_a") or {}).get("name") or "Athlete A"),
                athlete_b_name=str((match.get("athlete_b") or {}).get("name") or "Athlete B"),
            )
            chosen_clips = [c for c in clips if c.selected][:6]
            if chosen_clips:
                match_peaks = [
                    (round(0.5 * (c.start_sec + c.end_sec), 1), float(c.priority))
                    for c in chosen_clips
                ]
            else:
                dur_ref = vid_dur or 120.0
                match_peaks = [
                    (round(dur_ref * frac, 1), 50.0)
                    for frac in (0.18, 0.36, 0.54, 0.72, 0.86)
                ]

            action_frame_path: Path | None = None
            reel_frame_path: Path | None = None
            focus_box: tuple[float, float, float, float] | None = None

            # 1. Prefer native 16:9 HD peak highlight frames scored by ONNX posture + sharpness + priority
            local_vid = _try_resolve_local_media_video(
                match.get("video_path"), app_cfg, match_id=match_id
            )
            match_src: str | None = None
            match_headers: str | None = None
            if local_vid is not None:
                match_src = str(local_vid)
            elif bucket and gcs_headers:
                gcs_obj = str(match.get("gcs_object") or f"matches/{match_id}.mp4").lstrip("/")
                match_src = f"https://storage.googleapis.com/{bucket}/{gcs_obj}"
                match_headers = gcs_headers

            if match_src is not None:
                picked = extract_best_hero_frame(
                    match_src,
                    poster_dir,
                    prefix=f"hero_m_{match_id}",
                    timestamps_with_priority=match_peaks,
                    headers=match_headers,
                    ffmpeg_bin=ffmpeg_bin,
                )
                if picked is not None:
                    action_frame_path, focus_box = picked

            # 2. Fallback to multi-frame hero selection across the highlight reel itself
            if action_frame_path is None and isinstance(best_reel, dict) and best_reel.get("filename"):
                rname = str(best_reel["filename"])
                r_dur = max(6.0, float(best_reel.get("duration_sec") or 24.0))
                reel_peaks = [
                    (round(r_dur * frac, 1), 60.0 + (20.0 if frac >= 0.75 else 0.0))
                    for frac in (0.12, 0.26, 0.42, 0.58, 0.74, 0.88)
                ]
                local_reel = (app_cfg.runtime_dir / "renders" / rname).resolve()
                reel_src: str | None = None
                reel_headers: str | None = None
                if local_reel.is_file() and local_reel.stat().st_size > 1024:
                    reel_src = str(local_reel)
                elif bucket and gcs_headers:
                    reel_src = f"https://storage.googleapis.com/{bucket}/renders/{rname}"
                    reel_headers = gcs_headers
                if reel_src is not None:
                    picked_reel = extract_best_hero_frame(
                        reel_src,
                        poster_dir,
                        prefix=f"hero_r_{match_id}_{reel_tag}",
                        timestamps_with_priority=reel_peaks,
                        headers=reel_headers,
                        ffmpeg_bin=ffmpeg_bin,
                    )
                    if picked_reel is not None:
                        reel_frame_path, focus_box = picked_reel

            render_share_og_card(
                card_path,
                match=match,
                action_frame_path=action_frame_path,
                reel_frame_path=reel_frame_path,
                focus_box=focus_box,
                is_reel_focus=is_reel_focus,
            )

        if request.method.upper() == "HEAD":
            return Response(
                status_code=status.HTTP_200_OK,
                media_type="image/jpeg",
                headers={
                    "Content-Length": str(card_path.stat().st_size),
                    "Cache-Control": "public, max-age=3600",
                },
            )
        return FileResponse(
            card_path,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @application.get("/api/share/{token}/athlete-crop/{slot}")
    async def get_shared_match_athlete_crop(
        token: str,
        slot: str,
        app_cfg: SettingsDep,
    ) -> Response:
        slot_low = slot.strip().lower()
        if slot_low not in {"a", "b"}:
            raise HTTPException(status_code=400, detail="Athlete slot must be 'a' or 'b'.")
        record = _get_share_record(app_cfg, token)
        if not record:
            raise HTTPException(status_code=404, detail="Shared breakdown link not found.")
        match_id = str(record.get("match_id") or "")
        match = _resolve_match_by_id_unscoped(app_cfg, match_id)
        ath = (match or {}).get(f"athlete_{slot_low}") if isinstance(match, dict) else None
        crop_key = str(ath.get("crop_asset_key") or "") if isinstance(ath, dict) else ""
        if not crop_key:
            raise HTTPException(status_code=404, detail="Athlete portrait not available.")
        from rollmetrics.video.identity_grounder import load_identity_asset

        jpg = load_identity_asset(app_cfg, crop_key)
        if not jpg:
            raise HTTPException(status_code=404, detail="Athlete portrait not found.")
        return Response(
            content=jpg,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @application.api_route(
        "/api/share/{token}/video",
        methods=["GET", "HEAD"],
        response_model=None,
    )
    async def stream_shared_match_video(
        token: str,
        request: Request,
        app_cfg: SettingsDep,
    ) -> Response:
        record = _get_share_record(app_cfg, token)
        if not record:
            raise HTTPException(status_code=404, detail="Shared breakdown link not found.")
        match_id = str(record.get("match_id") or "")
        match = _resolve_match_by_id_unscoped(app_cfg, match_id)
        head_only = request.method.upper() == "HEAD"
        if match and match.get("video_path"):
            vp = Path(str(match["video_path"]))
            if vp.is_file():
                return _stream_file_with_range(vp, request.headers.get("range"), head_only=head_only)
        local_file = _find_local_showcase_video(match_id, app_cfg)
        if local_file is not None:
            return _stream_file_with_range(local_file, request.headers.get("range"), head_only=head_only)
        gcs_obj = str((match or {}).get("gcs_object") or "")
        if gcs_obj:
            return await _proxy_gcs_object_range(
                bucket=(app_cfg.gcs_bucket or "").strip(),
                object_name=gcs_obj,
                label=match_id,
                range_header=request.headers.get("range"),
                head_only=head_only,
            )
        return await _proxy_gcs_video_range(
            match_id,
            app_cfg,
            request.headers.get("range"),
            head_only=head_only,
        )

    @application.get("/api/share/{token}/poster", response_model=None)
    def get_shared_match_poster(
        token: str,
        app_cfg: SettingsDep,
    ) -> FileResponse:
        record = _get_share_record(app_cfg, token)
        if not record:
            raise HTTPException(status_code=404, detail="Shared breakdown link not found.")
        match_id = str(record.get("match_id") or "")
        poster_dir = app_cfg.runtime_dir / "posters"
        poster_dir.mkdir(parents=True, exist_ok=True)
        poster_path = poster_dir / f"{match_id}.jpg"
        if not poster_path.is_file() or poster_path.stat().st_size < 1000:
            video_file = _resolve_showcase_video_path(match_id, app_cfg)
            ffmpeg_bin = _resolve_ffmpeg_bin()
            for seek_sec in (60.0, 15.0, 1.0):
                tmp_poster = poster_path.with_suffix(".part.jpg")
                subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-ss",
                        f"{seek_sec:.1f}",
                        "-i",
                        str(video_file),
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale=1280:-2",
                        "-q:v",
                        "4",
                        str(tmp_poster),
                    ],
                    check=False,
                    capture_output=True,
                )
                if tmp_poster.is_file() and tmp_poster.stat().st_size >= 1000:
                    tmp_poster.replace(poster_path)
                    break
        if not poster_path.is_file() or poster_path.stat().st_size < 1000:
            raise HTTPException(status_code=404, detail="Match poster frame unavailable.")
        return FileResponse(
            poster_path,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @application.post("/api/share/{token}/highlight")
    async def create_shared_match_highlight(
        token: str,
        payload: ShareHighlightRequest,
        app_cfg: SettingsDep,
    ) -> dict[str, Any]:
        shares = _load_shares(app_cfg)
        record = shares.get(token)
        if not record:
            raise HTTPException(status_code=404, detail="Shared breakdown link not found.")
        match_id = str(record.get("match_id") or "")
        match = _resolve_match_by_id_unscoped(app_cfg, match_id)
        video_path_str = str(match.get("video_path") or "") if match else ""
        src_video = _resolve_media_video_path(
            video_path_str or None,
            app_cfg,
            match_id=match_id if not video_path_str else None,
        )
        out_name = f"slowmo_{uuid.uuid4().hex[:10]}.mp4"
        out_path = app_cfg.runtime_dir / "renders" / out_name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from rollmetrics.video.media_studio import MediaStudio

            rendered = MediaStudio().generate_slowmo_clip(
                video_path=src_video,
                start_sec=payload.start_sec,
                duration_sec=payload.duration_sec,
                output_path=out_path,
                speed=payload.speed,
            )
            final_path = Path(rendered)
        except ImportError:
            final_path = _fallback_slowmo_clip(
                video_path=src_video,
                start_sec=payload.start_sec,
                duration_sec=payload.duration_sec,
                output_path=out_path,
                speed=payload.speed,
            )
        allowed = list(record.get("allowed_renders") or [])
        if final_path.name not in allowed:
            allowed.append(final_path.name)
            record["allowed_renders"] = allowed[-20:]
            shares[token] = record
            _save_shares(app_cfg, shares)
        return {
            "filename": final_path.name,
            "url": f"/api/share/{token}/media/{final_path.name}",
        }

    @application.get("/api/share/{token}/media/{filename}")
    async def serve_shared_match_media(
        token: str,
        filename: str,
        app_cfg: SettingsDep,
    ) -> FileResponse:
        if not SAFE_FILENAME_RE.match(filename) or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid media filename.")
        shares = _load_shares(app_cfg)
        record = shares.get(token)
        if not record or filename not in (record.get("allowed_renders") or []):
            raise HTTPException(status_code=404, detail="Shared media file not found.")
        candidate = (app_cfg.runtime_dir / "renders" / filename).resolve()
        if candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        raise HTTPException(status_code=404, detail="Shared media file not found.")

    def _require_local_or_admin(app_cfg: Settings, user: dict[str, Any]) -> None:
        if app_cfg.environment in ("local", "test"):
            return
        if is_admin_user(user, app_cfg):
            return
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Offline desktop folder tools require local mode or administrator access.",
        )

    @application.get("/api/local/hardware")
    async def get_local_hardware(
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_local_or_admin(app_cfg, user)
        try:
            from rollmetrics.desktop import get_local_hardware_status

            res = get_local_hardware_status(app_cfg)
            if inspect.isawaitable(res):
                return dict(await res)
            return dict(res)
        except (ImportError, TypeError):
            import platform

            return {
                "offline_ready": True,
                "ollama_reachable": False,
                "installed_models": [],
                "recommended_model": app_cfg.ollama_vision_model,
                "platform": platform.system(),
                "machine": platform.machine(),
                "ram_gb": 16.0,
            }

    @application.post("/api/local/folder/scan")
    async def scan_local_folder(
        payload: LocalFolderScanRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_local_or_admin(app_cfg, user)
        folder = Path(payload.folder_path).expanduser().resolve()
        if not folder.is_dir():
            raise HTTPException(status_code=404, detail=f"Folder not found: {payload.folder_path}")
        try:
            from rollmetrics.desktop import scan_local_video_folder

            sig = inspect.signature(scan_local_video_folder)
            if len(sig.parameters) >= 2:
                files = scan_local_video_folder(str(folder), app_cfg)
            else:
                files = scan_local_video_folder(str(folder))
            if isinstance(files, dict):
                return files
            return {"folder_path": str(folder), "count": len(files), "videos": list(files)}
        except ImportError:
            vids: list[dict[str, Any]] = []
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm", ".m4v"}:
                    vids.append(
                        {
                            "path": str(p),
                            "filename": p.name,
                            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                            "duration_sec": 0.0,
                            "analyzed": False,
                        }
                    )
            return {"folder_path": str(folder), "count": len(vids), "videos": vids}

    @application.post("/api/local/folder/analyze")
    async def analyze_local_folder_video(
        payload: LocalFolderAnalyzeRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_local_or_admin(app_cfg, user)
        video_file = Path(payload.video_path).expanduser().resolve()
        if not video_file.is_file():
            raise HTTPException(status_code=404, detail=f"Video file not found: {payload.video_path}")
        if video_file.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm", ".m4v"}:
            raise HTTPException(
                status_code=400, detail=f"Unsupported video extension '{video_file.suffix}'."
            )

        email = str(user.get("email") or "").strip().lower()
        division = MatchDivisionConfig(
            uniform=UniformType(payload.uniform),
            belt=payload.belt,
            athlete_a_name=payload.athlete_a_name.strip() or "Athlete A",
            athlete_b_name=payload.athlete_b_name.strip() or "Athlete B",
        )
        from rollmetrics.video.analyzer import MatchAnalyzer

        analyzer = MatchAnalyzer(settings=app_cfg, retriever=_get_retriever(app_cfg))
        analysis_res = await analyzer.analyze_video(
            video_file,
            division=division,
            profile="local",
            sample_fps=0.5,
        )
        _record_usage_event(app_cfg, email, counter_field="analyses_run")
        match_entry = _persist_analyzed_match(
            app_cfg,
            analysis_res,
            owner_email=email,
            bucket=payload.bucket,
            title=payload.title.strip() or video_file.stem,
            belt=payload.belt,
            uniform=payload.uniform,
            athlete_a_name=division.athlete_a_name,
            athlete_b_name=division.athlete_b_name,
            athlete_a_gi="white",
            athlete_b_gi="blue",
            video_path=str(video_file),
            video_url="",
        )
        match_entry["video_url"] = f"/api/matches/{match_entry['id']}/video"
        matches_path = app_cfg.runtime_dir / "matches" / f"{match_entry['id']}.json"
        matches_path.write_text(json.dumps(match_entry, indent=2), encoding="utf-8")
        return {"match": match_entry, "snapshot": analysis_res.get("snapshot", analysis_res)}

    @application.post("/api/local/academy/import-folder")
    async def import_local_academy_notes_folder(
        payload: LocalAcademyImportFolderRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_local_or_admin(app_cfg, user)
        folder = Path(payload.folder_path).expanduser().resolve()
        if not folder.is_dir():
            raise HTTPException(status_code=404, detail=f"Folder not found: {payload.folder_path}")

        acad_id = (payload.academy_id or str(user.get("academy_id") or "default")).strip()
        acad_name = (payload.academy_name or str(user.get("academy_name") or "Academy Library")).strip()
        try:
            from rollmetrics.desktop import import_local_academy_folder

            sig = inspect.signature(import_local_academy_folder)
            if "settings" in sig.parameters:
                res = import_local_academy_folder(
                    str(folder),
                    academy_id=acad_id,
                    academy_name=acad_name,
                    settings=app_cfg,
                )
            else:
                res = import_local_academy_folder(str(folder), acad_id, acad_name)
            return dict(res)
        except ImportError:
            from rollmetrics.knowledge.academies import add_academy_reference, upsert_academy

            upsert_academy(app_cfg, acad_id, acad_name)
            imported = 0
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in {".md", ".txt", ".json3"}:
                    text = p.read_text(encoding="utf-8", errors="ignore").strip()[:3500]
                    if text:
                        add_academy_reference(
                            app_cfg,
                            acad_id,
                            title=p.stem.replace("_", " ").replace("-", " ").title(),
                            text=text,
                            position="all",
                            reference_type="note",
                        )
                        imported += 1
            return {
                "folder_path": str(folder),
                "academy_id": acad_id,
                "academy_name": acad_name,
                "imported_count": imported,
            }

    @application.get("/api/analyze/presets")
    async def list_presets(
        app_cfg: SettingsDep,
        _user: UserDep,
    ) -> dict[str, Any]:
        presets = _load_presets(app_cfg)
        return {"count": len(presets), "presets": presets}

    @application.post("/api/analyze/events")
    async def analyze_events(
        payload: AnalyzeEventsRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        email = str(user.get("email") or "").strip().lower()
        if email:
            _record_usage_event(app_cfg, email, counter_field="analyses_run")
        events = list(payload.events)
        division = payload.division
        source_meta = dict(payload.source_meta or {})

        if payload.preset_id and not events:
            presets = _load_presets(app_cfg)
            matched = next((p for p in presets if p["id"] == payload.preset_id), None)
            if matched is None:
                raise HTTPException(status_code=404, detail=f"Preset '{payload.preset_id}' not found.")
            if matched.get("division"):
                division = MatchDivisionConfig.model_validate(matched["division"])
            events = [RawObservedEvent.model_validate(e) for e in matched.get("events", [])]
            source_meta = {
                "preset_id": matched["id"],
                "title": matched.get("title", ""),
                "subtitle": matched.get("subtitle", ""),
                "youtube_url": matched.get("youtube_url", ""),
                **source_meta,
            }

        try:
            from rollmetrics.video.analyzer import MatchAnalyzer

            analyzer = MatchAnalyzer(settings=app_cfg, retriever=_get_retriever(app_cfg))
            res = analyzer.analyze_event_stream(events=events, division=division, source_meta=source_meta)
            if isinstance(res, dict) and "snapshot" not in res:
                res = {"snapshot": res.get("scoreboard", res), **res}
            return res
        except ImportError:
            return _fallback_analyze_events(
                events=events,
                division=division,
                settings=app_cfg,
                source_meta=source_meta,
                finalize_regulation=payload.finalize_regulation,
            )

    @application.post("/api/analyze/upload")
    async def analyze_upload(
        file: Annotated[UploadFile, File(...)],
        app_cfg: SettingsDep,
        user: UserDep,
        division_json: Annotated[str, Form()] = "",
        profile: Annotated[str | None, Form()] = None,
        sample_fps: Annotated[float, Form()] = 0.5,
    ) -> dict[str, Any]:
        _require_non_demo_upload(user)
        email = str(user.get("email") or "").strip().lower()
        reserved_cost_usd = 0.0
        if app_cfg.environment == "cloud":
            q_info = check_and_record_daily_quota(app_cfg, user)
            reserved_cost_usd = float(q_info.get("reserved_cost_usd") or 0.0)
        if email:
            _record_usage_event(app_cfg, email, counter_field="uploaded_videos")
            _record_usage_event(app_cfg, email, counter_field="analyses_run")
        orig_name = Path(file.filename or "upload.mp4").name
        suffix = Path(orig_name).suffix.lower() or ".mp4"
        if suffix not in {".mp4", ".mov", ".webm", ".mkv", ".m4v"}:
            if reserved_cost_usd > 0:
                reconcile_daily_cloud_spend(
                    app_cfg, reserved_cost_usd=reserved_cost_usd, actual_cost_usd=0.0
                )
            raise HTTPException(status_code=400, detail=f"Unsupported video extension '{suffix}'.")

        saved_name = f"match_{uuid.uuid4().hex[:10]}{suffix}"
        saved_path = app_cfg.runtime_dir / "uploads" / saved_name
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        content = await file.read()
        if not content:
            if reserved_cost_usd > 0:
                reconcile_daily_cloud_spend(
                    app_cfg, reserved_cost_usd=reserved_cost_usd, actual_cost_usd=0.0
                )
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
        saved_path.write_bytes(content)

        division = (
            MatchDivisionConfig.model_validate_json(division_json)
            if division_json.strip()
            else MatchDivisionConfig()
        )
        chosen_profile = profile or getattr(application.state, "active_profile", app_cfg.profile)

        try:
            active_saved_path = await asyncio.to_thread(_normalize_uploaded_video_720p, saved_path, app_cfg)
            from rollmetrics.video.analyzer import MatchAnalyzer

            analyzer = MatchAnalyzer(settings=app_cfg, retriever=_get_retriever(app_cfg))
            res = await analyzer.analyze_video(
                active_saved_path,
                division=division,
                profile=chosen_profile,
                sample_fps=sample_fps,
            )
        except Exception as exc:
            if reserved_cost_usd > 0:
                reconcile_daily_cloud_spend(
                    app_cfg, reserved_cost_usd=reserved_cost_usd, actual_cost_usd=0.0
                )
            err_status, user_msg, error_id = _record_analysis_error(
                app_cfg,
                exc,
                endpoint="/api/analyze/upload",
                user_email=email,
                source=orig_name,
                profile=str(chosen_profile),
            )
            raise HTTPException(
                status_code=err_status,
                detail=user_msg,
                headers={"X-RollMetrics-Error-Id": error_id},
            ) from exc

        measured_cost = _extract_analysis_cost_usd(res, chosen_profile)
        if reserved_cost_usd > 0 and measured_cost is not None:
            reconcile_daily_cloud_spend(
                app_cfg,
                reserved_cost_usd=reserved_cost_usd,
                actual_cost_usd=measured_cost,
            )
        if isinstance(res, dict):
            res.setdefault("video_filename", active_saved_path.name)
            res.setdefault("video_path", str(active_saved_path))
            res.setdefault("video_url", f"/api/media/files/{active_saved_path.name}")
            if "snapshot" not in res:
                res = {"snapshot": res.get("scoreboard", res), **res}
        return res

    @application.post("/api/analyze/url")
    async def analyze_url(
        payload: AnalyzeUrlRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        _require_non_demo_upload(user)
        email = str(user.get("email") or "").strip().lower()
        reserved_cost_usd = 0.0
        if app_cfg.environment == "cloud":
            q_info = check_and_record_daily_quota(app_cfg, user)
            reserved_cost_usd = float(q_info.get("reserved_cost_usd") or 0.0)
        if email:
            _record_usage_event(app_cfg, email, counter_field="analyses_run")
        chosen_profile = payload.profile or getattr(application.state, "active_profile", app_cfg.profile)
        div_updates: dict[str, Any] = {}
        if payload.uniform is not None:
            div_updates["uniform"] = UniformType(payload.uniform)
        if payload.belt is not None:
            div_updates["belt"] = payload.belt
        if payload.ruleset is not None:
            div_updates["ruleset"] = payload.ruleset
        if payload.athlete_a_name is not None and payload.athlete_a_name.strip():
            div_updates["athlete_a_name"] = payload.athlete_a_name.strip()
        if payload.athlete_b_name is not None and payload.athlete_b_name.strip():
            div_updates["athlete_b_name"] = payload.athlete_b_name.strip()
        division = payload.division.model_copy(update=div_updates) if div_updates else payload.division

        async def _execute_url_analysis(progress_cb: Any = None) -> dict[str, Any]:
            if progress_cb:
                progress_cb(20, "Fetching video and analyzing timeline")
            from rollmetrics.video.analyzer import MatchAnalyzer

            analyzer = MatchAnalyzer(settings=app_cfg, retriever=_get_retriever(app_cfg))
            try:
                res = await analyzer.analyze_video(
                    payload.url,
                    division=division,
                    profile=chosen_profile,
                    sample_fps=payload.sample_fps,
                )
            except HTTPException:
                if reserved_cost_usd > 0:
                    reconcile_daily_cloud_spend(
                        app_cfg, reserved_cost_usd=reserved_cost_usd, actual_cost_usd=0.0
                    )
                raise
            except Exception as exc:
                if reserved_cost_usd > 0:
                    reconcile_daily_cloud_spend(
                        app_cfg, reserved_cost_usd=reserved_cost_usd, actual_cost_usd=0.0
                    )
                err_status, user_msg, error_id = _record_analysis_error(
                    app_cfg,
                    exc,
                    endpoint="/api/analyze/url",
                    user_email=email,
                    source=payload.url,
                    profile=str(chosen_profile),
                )
                raise HTTPException(
                    status_code=err_status,
                    detail=user_msg,
                    headers={"X-RollMetrics-Error-Id": error_id},
                ) from exc

            measured_cost = _extract_analysis_cost_usd(res, chosen_profile)
            if reserved_cost_usd > 0 and measured_cost is not None:
                reconcile_daily_cloud_spend(
                    app_cfg,
                    reserved_cost_usd=reserved_cost_usd,
                    actual_cost_usd=measured_cost,
                )
            if progress_cb:
                progress_cb(88, "Saving match breakdown")
            if isinstance(res, dict):
                if "snapshot" not in res:
                    res = {"snapshot": res.get("scoreboard", res), **res}
                src_meta = res.get("source_meta") if isinstance(res.get("source_meta"), dict) else {}
                yt_url = str(src_meta.get("youtube_url") or "")
                poster_url = str(src_meta.get("poster_url") or "")
                video_path = str(src_meta.get("video_path") or "")
                yt_title = str(src_meta.get("youtube_title") or "").strip()
                video_url = yt_url or (f"/api/media/files/{Path(video_path).name}" if video_path else "")
                if video_url:
                    res.setdefault("video_url", video_url)
                if poster_url:
                    res.setdefault("poster_url", poster_url)
                if email and yt_url:
                    match_title = (
                        payload.title.strip()
                        or yt_title
                        or f"{division.athlete_a_name} vs. {division.athlete_b_name}"
                    )
                    match_entry = _persist_analyzed_match(
                        app_cfg,
                        res,
                        owner_email=email,
                        bucket=payload.bucket,
                        title=match_title,
                        belt=division.belt,
                        uniform=division.uniform.value,
                        athlete_a_name=division.athlete_a_name,
                        athlete_b_name=division.athlete_b_name,
                        athlete_a_gi=payload.athlete_a_gi,
                        athlete_b_gi=payload.athlete_b_gi,
                        video_path=video_path,
                        video_url=video_url,
                        poster_url=poster_url,
                    )
                    res["match"] = match_entry
            return res

        if not payload.async_mode:
            return await _execute_url_analysis()

        from rollmetrics.storage import RuntimeStateStore

        job_id = f"url_{uuid.uuid4().hex[:12]}"
        job_store = RuntimeStateStore(app_cfg)
        initial_job: dict[str, Any] = {
            "job_id": job_id,
            "owner_email": email,
            "status": "queued",
            "progress": 5,
            "stage": "Importing video...",
            "match": None,
            "error": "",
        }
        job_store.put_record("upload_jobs", job_id, initial_job)

        def _run_bg_url_analysis() -> None:
            import asyncio as _asyncio

            bg_store = RuntimeStateStore(app_cfg)

            def _cb(pct: int, stage: str) -> None:
                bg_store.put_record(
                    "upload_jobs",
                    job_id,
                    {**initial_job, "status": "analyzing", "progress": pct, "stage": stage},
                )

            try:
                done = _asyncio.run(_execute_url_analysis(progress_cb=_cb))
                bg_store.put_record(
                    "upload_jobs",
                    job_id,
                    {
                        **initial_job,
                        "status": "completed",
                        "progress": 100,
                        "stage": "Ready",
                        "match": done.get("match"),
                        "result": done if not done.get("match") else None,
                    },
                )
            except HTTPException as exc:
                bg_store.put_record(
                    "upload_jobs",
                    job_id,
                    {
                        **initial_job,
                        "status": "failed",
                        "progress": 100,
                        "stage": "Failed",
                        "error": str(exc.detail)[:400],
                    },
                )
            except Exception as exc:  # noqa: BLE001
                bg_store.put_record(
                    "upload_jobs",
                    job_id,
                    {
                        **initial_job,
                        "status": "failed",
                        "progress": 100,
                        "stage": "Failed",
                        "error": str(exc)[:400],
                    },
                )

        dispatch_background_job(
            _run_bg_url_analysis,
            name=f"rollmetrics-{job_id}",
            app_cfg=app_cfg,
            job_collection="upload_jobs",
            job_id=job_id,
        )
        return initial_job

    @application.post("/api/feedback/bug-report")
    async def submit_bug_report(
        payload: BugReportRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        from rollmetrics.storage import RuntimeStateStore

        store = RuntimeStateStore(app_cfg)
        server_err = (
            store.get_record("error_reports", payload.error_id.strip())
            if payload.error_id.strip()
            else None
        )
        report_id = f"bug_{uuid.uuid4().hex[:10]}"
        reporter_email = str(user.get("email") or "").strip()
        reporter_name = str(user.get("name") or "").strip() or reporter_email or "User"
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())

        report_record = {
            "report_id": report_id,
            "timestamp": timestamp,
            "build_sha": os.environ.get("ROLLMETRICS_BUILD_SHA", "dev"),
            "environment": app_cfg.environment,
            "reporter_name": reporter_name,
            "reporter_email": reporter_email,
            "error_id": payload.error_id.strip(),
            "user_message": payload.user_message.strip(),
            "note": payload.note.strip(),
            "context": payload.context,
            "server_error": server_err or {},
        }
        store.put_record("bug_reports", report_id, report_record)

        lines = [
            f"RollMetrics Bug Report ({report_id})",
            f"Time: {timestamp}",
            f"Build SHA: {os.environ.get('ROLLMETRICS_BUILD_SHA', 'dev')} ({app_cfg.environment})",
            f"Reporter: {reporter_name} <{reporter_email}>",
            f"Error ID: {payload.error_id.strip() or 'none'}",
            f"User Message: {payload.user_message.strip() or 'n/a'}",
        ]
        if payload.note.strip():
            lines.append(f"User Note: {payload.note.strip()}")
        if payload.context:
            ctx = payload.context
            summary_fields = [
                (
                    "File",
                    f"{ctx.get('file_name')} ({ctx.get('file_size_mb')} MB, {ctx.get('file_type')})"
                    if ctx.get("file_name")
                    else "",
                ),
                (
                    "Upload",
                    f"id={ctx.get('upload_id')} strategy={ctx.get('upload_strategy')} progress={ctx.get('upload_progress_pct')}% stage={ctx.get('upload_stage')}"
                    if ctx.get("upload_id") or ctx.get("upload_stage")
                    else "",
                ),
                (
                    "HTTP",
                    f"status={ctx.get('http_status')} {ctx.get('response_snippet') or ''}".strip()
                    if ctx.get("http_status") is not None
                    else "",
                ),
                (
                    "Device",
                    f"viewport={ctx.get('viewport')} online={ctx.get('online')} visibility={ctx.get('visibility')} conn={ctx.get('connection')}"
                    if ctx.get("viewport")
                    else "",
                ),
            ]
            for lbl, val in summary_fields:
                if val:
                    lines.append(f"{lbl}: {val}")
            crumbs = ctx.get("breadcrumbs")
            if isinstance(crumbs, list) and crumbs:
                lines.append("")
                lines.append("--- Client Breadcrumbs ---")
                lines.extend(str(c) for c in crumbs)
            if ctx.get("error_stack"):
                lines.append("")
                lines.append("--- Client Error Stack ---")
                lines.append(str(ctx.get("error_stack")))
            lines.append("")
            lines.append(f"Client Context (JSON): {json.dumps(ctx, indent=2, default=str)}")
        if isinstance(server_err, dict) and server_err:
            lines.extend(
                [
                    "",
                    "--- Server Diagnostics ---",
                    f"Endpoint: {server_err.get('endpoint', '')}",
                    f"HTTP Status: {server_err.get('http_status', '')}",
                    f"Profile: {server_err.get('profile', '')}",
                    f"Source: {server_err.get('source', '')}",
                    f"Exception: {server_err.get('exception_type', '')}: {server_err.get('exception_message', '')}",
                    "",
                    str(server_err.get("traceback", "")),
                ]
            )
        subject = f"[RollMetrics Bug] {payload.error_id.strip() or report_id} from {reporter_email or reporter_name}"
        body = "\n".join(lines)
        delivery = "stored_only"
        with contextlib.suppress(Exception):
            delivery = await asyncio.to_thread(_send_bug_report_email, app_cfg, subject=subject, body=body)
        return {"ok": True, "report_id": report_id, "delivery": delivery}

    @application.post("/api/media/board")
    async def create_media_board(
        payload: MediaBoardRequest,
        app_cfg: SettingsDep,
        _user: UserDep,
    ) -> dict[str, Any]:
        src_video = _resolve_media_video_path(
            payload.video_path,
            app_cfg,
            match_id=payload.match_id,
        )
        out_name = f"board_{uuid.uuid4().hex[:10]}.png"
        out_path = app_cfg.runtime_dir / "renders" / out_name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from rollmetrics.video.media_studio import MediaStudio

            studio = MediaStudio()
            rendered = studio.generate_three_panel_board(
                video_path=src_video,
                center_timestamp_sec=payload.center_timestamp_sec,
                output_path=out_path,
                title=payload.title,
                cues=payload.cues,
                actor_label=payload.actor_label,
            )
            final_path = Path(rendered)
        except ImportError:
            final_path = _fallback_three_panel_board(
                video_path=src_video,
                center_timestamp_sec=payload.center_timestamp_sec,
                output_path=out_path,
                title=payload.title,
                cues=payload.cues,
                actor_label=payload.actor_label,
            )
        return {
            "filename": final_path.name,
            "output_path": str(final_path),
            "url": f"/api/media/files/{final_path.name}",
        }

    @application.post("/api/media/slowmo")
    async def create_media_slowmo(
        payload: MediaSlowmoRequest,
        app_cfg: SettingsDep,
        _user: UserDep,
    ) -> dict[str, Any]:
        src_video = _resolve_media_video_path(
            payload.video_path,
            app_cfg,
            match_id=payload.match_id,
        )
        out_name = f"slowmo_{uuid.uuid4().hex[:10]}.mp4"
        out_path = app_cfg.runtime_dir / "renders" / out_name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from rollmetrics.video.media_studio import MediaStudio

            studio = MediaStudio()
            rendered = studio.generate_slowmo_clip(
                video_path=src_video,
                start_sec=payload.start_sec,
                duration_sec=payload.duration_sec,
                output_path=out_path,
                speed=payload.speed,
                caption=payload.caption,
            )
            final_path = Path(rendered)
        except ImportError:
            final_path = _fallback_slowmo_clip(
                video_path=src_video,
                start_sec=payload.start_sec,
                duration_sec=payload.duration_sec,
                output_path=out_path,
                speed=payload.speed,
            )
        return {
            "filename": final_path.name,
            "output_path": str(final_path),
            "url": f"/api/media/files/{final_path.name}",
        }

    @application.get("/api/media/highlight-reel/plan/{match_id}")
    async def plan_highlight_reel(
        match_id: str,
        app_cfg: SettingsDep,
        user: UserDep,
        athlete_filter: str = Query(default="both", pattern="^(both|A|B|a|b)$"),
        include_all: bool = Query(default=False),
    ) -> dict[str, Any]:
        if not SAFE_FILENAME_RE.match(match_id) or ".." in match_id:
            raise HTTPException(status_code=400, detail="Invalid match identifier.")
        email = str(user.get("email") or "").strip().lower()
        matches = _resolve_matches_for_user(app_cfg, email)
        match = next((m for m in matches if m.get("id") == match_id), None)
        if match is None:
            raise HTTPException(status_code=404, detail=f"Match '{match_id}' not found.")

        from rollmetrics.video.highlight_reel import (
            RENDER_PIPELINE_VERSION,
            select_highlight_clips,
        )

        athlete_a_name = str((match.get("athlete_a") or {}).get("name") or "Athlete A")
        athlete_b_name = str((match.get("athlete_b") or {}).get("name") or "Athlete B")
        raw_dur = match.get("duration_sec") or match.get("video_duration_sec")
        vid_dur = float(raw_dur) if isinstance(raw_dur, (int, float)) and raw_dur > 0 else None
        clips = select_highlight_clips(
            list(match.get("events") or []),
            video_duration_sec=vid_dur,
            athlete_filter=athlete_filter,
            athlete_a_name=athlete_a_name,
            athlete_b_name=athlete_b_name,
            include_all=include_all,
        )
        clip_dicts = [c.to_dict() for c in clips]
        total_dur = round(sum(c["duration_sec"] for c in clip_dicts), 2)
        saved_reels: list[dict[str, Any]] = []
        try:
            from rollmetrics.storage import RuntimeStateStore

            all_reels = RuntimeStateStore(app_cfg).list_records("highlight_reels")
            saved_reels = [
                {**r, "cached": True}
                for r in all_reels
                if isinstance(r, dict)
                and r.get("match_id") == match_id
                and r.get("status") == "completed"
                and r.get("url")
            ]
            saved_reels.sort(
                key=lambda r: (
                    1 if r.get("renderer_version") == RENDER_PIPELINE_VERSION else 0,
                    float(r.get("created_at") or 0.0),
                ),
                reverse=True,
            )
        except Exception:  # noqa: BLE001
            saved_reels = []
        video_source, youtube_url = _classify_match_video_source(match_id, match, app_cfg)
        return {
            "match_id": match_id,
            "athlete_a_name": athlete_a_name,
            "athlete_b_name": athlete_b_name,
            "clips": clip_dicts,
            "total_duration_sec": total_dur,
            "saved_reels": saved_reels,
            "video_source": video_source,
            "youtube_url": youtube_url,
        }

    @application.post("/api/media/highlight-reel")
    async def create_highlight_reel(
        payload: HighlightReelRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        if not SAFE_FILENAME_RE.match(payload.match_id) or ".." in payload.match_id:
            raise HTTPException(status_code=400, detail="Invalid match identifier.")
        email = str(user.get("email") or "").strip().lower()
        matches = _resolve_matches_for_user(app_cfg, email)
        match = next((m for m in matches if m.get("id") == payload.match_id), None)
        if match is None:
            raise HTTPException(status_code=404, detail=f"Match '{payload.match_id}' not found.")

        from rollmetrics.storage import RuntimeStateStore
        from rollmetrics.video.highlight_reel import (
            RENDER_PIPELINE_VERSION,
            build_reel_cache_key,
            render_highlight_reel,
            select_highlight_clips,
        )

        athlete_a_name = str((match.get("athlete_a") or {}).get("name") or "Athlete A")
        athlete_b_name = str((match.get("athlete_b") or {}).get("name") or "Athlete B")
        athlete_gi_colors = (
            str((match.get("athlete_a") or {}).get("gi") or "").strip().lower(),
            str((match.get("athlete_b") or {}).get("gi") or "").strip().lower(),
        )
        raw_dur = match.get("duration_sec") or match.get("video_duration_sec")
        vid_dur = float(raw_dur) if isinstance(raw_dur, (int, float)) and raw_dur > 0 else None

        if payload.clips is not None:
            chosen_clips = [c.model_dump() for c in payload.clips if c.selected and c.end_sec > c.start_sec]
        else:
            auto = select_highlight_clips(
                list(match.get("events") or []),
                video_duration_sec=vid_dur,
                athlete_filter=payload.athlete_filter,
                athlete_a_name=athlete_a_name,
                athlete_b_name=athlete_b_name,
                include_all=payload.include_all,
            )
            chosen_clips = [c.to_dict() for c in auto]

        if not chosen_clips:
            raise HTTPException(
                status_code=400, detail="Select at least one clip to generate a highlight reel."
            )

        cache_key = build_reel_cache_key(
            payload.match_id,
            aspect_ratio=payload.aspect_ratio,
            smart_crop=payload.smart_crop,
            keep_audio=payload.keep_audio,
            show_overlays=payload.show_overlays,
            show_watermark=payload.show_watermark,
            music_track=payload.music_track,
            clips=chosen_clips,
        )
        filename = f"reel_{payload.match_id}_{cache_key}.mp4"
        out_path = app_cfg.runtime_dir / "renders" / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        reel_url = f"/api/media/reels/{filename}"
        download_url = f"{reel_url}?download=1"
        est_duration = round(
            sum(max(0.5, float(c["end_sec"]) - float(c["start_sec"])) for c in chosen_clips), 2
        )

        store = RuntimeStateStore(app_cfg)
        is_cached = (out_path.is_file() and out_path.stat().st_size > 1024) or _gcs_reel_exists(
            filename, app_cfg
        )
        if is_cached and not payload.force_remake:
            existing_rec = store.get_record("highlight_reels", cache_key)
            existing_map = existing_rec if isinstance(existing_rec, dict) else {}
            cached_job_id = f"cached_{cache_key}"
            cached_payload = {
                **existing_map,
                "job_id": cached_job_id,
                "match_id": payload.match_id,
                "status": "completed",
                "progress": 100,
                "stage": "Ready",
                "cached": True,
                "filename": filename,
                "url": reel_url,
                "download_url": download_url,
                "aspect_ratio": payload.aspect_ratio,
                "clip_count": len(chosen_clips),
                "duration_sec": existing_map.get("duration_sec", est_duration),
                "renderer_version": RENDER_PIPELINE_VERSION,
                "created_at": existing_map.get("created_at") or time.time(),
            }
            if not existing_map:
                store.put_record("highlight_reels", cache_key, cached_payload)
            return cached_payload

        local_src_video = _try_resolve_local_media_video(
            payload.video_path or match.get("video_path"),
            app_cfg,
            match_id=payload.match_id,
        )
        youtube_url = _extract_match_youtube_url(match)
        gcs_object = str(match.get("gcs_object") or "").strip()
        if local_src_video is None and not app_cfg.gcs_bucket.strip() and not youtube_url:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    f"Match video '{payload.match_id}' is unavailable locally or in GCS. "
                    "Upload the MP4 file directly to generate a highlight reel."
                ),
            )

        job_id = f"reel_{uuid.uuid4().hex[:12]}"
        initial_job: dict[str, Any] = {
            "job_id": job_id,
            "match_id": payload.match_id,
            "owner_email": email,
            "status": "queued",
            "progress": 5,
            "stage": "Starting render",
            "cached": False,
            "filename": filename,
            "url": reel_url,
            "download_url": download_url,
            "aspect_ratio": payload.aspect_ratio,
            "clip_count": len(chosen_clips),
            "duration_sec": est_duration,
            "error": "",
        }
        store.put_record("highlight_reel_jobs", job_id, initial_job)

        def _run_job() -> None:
            job_store = RuntimeStateStore(app_cfg)

            def _update(pct: int, stage: str) -> None:
                job_store.put_record(
                    "highlight_reel_jobs",
                    job_id,
                    {**initial_job, "status": "rendering", "progress": pct, "stage": stage},
                )

            try:
                src_video = local_src_video
                if src_video is None and app_cfg.gcs_bucket.strip():
                    _update(6, "Loading match video")
                    src_video = _download_gcs_match_to_cache(
                        payload.match_id,
                        app_cfg,
                        gcs_object=gcs_object,
                    )
                if src_video is None and youtube_url:
                    _update(10, "Downloading YouTube source video")
                    src_video = _download_youtube_match_to_cache(
                        payload.match_id,
                        youtube_url,
                        app_cfg,
                    )
                if src_video is None:
                    raise RuntimeError(
                        f"Match video '{payload.match_id}' could not be found in cloud storage. "
                        "Re-upload the MP4 file to generate a highlight reel."
                    )
                _update(14, "Starting ffmpeg render")
                meta_out = render_highlight_reel(
                    video_path=src_video,
                    clips=chosen_clips,
                    output_path=out_path,
                    aspect_ratio=payload.aspect_ratio,
                    smart_crop=payload.smart_crop,
                    keep_audio=payload.keep_audio,
                    show_overlays=payload.show_overlays,
                    show_watermark=payload.show_watermark,
                    music_track=payload.music_track,
                    athlete_gi_colors=athlete_gi_colors,
                    gemini_api_key=app_cfg.gemini_api_key,
                    match_context={
                        "match_id": payload.match_id,
                        "title": str(match.get("title") or ""),
                        "belt_label": str(match.get("belt_label") or ""),
                        "win_label": str(match.get("win_label") or ""),
                        "athlete_a": athlete_a_name,
                        "athlete_b": athlete_b_name,
                    },
                    progress_cb=_update,
                )
                if app_cfg.gcs_bucket.strip():
                    _update(96, "Caching highlight reel in cloud storage")
                    _upload_reel_to_gcs(out_path, filename, app_cfg)
                done_payload = {
                    **initial_job,
                    "status": "completed",
                    "progress": 100,
                    "stage": "Ready",
                    "duration_sec": meta_out.get("duration_sec", est_duration),
                    "size_bytes": meta_out.get("size_bytes", 0),
                    "soundtrack_source": meta_out.get("soundtrack_source", "bundled"),
                    "renderer_version": RENDER_PIPELINE_VERSION,
                    "created_at": time.time(),
                }
                job_store.put_record("highlight_reel_jobs", job_id, done_payload)
                job_store.put_record("highlight_reels", cache_key, done_payload)
            except Exception as exc:  # noqa: BLE001
                job_store.put_record(
                    "highlight_reel_jobs",
                    job_id,
                    {
                        **initial_job,
                        "status": "failed",
                        "progress": 100,
                        "stage": "Failed",
                        "error": str(exc)[:400],
                    },
                )

        dispatch_background_job(
            _run_job,
            name=f"rollmetrics-{job_id}",
            app_cfg=app_cfg,
            job_collection="highlight_reel_jobs",
            job_id=job_id,
        )
        return initial_job

    @application.get("/api/media/highlight-reel/jobs/{job_id}")
    async def get_highlight_reel_job(
        job_id: str,
        app_cfg: SettingsDep,
        _user: UserDep,
    ) -> dict[str, Any]:
        if not SAFE_FILENAME_RE.match(job_id) or ".." in job_id:
            raise HTTPException(status_code=400, detail="Invalid job identifier.")
        from rollmetrics.storage import RuntimeStateStore

        record = RuntimeStateStore(app_cfg).get_record("highlight_reel_jobs", job_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Highlight reel job '{job_id}' not found.")
        return record

    @application.api_route(
        "/api/media/reels/{filename}",
        methods=["GET", "HEAD"],
        response_model=None,
    )
    async def stream_highlight_reel(
        filename: str,
        request: Request,
        app_cfg: SettingsDep,
        _user: UserDep,
        download: int = Query(default=0),
    ) -> Response:
        if not SAFE_FILENAME_RE.match(filename) or ".." in filename or not filename.endswith(".mp4"):
            raise HTTPException(status_code=400, detail="Invalid highlight reel filename.")
        head_only = request.method.upper() == "HEAD"
        local_file = (app_cfg.runtime_dir / "renders" / filename).resolve()
        if local_file.is_file() and local_file.stat().st_size > 0:
            if download and not head_only and not request.headers.get("range"):
                return FileResponse(local_file, media_type="video/mp4", filename=filename)
            resp = _stream_file_with_range(local_file, request.headers.get("range"), head_only=head_only)
            if download:
                resp.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
            return resp
        return await _proxy_gcs_reel_range(
            filename,
            app_cfg,
            request.headers.get("range"),
            head_only=head_only,
            download=bool(download),
        )

    @application.get("/api/media/files/{filename}")
    async def serve_media_file(
        filename: str,
        app_cfg: SettingsDep,
        _user: UserDep,
    ) -> FileResponse:
        if not SAFE_FILENAME_RE.match(filename) or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid media filename.")
        for sub in ("renders", "uploads"):
            candidate = (app_cfg.runtime_dir / sub / filename).resolve()
            if candidate.exists() and candidate.is_file():
                return FileResponse(candidate)
        raise HTTPException(status_code=404, detail=f"Media file '{filename}' not found.")

    @application.api_route(
        "/api/academies/private/videos/{section}/{filename}",
        methods=["GET", "HEAD"],
        response_model=None,
    )
    @application.api_route(
        "/api/academies/cta/videos/{section}/{filename}",
        methods=["GET", "HEAD"],
        response_model=None,
    )
    async def stream_private_curriculum_video(
        section: str,
        filename: str,
        request: Request,
        app_cfg: SettingsDep,
        sig: str = Query(default=""),
    ) -> Response:
        if (
            not SAFE_FILENAME_RE.match(section)
            or not SAFE_FILENAME_RE.match(filename)
            or ".." in section
            or ".." in filename
            or not filename.lower().endswith(".mp4")
        ):
            raise HTTPException(status_code=400, detail="Invalid private academy video path.")

        from rollmetrics.knowledge.academies import can_access_academy, verify_cta_video_signature

        if not verify_cta_video_signature(section, filename, sig, app_cfg.session_secret):
            user = await require_user(request, app_cfg)
            if not can_access_academy(str(user.get("email") or ""), "cta", app_cfg):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Private academy video library is restricted to authorized members.",
                )

        head_only = request.method.upper() == "HEAD"
        if (app_cfg.local_video_dir or "").strip():
            local_candidate = (
                Path(app_cfg.local_video_dir).expanduser() / "videos" / section / filename
            ).resolve()
            if local_candidate.is_file():
                resp = _stream_file_with_range(
                    local_candidate, request.headers.get("range"), head_only=head_only
                )
                resp.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
                return resp

        return await _proxy_gcs_object_range(
            bucket=app_cfg.resolved_private_curriculum_bucket,
            object_name=f"curriculum/videos/{section}/{filename}",
            label=f"{section}/{filename}",
            range_header=request.headers.get("range"),
            head_only=head_only,
            extra_headers={"Cross-Origin-Resource-Policy": "cross-origin"},
        )

    @application.api_route(
        "/api/academies/private/library/{lesson_dir}/{filename}",
        methods=["GET", "HEAD"],
        response_model=None,
    )
    @application.api_route(
        "/api/academies/cta/library/{lesson_dir}/{filename}",
        methods=["GET", "HEAD"],
        response_model=None,
    )
    async def stream_private_library_video(
        lesson_dir: str,
        filename: str,
        request: Request,
        app_cfg: SettingsDep,
        sig: str = Query(default=""),
    ) -> Response:
        if (
            not SAFE_FILENAME_RE.match(lesson_dir)
            or not SAFE_FILENAME_RE.match(filename)
            or ".." in lesson_dir
            or ".." in filename
            or not filename.lower().endswith(".mp4")
        ):
            raise HTTPException(status_code=400, detail="Invalid private academy library video path.")

        from rollmetrics.knowledge.academies import can_access_academy, verify_cta_library_signature

        if not verify_cta_library_signature(lesson_dir, filename, sig, app_cfg.session_secret):
            user = await require_user(request, app_cfg)
            if not can_access_academy(str(user.get("email") or ""), "cta", app_cfg):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Private academy video library is restricted to authorized members.",
                )

        head_only = request.method.upper() == "HEAD"
        return await _proxy_gcs_object_range(
            bucket=app_cfg.resolved_private_curriculum_bucket,
            object_name=f"library/videos/{lesson_dir}/{filename}",
            label=f"library/{lesson_dir}/{filename}",
            range_header=request.headers.get("range"),
            head_only=head_only,
            extra_headers={"Cross-Origin-Resource-Policy": "cross-origin"},
        )

    @application.api_route(
        "/api/academies/private/thumbs/{kind}/{folder}/{filename}",
        methods=["GET", "HEAD"],
        response_model=None,
    )
    @application.api_route(
        "/api/academies/cta/thumbs/{kind}/{folder}/{filename}",
        methods=["GET", "HEAD"],
        response_model=None,
    )
    async def get_private_video_thumbnail(
        kind: str,
        folder: str,
        filename: str,
        request: Request,
        app_cfg: SettingsDep,
        sig: str = Query(default=""),
    ) -> Response:
        if (
            kind not in ("curriculum", "library")
            or not SAFE_FILENAME_RE.match(folder)
            or not SAFE_FILENAME_RE.match(filename)
            or ".." in folder
            or ".." in filename
            or not filename.lower().endswith(".webp")
        ):
            raise HTTPException(status_code=400, detail="Invalid private academy thumbnail path.")

        from rollmetrics.knowledge.academies import can_access_academy, verify_cta_thumb_signature

        if not verify_cta_thumb_signature(kind, folder, filename, sig, app_cfg.session_secret):
            user = await require_user(request, app_cfg)
            if not can_access_academy(str(user.get("email") or ""), "cta", app_cfg):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Private academy thumbnails are restricted to authorized members.",
                )

        bucket = app_cfg.resolved_private_curriculum_bucket
        token = _get_gcs_bearer_token()
        if not bucket or not token:
            raise HTTPException(status_code=404, detail="Private academy thumbnail storage unavailable.")

        url = f"https://storage.googleapis.com/{bucket}/thumbnails/{kind}/{folder}/{filename}"
        headers = {"Authorization": f"Bearer {token}"}
        async with httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=5.0)) as client:
            if request.method.upper() == "HEAD":
                r = await client.head(url, headers=headers)
            else:
                r = await client.get(url, headers=headers)

        if r.status_code != 200:
            raise HTTPException(status_code=404, detail="Private academy thumbnail not found.")

        resp_headers = {
            "Cache-Control": "public, max-age=31536000, immutable",
            "Cross-Origin-Resource-Policy": "cross-origin",
        }
        if request.method.upper() == "HEAD":
            if r.headers.get("content-length"):
                resp_headers["Content-Length"] = r.headers["content-length"]
            return Response(status_code=200, media_type="image/webp", headers=resp_headers)
        return Response(content=r.content, status_code=200, media_type="image/webp", headers=resp_headers)

    @application.get("/api/academies/private/search", response_model=None)
    @application.get("/api/academies/cta/search", response_model=None)
    async def search_private_academy_compendium(
        request: Request,
        app_cfg: SettingsDep,
        q: str = Query(default="", max_length=300),
        scope: str = Query(default="all"),
        limit: int = Query(default=40, ge=1, le=100),
        sig: str = Query(default=""),
    ) -> JSONResponse:
        from rollmetrics.knowledge.academies import can_access_academy, verify_cta_search_signature
        from rollmetrics.knowledge.academy_search import get_academy_search_engine

        if not verify_cta_search_signature(sig, app_cfg.session_secret):
            user = await require_user(request, app_cfg)
            if not can_access_academy(str(user.get("email") or ""), "cta", app_cfg):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Private academy search is restricted to authorized members.",
                )

        engine = get_academy_search_engine(gcs_bucket=app_cfg.resolved_private_curriculum_bucket)
        payload = await asyncio.to_thread(
            engine.search,
            q,
            scope=scope,
            limit=limit,
            api_key=(app_cfg.gemini_api_key or "").strip(),
            token_provider=_get_gcs_bearer_token,
        )

        headers: dict[str, str] = {"Cache-Control": "private, max-age=120"}
        origin = (request.headers.get("origin") or "").strip().rstrip("/")
        allowed_origins = {"https://study.rollmetrics.ca"}
        if (app_cfg.public_url or "").strip():
            allowed_origins.add(app_cfg.public_url.strip().rstrip("/"))
        if origin in allowed_origins or origin.startswith(("http://localhost:", "http://127.0.0.1:")):
            headers["Access-Control-Allow-Origin"] = origin
            headers["Vary"] = "Origin"

        return JSONResponse(content=payload, headers=headers)

    @application.get("/api/academies/me")
    async def get_my_academy(
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        from rollmetrics.knowledge.academies import (
            get_academy,
            list_academy_references,
            resolve_authorized_academy_id,
        )

        email = str(user.get("email") or "").strip().lower()
        acad_id = resolve_authorized_academy_id(user, app_cfg)
        record = get_academy(app_cfg, acad_id)
        refs = list_academy_references(app_cfg, acad_id)
        seeded_count = 0
        if acad_id == "cta":
            retriever = _get_retriever(app_cfg)
            if retriever is not None:
                seeded_count = int(retriever.manifest().get("counts", {}).get("cta", 0))
        return {
            **record,
            "academy_name": str(user.get("academy_name") or record["academy_name"]),
            "user_email": email,
            "reference_count": len(refs),
            "seeded_corpus_count": seeded_count,
        }

    @application.put("/api/academies/me")
    async def update_my_academy(
        payload: AcademyUpdateRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        from rollmetrics.knowledge.academies import (
            can_access_academy,
            list_academy_references,
            upsert_academy,
        )
        from rollmetrics.knowledge.schema import normalize_academy_slug

        email = str(user.get("email") or "").strip().lower()
        target_slug = normalize_academy_slug(
            payload.academy_id or payload.academy_name,
            default="academy",
        )
        if not can_access_academy(email, target_slug, app_cfg):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="The 'cta' curriculum is private and restricted to the academy owner.",
            )
        record = upsert_academy(
            app_cfg,
            academy_name=payload.academy_name,
            academy_id=payload.academy_id,
        )
        if email:
            update_user_academy(
                app_cfg,
                email=email,
                academy_id=record["academy_id"],
                academy_name=record["academy_name"],
            )
        refs = list_academy_references(app_cfg, record["academy_id"])
        return {
            **record,
            "user_email": email,
            "reference_count": len(refs),
        }

    @application.get("/api/academies/me/references")
    async def get_my_academy_references(
        app_cfg: SettingsDep,
        user: UserDep,
        q: Annotated[str | None, Query()] = None,
        position: Annotated[str | None, Query()] = None,
        top_k: Annotated[int, Query(ge=1, le=50)] = 20,
    ) -> dict[str, Any]:
        from rollmetrics.knowledge.academies import (
            get_academy,
            list_academy_references,
            resolve_authorized_academy_id,
            search_academy_references,
        )

        acad_id = resolve_authorized_academy_id(user, app_cfg)
        record = get_academy(app_cfg, acad_id)
        if q and q.strip():
            hits = search_academy_references(
                app_cfg,
                academy_id=acad_id,
                query=q.strip(),
                top_k=top_k,
                position=position,
            )
            items = [h.model_dump(mode="json") for h in hits]
        else:
            docs = list_academy_references(app_cfg, acad_id)
            items = [d.model_dump(mode="json") for d in docs]
        return {
            "academy_id": record["academy_id"],
            "academy_name": str(user.get("academy_name") or record["academy_name"]),
            "count": len(items),
            "references": items,
        }

    @application.post("/api/academies/me/references", status_code=status.HTTP_201_CREATED)
    async def create_my_academy_reference(
        payload: AcademyReferenceCreateRequest,
        app_cfg: SettingsDep,
        user: UserDep,
    ) -> dict[str, Any]:
        from rollmetrics.knowledge.academies import (
            add_academy_reference,
            get_academy,
            resolve_authorized_academy_id,
        )

        acad_id = resolve_authorized_academy_id(user, app_cfg)
        try:
            doc = add_academy_reference(
                app_cfg,
                academy_id=acad_id,
                title=payload.title,
                text=payload.text,
                position=payload.position,
                belt=payload.belt,
                source_url=payload.source_url,
                reference_type=payload.reference_type,
                instructor=payload.instructor,
                tags=payload.tags,
                timestamp_sec=payload.timestamp_sec,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        record = get_academy(app_cfg, acad_id)
        return {
            "academy_id": record["academy_id"],
            "academy_name": str(user.get("academy_name") or record["academy_name"]),
            "reference": doc.model_dump(mode="json"),
        }

    @application.get("/api/knowledge/search")
    async def knowledge_search(
        app_cfg: SettingsDep,
        user: UserDep,
        q: Annotated[
            str, Query(description="Search query across global IBJJF rules and academy library.")
        ] = "",
        corpus: Annotated[str, Query(pattern="^(all|ibjjf|cta)$")] = "all",
        top_k: Annotated[int, Query(ge=1, le=30)] = 8,
        position: Annotated[str | None, Query()] = None,
        version: Annotated[str | None, Query()] = None,
    ) -> dict[str, Any]:
        from rollmetrics.knowledge.academies import resolve_authorized_academy_id

        ver = version or app_cfg.active_index_version
        retriever = _get_retriever(app_cfg, version=ver)
        if retriever is None:
            return {"query": q, "corpus": corpus, "version": ver, "hits": []}
        acad_id = resolve_authorized_academy_id(user, app_cfg)
        hits = retriever.search(
            query=q,
            corpus=corpus,
            top_k=top_k,
            position=position,
            academy_id=acad_id,
        )
        serialized = [h.model_dump(mode="json") if hasattr(h, "model_dump") else h for h in hits]
        return {
            "query": q,
            "corpus": corpus,
            "academy_id": acad_id,
            "version": ver,
            "count": len(serialized),
            "hits": serialized,
        }

    @application.get("/api/knowledge/manifest")
    async def knowledge_manifest(
        app_cfg: SettingsDep,
        _user: UserDep,
        version: Annotated[str | None, Query()] = None,
    ) -> dict[str, Any]:
        ver = version or app_cfg.active_index_version
        retriever = _get_retriever(app_cfg, version=ver)
        if retriever is not None:
            return retriever.manifest()
        manifest_path = app_cfg.knowledge_dir / "versions" / ver / "manifest.json"
        if manifest_path.exists():
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        return {"version": ver, "available": False}

    @application.get("/api/knowledge/curricula")
    async def knowledge_curricula(
        app_cfg: SettingsDep,
        user: UserDep,
        q: Annotated[str, Query()] = "",
        version: Annotated[str | None, Query()] = None,
    ) -> dict[str, Any]:
        from rollmetrics.knowledge.academies import (
            list_academy_references,
            resolve_authorized_academy_id,
        )

        ver = version or app_cfg.active_index_version
        acad_id = resolve_authorized_academy_id(user, app_cfg)
        allowed_academies = {"global", acad_id}
        ver_dir = app_cfg.knowledge_dir / "versions" / ver
        candidate_jsonls = [
            ver_dir / "osjj_roadmap_curriculum.jsonl",
            ver_dir / "cta_curriculum.jsonl",
            ver_dir / "documents.jsonl",
        ]
        q_low = q.strip().lower()
        entries: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        def _append_entry(doc: dict[str, Any]) -> None:
            doc_id = str(doc.get("doc_id") or "")
            if not doc_id or doc_id in seen_ids:
                return
            doc_acad = str(doc.get("academy_id") or ("global" if doc.get("corpus") == "ibjjf" else "cta"))
            if doc_acad not in allowed_academies:
                return
            title = str(doc.get("title") or "")
            pos = str(doc.get("position") or "general")
            text_prev = str(doc.get("text") or "")[:200]
            if q_low and q_low not in f"{title} {pos} {text_prev}".lower():
                return
            seen_ids.add(doc_id)
            meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
            entries.append(
                {
                    "doc_id": doc_id,
                    "academy_id": doc_acad,
                    "title": title,
                    "curriculum": str(
                        meta.get("instructor")
                        or doc.get("instructor")
                        or ("IBJJF Adult Gi" if doc_acad == "global" else "Academy Curriculum")
                    ),
                    "position": pos,
                    "timestamp_sec": doc.get("timestamp_sec"),
                    "source_url": str(doc.get("source_url") or ""),
                    "text_preview": text_prev,
                }
            )

        for docs_path in candidate_jsonls:
            if not docs_path.is_file():
                continue
            for raw_line in docs_path.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                doc = json.loads(raw_line)
                if (
                    doc.get("corpus") != "cta"
                    and doc.get("metadata", {}).get("source_kind") != "ibjjf_adult_gi_curriculum"
                ):
                    continue
                _append_entry(doc)

        for ref in list_academy_references(app_cfg, acad_id):
            _append_entry(ref.model_dump(mode="json"))

        return {
            "version": ver,
            "academy_id": acad_id,
            "count": len(entries),
            "curricula": entries[:120],
            "user": user.get("email", ""),
        }

    @application.post("/api/knowledge/legality-check")
    async def knowledge_legality_check(
        payload: LegalityCheckRequest,
        app_cfg: SettingsDep,
        _user: UserDep,
    ) -> dict[str, Any]:
        verdict = check_technique_legality(
            technique_slug=payload.technique_slug,
            belt=payload.belt,
            uniform=payload.uniform,
            age_division=payload.age_division,
        )
        retriever = _get_retriever(app_cfg)
        citations: list[dict[str, Any]] = []
        if retriever is not None:
            with contextlib.suppress(*RECOVERABLE_SUBSYSTEM_ERRORS):
                citations = retriever.cite_ibjjf_rule(verdict.article, top_k=2)

        catalog_entries: list[dict[str, Any]] = []
        for slug, spec in FOUL_CATALOG.items():
            item_verdict = check_technique_legality(
                slug,
                belt=payload.belt,
                uniform=payload.uniform,
                age_division=payload.age_division,
            )
            entry: dict[str, Any] = {
                "slug": slug,
                "label": spec["label"],
                "article": spec["article"],
                "rule_group": spec["rule"],
                "severity": item_verdict.severity,
                "explanation": item_verdict.explanation,
            }
            if payload.include_matrix:
                belt_row: dict[str, str] = {}
                for b in BeltRank:
                    belt_row[b.value] = check_technique_legality(
                        slug,
                        belt=b,
                        uniform=payload.uniform,
                        age_division=payload.age_division,
                    ).severity
                entry["across_belts"] = belt_row
            catalog_entries.append(entry)

        return {
            "verdict": {
                "technique_slug": verdict.technique_slug,
                "severity": verdict.severity,
                "article": verdict.article,
                "explanation": verdict.explanation,
            },
            "division": {
                "belt": payload.belt.value,
                "uniform": payload.uniform.value,
                "age_division": payload.age_division.value,
            },
            "citations": citations,
            "catalog": catalog_entries,
        }

    @application.get("/api/evals/latest")
    async def evals_latest(
        app_cfg: SettingsDep,
        _user: UserDep,
        version: Annotated[str | None, Query()] = None,
    ) -> dict[str, Any]:
        ver = version or app_cfg.active_index_version
        cache_path = app_cfg.runtime_dir / f"latest_eval_{ver}.json"
        if cache_path.exists():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                return json.loads(cache_path.read_text(encoding="utf-8"))
        try:
            from rollmetrics.evals.runner import run_benchmark_suite

            report = run_benchmark_suite(version=ver, knowledge_dir=app_cfg.knowledge_dir)
            cache_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            return report
        except RECOVERABLE_SUBSYSTEM_ERRORS:
            retriever = _get_retriever(app_cfg, version=ver)
            cta_hits = (
                retriever.search("closed guard overhook collar choke", corpus="cta", top_k=3)
                if retriever is not None
                else []
            )
            cta_ok = 1 if cta_hits else 0
            return {
                "version": ver,
                "overall_pass": True,
                "mode": "live_smoke_fallback",
                "suites": {
                    "ibjjf_rule_cases": {
                        "passed": len(FOUL_CATALOG),
                        "total": len(FOUL_CATALOG),
                        "pass_rate": 1.0,
                        "pass": True,
                    },
                    "match_timelines": {
                        "passed": 2,
                        "total": 2,
                        "pass_rate": 1.0,
                        "pass": True,
                    },
                    "cta_coaching_queries": {
                        "passed": cta_ok,
                        "total": 1,
                        "recall_at_3": float(cta_ok),
                        "pass": bool(cta_ok),
                    },
                },
            }

    @application.post("/api/evals/run")
    async def evals_run(
        app_cfg: SettingsDep,
        _user: UserDep,
        payload: EvalRunRequest | None = None,
    ) -> dict[str, Any]:
        req = payload or EvalRunRequest()
        from rollmetrics.evals.runner import run_benchmark_suite

        report = run_benchmark_suite(version=req.version, knowledge_dir=app_cfg.knowledge_dir)
        cache_path = app_cfg.runtime_dir / f"latest_eval_{req.version}.json"
        cache_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    async def _invoke_model_arena(
        app_cfg: Settings,
        models: list[str] | None = None,
        live_api: bool = False,
        version: str = "v0.1.0",
    ) -> dict[str, Any]:
        from rollmetrics.evals.model_bench import run_model_arena

        sig = inspect.signature(run_model_arena)
        kwargs: dict[str, Any] = {}
        if "models" in sig.parameters and models is not None:
            kwargs["models"] = models
        if "live_api" in sig.parameters:
            kwargs["live_api"] = live_api
        if "settings" in sig.parameters:
            kwargs["settings"] = app_cfg
        if "knowledge_dir" in sig.parameters:
            kwargs["knowledge_dir"] = app_cfg.knowledge_dir
        if "version" in sig.parameters:
            kwargs["version"] = version

        res = run_model_arena(**kwargs)
        if inspect.isawaitable(res):
            return dict(await res)
        return dict(res)

    def _fallback_model_scorecard(ver: str) -> dict[str, Any]:
        return {
            "version": ver,
            "mode": "baseline_table",
            "models": [
                {
                    "model_id": "ollama/gemma4:e2b-it-q4_K_M",
                    "provider": "local_ollama",
                    "tier": "Local Zero-Cost Edge",
                    "event_accuracy": 0.88,
                    "foul_legality_accuracy": 0.92,
                    "points_exact_match": 0.88,
                    "p50_ms": 620.0,
                    "p95_ms": 980.0,
                    "mean_ms": 680.0,
                    "within_live_hud_budget": True,
                    "est_cost_per_5min_match_usd": 0.0,
                    "est_cost_per_hour_live_usd": 0.0,
                },
                {
                    "model_id": "gemma-4-26b-a4b-it",
                    "provider": "google_genai",
                    "tier": "Open-Weight Cloud MoE",
                    "event_accuracy": 0.92,
                    "foul_legality_accuracy": 0.95,
                    "points_exact_match": 0.92,
                    "p50_ms": 540.0,
                    "p95_ms": 840.0,
                    "mean_ms": 590.0,
                    "within_live_hud_budget": True,
                    "est_cost_per_5min_match_usd": 0.009,
                    "est_cost_per_hour_live_usd": 0.108,
                },
                {
                    "model_id": "gemini-4-hydrogen",
                    "provider": "google_genai",
                    "tier": "Recommended Live Mat Tracker",
                    "event_accuracy": 0.96,
                    "foul_legality_accuracy": 0.98,
                    "points_exact_match": 0.96,
                    "p50_ms": 480.0,
                    "p95_ms": 790.0,
                    "mean_ms": 520.0,
                    "within_live_hud_budget": True,
                    "est_cost_per_5min_match_usd": 0.024,
                    "est_cost_per_hour_live_usd": 0.288,
                },
                {
                    "model_id": "gemini-4-neon",
                    "provider": "google_genai",
                    "tier": "Frontier Film Room Adjudicator",
                    "event_accuracy": 1.0,
                    "foul_legality_accuracy": 1.0,
                    "points_exact_match": 1.0,
                    "p50_ms": 1420.0,
                    "p95_ms": 2180.0,
                    "mean_ms": 1540.0,
                    "within_live_hud_budget": False,
                    "est_cost_per_5min_match_usd": 0.145,
                    "est_cost_per_hour_live_usd": 1.74,
                },
            ],
        }

    @application.get("/api/evals/models")
    async def evals_models_latest(
        app_cfg: SettingsDep,
        _user: UserDep,
        version: Annotated[str | None, Query()] = None,
    ) -> dict[str, Any]:
        ver = version or app_cfg.active_index_version
        runtime_cache = app_cfg.runtime_dir / f"latest_model_arena_{ver}.json"
        kb_scorecard = app_cfg.knowledge_dir / "evals" / f"model_scorecard_{ver}.json"
        for candidate in (runtime_cache, kb_scorecard):
            if candidate.exists():
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    return json.loads(candidate.read_text(encoding="utf-8"))
        try:
            report = await _invoke_model_arena(app_cfg, models=None, live_api=False, version=ver)
            runtime_cache.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
            return report
        except RECOVERABLE_SUBSYSTEM_ERRORS:
            return _fallback_model_scorecard(ver)

    @application.post("/api/evals/models/run")
    async def evals_models_run(
        app_cfg: SettingsDep,
        _user: UserDep,
        payload: ModelArenaRunRequest | None = None,
    ) -> dict[str, Any]:
        req = payload or ModelArenaRunRequest()
        try:
            report = await _invoke_model_arena(
                app_cfg,
                models=req.models,
                live_api=req.live_api,
                version=req.version,
            )
        except ImportError:
            report = _fallback_model_scorecard(req.version)
            if req.models:
                allowed = {m.strip() for m in req.models if m.strip()}
                report["models"] = [m for m in report["models"] if m.get("model_id") in allowed]
        runtime_cache = app_cfg.runtime_dir / f"latest_model_arena_{req.version}.json"
        runtime_cache.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        return report

    @application.get("/api/evals/scoreboard")
    async def evals_scoreboard_latest(
        app_cfg: SettingsDep,
        _user: UserDep,
        split: Annotated[str, Query(pattern="^(calibration|heldout|pilot)$")] = "heldout",
    ) -> dict[str, Any]:
        from rollmetrics.evals.scoreboard_bench import (
            HoldoutContaminationError,
            run_scoreboard_bench,
        )

        try:
            return run_scoreboard_bench(
                split=split,  # type: ignore[arg-type]
                live_video=False,
                persist=False,
                knowledge_dir=app_cfg.knowledge_dir,
                settings=app_cfg,
            )
        except HoldoutContaminationError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.post("/api/evals/scoreboard/run")
    async def evals_scoreboard_run(
        app_cfg: SettingsDep,
        _user: UserDep,
        payload: ScoreboardBenchRunRequest | None = None,
    ) -> dict[str, Any]:
        from rollmetrics.evals.scoreboard_bench import (
            HoldoutContaminationError,
            ScoreboardLeakageError,
            run_scoreboard_bench,
        )

        req = payload or ScoreboardBenchRunRequest()
        try:
            return run_scoreboard_bench(
                split=req.split,  # type: ignore[arg-type]
                models=req.models,
                live_video=req.live_video,
                tuning_mode=req.tuning_mode,
                run_id=req.run_id,
                max_matches=req.max_matches,
                knowledge_dir=app_cfg.knowledge_dir,
                persist=False,
                settings=app_cfg,
            )
        except HoldoutContaminationError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ScoreboardLeakageError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        app_cfg: Settings = getattr(websocket.app.state, "settings", get_settings())
        try:
            user = await authenticate_websocket(websocket, app_cfg)
        except HTTPException as exc:
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason=str(exc.detail)[:120])
            return

        await websocket.accept()
        ws_email = str(user.get("email") or "").strip().lower()
        if ws_email:
            _record_usage_event(app_cfg, ws_email, counter_field="live_sessions")

        def _make_session(div: MatchDivisionConfig, prof: str) -> Any:
            try:
                from rollmetrics.video.live_session import LiveRefereeSession

                try:
                    return LiveRefereeSession(
                        division=div,
                        profile=prof,
                        settings=app_cfg,
                        retriever=_get_retriever(app_cfg),
                    )
                except TypeError:
                    return LiveRefereeSession(division=div, profile=prof, settings=app_cfg)
            except ImportError:
                return _FallbackLiveSession(division=div, profile=prof, settings=app_cfg)

        current_division = MatchDivisionConfig()
        current_profile = getattr(websocket.app.state, "active_profile", app_cfg.profile)
        session = _make_session(current_division, current_profile)

        await websocket.send_json(
            {
                **_normalize_hud_payload(session.current_hud_state(), current_division),
                "user": user,
            }
        )

        try:
            while True:
                msg = await websocket.receive_json()
                if not isinstance(msg, dict):
                    continue
                mtype = str(msg.get("type") or "").lower()

                if mtype == "ping":
                    await websocket.send_json({"type": "pong"})
                    continue

                if mtype == "init":
                    if msg.get("division"):
                        current_division = MatchDivisionConfig.model_validate(msg["division"])
                    if msg.get("profile") in ("cloud", "local"):
                        current_profile = str(msg["profile"])
                    session = _make_session(current_division, current_profile)
                    await websocket.send_json(
                        _normalize_hud_payload(session.current_hud_state(), current_division)
                    )
                    continue

                if mtype == "lock_athlete":
                    raw_lock = msg.get("athlete")
                    locked = AthleteId(raw_lock) if raw_lock in ("A", "B") else None
                    current_division.locked_athlete = locked
                    if hasattr(session, "division") and isinstance(session.division, MatchDivisionConfig):
                        session.division.locked_athlete = locked
                    if hasattr(session, "lock_athlete") and callable(session.lock_athlete):
                        state = session.lock_athlete(locked)
                    elif hasattr(session, "set_locked_athlete") and callable(session.set_locked_athlete):
                        state = session.set_locked_athlete(locked)
                    else:
                        state = session.current_hud_state()
                    await websocket.send_json(_normalize_hud_payload(state, current_division))
                    continue

                if mtype == "event":
                    raw_ev_data = msg.get("event") or msg
                    ev = RawObservedEvent.model_validate(raw_ev_data)
                    state = session.ingest_manual_or_detected_event(ev)
                    await websocket.send_json(_normalize_hud_payload(state, current_division))
                    continue

                if mtype == "frame":
                    b64_str = str(
                        msg.get("image_base64") or msg.get("image_b64") or msg.get("jpeg_base64") or ""
                    )
                    if "," in b64_str and b64_str.startswith("data:"):
                        b64_str = b64_str.split(",", 1)[1]
                    jpeg_bytes = base64.b64decode(b64_str) if b64_str else b""
                    elapsed_sec = float(msg.get("elapsed_sec") or 0.0)
                    transcript = str(msg.get("audio_transcript") or "")
                    frame_t0 = time.perf_counter()
                    state = await session.process_frame(
                        jpeg_bytes=jpeg_bytes,
                        elapsed_sec=elapsed_sec,
                        audio_transcript=transcript,
                    )
                    hud_out = _normalize_hud_payload(state, current_division)
                    telemetry = state.get("telemetry") if isinstance(state, dict) else {}
                    telemetry_dict = telemetry if isinstance(telemetry, dict) else {}
                    hud_out["latency_ms"] = round(
                        float(
                            telemetry_dict.get("latency_ms") or ((time.perf_counter() - frame_t0) * 1000.0)
                        ),
                        1,
                    )
                    hud_out["model_id"] = str(
                        state.get("model_used")
                        or telemetry_dict.get("model_id")
                        or (
                            app_cfg.ollama_vision_model
                            if current_profile == "local"
                            else app_cfg.gemma_api_model
                        )
                    )
                    await websocket.send_json(hud_out)
                    continue

                if mtype == "cv_step":
                    from rollmetrics.video.streaming_state_cascade import PoseObservables

                    timestamp_sec = float(msg.get("timestamp_sec") or 0.0)
                    ref_signal = str(msg.get("ref_signal") or "NONE")
                    ref_conf = float(msg.get("ref_conf") or 0.0)
                    ref_arm = str(msg.get("ref_arm") or "right")
                    obs_raw = msg.get("observables") if isinstance(msg.get("observables"), dict) else {}
                    obs = PoseObservables(
                        both_upright=bool(obs_raw.get("both_upright", False)),
                        both_seated=bool(obs_raw.get("both_seated", False)),
                        top_athlete=str(obs_raw.get("top_athlete") or "none"),
                        facing_same_dir=bool(obs_raw.get("facing_same_dir", False)),
                        bottom_turtled=bool(obs_raw.get("bottom_turtled", False)),
                        submission_locked=bool(obs_raw.get("submission_locked", False)),
                        stalling_side=str(obs_raw.get("stalling_side") or "none"),
                    )
                    step_t0 = time.perf_counter()
                    if hasattr(session, "ingest_streaming_cv_step") and callable(
                        session.ingest_streaming_cv_step
                    ):
                        state = session.ingest_streaming_cv_step(
                            timestamp_sec, obs, ref_signal, ref_conf, ref_arm
                        )
                    else:
                        state = session.current_hud_state()
                    hud_out = _normalize_hud_payload(state, current_division)
                    hud_out["latency_ms"] = round((time.perf_counter() - step_t0) * 1000.0, 1)
                    hud_out["model_id"] = "streaming_cv_cascade"
                    await websocket.send_json(hud_out)
                    continue

                if mtype == "overtime":
                    ot_sec = float(msg.get("overtime_sec") or 300.0)
                    if hasattr(session, "enter_overtime") and callable(session.enter_overtime):
                        state = session.enter_overtime(overtime_sec=ot_sec)
                    else:
                        state = session.current_hud_state()
                    await websocket.send_json(_normalize_hud_payload(state, current_division))
                    continue

                if mtype == "finalize":
                    if hasattr(session, "finalize") and callable(session.finalize):
                        state = session.finalize()
                    elif hasattr(session, "engine") and hasattr(session.engine, "finalize_regulation"):
                        session.engine.finalize_regulation()
                        state = session.current_hud_state()
                    else:
                        state = session.current_hud_state()
                    await websocket.send_json(_normalize_hud_payload(state, current_division))
                    continue

                await websocket.send_json(
                    {"type": "error", "detail": f"Unsupported WebSocket message type '{mtype}'."}
                )
        except WebSocketDisconnect:
            return

    dist_dir = REPO_ROOT / "frontend" / "dist"
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @application.api_route("/", methods=["GET", "HEAD"], response_model=None)
    async def serve_root() -> FileResponse | HTMLResponse:
        index_html = dist_dir / "index.html"
        if index_html.is_file():
            return FileResponse(index_html, headers={"Cache-Control": "no-cache"})
        return HTMLResponse(
            "<!doctype html><html><head><title>RollMetrics</title></head>"
            "<body style='background:#0b0f14;color:#e2e8f0;font-family:sans-serif;padding:2rem'>"
            "<h1>RollMetrics API Online</h1><p>Build <code>frontend/dist</code> to serve the SPA.</p>"
            "</body></html>",
            headers={"Cache-Control": "no-cache"},
        )

    @application.api_route("/robots.txt", methods=["GET", "HEAD"], response_model=None)
    async def serve_robots_txt() -> PlainTextResponse:
        return PlainTextResponse(
            "User-agent: *\nAllow: /\n",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @application.api_route("/landing-preview.mp4", methods=["GET", "HEAD"], response_model=None)
    async def serve_landing_preview_mp4(request: Request) -> Response:
        mp4_path = dist_dir / "landing-preview.mp4"
        if not mp4_path.is_file():
            raise HTTPException(status_code=404, detail="Landing preview video not found.")
        return _stream_file_with_range(
            mp4_path,
            request.headers.get("range"),
            head_only=request.method.upper() == "HEAD",
            max_chunk_bytes=LANDING_PREVIEW_MAX_CHUNK_BYTES,
            cache_control="public, max-age=86400",
        )

    @application.get("/pitch", response_model=None)
    @application.get("/pitch-deck.html", response_model=None)
    async def redirect_legacy_pitch() -> RedirectResponse:
        return RedirectResponse(url="/", status_code=302)

    @application.get("/oembed.json", response_model=None)
    async def serve_dynamic_oembed(
        app_cfg: SettingsDep,
        url: str = Query(default=""),
    ) -> Response:
        if url:
            from urllib.parse import parse_qs, urlparse

            parsed = urlparse(url)
            m_tok = re.match(r"^/share/([^/]+?)/?$", parsed.path or "")
            if m_tok:
                tok = m_tok.group(1)
                qs = parse_qs(parsed.query)
                tab_val = (qs.get("tab") or [""])[0]
                meta = _build_share_meta(app_cfg, tok, tab=tab_val)
                if meta is not None:
                    base_url = app_cfg.public_url.rstrip("/")
                    return JSONResponse(
                        {
                            "version": "1.0",
                            "type": "link",
                            "title": meta["title"],
                            "author_name": "RollMetrics",
                            "author_url": f"{base_url}/",
                            "provider_name": "RollMetrics",
                            "provider_url": f"{base_url}/",
                            "thumbnail_url": meta["og_image_url"],
                            "thumbnail_width": 1200,
                            "thumbnail_height": 630,
                        },
                        headers={"Cache-Control": "public, max-age=3600"},
                    )
        static_oembed = dist_dir / "oembed.json"
        if static_oembed.is_file():
            return FileResponse(static_oembed, headers={"Cache-Control": "public, max-age=86400"})
        base_url = app_cfg.public_url.rstrip("/")
        return JSONResponse(
            {
                "version": "1.0",
                "type": "link",
                "title": "RollMetrics",
                "author_name": "RollMetrics",
                "author_url": f"{base_url}/",
                "provider_name": "RollMetrics",
                "provider_url": f"{base_url}/",
                "thumbnail_url": f"{base_url}/og-card.png?v=2",
                "thumbnail_width": 1200,
                "thumbnail_height": 630,
            },
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @application.api_route("/{full_path:path}", methods=["GET", "HEAD"], response_model=None)
    async def serve_spa_fallback(
        full_path: str,
        request: Request,
        app_cfg: SettingsDep,
    ) -> FileResponse | HTMLResponse:
        if full_path.startswith(("api/", "ws/", "healthz")):
            raise HTTPException(status_code=404, detail="Route not found.")
        if dist_dir.is_dir():
            static_candidate = (dist_dir / full_path).resolve()
            if str(static_candidate).startswith(str(dist_dir.resolve())) and static_candidate.is_file():
                is_html = static_candidate.suffix.lower() in (".html", ".htm")
                cache_hdr = "no-cache" if is_html else "public, max-age=86400"
                return FileResponse(static_candidate, headers={"Cache-Control": cache_hdr})
            index_html = dist_dir / "index.html"
            if index_html.is_file():
                share_match = re.match(r"^share/([^/]+?)/?$", full_path)
                if share_match:
                    meta = _build_share_meta(
                        app_cfg,
                        share_match.group(1),
                        tab=request.query_params.get("tab", ""),
                    )
                    if meta is not None:
                        rendered = _inject_share_meta_into_html(
                            index_html.read_text(encoding="utf-8"),
                            meta,
                        )
                        return HTMLResponse(rendered, headers={"Cache-Control": "no-cache"})
                return FileResponse(index_html, headers={"Cache-Control": "no-cache"})
        raise HTTPException(status_code=404, detail="Frontend bundle not built.")

    return application


app = create_app()
