"""RollMetrics core configuration (local-first + Cloud Run parity)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_runtime_secrets_file(default_path: str = "/run/secrets/runtime.json") -> None:
    """Populate os.environ from a mounted JSON secret bundle when present."""
    secret_path = os.environ.get("RUNTIME_SECRETS_FILE", default_path)
    if not secret_path or not os.path.isfile(secret_path):
        return
    try:
        data = json.loads(Path(secret_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(data, dict):
        for key, val in data.items():
            if isinstance(key, str) and isinstance(val, str) and key not in os.environ:
                os.environ[key] = val


_load_runtime_secrets_file()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ROLLMETRICS_", env_file=".env", extra="ignore")

    app_name: str = "RollMetrics"
    public_url: str = "http://127.0.0.1:8090"
    environment: Literal["local", "cloud", "test"] = "local"
    host: str = "0.0.0.0"
    port: int = Field(default_factory=lambda: int(os.environ.get("PORT", "8090")))

    # Authentication: Google Sign-In ID token verification, Email OTP, and session tokens
    google_client_id: str = ""
    firebase_project_id: str = ""
    allowlist_emails: str = ""
    owner_email: str = ""
    default_academy_id: str = "osjj-roadmap"
    allow_open_signup: bool = False
    allow_local_dev_bypass: bool = True
    session_secret: str = ""
    session_ttl_days: int = 30
    resend_api_key: str = ""
    resend_webhook_secret: str = ""
    auth_email_from: str = "RollMetrics <noreply@rollmetrics.ca>"
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    email_otp_ttl_sec: int = 600

    # Model profile: 'local' (Ollama Gemma 4 default) or 'cloud' (Gemini 4 Hydrogen + Neon)
    profile: Literal["cloud", "local"] = "local"
    gemini_api_key: str = Field(default_factory=lambda: os.environ.get("GEMINI_API_KEY", ""))
    tracker_model: str = "gemini-4-hydrogen"
    adjudicator_model: str = "gemini-4-neon"
    full_video_strategy: Literal[
        "global_var", "motion_pause_me", "motion_pause_hybrid", "sliding_window", "whole_video"
    ] = "global_var"
    embedding_model: str = "gemini-embedding-2"
    gemma_api_model: str = "gemma-4-26b-a4b-it"
    gemini_service_tier: Literal["flex", "standard", "priority"] = "flex"
    default_upload_estimated_cost_usd: float = 0.25
    normalize_uploads_720p: bool = True

    # Local Ollama settings (Apple Silicon M3 16GB friendly defaults)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_vision_model: str = "gemma3:4b"
    ollama_text_model: str = "gemma3:4b"

    # Storage & versioned Knowledge Index paths
    knowledge_dir: Path = REPO_ROOT / "knowledge_base"
    active_index_version: str = "v0.1.0"
    runtime_dir: Path = REPO_ROOT / "data" / "runtime"
    local_video_dir: str = ""
    gcs_bucket: str = ""
    private_curriculum_bucket: str = ""
    cta_gcs_bucket: str = ""

    # Optional Cloud Tasks self-dispatch for request-scoped background workers on Cloud Run
    cloud_tasks_project: str = ""
    cloud_tasks_location: str = "us-central1"
    cloud_tasks_queue: str = ""

    @property
    def resolved_private_curriculum_bucket(self) -> str:
        return (self.private_curriculum_bucket or self.cta_gcs_bucket).strip()

    def parsed_allowlist(self) -> set[str]:
        return {e.strip().lower() for e in self.allowlist_emails.split(",") if e.strip()}


def get_settings() -> Settings:
    return Settings()
