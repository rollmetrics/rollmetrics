"""Shared Google Cloud Storage ADC bearer-token cache for RollMetrics services."""

from __future__ import annotations

from typing import Any

_GCS_CRED_CACHE: dict[str, Any] = {"default_fn": None, "creds": None}


def clear_gcs_token_cache() -> None:
    """Reset cached Google Application Default Credentials."""
    _GCS_CRED_CACHE["default_fn"] = None
    _GCS_CRED_CACHE["creds"] = None


def get_gcs_bearer_token(
    scope: str = "https://www.googleapis.com/auth/devstorage.read_write",
) -> str | None:
    """Obtain and cache an ADC bearer token for GCS JSON API calls, returning None when unavailable."""
    try:
        import google.auth
        import google.auth.transport.requests as g_requests
        from google.auth.exceptions import GoogleAuthError
    except ImportError:
        return None
    try:
        default_fn = google.auth.default
        creds = _GCS_CRED_CACHE["creds"] if _GCS_CRED_CACHE["default_fn"] is default_fn else None
        if creds is None:
            creds, _ = default_fn(scopes=[scope])
            _GCS_CRED_CACHE["default_fn"] = default_fn
            _GCS_CRED_CACHE["creds"] = creds
        if (
            not getattr(creds, "valid", False)
            or getattr(creds, "expired", False)
            or not getattr(creds, "token", None)
        ):
            creds.refresh(g_requests.Request())
        token = getattr(creds, "token", None)
        return str(token) if token else None
    except (GoogleAuthError, OSError, RuntimeError, ValueError):
        return None
