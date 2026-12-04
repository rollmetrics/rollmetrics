"""Official Google Photos Picker API client for server-side match video imports."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import httpx

PICKER_API_BASE = "https://photospicker.googleapis.com/v1"
_SAFE_SESSION_RE = re.compile(r"^[a-zA-Z0-9._:-]{4,200}$")
_DEFAULT_MAX_DOWNLOAD_BYTES = 1500 * 1024 * 1024  # 1.5 GiB


def is_valid_google_photos_base_url(url: str) -> bool:
    """Validates that a Google Photos media baseUrl uses HTTPS on googleusercontent.com."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    host = (parsed.hostname or "").lower()
    return host == "googleusercontent.com" or host.endswith(".googleusercontent.com")


def validate_picker_session_id(session_id: str) -> str:
    clean = session_id.strip()
    if not _SAFE_SESSION_RE.match(clean):
        raise ValueError("Invalid Google Photos picker session ID.")
    return clean


async def create_picker_session(access_token: str, timeout_sec: float = 15.0) -> dict[str, Any]:
    """Creates a single-item Google Photos Picker session."""
    token = access_token.strip()
    if not token:
        raise ValueError("Missing Google Photos access token.")
    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        resp = await client.post(
            f"{PICKER_API_BASE}/sessions",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            json={"pickingConfig": {"maxItemCount": "1"}},
        )
        resp.raise_for_status()
        data = resp.json()
    return {
        "session_id": str(data.get("id") or ""),
        "picker_uri": str(data.get("pickerUri") or ""),
        "polling_config": data.get("pollingConfig") or {},
        "expire_time": str(data.get("expireTime") or ""),
        "media_items_set": bool(data.get("mediaItemsSet")),
    }


async def poll_picker_session(
    access_token: str,
    session_id: str,
    timeout_sec: float = 15.0,
) -> dict[str, Any]:
    """Checks whether the user finished picking a video, and returns the selected item if ready."""
    token = access_token.strip()
    if not token:
        raise ValueError("Missing Google Photos access token.")
    clean_id = validate_picker_session_id(session_id)
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        sess_resp = await client.get(f"{PICKER_API_BASE}/sessions/{quote(clean_id, safe='')}", headers=headers)
        sess_resp.raise_for_status()
        sess_data = sess_resp.json()
        media_set = bool(sess_data.get("mediaItemsSet"))
        selected: dict[str, Any] | None = None
        if media_set:
            items_resp = await client.get(
                f"{PICKER_API_BASE}/mediaItems",
                params={"sessionId": clean_id, "pageSize": "5"},
                headers=headers,
            )
            items_resp.raise_for_status()
            items = items_resp.json().get("mediaItems") or []
            picked = next(
                (it for it in items if str(it.get("type") or "").upper() == "VIDEO"),
                items[0] if items else None,
            )
            if isinstance(picked, dict):
                mf = picked.get("mediaFile") if isinstance(picked.get("mediaFile"), dict) else {}
                selected = {
                    "id": str(picked.get("id") or ""),
                    "type": str(picked.get("type") or ""),
                    "filename": str(mf.get("filename") or "google_photos_match.mp4"),
                    "mime_type": str(mf.get("mimeType") or "video/mp4"),
                    "base_url": str(mf.get("baseUrl") or ""),
                }
    return {
        "session_id": clean_id,
        "media_items_set": media_set,
        "item": selected,
    }


async def download_google_photos_video(
    access_token: str,
    base_url: str,
    dest_path: Path,
    *,
    max_bytes: int = _DEFAULT_MAX_DOWNLOAD_BYTES,
    timeout_sec: float = 300.0,
) -> int:
    """Streams a selected Google Photos video (=dv) directly to local disk."""
    token = access_token.strip()
    if not token:
        raise ValueError("Missing Google Photos access token.")
    clean_url = base_url.strip()
    if not is_valid_google_photos_base_url(clean_url):
        raise ValueError("Invalid Google Photos media URL.")
    download_url = clean_url if clean_url.endswith("=dv") else f"{clean_url}=dv"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    written = 0
    try:
        async with (
            httpx.AsyncClient(timeout=timeout_sec, follow_redirects=True) as client,
            client.stream("GET", download_url, headers={"Authorization": f"Bearer {token}"}) as resp,
        ):
            resp.raise_for_status()
            with tmp_path.open("wb") as fh:
                async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                    written += len(chunk)
                    if written > max_bytes:
                        raise ValueError("Google Photos video exceeds maximum supported size.")
                    fh.write(chunk)
        if written <= 0:
            raise ValueError("Google Photos returned an empty video stream.")
        tmp_path.replace(dest_path)
        return written
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
