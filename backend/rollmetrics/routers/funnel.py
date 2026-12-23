"""Lightweight product funnel event tracker router (`/api/funnel/event`, `/api/admin/funnel`)."""

import contextlib
import json
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

ALLOWED_FUNNEL_EVENTS = (
    "demo_view",
    "position_chip_click",
    "upload_trim_used",
    "reel_shared",
    "athletes_view",
    "match_uploaded",
)

_FUNNEL_LABELS = {
    "demo_view": "Demo Views",
    "position_chip_click": "Position Chip Clicks",
    "upload_trim_used": "Pre-Upload Trims",
    "reel_shared": "9:16 Reels Shared",
    "athletes_view": "Athlete Profile Views",
    "match_uploaded": "Matches Uploaded",
}


class FunnelEventRequest(BaseModel):
    event: str = Field(..., min_length=1, max_length=64)
    match_id: str | None = Field(default=None, max_length=128)


def _funnel_path(settings: Any):
    return settings.runtime_dir / "funnel_events.json"


def load_funnel_store(settings: Any) -> dict[str, Any]:
    path = _funnel_path(settings)
    if path.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
    return {"totals": {}, "daily": {}}


def record_funnel_event(settings: Any, event_name: str) -> dict[str, Any]:
    clean = str(event_name or "").strip().lower()
    if clean not in ALLOWED_FUNNEL_EVENTS:
        raise ValueError(f"Unsupported funnel event: {clean}")
    store = load_funnel_store(settings)
    totals = store.get("totals") if isinstance(store.get("totals"), dict) else {}
    daily = store.get("daily") if isinstance(store.get("daily"), dict) else {}

    today = time.strftime("%Y-%m-%d", time.gmtime())
    totals[clean] = int(totals.get(clean) or 0) + 1
    day_bucket = daily.get(today) if isinstance(daily.get(today), dict) else {}
    day_bucket[clean] = int(day_bucket.get(clean) or 0) + 1
    daily[today] = day_bucket

    # Keep only the most recent 30 days so runtime state stays bounded.
    if len(daily) > 30:
        for old_day in sorted(daily.keys())[:-30]:
            daily.pop(old_day, None)

    store["totals"] = totals
    store["daily"] = daily
    store["updated_at"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())

    path = _funnel_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(store, indent=2), encoding="utf-8")
    return summarize_funnel_store(store)


def summarize_funnel_store(store: dict[str, Any]) -> dict[str, Any]:
    totals = store.get("totals") if isinstance(store.get("totals"), dict) else {}
    daily = store.get("daily") if isinstance(store.get("daily"), dict) else {}
    today = time.strftime("%Y-%m-%d", time.gmtime())
    today_bucket = daily.get(today) if isinstance(daily.get(today), dict) else {}

    metrics = [
        {
            "event": name,
            "label": _FUNNEL_LABELS[name],
            "total": int(totals.get(name) or 0),
            "today": int(today_bucket.get(name) or 0),
        }
        for name in ALLOWED_FUNNEL_EVENTS
    ]
    demo_views = int(totals.get("demo_view") or 0)
    chip_clicks = int(totals.get("position_chip_click") or 0)
    uploads = int(totals.get("match_uploaded") or 0)
    reels_shared = int(totals.get("reel_shared") or 0)
    trims = int(totals.get("upload_trim_used") or 0)

    def _pct(num: int, den: int) -> float:
        return round(100.0 * num / den, 1) if den > 0 else 0.0

    return {
        "metrics": metrics,
        "rates": {
            "demo_activation_pct": _pct(chip_clicks, demo_views),
            "trim_adoption_pct": _pct(trims, uploads),
            "reel_share_rate_pct": _pct(reels_shared, uploads),
        },
        "recent_days": sorted(daily.keys(), reverse=True)[:7],
        "updated_at": str(store.get("updated_at") or ""),
    }


def build_funnel_router(
    *,
    settings_dep: Any,
    user_dep: Any,
) -> APIRouter:
    """Create `/api/funnel/event` and `/api/admin/funnel` APIRouter."""
    router = APIRouter(tags=["funnel"])

    @router.post("/api/funnel/event")
    async def post_funnel_event(
        payload: FunnelEventRequest,
        request: Request,
        app_cfg: settings_dep,
    ) -> dict[str, Any]:
        del request
        clean = payload.event.strip().lower()
        if clean not in ALLOWED_FUNNEL_EVENTS:
            raise HTTPException(status_code=400, detail=f"Unsupported funnel event '{clean}'.")
        summary = record_funnel_event(app_cfg, clean)
        return {"ok": True, "event": clean, "totals": {m["event"]: m["total"] for m in summary["metrics"]}}

    @router.get("/api/admin/funnel")
    async def get_admin_funnel(
        app_cfg: settings_dep,
        user: user_dep,
    ) -> dict[str, Any]:
        del user
        return summarize_funnel_store(load_funnel_store(app_cfg))

    return router
