"""FastAPI router for longitudinal Athlete Profiles (`/api/athletes`)."""

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, HTTPException


def build_athletes_router(
    *,
    settings_dep: Any,
    user_dep: Any,
    resolve_matches_for_user: Callable[..., list[dict[str, Any]]],
) -> APIRouter:
    """Create the `/api/athletes` APIRouter using caller-supplied auth/data dependencies."""
    router = APIRouter(tags=["athletes"])

    @router.get("/api/athletes")
    async def list_athlete_profiles(
        app_cfg: settings_dep,
        user: user_dep,
    ) -> dict[str, Any]:
        from rollmetrics.athletes import build_athlete_profiles

        email = str(user.get("email") or "").strip().lower()
        matches = resolve_matches_for_user(
            app_cfg,
            email,
            active_academy_id=str(user.get("academy_id") or ""),
        )
        return {"athletes": build_athlete_profiles(matches)}

    @router.get("/api/athletes/{athlete_slug}")
    async def get_single_athlete_profile(
        athlete_slug: str,
        app_cfg: settings_dep,
        user: user_dep,
    ) -> dict[str, Any]:
        from rollmetrics.athletes import get_athlete_profile

        email = str(user.get("email") or "").strip().lower()
        matches = resolve_matches_for_user(
            app_cfg,
            email,
            active_academy_id=str(user.get("academy_id") or ""),
        )
        profile = get_athlete_profile(matches, athlete_slug)
        if profile is None:
            raise HTTPException(status_code=404, detail="Athlete profile not found.")
        return {"athlete": profile}

    return router
