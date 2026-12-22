"""Cloud Tasks request-scoped background job dispatch for zero-idle Cloud Run billing."""

from __future__ import annotations

import hashlib
import hmac
import logging
import threading
import uuid
from collections.abc import Callable

import google.auth
import google.auth.transport.requests
import httpx

from rollmetrics.config import Settings

_LOGGER = logging.getLogger(__name__)
_CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
_TASKS_LOCK = threading.Lock()
_PENDING_TASKS: dict[str, Callable[[], None]] = {}


def compute_task_signature(secret: str, task_id: str) -> str:
    return hmac.new(
        secret.encode(),
        f"rm-task:{task_id}".encode(),
        hashlib.sha256,
    ).hexdigest()


def verify_task_signature(secret: str, task_id: str, provided: str) -> bool:
    if not secret or not provided:
        return False
    return hmac.compare_digest(compute_task_signature(secret, task_id), provided)


def _get_gcp_access_token() -> str:
    creds, _ = google.auth.default(scopes=[_CLOUD_PLATFORM_SCOPE])
    if not creds.valid or not creds.token:
        creds.refresh(google.auth.transport.requests.Request())
    return str(creds.token or "")


def _enqueue_cloud_task(app_cfg: Settings, task_id: str) -> bool:
    project = app_cfg.cloud_tasks_project.strip()
    location = app_cfg.cloud_tasks_location.strip()
    queue = app_cfg.cloud_tasks_queue.strip()
    base = app_cfg.public_url.strip().rstrip("/")

    try:
        token = _get_gcp_access_token()
    except Exception:
        _LOGGER.warning("Failed obtaining GCP token for Cloud Tasks dispatch", exc_info=True)
        return False
    if not token:
        return False

    api_url = (
        f"https://cloudtasks.googleapis.com/v2/projects/{project}"
        f"/locations/{location}/queues/{queue}/tasks"
    )
    sig = compute_task_signature(app_cfg.session_secret.strip(), task_id)
    payload = {
        "task": {
            "httpRequest": {
                "httpMethod": "POST",
                "url": f"{base}/internal/tasks/run/{task_id}",
                "headers": {"X-RollMetrics-Task-Sig": sig},
            }
        }
    }
    try:
        resp = httpx.post(
            api_url,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=10.0,
        )
        if 200 <= resp.status_code < 300 or resp.status_code == 409:
            return True
        _LOGGER.warning(
            "Cloud Tasks enqueue returned HTTP %d: %s",
            resp.status_code,
            resp.text[:250],
        )
        return False
    except httpx.HTTPError:
        _LOGGER.warning("Cloud Tasks HTTP request failed for %s", task_id, exc_info=True)
        return False


def pop_registered_task(task_id: str) -> Callable[[], None] | None:
    with _TASKS_LOCK:
        return _PENDING_TASKS.pop(task_id, None)


def dispatch_background_job(
    target: Callable[[], None],
    *,
    name: str,
    app_cfg: Settings,
) -> str:
    """Run `target` inside a request-scoped Cloud Task in cloud mode, or daemon thread locally."""
    use_cloud_tasks = (
        app_cfg.environment == "cloud"
        and bool(app_cfg.cloud_tasks_project.strip())
        and bool(app_cfg.cloud_tasks_location.strip())
        and bool(app_cfg.cloud_tasks_queue.strip())
        and bool(app_cfg.session_secret.strip())
        and bool(app_cfg.public_url.strip())
    )
    if use_cloud_tasks:
        task_id = uuid.uuid4().hex
        with _TASKS_LOCK:
            _PENDING_TASKS[task_id] = target
        if _enqueue_cloud_task(app_cfg, task_id):
            return task_id
        pop_registered_task(task_id)

    threading.Thread(target=target, daemon=True, name=name).start()
    return ""
