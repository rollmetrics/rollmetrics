"""Cloud Tasks request-scoped background job dispatch for zero-idle Cloud Run billing."""

from __future__ import annotations

import hashlib
import hmac
import logging
import threading
import uuid
from collections.abc import Callable
from typing import Any

import google.auth
import google.auth.transport.requests
import httpx

from rollmetrics.config import Settings
from rollmetrics.storage import RuntimeStateStore

_LOGGER = logging.getLogger(__name__)
_CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
_TASKS_LOCK = threading.Lock()
_PENDING_TASKS: dict[str, Callable[[], None]] = {}
_HANDLERS_LOCK = threading.Lock()
_TASK_HANDLERS: dict[str, Callable[[Settings, dict[str, Any]], None]] = {}
_TERMINAL_OR_ACTIVE_STATUSES = ("running", "completed", "recovered_failed")


def register_task_handler(
    task_type: str,
    handler: Callable[[Settings, dict[str, Any]], None],
) -> None:
    """Register a restart-safe handler callable keyed by durable task_type."""
    key = task_type.strip()
    if key:
        with _HANDLERS_LOCK:
            _TASK_HANDLERS[key] = handler


def get_task_handler(
    task_type: str,
) -> Callable[[Settings, dict[str, Any]], None] | None:
    """Look up a registered durable handler by task_type."""
    with _HANDLERS_LOCK:
        return _TASK_HANDLERS.get(task_type.strip())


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
    task_type: str = "",
    payload: dict[str, Any] | None = None,
    job_collection: str = "",
    job_id: str = "",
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
        store = RuntimeStateStore(app_cfg)
        task_record: dict[str, Any] = {
            "task_id": task_id,
            "name": name,
            "task_type": task_type.strip(),
            "payload": dict(payload) if payload is not None else None,
            "job_collection": job_collection.strip(),
            "job_id": job_id.strip(),
            "status": "queued",
        }
        store.put_record("cloud_tasks", task_id, task_record)
        with _TASKS_LOCK:
            _PENDING_TASKS[task_id] = target
        if _enqueue_cloud_task(app_cfg, task_id):
            return task_id
        pop_registered_task(task_id)
        store.put_record("cloud_tasks", task_id, {**task_record, "status": "fallback_local"})

    threading.Thread(target=target, daemon=True, name=name).start()
    return ""


def execute_cloud_task(task_id: str, app_cfg: Settings) -> dict[str, Any]:
    """Execute a queued Cloud Task with idempotency, durable handler fallback, and orphan recovery."""
    store = RuntimeStateStore(app_cfg)
    record = store.get_record("cloud_tasks", task_id)
    if record is not None and record.get("status") in _TERMINAL_OR_ACTIVE_STATUSES:
        return {"status": "noop", "task_id": task_id}

    fn = pop_registered_task(task_id)
    durable_handler: Callable[[Settings, dict[str, Any]], None] | None = None
    raw_payload: Any = None
    if fn is None and record is not None:
        t_type = str(record.get("task_type") or "").strip()
        raw_payload = record.get("payload")
        if t_type and isinstance(raw_payload, dict):
            durable_handler = get_task_handler(t_type)

    if fn is None and durable_handler is None:
        if record is not None:
            j_col = str(record.get("job_collection") or "").strip()
            j_id = str(record.get("job_id") or "").strip()
            if j_col and j_id:
                existing_job = store.get_record(j_col, j_id)
                if existing_job is not None and existing_job.get("status") == "queued":
                    store.put_record(
                        j_col,
                        j_id,
                        {
                            **existing_job,
                            "status": "failed",
                            "progress": 100,
                            "stage": "Failed",
                            "error": "Background worker restarted before starting job. Please retry.",
                        },
                    )
                    store.put_record("cloud_tasks", task_id, {**record, "status": "recovered_failed"})
                    return {"status": "recovered_failed", "task_id": task_id}
        return {"status": "noop", "task_id": task_id}

    if record is not None:
        store.put_record("cloud_tasks", task_id, {**record, "status": "running"})

    if fn is not None:
        fn()
    else:
        assert durable_handler is not None and isinstance(raw_payload, dict)
        durable_handler(app_cfg, raw_payload)

    if record is not None:
        store.put_record("cloud_tasks", task_id, {**record, "status": "completed"})
    return {"status": "completed", "task_id": task_id}
