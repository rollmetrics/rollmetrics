"""100% line and branch coverage tests for Cloud Tasks request-scoped background dispatch."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
import rollmetrics.cloud_tasks as ct_mod
from fastapi.testclient import TestClient
from rollmetrics.config import Settings
from rollmetrics.main import create_app


def test_task_signature_and_token_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    sig = ct_mod.compute_task_signature("sec-123", "task-abc")
    assert ct_mod.verify_task_signature("sec-123", "task-abc", sig) is True
    assert ct_mod.verify_task_signature("sec-123", "task-abc", "wrong") is False
    assert ct_mod.verify_task_signature("", "task-abc", sig) is False
    assert ct_mod.verify_task_signature("sec-123", "task-abc", "") is False

    # Already-valid credential branch
    valid_creds = MagicMock()
    valid_creds.valid = True
    valid_creds.token = "tok-ready"
    monkeypatch.setattr("google.auth.default", lambda scopes=None: (valid_creds, "proj"))
    assert ct_mod._get_gcp_access_token() == "tok-ready"
    valid_creds.refresh.assert_not_called()

    # Needs-refresh credential branch
    stale_creds = MagicMock()
    stale_creds.valid = False
    stale_creds.token = None

    def _do_refresh(_req: Any) -> None:
        stale_creds.valid = True
        stale_creds.token = "tok-refreshed"

    stale_creds.refresh.side_effect = _do_refresh
    monkeypatch.setattr("google.auth.default", lambda scopes=None: (stale_creds, "proj"))
    assert ct_mod._get_gcp_access_token() == "tok-refreshed"


def test_enqueue_and_dispatch_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud_cfg = Settings(
        environment="cloud",
        public_url="https://rollmetrics.example",
        session_secret="sec-xyz",
        cloud_tasks_project="rm-proj",
        cloud_tasks_location="us-central1",
        cloud_tasks_queue="rollmetrics-bg-jobs",
    )

    # 1. Token exception -> returns False
    def _boom_tok() -> str:
        raise RuntimeError("no adc")

    monkeypatch.setattr(ct_mod, "_get_gcp_access_token", _boom_tok)
    assert ct_mod._enqueue_cloud_task(cloud_cfg, "t1") is False

    # 2. Empty token -> returns False
    monkeypatch.setattr(ct_mod, "_get_gcp_access_token", lambda: "")
    assert ct_mod._enqueue_cloud_task(cloud_cfg, "t2") is False

    # 3. HTTP 200, HTTP 500, and httpx.HTTPError branches
    monkeypatch.setattr(ct_mod, "_get_gcp_access_token", lambda: "tok-ok")
    outcomes: list[Any] = [
        httpx.Response(200, json={"name": "task"}),
        httpx.Response(500, text="server err"),
        httpx.ConnectError("network down"),
    ]

    def _fake_post(url: str, **kwargs: Any) -> httpx.Response:
        nxt = outcomes.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    monkeypatch.setattr(ct_mod.httpx, "post", _fake_post)

    ran: list[str] = []
    done_ev = threading.Event()

    # Success enqueue registers task without running thread yet
    tid = ct_mod.dispatch_background_job(
        lambda: ran.append("cloud"), name="t-cloud", app_cfg=cloud_cfg
    )
    assert tid != ""
    assert ran == []
    fn = ct_mod.pop_registered_task(tid)
    assert fn is not None
    fn()
    assert ran == ["cloud"]
    assert ct_mod.pop_registered_task(tid) is None

    # Failed enqueue (HTTP 500) cleans registry and falls back to daemon thread
    def _fallback_target() -> None:
        ran.append("fallback")
        done_ev.set()

    tid_fb = ct_mod.dispatch_background_job(
        _fallback_target, name="t-fb", app_cfg=cloud_cfg
    )
    assert tid_fb == ""
    assert done_ev.wait(timeout=2.0) is True
    assert "fallback" in ran

    # Network exception branch in _enqueue_cloud_task
    assert ct_mod._enqueue_cloud_task(cloud_cfg, "t3") is False

    # Local mode runs daemon thread directly
    local_ev = threading.Event()
    local_cfg = Settings(environment="test")
    assert (
        ct_mod.dispatch_background_job(
            local_ev.set, name="t-local", app_cfg=local_cfg
        )
        == ""
    )
    assert local_ev.wait(timeout=2.0) is True


def test_internal_cloud_task_endpoint_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ct_mod, "_enqueue_cloud_task", lambda cfg, tid: True)
    cfg = Settings(
        environment="cloud",
        allow_local_dev_bypass=False,
        public_url="https://rollmetrics.example",
        session_secret="super-secret-key",
        cloud_tasks_project="rm-proj",
        cloud_tasks_location="us-central1",
        cloud_tasks_queue="rollmetrics-bg-jobs",
        runtime_dir=tmp_path / "runtime",
    )
    executed: list[str] = []
    tid = ct_mod.dispatch_background_job(
        lambda: executed.append("ran-inside-request"),
        name="rm-e2e-task",
        app_cfg=cfg,
    )
    assert tid != ""

    app = create_app(cfg)
    with TestClient(app) as client:
        # Bad signature -> 403
        r_bad = client.post(
            f"/internal/tasks/run/{tid}",
            headers={"X-RollMetrics-Task-Sig": "forged"},
        )
        assert r_bad.status_code == 403

        # Valid signature -> executes task synchronously inside HTTP request
        good_sig = ct_mod.compute_task_signature("super-secret-key", tid)
        r_ok = client.post(
            f"/internal/tasks/run/{tid}",
            headers={"X-RollMetrics-Task-Sig": good_sig},
        )
        assert r_ok.status_code == 200
        assert r_ok.json() == {"status": "completed", "task_id": tid}
        assert executed == ["ran-inside-request"]

        # Duplicate retry from Cloud Tasks is an idempotent no-op
        r_dup = client.post(
            f"/internal/tasks/run/{tid}",
            headers={"X-RollMetrics-Task-Sig": good_sig},
        )
        assert r_dup.status_code == 200
        assert r_dup.json() == {"status": "noop", "task_id": tid}
