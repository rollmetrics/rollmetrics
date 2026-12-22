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


def test_enqueue_and_dispatch_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cloud_cfg = Settings(
        environment="cloud",
        public_url="https://rollmetrics.example",
        session_secret="sec-xyz",
        cloud_tasks_project="rm-proj",
        cloud_tasks_location="us-central1",
        cloud_tasks_queue="rollmetrics-bg-jobs",
        runtime_dir=tmp_path / "runtime",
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

    # Failed enqueue (HTTP 500) cleans registry, marks fallback_local, and runs daemon thread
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
    local_cfg = Settings(environment="test", runtime_dir=tmp_path / "runtime-local")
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

        # Unknown task_id with no durable record returns noop
        unknown_sig = ct_mod.compute_task_signature("super-secret-key", "unknown-task")
        r_unk = client.post(
            "/internal/tasks/run/unknown-task",
            headers={"X-RollMetrics-Task-Sig": unknown_sig},
        )
        assert r_unk.status_code == 200
        assert r_unk.json() == {"status": "noop", "task_id": "unknown-task"}


def test_durable_handler_and_orphan_recovery_across_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rollmetrics.storage import RuntimeStateStore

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
    store = RuntimeStateStore(cfg)

    # Empty task_type registration is ignored safely
    ct_mod.register_task_handler("   ", lambda _c, _p: None)
    assert ct_mod.get_task_handler("   ") is None

    # 1. Cross-restart durable handler execution
    received: list[dict[str, Any]] = []
    ct_mod.register_task_handler("demo_durable", lambda _c, p: received.append(p))
    tid_dur = ct_mod.dispatch_background_job(
        lambda: received.append({"in_memory": True}),
        name="rm-durable",
        app_cfg=cfg,
        task_type="demo_durable",
        payload={"match_id": "m_123", "mode": "fast"},
    )
    assert ct_mod.pop_registered_task(tid_dur) is not None  # simulate container restart

    app = create_app(cfg)
    with TestClient(app) as client:
        sig_dur = ct_mod.compute_task_signature("super-secret-key", tid_dur)
        r_dur = client.post(
            f"/internal/tasks/run/{tid_dur}",
            headers={"X-RollMetrics-Task-Sig": sig_dur},
        )
        assert r_dur.status_code == 200
        assert r_dur.json() == {"status": "completed", "task_id": tid_dur}
        assert received == [{"match_id": "m_123", "mode": "fast"}]
        assert store.get_record("cloud_tasks", tid_dur)["status"] == "completed"  # type: ignore[index]

        # Duplicate retry is an idempotent noop
        r_dur_dup = client.post(
            f"/internal/tasks/run/{tid_dur}",
            headers={"X-RollMetrics-Task-Sig": sig_dur},
        )
        assert r_dur_dup.json() == {"status": "noop", "task_id": tid_dur}

        # 2. Orphaned queued job recovery when restart drops ephemeral closure
        store.put_record(
            "upload_jobs",
            "up_orphan",
            {"job_id": "up_orphan", "status": "queued", "progress": 10, "stage": "Starting", "error": ""},
        )
        tid_orp = ct_mod.dispatch_background_job(
            lambda: None,
            name="rm-orphan",
            app_cfg=cfg,
            job_collection="upload_jobs",
            job_id="up_orphan",
        )
        assert ct_mod.pop_registered_task(tid_orp) is not None
        sig_orp = ct_mod.compute_task_signature("super-secret-key", tid_orp)
        r_orp = client.post(
            f"/internal/tasks/run/{tid_orp}",
            headers={"X-RollMetrics-Task-Sig": sig_orp},
        )
        assert r_orp.status_code == 200
        assert r_orp.json() == {"status": "recovered_failed", "task_id": tid_orp}
        recovered = store.get_record("upload_jobs", "up_orphan")
        assert recovered is not None
        assert recovered["status"] == "failed"
        assert "restarted" in recovered["error"].lower()
        assert store.get_record("cloud_tasks", tid_orp)["status"] == "recovered_failed"  # type: ignore[index]
        r_orp_dup = client.post(
            f"/internal/tasks/run/{tid_orp}",
            headers={"X-RollMetrics-Task-Sig": sig_orp},
        )
        assert r_orp_dup.json() == {"status": "noop", "task_id": tid_orp}

        # 3. Non-queued job on restart is left untouched and returns noop
        store.put_record(
            "upload_jobs",
            "up_done",
            {"job_id": "up_done", "status": "completed", "progress": 100, "stage": "Ready", "error": ""},
        )
        tid_done = ct_mod.dispatch_background_job(
            lambda: None,
            name="rm-done",
            app_cfg=cfg,
            job_collection="upload_jobs",
            job_id="up_done",
        )
        assert ct_mod.pop_registered_task(tid_done) is not None
        sig_done = ct_mod.compute_task_signature("super-secret-key", tid_done)
        r_done = client.post(
            f"/internal/tasks/run/{tid_done}",
            headers={"X-RollMetrics-Task-Sig": sig_done},
        )
        assert r_done.json() == {"status": "noop", "task_id": tid_done}
        assert store.get_record("upload_jobs", "up_done")["status"] == "completed"  # type: ignore[index]

    # 4. In-memory closure without persisted cloud_tasks record still executes cleanly
    ran_mem: list[str] = []
    ct_mod._PENDING_TASKS["mem-only"] = lambda: ran_mem.append("ok")
    assert ct_mod.execute_cloud_task("mem-only", cfg) == {"status": "completed", "task_id": "mem-only"}
    assert ran_mem == ["ok"]

    # 5. Persisted task with no handler and no job link returns noop
    tid_bare = ct_mod.dispatch_background_job(lambda: None, name="rm-bare", app_cfg=cfg)
    assert ct_mod.pop_registered_task(tid_bare) is not None
    assert ct_mod.execute_cloud_task(tid_bare, cfg) == {"status": "noop", "task_id": tid_bare}


def test_auto_reel_durable_handler_registered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import rollmetrics.main as main_mod

    handler = ct_mod.get_task_handler("auto_reel")
    assert handler is not None
    assert handler is main_mod._execute_auto_reel_task

    cfg = Settings(environment="test", runtime_dir=tmp_path / "runtime")
    rendered_calls: list[dict[str, Any]] = []
    src_mp4 = tmp_path / "match.mp4"
    src_mp4.write_bytes(b"mp4data")

    monkeypatch.setattr(main_mod, "_try_resolve_local_media_video", lambda *_a, **_k: src_mp4)
    monkeypatch.setattr(
        "rollmetrics.video.highlight_reel.render_highlight_reel",
        lambda **kwargs: rendered_calls.append(kwargs) or {"duration_sec": 8.0, "size_bytes": 1234},
    )
    main_mod._execute_auto_reel_task(
        cfg,
        {
            "match_id": "m_test",
            "match_snapshot": {"title": "Test", "video_path": str(src_mp4)},
            "chosen_clips": [{"start_sec": 1.0, "end_sec": 9.0}],
            "athlete_gi_colors": ["white", "blue"],
            "athlete_a_name": "A",
            "athlete_b_name": "B",
            "cache_key": "ck1",
            "filename": "reel_m_test_ck1.mp4",
            "reel_url": "/api/media/reels/reel_m_test_ck1.mp4",
            "download_url": "/api/media/reels/reel_m_test_ck1.mp4?download=1",
            "est_duration": 8.0,
        },
    )
    assert len(rendered_calls) == 1
    assert rendered_calls[0]["athlete_gi_colors"] == ("white", "blue")
