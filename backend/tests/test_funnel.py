"""Unit and API tests for product funnel tracking router."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from rollmetrics.main import create_app
from rollmetrics.routers.funnel import record_funnel_event


def test_funnel_event_validation_and_rates(tmp_path) -> None:
    class _Cfg:
        runtime_dir = tmp_path

    cfg = _Cfg()
    record_funnel_event(cfg, "demo_view")
    record_funnel_event(cfg, "demo_view")
    record_funnel_event(cfg, "position_chip_click")
    record_funnel_event(cfg, "match_uploaded")
    record_funnel_event(cfg, "upload_trim_used")
    summary = record_funnel_event(cfg, "reel_shared")

    by_event = {m["event"]: m for m in summary["metrics"]}
    assert by_event["demo_view"]["total"] == 2
    assert by_event["demo_view"]["today"] == 2
    assert by_event["position_chip_click"]["total"] == 1
    assert summary["rates"]["demo_activation_pct"] == 50.0
    assert summary["rates"]["trim_adoption_pct"] == 100.0
    assert summary["rates"]["reel_share_rate_pct"] == 100.0

    with pytest.raises(ValueError, match="Unsupported funnel event"):
        record_funnel_event(cfg, "not_a_real_event")


def test_funnel_api_endpoints() -> None:
    app = create_app()
    client = TestClient(app)

    bad = client.post("/api/funnel/event", json={"event": "bogus_event"})
    assert bad.status_code == 400

    ok = client.post("/api/funnel/event", json={"event": "demo_view"})
    assert ok.status_code == 200
    assert ok.json()["ok"] is True
    assert ok.json()["totals"]["demo_view"] >= 1

    admin = client.get("/api/admin/funnel")
    assert admin.status_code == 200
    body = admin.json()
    assert "metrics" in body
    assert "rates" in body
