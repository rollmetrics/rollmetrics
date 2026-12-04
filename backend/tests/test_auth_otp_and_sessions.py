"""Comprehensive tests for session tokens, passwordless Email OTP, demo quota, user hydration, and GCS storage."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import smtplib
import time
import types
from pathlib import Path
from typing import Any, Self

import httpx
import pytest
import rollmetrics.auth as auth_mod
import rollmetrics.storage as storage_mod
from fastapi import HTTPException
from rollmetrics.config import Settings
from rollmetrics.storage import RuntimeStateStore, _clear_gcs_token_cache, _get_gcs_bearer_token


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "environment": "local",
        "runtime_dir": tmp_path / "runtime",
        "allow_open_signup": False,
        "allow_local_dev_bypass": False,
        "allowlist_emails": "coach@example.com",
        "session_secret": "unit-test-secret-key",
        "gcs_bucket": "",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_session_token_create_verify_tamper_and_expiry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path)
    token = auth_mod.create_session_token(
        email="Coach@Example.com",
        name="Coach Alex",
        settings=settings,
        picture="https://example.com/pic.png",
        auth_method="email_otp",
    )
    assert token.startswith("rm_sess.")
    claims = auth_mod.verify_session_token(token, settings)
    assert claims == {
        "email": "coach@example.com",
        "name": "Coach Alex",
        "picture": "https://example.com/pic.png",
        "auth_mode": "email_otp",
    }

    # Tampered signature fails with 401
    parts = token.split(".")
    bad_sig = parts[2][:-1] + ("A" if parts[2][-1] != "A" else "B")
    with pytest.raises(HTTPException) as exc:
        auth_mod.verify_session_token(f"{parts[0]}.{parts[1]}.{bad_sig}", settings)
    assert exc.value.status_code == 401

    # Invalid format fails with 401
    for malformed in ("not-a-session", "rm_sess.onlytwo", "rm_sess..sig", "rm_sess.payload."):
        with pytest.raises(HTTPException) as exc:
            auth_mod.verify_session_token(malformed, settings)
        assert exc.value.status_code == 401

    # Malformed base64 / JSON / non-dict payload / missing email claim (signed with real secret)
    secret = auth_mod._derive_session_secret(settings)
    for raw_payload in (
        b"\xff\xfe",
        b'["list-not-dict"]',
        json.dumps({"exp": int(time.time()) + 300}).encode(),
    ):
        payload_b64 = auth_mod._b64url_encode(raw_payload)
        sig_b64 = auth_mod._b64url_encode(
            hmac.new(secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
        )
        with pytest.raises(HTTPException) as exc:
            auth_mod.verify_session_token(f"rm_sess.{payload_b64}.{sig_b64}", settings)
        assert exc.value.status_code == 401

    # Expired token fails with 401
    now = int(time.time())
    monkeypatch.setattr(auth_mod.time, "time", lambda: now + 40 * 86400)
    with pytest.raises(HTTPException) as exc:
        auth_mod.verify_session_token(token, settings)
    assert exc.value.status_code == 401


def test_session_secret_derivation_local_and_cloud(tmp_path: Path) -> None:
    local_settings = _make_settings(tmp_path, environment="local", session_secret="")
    tok = auth_mod.create_session_token("coach@example.com", "Coach", local_settings)
    assert auth_mod.verify_session_token(tok, local_settings)["email"] == "coach@example.com"

    cloud_fallback = _make_settings(
        tmp_path,
        environment="cloud",
        session_secret="",
        gemini_api_key="gem-key-123",
    )
    tok_cloud = auth_mod.create_session_token("coach@example.com", "Coach", cloud_fallback)
    assert auth_mod.verify_session_token(tok_cloud, cloud_fallback)["email"] == "coach@example.com"

    cloud_client_id = _make_settings(
        tmp_path,
        environment="cloud",
        session_secret="",
        gemini_api_key="",
        google_client_id="client-id-456",
    )
    tok_cid = auth_mod.create_session_token("coach@example.com", "Coach", cloud_client_id)
    assert auth_mod.verify_session_token(tok_cid, cloud_client_id)["email"] == "coach@example.com"

    cloud_unconfigured = _make_settings(
        tmp_path,
        environment="cloud",
        session_secret="",
        gemini_api_key="",
        google_client_id="",
    )
    with pytest.raises(HTTPException) as exc:
        auth_mod.create_session_token("coach@example.com", "Coach", cloud_unconfigured)
    assert exc.value.status_code == 500


def test_authenticate_session_token_cookie_and_websocket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path, environment="cloud", allow_open_signup=False)
    allowed_tok = auth_mod.create_session_token("coach@example.com", "Coach", settings)
    blocked_tok = auth_mod.create_session_token("stranger@example.com", "Stranger", settings)

    user = auth_mod.authenticate_token_or_bypass(allowed_tok, settings)
    assert user["email"] == "coach@example.com"
    assert user["is_admin"] is True

    with pytest.raises(HTTPException) as exc:
        auth_mod.authenticate_token_or_bypass(blocked_tok, settings)
    assert exc.value.status_code == 403

    # require_user falls back to HttpOnly cookie when Bearer header is absent
    cookie_req = types.SimpleNamespace(
        headers={},
        query_params={},
        cookies={auth_mod.SESSION_COOKIE_NAME: allowed_tok},
    )
    assert auth_mod.extract_bearer_token(cookie_req) == ""
    assert auth_mod.extract_session_cookie(cookie_req) == allowed_tok
    resolved = asyncio.run(auth_mod.require_user(cookie_req, settings))
    assert resolved["email"] == "coach@example.com"

    # require_user runs Google ID token verification via asyncio.to_thread
    monkeypatch.setattr(
        auth_mod.google_id_token,
        "verify_oauth2_token",
        lambda *_a, **_kw: {"email": "coach@example.com", "name": "Coach G", "email_verified": True},
    )
    google_req = types.SimpleNamespace(
        headers={"authorization": "Bearer google-id-tok"},
        query_params={},
        cookies={},
    )
    g_user = asyncio.run(auth_mod.require_user(google_req, settings))
    assert g_user["email"] == "coach@example.com"
    assert g_user["auth_mode"] == "google_id_token"

    # authenticate_websocket supports HttpOnly session cookie and Google ID token
    ws_cookie = types.SimpleNamespace(
        headers={},
        query_params={},
        cookies={auth_mod.SESSION_COOKIE_NAME: allowed_tok},
    )
    assert asyncio.run(auth_mod.authenticate_websocket(ws_cookie, settings))["email"] == "coach@example.com"

    ws_google = types.SimpleNamespace(
        headers={"authorization": "Bearer google-id-tok"},
        query_params={},
        cookies={},
    )
    assert asyncio.run(auth_mod.authenticate_websocket(ws_google, settings))["email"] == "coach@example.com"


def test_email_otp_full_flow_errors_and_attempts(tmp_path: Path) -> None:
    settings = _make_settings(
        tmp_path,
        environment="local",
        allow_open_signup=False,
        allowlist_emails="coach@example.com",
        owner_email="owner@example.com",
    )

    # Invalid email rejected with 400
    with pytest.raises(HTTPException) as exc:
        auth_mod.create_email_otp_challenge(settings, "not-an-email")
    assert exc.value.status_code == 400

    # Non-allowlisted email rejected with 403
    with pytest.raises(HTTPException) as exc:
        auth_mod.create_email_otp_challenge(settings, "blocked@example.com")
    assert exc.value.status_code == 403

    # Local dev mode returns dev_code
    challenge = auth_mod.create_email_otp_challenge(settings, "owner@example.com")
    assert challenge["delivery"] == "local_dev"
    assert len(challenge["dev_code"]) == 6
    assert challenge["dev_code"].isdigit()

    # Verify invalid inputs -> 400
    with pytest.raises(HTTPException) as exc:
        auth_mod.verify_email_otp_challenge(settings, "bad-email", "123456")
    assert exc.value.status_code == 400
    with pytest.raises(HTTPException) as exc:
        auth_mod.verify_email_otp_challenge(settings, "owner@example.com", "  ")
    assert exc.value.status_code == 400

    # Verify missing challenge -> 401
    with pytest.raises(HTTPException) as exc:
        auth_mod.verify_email_otp_challenge(settings, "coach@example.com", "000000")
    assert exc.value.status_code == 401

    # Wrong code increments attempts up to 5 (first 4 are 401, 5th is 429 and deletes challenge)
    wrong_code = "000000" if challenge["dev_code"] != "000000" else "111111"
    for _ in range(4):
        with pytest.raises(HTTPException) as exc:
            auth_mod.verify_email_otp_challenge(settings, "owner@example.com", wrong_code)
        assert exc.value.status_code == 401
    with pytest.raises(HTTPException) as exc:
        auth_mod.verify_email_otp_challenge(settings, "owner@example.com", wrong_code)
    assert exc.value.status_code == 429

    # Pre-exhausted challenge record also returns 429
    store = RuntimeStateStore(settings)
    key = auth_mod._email_state_key("owner@example.com")
    store.put_record(
        "auth_challenges",
        key,
        {
            "email": "owner@example.com",
            "salt": "s",
            "code_hash": auth_mod._hash_otp_code("123456", "s"),
            "expires_at": int(time.time()) + 300,
            "attempts": 5,
        },
    )
    with pytest.raises(HTTPException) as exc:
        auth_mod.verify_email_otp_challenge(settings, "owner@example.com", "123456")
    assert exc.value.status_code == 429

    # Expired challenge returns 401
    store.put_record(
        "auth_challenges",
        key,
        {
            "email": "owner@example.com",
            "salt": "s",
            "code_hash": auth_mod._hash_otp_code("123456", "s"),
            "expires_at": int(time.time()) - 10,
            "attempts": 0,
        },
    )
    with pytest.raises(HTTPException) as exc:
        auth_mod.verify_email_otp_challenge(settings, "owner@example.com", "123456")
    assert exc.value.status_code == 401

    # Successful verify deletes challenge, upserts profile, and mints a working session token
    fresh = auth_mod.create_email_otp_challenge(settings, "coach@example.com")
    verified = auth_mod.verify_email_otp_challenge(settings, "coach@example.com", fresh["dev_code"])
    assert verified["user"]["email"] == "coach@example.com"
    assert verified["token"].startswith("rm_sess.")
    assert store.get_record("auth_challenges", auth_mod._email_state_key("coach@example.com")) is None

    # Allowlist revoked between challenge creation and verify -> 403
    fresh2 = auth_mod.create_email_otp_challenge(settings, "coach@example.com")
    strict_settings = _make_settings(tmp_path, allowlist_emails="other@example.com", owner_email="")
    with pytest.raises(HTTPException) as exc:
        auth_mod.verify_email_otp_challenge(strict_settings, "coach@example.com", fresh2["dev_code"])
    assert exc.value.status_code == 403


def test_otp_delivery_resend_smtp_and_cloud_unconfigured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Resend success
    resend_settings = _make_settings(
        tmp_path,
        environment="cloud",
        allow_open_signup=True,
        resend_api_key="re_test_123",
    )
    captured: list[dict[str, Any]] = []

    def _fake_post(url: str, headers: dict[str, str], json: dict[str, Any], timeout: float) -> Any:
        captured.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return types.SimpleNamespace(status_code=200)

    monkeypatch.setattr(auth_mod.httpx, "post", _fake_post)
    res = auth_mod.create_email_otp_challenge(resend_settings, "athlete@example.com")
    assert res["delivery"] == "resend"
    assert "dev_code" not in res
    assert captured[0]["url"] == "https://api.resend.com/emails"

    # Resend non-200 -> 502
    monkeypatch.setattr(auth_mod.httpx, "post", lambda *_a, **_kw: types.SimpleNamespace(status_code=500))
    with pytest.raises(HTTPException) as exc:
        auth_mod.send_otp_email(resend_settings, "athlete@example.com", "123456")
    assert exc.value.status_code == 502

    # Resend network error -> 502
    monkeypatch.setattr(
        auth_mod.httpx,
        "post",
        lambda *_a, **_kw: (_ for _ in ()).throw(httpx.ConnectError("down")),
    )
    with pytest.raises(HTTPException) as exc:
        auth_mod.send_otp_email(resend_settings, "athlete@example.com", "123456")
    assert exc.value.status_code == 502

    # SMTP STARTTLS success (with login and without login)
    smtp_events: list[str] = []

    class _FakeSMTP:
        def __init__(self, host: str, port: int, timeout: float = 15) -> None:
            smtp_events.append(f"init:{host}:{port}")

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def starttls(self) -> None:
            smtp_events.append("starttls")

        def login(self, user: str, pwd: str) -> None:
            smtp_events.append(f"login:{user}")

        def send_message(self, msg: Any) -> None:
            smtp_events.append(f"send:{msg['To']}")

    monkeypatch.setattr(auth_mod.smtplib, "SMTP", _FakeSMTP)
    smtp_settings = _make_settings(
        tmp_path,
        environment="cloud",
        allow_open_signup=True,
        smtp_host="smtp.example.com",
        smtp_port=587,
        smtp_user="mailer@example.com",
        smtp_password="secret",
    )
    assert auth_mod.send_otp_email(smtp_settings, "athlete@example.com", "654321") == "smtp"
    assert "login:mailer@example.com" in smtp_events

    smtp_no_auth = _make_settings(
        tmp_path,
        environment="cloud",
        allow_open_signup=True,
        smtp_host="smtp.example.com",
        smtp_user="",
    )
    assert auth_mod.send_otp_email(smtp_no_auth, "athlete@example.com", "654321") == "smtp"

    # SMTP failure -> 502
    monkeypatch.setattr(
        auth_mod.smtplib,
        "SMTP",
        lambda *_a, **_kw: (_ for _ in ()).throw(smtplib.SMTPException("refused")),
    )
    with pytest.raises(HTTPException) as exc:
        auth_mod.send_otp_email(smtp_settings, "athlete@example.com", "654321")
    assert exc.value.status_code == 502

    # Cloud mode with neither Resend nor SMTP -> 503
    unconfigured = _make_settings(tmp_path, environment="cloud", allow_open_signup=True)
    with pytest.raises(HTTPException) as exc:
        auth_mod.send_otp_email(unconfigured, "athlete@example.com", "654321")
    assert exc.value.status_code == 503


def test_demo_quota_exclusion_and_user_hydration(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, environment="cloud", allow_open_signup=True)

    # Demo user MUST NOT receive unlimited quota even if teams is populated
    demo_user = auth_mod.authenticate_token_or_bypass(auth_mod.DEMO_SEBASTIAN_TOKEN, settings)
    assert demo_user["role"] == "demo"
    assert demo_user["teams"] == []
    assert auth_mod.has_unlimited_quota({**demo_user, "teams": ["Demo Team"]}, settings) is False

    # Admin, coach, and non-demo team member still get unlimited quota
    assert auth_mod.has_unlimited_quota({"email": "coach@example.com", "role": "admin"}, settings) is True
    assert auth_mod.has_unlimited_quota({"email": "c@example.com", "role": "coach"}, settings) is True
    assert (
        auth_mod.has_unlimited_quota(
            {"email": "m@example.com", "role": "member", "teams": ["CTA"]}, settings
        )
        is True
    )
    assert (
        auth_mod.has_unlimited_quota({"email": "m@example.com", "role": "member", "teams": []}, settings)
        is False
    )

    # User hydration from RuntimeStateStore after users.json is removed (cold start)
    auth_mod.upsert_user_profile(settings, {"email": "alice@example.com", "name": "Alice"})
    auth_mod.update_user_academy(settings, "alice@example.com", "cta", "Caio Terra Association")
    auth_mod.update_user_profile(settings, "alice@example.com", belt="purple", coach="Caio")

    users_json = settings.runtime_dir / "users.json"
    assert users_json.is_file()
    users_json.unlink()

    hydrated = auth_mod.load_user_profiles(settings)
    assert "alice@example.com" in hydrated
    assert hydrated["alice@example.com"]["belt"] == "purple"
    assert hydrated["alice@example.com"]["academy_id"] == "cta"


def test_storage_adc_cache_and_gcs_list_pagination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import google.auth

    _clear_gcs_token_cache()
    default_calls = 0
    refresh_calls = 0

    class _Creds:
        valid = False
        expired = False
        token: str | None = None

        def refresh(self, _req: Any) -> None:
            nonlocal refresh_calls
            refresh_calls += 1
            self.valid = True
            self.expired = False
            self.token = f"tok-{refresh_calls}"

    creds_instance = _Creds()

    def _fake_default(**_kw: Any) -> tuple[_Creds, str]:
        nonlocal default_calls
        default_calls += 1
        return creds_instance, "proj"

    monkeypatch.setattr(google.auth, "default", _fake_default)
    assert _get_gcs_bearer_token() == "tok-1"
    assert _get_gcs_bearer_token() == "tok-1"
    assert default_calls == 1
    assert refresh_calls == 1

    # When expired, refreshes cached creds without calling google.auth.default again
    creds_instance.expired = True
    assert _get_gcs_bearer_token() == "tok-2"
    assert default_calls == 1
    assert refresh_calls == 2
    _clear_gcs_token_cache()

    # Multi-page nextPageToken loop in _gcs_list_objects
    cloud_settings = _make_settings(tmp_path, environment="cloud", gcs_bucket="rm-bucket")
    store = RuntimeStateStore(cloud_settings)
    monkeypatch.setattr(storage_mod, "_get_gcs_bearer_token", lambda: "tok-page")

    seen_urls: list[str] = []

    def _fake_get(url: str, **_kw: Any) -> Any:
        seen_urls.append(url)
        if "pageToken=p2" in url:
            return types.SimpleNamespace(
                status_code=200,
                json=lambda: {"items": [{"name": "state/users/b.json"}]},
            )
        return types.SimpleNamespace(
            status_code=200,
            json=lambda: {
                "items": [{"name": "state/users/a.json"}],
                "nextPageToken": "p2",
            },
        )

    monkeypatch.setattr(storage_mod.httpx, "get", _fake_get)
    objs = store._gcs_list_objects("users")
    assert objs == ["state/users/a.json", "state/users/b.json"]
    assert len(seen_urls) == 2

    # Non-200 status stops pagination cleanly
    monkeypatch.setattr(
        storage_mod.httpx,
        "get",
        lambda *_a, **_kw: types.SimpleNamespace(status_code=500, json=dict),
    )
    assert store._gcs_list_objects("users") == []


def test_auth_endpoints_google_exchange_email_otp_cookie_logout_and_coop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.responses import HTMLResponse
    from fastapi.testclient import TestClient
    from rollmetrics.main import create_app

    cfg = Settings(
        environment="local",
        allow_local_dev_bypass=False,
        allow_open_signup=True,
        session_secret="test-secret-key-for-api-endpoints",
        runtime_dir=tmp_path / "rt",
    )
    app = create_app(settings=cfg)

    @app.get("/_test_html")
    def _test_html() -> HTMLResponse:
        return HTMLResponse("<html>ok</html>")

    # Place before any catch-all SPA route registered by create_app
    app.router.routes.insert(0, app.router.routes.pop())

    client = TestClient(app)

    # /api/auth/config exposes email_otp_enabled
    cfg_resp = client.get("/api/auth/config")
    assert cfg_resp.status_code == 200
    assert cfg_resp.json()["email_otp_enabled"] is True

    # HTML route gets Cross-Origin-Opener-Policy header
    html_resp = client.get("/_test_html")
    assert html_resp.status_code == 200
    assert html_resp.headers.get("cross-origin-opener-policy") == "same-origin-allow-popups"

    # 2-step Email OTP flow sets HttpOnly session cookie that authenticates /api/auth/me
    start_resp = client.post("/api/auth/email/start", json={"email": "grappler@example.com"})
    assert start_resp.status_code == 200
    dev_code = start_resp.json()["dev_code"]
    assert len(dev_code) == 6

    verify_resp = client.post(
        "/api/auth/email/verify",
        json={"email": "grappler@example.com", "code": dev_code},
    )
    assert verify_resp.status_code == 200
    assert verify_resp.json()["token"].startswith("rm_sess.")
    assert verify_resp.cookies.get("rollmetrics_session")

    me_resp = client.get("/api/auth/me")
    assert me_resp.status_code == 200
    assert me_resp.json()["email"] == "grappler@example.com"

    # Logout clears cookie
    logout_resp = client.post("/api/auth/logout")
    assert logout_resp.status_code == 200
    assert logout_resp.json()["ok"] is True

    # Google token exchange endpoint mints 30-day RollMetrics session token + cookie
    monkeypatch.setattr(
        "rollmetrics.auth.verify_google_token_and_allowlist",
        lambda _tok, _s: {
            "email": "googleuser@example.com",
            "name": "Google User",
            "picture": "https://example.com/pic.jpg",
            "sub": "sub-123",
            "role": "member",
        },
    )
    g_resp = client.post("/api/auth/google", json={"credential": "fake-google-jwt-123456"})
    assert g_resp.status_code == 200
    assert g_resp.json()["token"].startswith("rm_sess.")
    assert g_resp.json()["user"]["email"] == "googleuser@example.com"


def test_cloud_quota_enforced_on_analyze_upload_and_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient
    from rollmetrics.main import create_app
    from rollmetrics.video.analyzer import MatchAnalyzer

    cfg = Settings(
        environment="cloud",
        allow_local_dev_bypass=False,
        allow_open_signup=True,
        allowlist_emails="admin@example.com",
        session_secret="cloud-quota-test-secret",
        runtime_dir=tmp_path / "rt",
        gcs_bucket="",
    )
    app = create_app(settings=cfg)
    client = TestClient(app)

    async def _fake_analyze_video(self: Any, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"scoreboard": {"score_a": 2, "score_b": 0}}

    monkeypatch.setattr(MatchAnalyzer, "analyze_video", _fake_analyze_video)

    token = auth_mod.create_session_token("member@example.com", "Member", cfg)
    headers = {"Authorization": f"Bearer {token}"}

    upload_resp = client.post(
        "/api/analyze/upload",
        headers=headers,
        files={"file": ("bout.mp4", b"fake-mp4-bytes", "video/mp4")},
    )
    assert upload_resp.status_code == 200

    url_resp = client.post(
        "/api/analyze/url",
        headers=headers,
        json={"url": "https://example.com/match.mp4"},
    )
    assert url_resp.status_code == 200

    day_key = time.strftime("%Y-%m-%d", time.gmtime())
    store = RuntimeStateStore(cfg)
    quota_rec = store.get_record("quotas", day_key)
    assert quota_rec is not None
    assert quota_rec["user_counts"]["member@example.com"] == 2

    # Exhaust daily per-user quota (5/day) and verify both endpoints reject with 429
    quota_rec["user_counts"]["member@example.com"] = 5
    store.put_record("quotas", day_key, quota_rec)

    upload_blocked = client.post(
        "/api/analyze/upload",
        headers=headers,
        files={"file": ("bout.mp4", b"fake-mp4-bytes", "video/mp4")},
    )
    assert upload_blocked.status_code == 429

    url_blocked = client.post(
        "/api/analyze/url",
        headers=headers,
        json={"url": "https://example.com/match.mp4"},
    )
    assert url_blocked.status_code == 429


def test_magic_link_auth_and_async_streaming_upload_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient
    from rollmetrics.auth import create_email_otp_challenge, verify_email_magic_token
    from rollmetrics.main import create_app

    cfg = Settings(
        environment="local",
        allow_local_dev_bypass=False,
        allow_open_signup=True,
        session_secret="magic-link-test-secret",
        public_url="https://rollmetrics.ca",
        runtime_dir=tmp_path / "rt_magic",
    )
    app = create_app(settings=cfg)
    client = TestClient(app)

    # Validation errors on verify_email_magic_token
    with pytest.raises(HTTPException) as bad_exc:
        verify_email_magic_token(cfg, "bad-email", "")
    assert bad_exc.value.status_code == 400

    # Start magic link challenge -> gets dev_magic_token in local mode
    start_resp = client.post("/api/auth/email/start", json={"email": "magic@example.com"})
    assert start_resp.status_code == 200
    magic_token = start_resp.json()["dev_magic_token"]
    assert len(magic_token) > 16

    # Wrong token redirects with ?auth_error=magic_expired
    bad_redir = client.get(
        "/api/auth/email/magic?email=magic@example.com&token=wrong_token",
        follow_redirects=False,
    )
    assert bad_redir.status_code == 303
    assert "auth_error=magic_expired" in (bad_redir.headers.get("location") or "")

    # Valid one-click magic link sets 30-day HttpOnly cookie & redirects to /
    ok_redir = client.get(
        f"/api/auth/email/magic?email=magic@example.com&token={magic_token}",
        follow_redirects=False,
    )
    assert ok_redir.status_code == 303
    assert ok_redir.headers.get("location") == "/me"
    assert ok_redir.cookies.get("rollmetrics_session")

    # Cookie now authenticates /api/auth/me seamlessly
    me_resp = client.get("/api/auth/me")
    assert me_resp.status_code == 200
    assert me_resp.json()["email"] == "magic@example.com"

    # Reusing already-consumed magic link fails cleanly
    reuse_redir = client.get(
        f"/api/auth/email/magic?email=magic@example.com&token={magic_token}",
        follow_redirects=False,
    )
    assert reuse_redir.status_code == 303
    assert "auth_error=magic_expired" in (reuse_redir.headers.get("location") or "")

    # Allowlist check on verify_email_magic_token when open signup turned off after challenge
    strict_cfg = cfg.model_copy(update={"allow_open_signup": False, "allowlist_emails": "only@example.com"})
    ch_start = create_email_otp_challenge(cfg, "blocked@example.com")
    with pytest.raises(HTTPException) as forb:
        verify_email_magic_token(strict_cfg, "blocked@example.com", ch_start["dev_magic_token"])
    assert forb.value.status_code == 403

    # Async streaming upload complete + job status poll
    init_resp = client.post(
        "/api/uploads/init",
        json={
            "filename": "tourney.mp4",
            "content_type": "video/mp4",
            "size_bytes": 1024,
            "bucket": "my_matches",
            "uniform": "gi",
            "belt": "blue",
            "athlete_a_name": "Alex",
            "athlete_b_name": "Rival",
            "ruleset": "adcc",
        },
    )
    assert init_resp.status_code == 200
    upload_id = init_resp.json()["upload_id"]

    # Bad / missing job IDs
    assert client.get("/api/uploads/jobs/bad$id").status_code == 400
    assert client.get("/api/uploads/jobs/missing_job").status_code == 404

    comp_resp = client.post(
        "/api/uploads/complete",
        json={"upload_id": upload_id, "async_mode": True},
    )
    assert comp_resp.status_code == 200
    job_id = comp_resp.json()["job_id"]

    final_job: dict[str, Any] = comp_resp.json()
    for _ in range(40):
        poll = client.get(f"/api/uploads/jobs/{job_id}")
        assert poll.status_code == 200
        final_job = poll.json()
        if final_job["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert final_job["status"] == "completed"
    assert final_job["match"] is not None


def test_smtp_html_magic_link_and_gcs_streaming_upload_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import smtplib

    from fastapi.testclient import TestClient
    from rollmetrics.auth import send_otp_email
    from rollmetrics.main import create_app
    from rollmetrics.storage import RuntimeStateStore

    sent_msgs: list[Any] = []

    class _FakeSmtp:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *a: object) -> None:
            return None

        def starttls(self) -> None:
            return None

        def login(self, _u: str, _p: str) -> None:
            return None

        def send_message(self, msg: Any) -> None:
            sent_msgs.append(msg)

    monkeypatch.setattr(smtplib, "SMTP", _FakeSmtp)
    smtp_cfg = Settings(
        environment="cloud",
        smtp_host="smtp.gmail.com",
        smtp_port=587,
        smtp_user="sender@example.com",
        smtp_password="pw",
        runtime_dir=tmp_path / "smtp_rt",
    )
    assert (
        send_otp_email(smtp_cfg, "user@example.com", "123456", magic_link="https://rollmetrics.ca/m")
        == "smtp"
    )
    assert len(sent_msgs) == 1
    assert sent_msgs[0].is_multipart()

    rt = tmp_path / "gcs_up_rt"
    cfg = Settings(
        environment="local",
        allow_local_dev_bypass=True,
        runtime_dir=rt,
        gcs_bucket="test-bkt",
    )

    class _FakeStreamResp:
        status_code = 200

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *a: object) -> None:
            return None

        async def aiter_bytes(self, chunk_size: int = 1024) -> Any:
            yield b"fake-video-chunk-1"
            yield b"fake-video-chunk-2"

    class _FakeAsyncClient:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *a: object) -> None:
            return None

        def stream(self, *a: Any, **kw: Any) -> _FakeStreamResp:
            return _FakeStreamResp()

    monkeypatch.setattr("rollmetrics.main._get_gcs_bearer_token", lambda: "fake-tok")
    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(
        "rollmetrics.video.analyzer.MatchAnalyzer.analyze_video",
        lambda self, *a, **kw: (_ for _ in ()).throw(RuntimeError("boom-analyze")),
    )

    app = create_app(settings=cfg)
    client = TestClient(app)
    me_email = client.get("/api/auth/me").json()["email"]

    store = RuntimeStateStore(cfg)
    store.put_record(
        "uploads_meta",
        "up_stream_1",
        {
            "upload_id": "up_stream_1",
            "owner_email": me_email,
            "suffix": ".mp4",
            "gcs_object": "uploads/up_stream_1.mp4",
            "uniform": "gi",
            "belt": "blue",
            "ruleset": "ibjjf_v6",
            "athlete_a_name": "A",
            "athlete_b_name": "B",
        },
    )
    store.put_record(
        "upload_jobs",
        "other_job",
        {"job_id": "other_job", "owner_email": "someoneelse@example.com", "status": "queued"},
    )

    assert client.get("/api/uploads/jobs/other_job").status_code == 403

    comp = client.post("/api/uploads/complete", json={"upload_id": "up_stream_1", "async_mode": True})
    assert comp.status_code == 200
    jid = comp.json()["job_id"]
    for _ in range(40):
        st = client.get(f"/api/uploads/jobs/{jid}").json()
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert st["status"] == "failed"
    assert "boom-analyze" in st["error"]
