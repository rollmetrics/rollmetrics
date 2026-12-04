"""Google Sign-In OAuth2 ID tokens, passwordless Email OTP, and first-party session tokens."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import hmac
import json
import os
import re
import secrets
import smtplib
import time
from email.message import EmailMessage
from typing import Annotated, Any

import httpx
from fastapi import Depends, HTTPException, Request, WebSocket, status
from google.auth.exceptions import GoogleAuthError
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token

from rollmetrics.config import Settings, get_settings

SESSION_COOKIE_NAME = "rollmetrics_session"
_SESSION_PREFIX = "rm_sess"
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_MAX_OTP_ATTEMPTS = 5


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def _email_state_key(email: str) -> str:
    return hashlib.sha256(email.strip().lower().encode("utf-8")).hexdigest()[:32]


def _hash_otp_code(code: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{code}".encode()).hexdigest()


def _derive_session_secret(settings: Settings) -> bytes:
    explicit = settings.session_secret.strip()
    if explicit:
        return explicit.encode("utf-8")
    if settings.environment in ("local", "test"):
        seed = f"rollmetrics-local-session:{settings.public_url}"
        return hashlib.sha256(seed.encode("utf-8")).digest()
    fallback = settings.gemini_api_key.strip() or settings.google_client_id.strip()
    if fallback:
        return hashlib.sha256(f"rollmetrics-cloud-session:{fallback}".encode()).digest()
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Session signing secret is not configured.",
    )


def create_session_token(
    email: str,
    name: str,
    settings: Settings,
    picture: str = "",
    auth_method: str = "email_otp",
) -> str:
    """Mint a first-party HMAC-SHA256 signed RollMetrics session token."""
    clean_email = email.strip().lower()
    now = int(time.time())
    ttl_sec = max(60, int(settings.session_ttl_days) * 86400)
    payload = {
        "sub": clean_email,
        "email": clean_email,
        "name": (name or clean_email.split("@")[0]).strip(),
        "picture": (picture or "").strip(),
        "auth_method": auth_method,
        "iat": now,
        "exp": now + ttl_sec,
    }
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = hmac.new(_derive_session_secret(settings), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{_SESSION_PREFIX}.{payload_b64}.{_b64url_encode(sig)}"


def verify_session_token(token: str, settings: Settings) -> dict[str, Any]:
    """Verify an HMAC-SHA256 signed RollMetrics session token and return normalized claims."""
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != _SESSION_PREFIX or not parts[1] or not parts[2]:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid session token format.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    _, payload_b64, sig_b64 = parts
    expected_sig = _b64url_encode(
        hmac.new(_derive_session_secret(settings), payload_b64.encode("ascii"), hashlib.sha256).digest()
    )
    if not hmac.compare_digest(expected_sig, sig_b64):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid session token signature.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed session token payload.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed session token payload.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    exp = int(payload.get("exp") or 0)
    if exp <= int(time.time()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session token expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    email = str(payload.get("email") or payload.get("sub") or "").strip().lower()
    if not email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session token missing email claim.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return {
        "email": email,
        "name": str(payload.get("name") or email.split("@")[0]),
        "picture": str(payload.get("picture") or ""),
        "auth_mode": str(payload.get("auth_method") or "session_token"),
    }


def _extract_bearer_token(auth_header: str | None, query_token: str | None = None) -> str:
    if auth_header:
        parts = auth_header.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    if query_token and query_token.strip():
        return query_token.strip()
    return ""


def extract_bearer_token(request: Request) -> str:
    """Extract a Bearer header or ?token= query credential from a FastAPI request."""
    return _extract_bearer_token(
        request.headers.get("authorization"),
        request.query_params.get("token"),
    )


def extract_session_cookie(request: Request) -> str:
    """Extract the HttpOnly first-party session cookie from a FastAPI request."""
    return (request.cookies.get(SESSION_COOKIE_NAME) or "").strip()


def _is_email_authorized(email: str, settings: Settings) -> bool:
    if settings.allow_open_signup:
        return True
    allowlist = settings.parsed_allowlist()
    owner = settings.owner_email.strip().lower()
    return email in allowlist or (bool(owner) and email == owner)


def send_otp_email(settings: Settings, email: str, code: str, *, magic_link: str = "") -> str:
    """Deliver a one-click magic link and 6-digit fallback code via Resend, SMTP STARTTLS, or local_dev."""
    ttl_min = max(1, settings.email_otp_ttl_sec // 60)
    subject = "Sign in to RollMetrics" if magic_link else f"Your RollMetrics sign-in code: {code}"
    if magic_link:
        body = (
            "Click the link below to sign in to RollMetrics:\n\n"
            f"{magic_link}\n\n"
            f"Or enter this 6-digit code in the app: {code}\n\n"
            f"This sign-in link and code expire in {ttl_min} minutes."
        )
        html_body = (
            "<div style='font-family:system-ui,-apple-system,sans-serif;background:#0b0e13;"
            "color:#f8fafc;padding:28px;border-radius:12px;max-width:480px'>"
            "<div style='font-size:18px;font-weight:700;margin-bottom:12px'>RollMetrics</div>"
            "<p style='color:#cbd5e1;font-size:14px;line-height:1.5'>Click below to sign in to your RollMetrics account:</p>"
            f"<p style='margin:20px 0'><a href='{magic_link}' "
            "style='display:inline-block;background:#10b981;color:#0b0e13;font-weight:700;"
            "text-decoration:none;padding:12px 22px;border-radius:8px'>Sign in to RollMetrics</a></p>"
            f"<p style='color:#94a3b8;font-size:13px'>Or enter this 6-digit code: "
            f"<strong style='color:#f8fafc;letter-spacing:2px'>{code}</strong></p>"
            f"<p style='color:#64748b;font-size:12px'>Expires in {ttl_min} minutes.</p></div>"
        )
    else:
        body = f"Your RollMetrics sign-in code is {code}.\n\nThis code expires in {ttl_min} minutes."
        html_body = ""

    resend_key = settings.resend_api_key.strip()
    if resend_key:
        payload_json: dict[str, Any] = {
            "from": settings.auth_email_from,
            "to": [email],
            "subject": subject,
            "text": body,
        }
        if html_body:
            payload_json["html"] = html_body
        try:
            resp = httpx.post(
                "https://api.resend.com/emails",
                headers={"Authorization": f"Bearer {resend_key}"},
                json=payload_json,
                timeout=15.0,
            )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to send sign-in email via Resend.",
            ) from exc
        if resp.status_code not in (200, 201, 202):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to send sign-in email via Resend.",
            )
        return "resend"

    smtp_host = settings.smtp_host.strip()
    if smtp_host:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = settings.auth_email_from
        msg["To"] = email
        msg.set_content(body)
        if html_body:
            msg.add_alternative(html_body, subtype="html")
        try:
            with smtplib.SMTP(smtp_host, settings.smtp_port, timeout=15) as server:
                server.starttls()
                if settings.smtp_user.strip():
                    server.login(settings.smtp_user.strip(), settings.smtp_password)
                server.send_message(msg)
        except (OSError, smtplib.SMTPException) as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to send sign-in email via SMTP.",
            ) from exc
        return "smtp"

    if settings.environment in ("local", "test"):
        return "local_dev"

    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Email delivery is not configured on this server.",
    )


def sign_resend_inbound_token(secret: str) -> str:
    """Generates a deterministic HMAC-SHA256 capability token for the Resend inbound webhook URL."""
    clean = (secret or "").strip()
    if not clean:
        raise ValueError("session_secret is required to sign Resend inbound webhook URLs")
    return hmac.new(clean.encode("utf-8"), b"resend-inbound:v1", hashlib.sha256).hexdigest()


def verify_resend_inbound_signature(sig: str | None, secret: str | None) -> bool:
    """Verifies a Resend inbound webhook URL capability token in constant time."""
    clean_sig = (sig or "").strip().lower()
    clean_secret = (secret or "").strip()
    if len(clean_sig) != 64 or not clean_secret:
        return False
    return hmac.compare_digest(clean_sig, sign_resend_inbound_token(clean_secret))


def verify_svix_webhook_signature(
    raw_body: bytes,
    *,
    svix_id: str,
    svix_timestamp: str,
    svix_signature: str,
    webhook_secret: str,
) -> bool:
    """Verifies Resend/Svix webhook HMAC-SHA256 signature headers in constant time."""
    clean_secret = (webhook_secret or "").strip()
    if not clean_secret or not svix_id.strip() or not svix_timestamp.strip() or not svix_signature.strip():
        return False
    b64_key = clean_secret.removeprefix("whsec_")
    try:
        key_bytes = base64.b64decode(b64_key, validate=True)
    except ValueError:
        return False
    signed_content = f"{svix_id.strip()}.{svix_timestamp.strip()}.".encode() + raw_body
    expected_b64 = base64.b64encode(hmac.new(key_bytes, signed_content, hashlib.sha256).digest()).decode(
        "ascii"
    )
    for part in svix_signature.strip().split():
        if "," not in part:
            continue
        version, sig_b64 = part.split(",", 1)
        if version == "v1" and hmac.compare_digest(sig_b64, expected_b64):
            return True
    return False


def forward_resend_inbound_email(settings: Settings, payload: dict[str, Any]) -> dict[str, Any]:
    """Fetches a Resend inbound email body (when readable) and forwards it to the owner inbox."""
    if str(payload.get("type") or "").strip() != "email.received":
        return {"ok": True, "action": "ignored_event"}

    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    email_id = str(data.get("email_id") or "").strip()
    sender = str(data.get("from") or "").strip()
    raw_to = data.get("to")
    to_list = (
        [str(x).strip() for x in raw_to]
        if isinstance(raw_to, list)
        else ([str(raw_to).strip()] if raw_to else [])
    )
    subject = str(data.get("subject") or "").strip()

    recipient = settings.owner_email.strip()
    resend_key = settings.resend_api_key.strip()
    if not recipient or not resend_key:
        return {"ok": True, "action": "unconfigured"}

    sender_low = sender.lower()
    if "noreply@rollmetrics.ca" in sender_low or "[rollmetrics inbox]" in subject.lower():
        return {"ok": True, "action": "ignored_loop"}

    text_body = ""
    html_body = ""
    body_fetched = False
    if email_id:
        with contextlib.suppress(httpx.HTTPError, ValueError):
            get_resp = httpx.get(
                f"https://api.resend.com/emails/receiving/{email_id}",
                headers={"Authorization": f"Bearer {resend_key}"},
                timeout=15.0,
            )
            if get_resp.status_code == 200:
                full = get_resp.json()
                if isinstance(full, dict):
                    text_body = str(full.get("text") or "").strip()
                    html_body = str(full.get("html") or "").strip()
                    body_fetched = True

    to_str = ", ".join(to_list) or "rollmetrics.ca"
    header_lines = [
        f"Original From: {sender or 'unknown'}",
        f"Original To: {to_str}",
        f"Subject: {subject or '(no subject)'}",
    ]
    if email_id:
        header_lines.append(f"Resend Email ID: {email_id}")
    if not body_fetched:
        header_lines.append(
            "(Full body unavailable via API; view in Resend -> Emails -> Receiving or enable Receiving read permission on API key.)"
        )
    forwarded_text = "\n".join(header_lines) + "\n\n" + (text_body or "(no plain-text body)")

    fwd_payload: dict[str, Any] = {
        "from": settings.auth_email_from,
        "to": [recipient],
        "subject": f"[RollMetrics Inbox] {subject or '(no subject)'}",
        "text": forwarded_text,
    }
    if sender:
        fwd_payload["reply_to"] = sender
    if html_body:
        import html as html_mod

        meta_html = "<br/>".join(html_mod.escape(line) for line in header_lines)
        fwd_payload["html"] = (
            f"<div style='font-family:sans-serif;font-size:12px;color:#475569;"
            f"border-bottom:1px solid #e2e8f0;padding-bottom:10px;margin-bottom:14px;'>"
            f"{meta_html}</div>{html_body}"
        )

    try:
        send_resp = httpx.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {resend_key}"},
            json=fwd_payload,
            timeout=15.0,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to forward inbound email via Resend.",
        ) from exc
    if send_resp.status_code not in (200, 201, 202):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to forward inbound email via Resend.",
        )
    return {"ok": True, "action": "forwarded", "email_id": email_id, "body_fetched": body_fetched}


def create_email_otp_challenge(settings: Settings, email: str) -> dict[str, Any]:
    """Create and send a passwordless email magic link + 6-digit OTP challenge."""
    clean_email = (email or "").strip().lower()
    if not _EMAIL_RE.match(clean_email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Enter a valid email address.",
        )
    if not _is_email_authorized(clean_email, settings):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Account '{clean_email}' is outside the authorized RollMetrics allowlist.",
        )

    from urllib.parse import quote

    from rollmetrics.storage import RuntimeStateStore

    code = f"{secrets.randbelow(1_000_000):06d}"
    magic_token = secrets.token_urlsafe(32)
    salt = secrets.token_hex(16)
    ttl_sec = max(60, int(settings.email_otp_ttl_sec))
    expires_at = int(time.time()) + ttl_sec
    key = _email_state_key(clean_email)
    RuntimeStateStore(settings).put_record(
        "auth_challenges",
        key,
        {
            "email": clean_email,
            "salt": salt,
            "code_hash": _hash_otp_code(code, salt),
            "magic_hash": _hash_otp_code(magic_token, salt),
            "expires_at": expires_at,
            "attempts": 0,
        },
    )
    base_url = (settings.public_url or "https://rollmetrics.ca").strip().rstrip("/")
    magic_link = f"{base_url}/api/auth/email/magic?email={quote(clean_email, safe='')}&token={quote(magic_token, safe='')}"
    delivery = send_otp_email(settings, clean_email, code, magic_link=magic_link)
    response: dict[str, Any] = {
        "email": clean_email,
        "delivery": delivery,
        "expires_in_sec": ttl_sec,
    }
    if delivery == "local_dev":
        response["dev_code"] = code
        response["dev_magic_token"] = magic_token
    return response


def verify_email_magic_token(settings: Settings, email: str, token: str) -> dict[str, Any]:
    """Verify a one-click email magic link token, upsert user profile, and mint a session token."""
    clean_email = (email or "").strip().lower()
    clean_token = (token or "").strip()
    if not _EMAIL_RE.match(clean_email) or not clean_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Valid email and magic link token are required.",
        )

    from rollmetrics.storage import RuntimeStateStore

    store = RuntimeStateStore(settings)
    key = _email_state_key(clean_email)
    record = store.get_record("auth_challenges", key)
    if not record or int(record.get("expires_at") or 0) <= int(time.time()):
        store.delete_record("auth_challenges", key)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Magic link expired. Request a new sign-in email.",
        )

    expected_hash = str(record.get("magic_hash") or "")
    candidate_hash = _hash_otp_code(clean_token, str(record.get("salt") or ""))
    if not expected_hash or not hmac.compare_digest(expected_hash, candidate_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid magic link.",
        )

    store.delete_record("auth_challenges", key)
    if not _is_email_authorized(clean_email, settings):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Account '{clean_email}' is outside the authorized RollMetrics allowlist.",
        )

    display_name = clean_email.split("@")[0].replace(".", " ").replace("_", " ").title()
    user = upsert_user_profile(
        settings,
        {
            "email": clean_email,
            "name": display_name,
            "picture": "",
            "auth_mode": "email_magic",
        },
    )
    session_token = create_session_token(
        email=clean_email,
        name=str(user.get("name") or display_name),
        settings=settings,
        picture=str(user.get("picture") or ""),
        auth_method="email_magic",
    )
    return {"token": session_token, "user": user}


def verify_email_otp_challenge(settings: Settings, email: str, code: str) -> dict[str, Any]:
    """Verify a 6-digit email OTP code, upsert the user profile, and mint a session token."""
    clean_email = (email or "").strip().lower()
    clean_code = (code or "").strip()
    if not _EMAIL_RE.match(clean_email) or not clean_code:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Valid email and 6-digit code are required.",
        )

    from rollmetrics.storage import RuntimeStateStore

    store = RuntimeStateStore(settings)
    key = _email_state_key(clean_email)
    record = store.get_record("auth_challenges", key)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="No active sign-in code found. Request a new code.",
        )

    if int(record.get("expires_at") or 0) <= int(time.time()):
        store.delete_record("auth_challenges", key)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign-in code expired. Request a new code.",
        )

    attempts = int(record.get("attempts") or 0)
    if attempts >= _MAX_OTP_ATTEMPTS:
        store.delete_record("auth_challenges", key)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed attempts. Request a new sign-in code.",
        )

    expected_hash = str(record.get("code_hash") or "")
    candidate_hash = _hash_otp_code(clean_code, str(record.get("salt") or ""))
    if not hmac.compare_digest(expected_hash, candidate_hash):
        next_attempts = attempts + 1
        record["attempts"] = next_attempts
        if next_attempts >= _MAX_OTP_ATTEMPTS:
            store.delete_record("auth_challenges", key)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many failed attempts. Request a new sign-in code.",
            )
        store.put_record("auth_challenges", key, record)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid sign-in code.",
        )

    store.delete_record("auth_challenges", key)
    if not _is_email_authorized(clean_email, settings):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Account '{clean_email}' is outside the authorized RollMetrics allowlist.",
        )

    display_name = clean_email.split("@")[0].replace(".", " ").replace("_", " ").title()
    user = upsert_user_profile(
        settings,
        {
            "email": clean_email,
            "name": display_name,
            "picture": "",
            "auth_mode": "email_otp",
        },
    )
    token = create_session_token(
        email=clean_email,
        name=str(user.get("name") or display_name),
        settings=settings,
        picture=str(user.get("picture") or ""),
        auth_method="email_otp",
    )
    return {"user": user, "token": token}


def verify_google_token_and_allowlist(token: str, settings: Settings) -> dict[str, Any]:
    """Verify a Google OAuth2 ID token and enforce the RollMetrics email allowlist."""
    audience = settings.google_client_id.strip() or None
    try:
        claims = google_id_token.verify_oauth2_token(
            token,
            google_requests.Request(),
            audience=audience,
        )
    except (ValueError, GoogleAuthError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired Google ID token: {exc}",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if not isinstance(claims, dict):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed token claims.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if claims.get("email_verified") is False:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google account email is unverified.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    email = str(claims.get("email") or "").strip().lower()
    if not email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google ID token does not contain an email claim.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    allowlist = settings.parsed_allowlist()
    if not settings.allow_open_signup and email not in allowlist:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Account '{email}' is outside the authorized RollMetrics allowlist.",
        )

    return {
        "email": email,
        "name": str(claims.get("name") or email.split("@")[0]),
        "picture": str(claims.get("picture") or ""),
        "auth_mode": "google_id_token",
    }


def load_user_profiles(settings: Settings) -> dict[str, dict[str, Any]]:
    """Load persisted multi-user profiles from users.json hydrated with RuntimeStateStore."""
    profiles: dict[str, dict[str, Any]] = {}
    path = settings.runtime_dir / "users.json"
    if path.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                profiles = {str(k).lower(): v for k, v in raw.items() if isinstance(v, dict)}

    from rollmetrics.storage import RuntimeStateStore

    with contextlib.suppress(OSError, ValueError):
        for record in RuntimeStateStore(settings).list_records("users", hydrate_cloud=not path.is_file()):
            rec_email = str(record.get("email") or "").strip().lower()
            if rec_email and rec_email not in profiles:
                profiles[rec_email] = dict(record)
    return profiles


DEMO_USER_TOKEN = "demo-rollmetrics"
DEMO_USER_EMAIL = "demo@rollmetrics.ca"
DEMO_USER_NAME = "Demo Athlete"


def build_demo_user() -> dict[str, Any]:
    """Return the sandboxed non-admin demo user."""
    return {
        "email": DEMO_USER_EMAIL,
        "name": DEMO_USER_NAME,
        "picture": "",
        "auth_mode": "demo_session",
        "role": "demo",
        "teams": [],
        "academy_id": "ibjjf-adult-gi",
        "academy_name": "IBJJF Gi Curriculum",
        "is_admin": False,
    }


def is_admin_user(user: dict[str, Any], settings: Settings) -> bool:
    """Return True when the authenticated user is on the admin allowlist or local dev bypass."""
    if user.get("auth_mode") == "demo_session" or user.get("role") == "demo":
        return False
    if (
        settings.environment in ("local", "test")
        and settings.allow_local_dev_bypass
        and user.get("auth_mode") == "local_bypass"
    ):
        return True
    email = str(user.get("email") or "").strip().lower()
    return bool(email) and email in settings.parsed_allowlist()


def upsert_user_profile(
    settings: Settings,
    user: dict[str, Any],
    *,
    fast_read: bool = False,
) -> dict[str, Any]:
    """Persist or update a signed-in user profile in users.json and RuntimeStateStore."""
    email = str(user.get("email") or "").strip().lower()
    if not email:
        return user
    from rollmetrics.knowledge.academies import (
        DEFAULT_PUBLIC_ACADEMY_ID,
        can_access_academy,
        default_academy_for_email,
        get_academy,
    )
    from rollmetrics.storage import RuntimeStateStore

    default_acad_id, default_acad_name = default_academy_for_email(email, settings=settings)
    now_str = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    resolved_acad_id = default_acad_id
    resolved_acad_name = default_acad_name
    is_admin_flag = is_admin_user({**user, "email": email}, settings)
    role = (
        "demo"
        if user.get("auth_mode") == "demo_session" or email == DEMO_USER_EMAIL
        else ("admin" if is_admin_flag else "member")
    )
    default_teams: list[str] = []
    resolved_teams: list[str] = list(default_teams)
    profiles: dict[str, dict[str, Any]] = {}
    with contextlib.suppress(OSError):
        store = RuntimeStateStore(settings)
        user_key = _email_state_key(email)
        out_path = settings.runtime_dir / "users.json"
        has_local_profile = False
        if fast_read:
            if out_path.is_file():
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    raw_u = json.loads(out_path.read_text(encoding="utf-8"))
                    if isinstance(raw_u, dict):
                        profiles = {str(k).lower(): v for k, v in raw_u.items() if isinstance(v, dict)}
            has_local_profile = email in profiles
            existing = profiles.get(email) or store.get_record("users", user_key) or {}
        else:
            profiles = load_user_profiles(settings)
            existing = profiles.get(email, {})
        if role == "member" and (user.get("role") == "coach" or existing.get("role") == "coach"):
            role = "coach"
        resolved_acad_id = str(
            user.get("academy_id") or existing.get("academy_id") or default_acad_id
        ).strip()
        if not can_access_academy(email, resolved_acad_id, settings):
            resolved_acad_id = DEFAULT_PUBLIC_ACADEMY_ID
        acad_record = get_academy(settings, resolved_acad_id)
        raw_acad_name = str(
            user.get("academy_name")
            or existing.get("academy_name")
            or acad_record.get("academy_name")
            or default_acad_name
        ).strip()
        if resolved_acad_id != "cta" and raw_acad_name == "Private Academy Curriculum":
            raw_acad_name = str(acad_record.get("academy_name") or default_acad_name).strip()
        resolved_acad_name = raw_acad_name
        raw_teams = user.get("teams") if isinstance(user.get("teams"), list) else existing.get("teams")
        if isinstance(raw_teams, list) and raw_teams:
            resolved_teams = [str(t).strip() for t in raw_teams if str(t).strip()]
        profile_record = {
            "email": email,
            "name": str(user.get("name") or existing.get("name") or email.split("@")[0]),
            "picture": str(user.get("picture") or existing.get("picture") or ""),
            "belt": str(user.get("belt") or existing.get("belt") or "white"),
            "academy": str(
                user.get("academy")
                or existing.get("academy")
                or (default_teams[0] if default_teams else "")
            ),
            "coach": str(user.get("coach") or existing.get("coach") or ""),
            "role": role,
            "teams": resolved_teams,
            "academy_id": resolved_acad_id,
            "academy_name": resolved_acad_name,
            "created_at": str(existing.get("created_at") or now_str),
            "last_seen": now_str,
        }
        prev_last_seen = str(existing.get("last_seen") or "")
        profiles[email] = profile_record
        if not (fast_read and has_local_profile and prev_last_seen[:15] == now_str[:15]):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(profiles, indent=2), encoding="utf-8")
        if not fast_read or not existing:
            store.put_record("users", user_key, profile_record)
    return {
        **user,
        "name": str(profiles.get(email, {}).get("name") or user.get("name") or email.split("@")[0]),
        "picture": str(profiles.get(email, {}).get("picture") or user.get("picture") or ""),
        "belt": str(profiles.get(email, {}).get("belt") or user.get("belt") or "white"),
        "academy": str(profiles.get(email, {}).get("academy") or user.get("academy") or ""),
        "coach": str(profiles.get(email, {}).get("coach") or user.get("coach") or ""),
        "role": role,
        "teams": resolved_teams,
        "academy_id": resolved_acad_id,
        "academy_name": resolved_acad_name,
        "is_admin": is_admin_flag,
    }


def update_user_profile(
    settings: Settings,
    email: str,
    *,
    name: str | None = None,
    picture: str | None = None,
    belt: str | None = None,
    academy: str | None = None,
    coach: str | None = None,
    academy_id: str | None = None,
    academy_name: str | None = None,
) -> dict[str, Any]:
    """Update an athlete's editable profile fields in users.json and RuntimeStateStore."""
    clean_email = (email or "").strip().lower()
    profiles = load_user_profiles(settings)
    existing = profiles.get(clean_email, {"email": clean_email, "name": clean_email.split("@")[0]})
    now_str = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    updated = {
        **existing,
        "email": clean_email,
        "name": (
            name.strip()
            if isinstance(name, str) and name.strip()
            else str(existing.get("name") or clean_email.split("@")[0])
        ),
        "picture": (picture.strip() if isinstance(picture, str) else str(existing.get("picture") or "")),
        "belt": (
            belt.strip().lower()
            if isinstance(belt, str) and belt.strip()
            else str(existing.get("belt") or "white")
        ),
        "academy": (academy.strip() if isinstance(academy, str) else str(existing.get("academy") or "")),
        "coach": (coach.strip() if isinstance(coach, str) else str(existing.get("coach") or "")),
        "academy_id": (
            academy_id.strip()
            if isinstance(academy_id, str) and academy_id.strip()
            else str(existing.get("academy_id") or "osjj-roadmap")
        ),
        "academy_name": (
            academy_name.strip()
            if isinstance(academy_name, str) and academy_name.strip()
            else str(existing.get("academy_name") or "Open Source Curriculum")
        ),
        "created_at": str(existing.get("created_at") or now_str),
        "last_seen": now_str,
    }
    profiles[clean_email] = updated
    out_path = settings.runtime_dir / "users.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(profiles, indent=2), encoding="utf-8")
    from rollmetrics.storage import RuntimeStateStore

    RuntimeStateStore(settings).put_record("users", _email_state_key(clean_email), updated)
    return updated


def update_user_academy(
    settings: Settings,
    email: str,
    academy_id: str,
    academy_name: str,
) -> dict[str, Any]:
    """Update a user's active academy_id and academy_name in users.json and RuntimeStateStore."""
    clean_email = (email or "").strip().lower()
    profiles = load_user_profiles(settings)
    existing = profiles.get(clean_email, {"email": clean_email, "name": clean_email.split("@")[0]})
    now_str = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    updated = {
        **existing,
        "email": clean_email,
        "academy_id": academy_id,
        "academy_name": academy_name,
        "created_at": str(existing.get("created_at") or now_str),
        "last_seen": now_str,
    }
    profiles[clean_email] = updated
    out_path = settings.runtime_dir / "users.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(profiles, indent=2), encoding="utf-8")
    from rollmetrics.storage import RuntimeStateStore

    RuntimeStateStore(settings).put_record("users", _email_state_key(clean_email), updated)
    return updated


def get_user_watched_videos(settings: Settings, email: str) -> list[dict[str, Any]]:
    """Return a user's watched study video history (most recently watched first)."""
    clean_email = (email or "").strip().lower()
    if not clean_email:
        return []
    profiles = load_user_profiles(settings)
    existing = profiles.get(clean_email)
    if not isinstance(existing, dict):
        return []
    raw = existing.get("watched_videos")
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, dict) and str(item.get("url") or "").strip()]


def record_user_watched_video(
    settings: Settings,
    email: str,
    url: str,
    title: str = "",
) -> list[dict[str, Any]]:
    """Record a watched study video for a user in users.json and RuntimeStateStore."""
    clean_email = (email or "").strip().lower()
    clean_url = (url or "").strip()
    if not clean_email or not clean_url:
        return []
    profiles = load_user_profiles(settings)
    existing = profiles.get(clean_email, {"email": clean_email, "name": clean_email.split("@")[0]})
    now_str = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    now_epoch = int(time.time())
    prev_list = existing.get("watched_videos")
    history: list[dict[str, Any]] = [
        dict(item) for item in (prev_list if isinstance(prev_list, list) else []) if isinstance(item, dict)
    ]
    prev_entry = next((item for item in history if str(item.get("url") or "").strip() == clean_url), None)
    remaining = [item for item in history if str(item.get("url") or "").strip() != clean_url]
    new_entry = {
        "url": clean_url,
        "title": (title or (str(prev_entry.get("title") or "") if prev_entry else "")).strip(),
        "watched_at": now_str,
        "watched_ts": now_epoch,
        "watch_count": int((prev_entry or {}).get("watch_count") or 0) + 1,
    }
    updated_history = [new_entry, *remaining][:200]
    updated = {
        **existing,
        "email": clean_email,
        "watched_videos": updated_history,
        "created_at": str(existing.get("created_at") or now_str),
        "last_seen": now_str,
    }
    profiles[clean_email] = updated
    out_path = settings.runtime_dir / "users.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(profiles, indent=2), encoding="utf-8")
    from rollmetrics.storage import RuntimeStateStore

    RuntimeStateStore(settings).put_record("users", _email_state_key(clean_email), updated)
    return updated_history


def authenticate_token_or_bypass(
    token: str,
    settings: Settings,
) -> dict[str, Any]:
    """Authenticate an incoming token or permit local bypass strictly in local/test modes."""
    if token == DEMO_USER_TOKEN:
        return upsert_user_profile(settings, build_demo_user(), fast_read=True)
    if token.startswith(f"{_SESSION_PREFIX}."):
        claims = verify_session_token(token, settings)
        if not _is_email_authorized(claims["email"], settings):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Account '{claims['email']}' is outside the authorized RollMetrics allowlist.",
            )
        return upsert_user_profile(settings, claims, fast_read=True)
    if token:
        return upsert_user_profile(
            settings,
            verify_google_token_and_allowlist(token, settings),
            fast_read=True,
        )

    if settings.environment in ("local", "test") and settings.allow_local_dev_bypass:
        owner_email = settings.owner_email.strip().lower()
        allowlist = sorted(settings.parsed_allowlist())
        resolved_email = owner_email or (allowlist[0] if allowlist else "coach@example.com")
        display_name = resolved_email.split("@")[0].replace(".", " ").replace("_", " ").title()
        return upsert_user_profile(
            settings,
            {
                "email": resolved_email,
                "name": display_name,
                "picture": "",
                "auth_mode": "local_bypass",
            },
            fast_read=True,
        )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required: provide a valid sign-in token or session cookie.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_app_settings(request: Request) -> Settings:
    """Resolve Settings bound to FastAPI app.state or load defaults."""
    bound = getattr(request.app.state, "settings", None)
    if isinstance(bound, Settings):
        return bound
    return get_settings()


async def require_user(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> dict[str, Any]:
    """FastAPI dependency protecting /api/* routes via Bearer header, ?token=, or HttpOnly cookie."""
    token = extract_bearer_token(request) or extract_session_cookie(request)
    if settings.environment == "cloud" or (
        token and token != DEMO_USER_TOKEN and not token.startswith(f"{_SESSION_PREFIX}.")
    ):
        return await asyncio.to_thread(authenticate_token_or_bypass, token, settings)
    return authenticate_token_or_bypass(token, settings)


async def authenticate_websocket(websocket: WebSocket, settings: Settings) -> dict[str, Any]:
    """Authenticate /ws/live via ?token=, Authorization Bearer header, or HttpOnly session cookie."""
    token = (
        _extract_bearer_token(
            websocket.headers.get("authorization"),
            websocket.query_params.get("token"),
        )
        or (websocket.cookies.get(SESSION_COOKIE_NAME) or "").strip()
    )
    if token and token != DEMO_USER_TOKEN and not token.startswith(f"{_SESSION_PREFIX}."):
        return await asyncio.to_thread(authenticate_token_or_bypass, token, settings)
    return authenticate_token_or_bypass(token, settings)


def has_unlimited_quota(user: dict[str, Any], settings: Settings) -> bool:
    """Return True for admins, coaches, team members, or local dev bypass sessions (never demo)."""
    role = str(user.get("role") or "").strip().lower()
    if role == "demo" or user.get("auth_mode") == "demo_session":
        return False
    if is_admin_user(user, settings):
        return True
    if role == "coach":
        return True
    teams = user.get("teams")
    return isinstance(teams, list) and len(teams) > 0


def get_daily_cloud_budget_status(settings: Settings) -> dict[str, float]:
    """Return today's tracked cloud spend and configured ROLLMETRICS_MAX_DAILY_CLOUD_USD cap."""
    from rollmetrics.storage import RuntimeStateStore

    day_key = time.strftime("%Y-%m-%d", time.gmtime())
    try:
        max_usd = max(0.0, float(os.getenv("ROLLMETRICS_MAX_DAILY_CLOUD_USD", "10.0")))
    except ValueError:
        max_usd = 10.0
    store = RuntimeStateStore(settings)
    record = store.get_record("quotas", day_key) or {}
    spend_usd = float(record.get("cloud_spend_usd") or 0.0)
    return {"daily_cloud_spend_usd": round(spend_usd, 4), "max_daily_cloud_usd": round(max_usd, 4)}


DEFAULT_UPLOAD_ESTIMATED_COST_USD = 0.25


def check_and_record_daily_quota(
    settings: Settings,
    user: dict[str, Any],
    *,
    estimated_cost_usd: float | None = None,
    max_daily_uploads: int = 5,
) -> dict[str, Any]:
    """Enforce per-user open-signup daily quota (5/day) and global daily cloud spend cap."""
    from rollmetrics.storage import RuntimeStateStore

    effective_cost = (
        float(settings.default_upload_estimated_cost_usd)
        if estimated_cost_usd is None
        else float(estimated_cost_usd)
    )
    reserved_usd = round(max(0.0, effective_cost), 4)

    day_key = time.strftime("%Y-%m-%d", time.gmtime())
    email = str(user.get("email") or "anonymous").strip().lower()
    unlimited = has_unlimited_quota(user, settings)
    budget = get_daily_cloud_budget_status(settings)
    max_usd = budget["max_daily_cloud_usd"]

    store = RuntimeStateStore(settings)
    record = store.get_record("quotas", day_key) or {
        "date": day_key,
        "cloud_spend_usd": 0.0,
        "user_counts": {},
    }
    user_counts = dict(record.get("user_counts") or {})
    current_count = int(user_counts.get(email, 0))
    current_spend = float(record.get("cloud_spend_usd") or 0.0)

    if not unlimited and current_count >= max_daily_uploads:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Daily open-signup upload quota reached ({max_daily_uploads}/day). Join a team or self-host for unlimited analyses.",
        )

    if max_usd > 0 and (current_spend + reserved_usd) > max_usd:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Daily cloud analysis budget cap (${max_usd:.2f}/day) reached. Switch to Local Ollama or try again tomorrow.",
        )

    user_counts[email] = current_count + 1
    next_spend = round(current_spend + reserved_usd, 4)
    record["user_counts"] = user_counts
    record["cloud_spend_usd"] = next_spend
    store.put_record("quotas", day_key, record)
    return {
        "date": day_key,
        "user_count": user_counts[email],
        "user_limit": None if unlimited else max_daily_uploads,
        "reserved_cost_usd": reserved_usd,
        "daily_cloud_spend_usd": next_spend,
        "max_daily_cloud_usd": max_usd,
    }


def reconcile_daily_cloud_spend(
    settings: Settings,
    *,
    reserved_cost_usd: float,
    actual_cost_usd: float,
) -> dict[str, float]:
    """Reconcile reserved upload spend against measured token telemetry cost."""
    from rollmetrics.storage import RuntimeStateStore

    day_key = time.strftime("%Y-%m-%d", time.gmtime())
    budget = get_daily_cloud_budget_status(settings)
    store = RuntimeStateStore(settings)
    record = store.get_record("quotas", day_key) or {
        "date": day_key,
        "cloud_spend_usd": 0.0,
        "user_counts": {},
    }
    current_spend = float(record.get("cloud_spend_usd") or 0.0)
    adjusted_spend = round(
        max(0.0, current_spend - max(0.0, float(reserved_cost_usd)) + max(0.0, float(actual_cost_usd))),
        4,
    )
    record["cloud_spend_usd"] = adjusted_spend
    store.put_record("quotas", day_key, record)
    return {
        "daily_cloud_spend_usd": adjusted_spend,
        "max_daily_cloud_usd": budget["max_daily_cloud_usd"],
    }
