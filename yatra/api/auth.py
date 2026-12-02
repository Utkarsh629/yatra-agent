"""Sign-in with Google, then our own signed session token (stdlib HMAC, no JWT library).

1. The browser gets an ID token from Google (Google Identity Services) and posts it once.
2. verify_google_token() checks it with google-auth: Google's signature, aud = GOOGLE_CLIENT_ID,
   issuer, expiry; then email_verified.
3. We issue our token: base64url("user_id|expiry") + "." + base64url(HMAC-SHA256(SESSION_SECRET, that)).
   Only the server knows the secret, so a client can't change the user id or expiry.
4. Every authenticated request re-reads the user and the invite list, so revoking works at once,
   even though our token lives 7 days.
"""

import base64
import hashlib
import hmac
import time
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from google.auth import exceptions as google_errors
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token

from yatra.api.users import User

TOKEN_TTL_S = 7 * 24 * 3600  # 7 days; changing SESSION_SECRET logs everyone out


def verify_google_token(credential: str, client_id: str) -> dict:
    """The ID token's claims (sub, email, name...), or an HTTP error. The only network call in auth:
    google-auth fetches Google's public keys. Unit tests replace id_token.verify_oauth2_token.
    shortcut: the keys are fetched on every sign-in (no cache); fine at one sign-in per user per week,
    cache them (requests session + CacheControl) if sign-ins ever get frequent."""
    try:
        claims = id_token.verify_oauth2_token(credential, google_requests.Request(), client_id)
    except google_errors.TransportError as error:  # before GoogleAuthError: it is a subclass of it
        raise HTTPException(503, "Can't reach Google to check the sign-in. Please try again.") from error
    # ValueError: bad signature, wrong aud, expired. GoogleAuthError: wrong issuer (Google's own
    # sample catches only ValueError, which would let that one through as a 500).
    except (ValueError, google_errors.GoogleAuthError) as error:
        raise HTTPException(401, "Google sign-in could not be verified. Please try again.") from error
    if not claims.get("email_verified"):
        raise HTTPException(401, "Your Google account's email isn't verified.")
    return claims


def not_invited(requested: bool) -> HTTPException:
    """403 with a code the UI acts on: show "Yatra is invite-only" (or "request pending")."""
    return HTTPException(403, {"code": "not_invited", "message": "Yatra is invite-only.", "requested": requested})


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode()


def _sign(payload: str, secret: str) -> str:
    return _b64(hmac.new(secret.encode(), payload.encode(), hashlib.sha256).digest())


def make_token(subject: str, secret: str, now: float | None = None) -> str:
    """subject: the user id, as text."""
    expiry = int((time.time() if now is None else now) + TOKEN_TTL_S)
    payload = _b64(f"{subject}|{expiry}".encode())
    return f"{payload}.{_sign(payload, secret)}"


def read_token(token: str, secret: str, now: float | None = None) -> str | None:
    """The token's subject, or None if it is malformed, tampered with or expired."""
    payload, _, signature = token.partition(".")
    # compare_digest takes the same time whether the first or last character differs,
    # so an attacker can't guess the signature one character at a time by timing replies.
    if not hmac.compare_digest(signature.encode(), _sign(payload, secret).encode()):
        return None
    try:
        subject, expiry = base64.urlsafe_b64decode(payload).decode().rsplit("|", 1)
        expired = int(expiry) < (time.time() if now is None else now)
    except ValueError:  # bad base64 / UTF-8 / missing "|" / non-number; all are ValueError subclasses
        return None
    return None if expired else subject


bearer = HTTPBearer()  # reads "Authorization: Bearer <token>"; a missing header -> 401; shows a lock in /docs


def current_user(request: Request, credentials: Annotated[HTTPAuthorizationCredentials, Depends(bearer)]) -> User:
    """FastAPI dependency: the signed-in user. 401 = sign in again; 403 not_invited = access removed."""
    state = request.app.state
    subject = read_token(credentials.credentials, state.session_secret)
    user = state.users.get(int(subject)) if subject and subject.isdigit() else None
    if user is None:
        raise HTTPException(401, "Session expired or invalid; sign in again", headers={"WWW-Authenticate": "Bearer"})
    if not (user.invited or user.email in state.admin_emails):  # revoked since the token was issued
        raise HTTPException(403, {"code": "access_removed", "message": "Your access to Yatra has ended."})
    return user


def require_admin(request: Request, user: Annotated[User, Depends(current_user)]) -> User:
    """For future admin endpoints. Both the stored role and the current ADMIN_EMAILS must agree, so
    removing an email from ADMIN_EMAILS takes admin rights away at once (the role refreshes at sign-in)."""
    if user.role != "admin" or user.email not in request.app.state.admin_emails:
        raise HTTPException(403, "Admins only.")
    return user
