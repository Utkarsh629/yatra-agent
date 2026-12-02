"""Access code + name -> a signed session token (stdlib HMAC, no JWT library); chats belong to names.

Token: base64url("name|expiry") + "." + base64url(HMAC-SHA256(SESSION_SECRET, that payload)).
Only the server knows the secret, so a client can't change the name or expiry without breaking the signature.
"""

import base64
import hashlib
import hmac
import re
import time
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

TOKEN_TTL_S = 7 * 24 * 3600  # 7 days; changing SESSION_SECRET logs everyone out (v1's only revocation)
# No ":" allowed: thread ids are "name:uuid", so a name with ":" could match another name's prefix.
NAME_PATTERN = re.compile(r"[a-z0-9 ._-]{1,30}")  # checked after lowercasing


def normalize_name(raw: str) -> str:
    """Trim, lowercase, squeeze inner spaces; "  Ravi  Kumar " -> "ravi kumar". Raises ValueError if invalid."""
    name = " ".join(raw.split()).lower()  # split() with no argument splits on any run of whitespace
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError("Name must be 1-30 characters: a–z, digits, spaces, '.', '_' or '-'")
    return name


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode()


def _sign(payload: str, secret: str) -> str:
    return _b64(hmac.new(secret.encode(), payload.encode(), hashlib.sha256).digest())


def make_token(name: str, secret: str, now: float | None = None) -> str:
    expiry = int((time.time() if now is None else now) + TOKEN_TTL_S)
    payload = _b64(f"{name}|{expiry}".encode())
    return f"{payload}.{_sign(payload, secret)}"


def read_token(token: str, secret: str, now: float | None = None) -> str | None:
    """The token's name, or None if it is malformed, tampered with or expired."""
    payload, _, signature = token.partition(".")
    # compare_digest takes the same time whether the first or last character differs,
    # so an attacker can't guess the signature one character at a time by timing replies.
    if not hmac.compare_digest(signature.encode(), _sign(payload, secret).encode()):
        return None
    try:
        name, expiry = base64.urlsafe_b64decode(payload).decode().rsplit("|", 1)
        expired = int(expiry) < (time.time() if now is None else now)
    except ValueError:  # bad base64 / UTF-8 / missing "|" / non-number; all are ValueError subclasses
        return None
    return None if expired else name


bearer = HTTPBearer()  # reads "Authorization: Bearer <token>"; a missing header -> 401; shows a lock in /docs


def current_user(request: Request, credentials: Annotated[HTTPAuthorizationCredentials, Depends(bearer)]) -> str:
    """FastAPI dependency: the logged-in name, or 401 so the UI asks for the code again."""
    name = read_token(credentials.credentials, request.app.state.session_secret)
    if name is None:
        raise HTTPException(401, "Session expired or invalid; log in again", headers={"WWW-Authenticate": "Bearer"})
    return name
