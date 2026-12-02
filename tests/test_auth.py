"""Session tokens, Google token checks, admin rule and the access commands: no app, no network."""

import pytest
from fastapi import HTTPException

from conftest import GOOGLE_CLIENT_ID  # tests/ is on the import path (pytest adds it; no package)
from yatra.api.auth import TOKEN_TTL_S, make_token, read_token, require_admin, verify_google_token
from yatra.api.users import ACCESS_USAGE, MemoryUsers, User, access_command

SECRET = "test-secret"
NOW = 1_800_000_000.0


def test_token_round_trip():
    assert read_token(make_token("42", SECRET, NOW), SECRET, NOW) == "42"


def test_token_expires_after_7_days():
    token = make_token("42", SECRET, NOW)
    assert read_token(token, SECRET, NOW + TOKEN_TTL_S - 1) == "42"
    assert read_token(token, SECRET, NOW + TOKEN_TTL_S + 1) is None


def test_tampered_tokens_are_rejected():
    payload, signature = make_token("42", SECRET, NOW).split(".")
    other_payload = make_token("7", SECRET, NOW).split(".")[0]
    assert read_token(f"{other_payload}.{signature}", SECRET, NOW) is None  # user id swapped, old signature
    assert read_token(f"{payload}.{signature[:-2]}AA", SECRET, NOW) is None  # signature changed
    assert read_token(f"{payload}.{signature}", "other-secret", NOW) is None  # signed with another secret


@pytest.mark.parametrize("token", ["", ".", "garbage", "a.b.c", "!!!.???"])
def test_garbage_tokens_are_rejected(token):
    assert read_token(token, SECRET, NOW) is None


# ---- Google ID token checks (google-auth is faked: no network) ----

def test_a_valid_google_token_gives_its_claims(fake_google):
    claims = verify_google_token("ravi@example.com", GOOGLE_CLIENT_ID)
    assert (claims["sub"], claims["email"]) == ("sub-ravi@example.com", "ravi@example.com")


@pytest.mark.parametrize("credential, client_id, status", [
    ("ravi@example.com", "another-apps-client-id", 401),  # a token issued for a different app (aud)
    ("bad", GOOGLE_CLIENT_ID, 401),  # signature or expiry: ValueError
    ("wrong-issuer", GOOGLE_CLIENT_ID, 401),  # GoogleAuthError, which Google's own sample doesn't catch
    ("unverified:ravi@example.com", GOOGLE_CLIENT_ID, 401),  # email_verified false
    ("offline", GOOGLE_CLIENT_ID, 503),  # can't fetch Google's keys: try again later, not "invalid"
])
def test_bad_google_tokens_are_refused(fake_google, credential, client_id, status):
    with pytest.raises(HTTPException) as caught:
        verify_google_token(credential, client_id)
    assert caught.value.status_code == status


# ---- admin rule ----

class FakeRequest:  # just enough of a FastAPI Request for require_admin: request.app.state.admin_emails
    def __init__(self, admins: set[str]) -> None:
        self.app = type("App", (), {"state": type("State", (), {"admin_emails": admins})})


def user(role: str, email: str = "boss@example.com") -> User:
    return User(id=1, email=email, display_name="Boss", role=role, invited=True)


def test_require_admin():
    assert require_admin(FakeRequest({"boss@example.com"}), user("admin")).id == 1
    for request, who in [(FakeRequest({"boss@example.com"}), user("user")),  # not an admin
                         (FakeRequest(set()), user("admin"))]:  # removed from ADMIN_EMAILS since signing in
        with pytest.raises(HTTPException) as caught:
            require_admin(request, who)
        assert caught.value.status_code == 403


# ---- scripts/access.py commands, on the memory store ----

def test_access_commands():
    users, admins = MemoryUsers(), {"boss@example.com"}
    assert access_command(["list"], users, set()) == "Nobody is invited yet."
    assert access_command(["allow", " Ravi@Example.com "], users, admins) == "Allowed ravi@example.com."
    assert access_command(["list"], users, admins) == "ravi@example.com\nboss@example.com (admin, from ADMIN_EMAILS)"
    users.request_access("ravi@example.com", "Ravi")  # already invited: not pending
    users.request_access("priya@example.com", "Priya")
    assert access_command(["requests"], users, admins).endswith("priya@example.com  Priya")
    assert access_command(["revoke", "ravi@example.com"], users, admins) == "Revoked ravi@example.com."
    assert access_command(["revoke", "ravi@example.com"], users, admins) == "ravi@example.com was not on the list."
    assert "still allowed" in access_command(["revoke", "boss@example.com"], users, admins)
    assert access_command(["bogus"], users, admins) == ACCESS_USAGE


def test_memory_users_sign_in_keeps_one_row_per_google_account():
    users = MemoryUsers()
    first = users.sign_in("sub-1", "a@example.com", "A", "user")
    again = users.sign_in("sub-1", "new@example.com", "A2", "admin")  # email and name changed in Google
    assert first.id == again.id and users.get(first.id).email == "new@example.com"
    assert users.get(999) is None
