"""Shared test helpers. pytest loads conftest.py automatically; fixtures here need no import."""

import groq
import httpx
import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import RunnableLambda
from langsmith import utils as langsmith_utils
from pydantic import ValidationError

from yatra.models import TripRequest


class FakeLLM:
    """Stands in for ChatGoogleGenerativeAI.
    structured(prompt): what with_structured_output(...).invoke returns (Intake).
    reply(prompt): what .invoke returns (Clarify, and the tool-calling agent after bind_tools)."""

    def __init__(self, structured=None, reply=None):
        self.structured = structured
        self.reply = reply

    def with_structured_output(self, schema, **options):  # options: e.g. Groq's method/strict, ignored
        return RunnableLambda(self.structured)  # a Runnable, so .with_retry() works like the real one

    def bind_tools(self, tools):
        return self  # the fake's replies already decide which tools get called

    def model_copy(self, update=None):
        return self  # Groq's structured() sets an output limit and reasoning effort on a copy; the fake has neither

    def invoke(self, prompt):
        return self.reply(prompt)


@pytest.fixture(autouse=True)  # autouse: applies to every test without being named
def no_real_llm_in_unit_tests(request, monkeypatch):
    """Unit tests run without API keys, so a test that reaches a real model by mistake fails at once
    ("Missing setting ...") instead of silently spending Gemini/Groq quota. They also never send
    LangSmith traces. Integration tests keep their keys and the tracing setting from .env."""
    if request.node.get_closest_marker("integration") is None:
        for key in ("GOOGLE_API_KEY", "GROQ_API_KEY"):
            monkeypatch.setenv(key, "")  # require() treats empty as missing
        monkeypatch.setenv("LANGSMITH_TRACING", "false")
        # LangSmith checks the older *_TRACING_V2 names first; remove them so they can't override.
        for key in ("LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
            monkeypatch.delenv(key, raising=False)
    # LangSmith caches env reads (lru_cache), so clear it before and after: each test sees its own settings.
    langsmith_utils.get_env_var.cache_clear()
    yield  # the test runs here; monkeypatch restores the environment afterwards
    langsmith_utils.get_env_var.cache_clear()


@pytest.fixture
def fake_llm(monkeypatch):
    """Usage: fake_llm(module, structured=..., reply=...) replaces get_llm, get_structured and
    get_models inside that module. raising=False: a module imports only the ones it uses."""
    def install(module, **behaviour):
        fake = FakeLLM(**behaviour)
        monkeypatch.setattr(module, "get_llm", lambda kind: fake, raising=False)
        monkeypatch.setattr(module, "get_structured", lambda kind, schema: fake.with_structured_output(schema), raising=False)
        monkeypatch.setattr(module, "get_models", lambda kind: {"fake": fake}, raising=False)
    return install


def groq_bad_request(code: str) -> groq.BadRequestError:
    """A real Groq 400 error, shaped like the one the API sends (the code sits inside the message)."""
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))
    message = f"Error code: 400 - {{'error': {{'message': 'failed', 'type': 'invalid_request_error', 'code': '{code}'}}}}"
    return groq.BadRequestError(message, response=response, body={"error": {"code": code}})


_GROQ_REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def _groq_status(cls, code: int):
    return cls(f"Error code: {code}", response=httpx.Response(code, request=_GROQ_REQUEST), body=None)


# What ChatGroq really raises when Groq is unavailable: langchain-groq 1.2.1 passes the groq SDK's errors
# through unmapped (only context overflow is wrapped), so these are not LangChain's Model*Error types.
GROQ_DOWN_ERRORS = [
    _groq_status(groq.RateLimitError, 429), _groq_status(groq.InternalServerError, 500),
    _groq_status(groq.InternalServerError, 503),
    groq.APIConnectionError(request=_GROQ_REQUEST), groq.APITimeoutError(request=_GROQ_REQUEST),
]


def _validation_error() -> ValidationError:
    try:
        TripRequest(days="many")
    except ValidationError as error:
        return error
    raise AssertionError("expected a ValidationError")


# A bad model reply: the model's own result, retried with feedback, never a reason to switch provider.
BAD_REPLY_ERRORS = [OutputParserException("not JSON"), groq_bad_request("tool_use_failed"), _validation_error()]


GOOGLE_CLIENT_ID = "test-client-id"


@pytest.fixture
def fake_google(monkeypatch):
    """Replaces google-auth's id_token.verify_oauth2_token (the one network call in auth) with a fake
    that reads the "credential" as an instruction:
      "<email>" -> valid claims; "unverified:<email>" -> email_verified false;
      "bad" -> ValueError (bad signature/expired); "wrong-issuer" -> GoogleAuthError; "offline" -> TransportError.
    Like the real one, it rejects a token for another app (audience != GOOGLE_CLIENT_ID)."""
    from google.auth import exceptions as google_errors

    from yatra.api import auth

    def verify(credential, request, audience):
        if audience != GOOGLE_CLIENT_ID:
            raise ValueError("Token has wrong audience")
        if credential == "bad":
            raise ValueError("Could not verify token signature.")
        if credential == "wrong-issuer":
            raise google_errors.GoogleAuthError("Wrong issuer.")
        if credential == "offline":
            raise google_errors.TransportError("Could not fetch certificates.")
        verified = not credential.startswith("unverified:")
        email = credential.removeprefix("unverified:")
        return {"iss": "accounts.google.com", "aud": audience, "sub": f"sub-{email}", "email": email,
                "email_verified": verified, "name": email.split("@")[0].title()}

    monkeypatch.setattr(auth.id_token, "verify_oauth2_token", verify)


@pytest.fixture
def neon_user():
    """Integration tests only: make_user() creates a test user on Neon and returns (store, user).
    Afterwards every row the test users own is deleted (trips and usage first: they reference users), matched by
    id or email: a test may sign in again with another Google sub, which makes a second user with the same email.
    Emails end in @yatra-test.invalid (.invalid is a reserved TLD), so they can't be anyone's.
    A killed run (SIGTERM/SIGKILL) never reaches `finally`, so the start also sweeps test users older than an
    hour: an earlier run's leftovers, never a run going on right now."""
    import uuid

    from psycopg_pool import ConnectionPool

    from yatra.api.users import PostgresUsers
    from yatra.config import require
    from yatra.graph.build import CONNECTION_KWARGS

    def delete_users(conn, where: str, args: tuple) -> None:
        ids = [row["id"] for row in conn.execute(f"SELECT id FROM users WHERE {where}", args)]  # the pool uses dict rows
        conn.execute("DELETE FROM trips WHERE user_id = ANY(%s)", (ids,))  # "= ANY(%s)": a Python list as a SQL array
        conn.execute("DELETE FROM usage WHERE user_id = ANY(%s)", (ids,))
        conn.execute("DELETE FROM users WHERE id = ANY(%s)", (ids,))

    test_email = "%@yatra-test.invalid"
    with ConnectionPool(require("DATABASE_URL"), kwargs=CONNECTION_KWARGS, min_size=1, max_size=1) as pool:
        store, made = PostgresUsers(pool), []
        with pool.connection() as conn:
            delete_users(conn, "email LIKE %s AND created_at < now() - interval '1 hour'", (test_email,))

        def make_user(name: str = "tester"):
            tag = uuid.uuid4().hex[:8]
            user = store.sign_in(f"test-sub-{tag}", f"{name}-{tag}@yatra-test.invalid", name, "user")
            made.append(user)
            return user

        try:
            yield store, make_user
        finally:
            with pool.connection() as conn:
                delete_users(conn, "id = ANY(%s) OR email = ANY(%s)", ([u.id for u in made], [u.email for u in made]))
                conn.execute("DELETE FROM allowed_emails WHERE email LIKE %s", (test_email,))
                conn.execute("DELETE FROM access_requests WHERE email LIKE %s", (test_email,))
