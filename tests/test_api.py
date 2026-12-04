"""The API with FAKE_GRAPH=true: real FastAPI, real SSE, real event mapping, real auth; no LLM, no database."""

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_google_genai.chat_models import GoogleAPIError
from psycopg import OperationalError
from psycopg_pool import PoolTimeout

from yatra.api import fake_graph
from yatra.api.app import add_cors, allowed_origins, app
from yatra.api.auth import make_token
from yatra.api.fake_graph import fake_route
from yatra.events import PROVIDERS_BUSY
from conftest import GOOGLE_CLIENT_ID  # tests/ is on the import path (pytest adds it; no package)

SECRET = "test-secret"
ADMIN = "admin@example.com"


@pytest.fixture(autouse=True)  # autouse: every test in this file gets these settings
def auth_settings(monkeypatch, fake_google):  # fake_google: Google sign-in without the network
    monkeypatch.setenv("SESSION_SECRET", SECRET)
    monkeypatch.setenv("GOOGLE_CLIENT_ID", GOOGLE_CLIENT_ID)
    monkeypatch.setenv("ADMIN_EMAILS", f" {ADMIN.upper()} , ")  # spaces, case and empty parts are tidied


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("FAKE_GRAPH", "true")
    monkeypatch.setattr(fake_graph, "PAUSE_S", 0)  # no pauses in tests
    with TestClient(app) as test_client:  # `with` runs the app's lifespan (startup, then shutdown)
        yield test_client


def sse_events(text: str) -> list[tuple[str, object]]:
    """Parse a text/event-stream body into (event, data) pairs. Blocks are separated by a blank
    line; FastAPI JSON-encodes every data value. Lines starting with ":" are keep-alive comments."""
    events = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if not line.startswith(":"))
        if fields:
            events.append((fields["event"], json.loads(fields["data"])))
    return events


def login(client: TestClient, name: str = "Ravi") -> dict[str, str]:
    """Invite <name>@example.com, sign in with (fake) Google, return the header later requests send."""
    email = f"{name.lower()}@example.com"
    client.app.state.users.allow(email)
    response = client.post("/api/session/google", json={"credential": email})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['token']}"}


def user_id(client: TestClient, name: str) -> int:
    return client.app.state.users.users[f"sub-{name.lower()}@example.com"]["id"]


def chat(client: TestClient, message: str, thread_id: str | None = None, name: str = "Ravi") -> list[tuple[str, object]]:
    response = client.post("/api/chat", json={"message": message, "thread_id": thread_id}, headers=login(client, name))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return sse_events(response.text)


def names(events: list[tuple[str, object]]) -> list[str]:
    return [name for name, _ in events]


@pytest.mark.parametrize("text, route", [
    ("ask me something", "clarify"), ("Plan it", "plan"), ("2", "plan"), ("hill station in December", "discover"),
    ("12 days", "discover"), ("Shimla on a tiny budget", "plan"),
])
def test_fake_route(text, route):
    assert fake_route(text) == route


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_discover_turn_streams_steps_then_reply_and_picks(client):
    events = chat(client, "hill station in December")
    assert names(events) == ["thread", "step", "route", "step", "step", "reply", "candidates"]
    assert events[0][1].startswith(f"{user_id(client, 'Ravi')}:")  # a new chat's id starts with its owner's user id
    picks = events[-1][1]["picks"]
    assert [c["name"] for c in picks] == ["Shimla", "Mussoorie", "Nainital"]
    assert all(c["transport_total_inr"] and c["cost_text"].startswith("about ₹") and c["reason"] for c in picks)
    first = picks[0]  # the total and its breakdown, as separate server-built texts
    assert first["cost_text"] == f"about {first['breakdown_text']} = {first['total_text']}"
    assert events[-1][1]["footnote"].startswith("* Estimates")


def test_plan_turn_sends_the_itinerary_after_the_reply(client):
    events = chat(client, "plan it")
    assert names(events)[-2:] == ["reply", "itinerary"]
    plan = events[-1][1]
    assert plan["itinerary"]["destination"] == "Shimla"
    assert plan["cost_text"].startswith("about ₹")
    assert isinstance(plan["problems"], list) and plan["unfixable"] is False


def test_clarify_turn_continues_the_same_thread(client):
    first = chat(client, "hill station")
    thread_id = first[0][1]
    events = chat(client, "ask me", thread_id)
    assert events[0] == ("thread", thread_id)
    assert names(events) == ["thread", "step", "route", "reply"]


def test_empty_message_is_rejected(client):
    assert client.post("/api/chat", json={"message": ""}, headers=login(client)).status_code == 422


# ---- sign-in with Google, invite-only ----

def google(client: TestClient, credential: str):
    return client.post("/api/session/google", json={"credential": credential})


def test_config_gives_the_client_id_and_the_dev_flag(client):
    assert client.get("/api/config").json() == {"google_client_id": GOOGLE_CLIENT_ID, "dev_login": True}


def test_invited_sign_in_creates_the_user_and_returns_a_token(client):
    client.app.state.users.allow("ravi@example.com")
    body = google(client, "Ravi@Example.com").json()  # Google may return mixed case; we store lowercase
    assert body["user"] == {"name": "Ravi", "email": "ravi@example.com", "role": "user"}
    again = google(client, "Ravi@Example.com").json()
    assert len(client.app.state.users.users) == 1  # the same Google account: the same user row
    assert client.get("/api/trips", headers={"Authorization": f"Bearer {again['token']}"}).status_code == 200


def test_admin_email_signs_in_without_an_invite(client):
    assert google(client, ADMIN).json()["user"]["role"] == "admin"


@pytest.mark.parametrize("credential, status", [("bad", 401), ("wrong-issuer", 401), ("unverified:ravi@example.com", 401),
                                                ("offline", 503)])
def test_unverifiable_google_tokens_are_rejected(client, credential, status):
    client.app.state.users.allow("ravi@example.com")
    assert google(client, credential).status_code == status


def test_not_invited_then_request_access_then_pending(client):
    first = google(client, "stranger@example.com")
    assert first.status_code == 403
    assert first.json()["detail"] == {"code": "not_invited", "message": "Yatra is invite-only.", "requested": False}
    assert client.app.state.users.users == {}  # no user row for someone not invited
    for _ in range(2):  # asking twice keeps one request
        assert client.post("/api/access-request", json={"credential": "stranger@example.com"}).json() == {"status": "requested"}
    assert [r["email"] for r in client.app.state.users.pending_requests()] == ["stranger@example.com"]
    assert google(client, "stranger@example.com").json()["detail"]["requested"] is True  # UI: "request pending"


def test_access_request_needs_a_real_google_token(client):
    assert client.post("/api/access-request", json={"credential": "bad"}).status_code == 401
    assert client.app.state.users.pending_requests() == []


def test_revoking_blocks_the_next_request_despite_a_valid_token(client):
    headers = login(client)
    assert client.get("/api/trips", headers=headers).status_code == 200
    client.app.state.users.revoke("ravi@example.com")
    response = client.get("/api/trips", headers=headers)
    assert response.status_code == 403 and response.json()["detail"]["code"] == "access_removed"
    assert client.post("/api/chat", json={"message": "hi"}, headers=headers).status_code == 403


def test_dev_sign_in_works_only_in_fake_mode(client, monkeypatch):
    client.app.state.users.allow("dev@example.com")
    assert client.post("/api/session/dev", json={"email": "dev@example.com"}).status_code == 200
    assert client.post("/api/session/dev", json={"email": "other@example.com"}).status_code == 403  # still invite-only
    client.app.state.fake_mode = False  # as in a real deployment (startup reads FAKE_GRAPH)
    assert client.post("/api/session/dev", json={"email": "dev@example.com"}).status_code == 404


@pytest.mark.parametrize("headers", [
    {},  # no token
    {"Authorization": "Bearer garbage"},
    {"Authorization": f"Bearer {make_token('1', 'another-secret')}"},  # tampered: not signed by this server
    {"Authorization": f"Bearer {make_token('1', SECRET, now=0)}"},  # expired in 1970
    {"Authorization": f"Bearer {make_token('999', SECRET)}"},  # a valid signature, but no such user
    {"Authorization": f"Bearer {make_token('ravi', SECRET)}"},  # an old name token: not a user id
])
def test_chat_without_a_valid_token_is_401(client, headers):
    response = client.post("/api/chat", json={"message": "hi"}, headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_someone_elses_thread_is_403(client):
    thread_id = chat(client, "hill station", name="Priya")[0][1]
    response = client.post("/api/chat", json={"message": "plan it", "thread_id": thread_id}, headers=login(client, "Ravi"))
    assert response.status_code == 403


def test_a_user_id_that_is_a_prefix_of_another_cannot_take_its_thread(client):
    """User 1 must not continue user 11's "11:..." thread: the check includes the ":"."""
    for n in range(1, 12):
        login(client, f"user{n}")
    thread_id = chat(client, "hill station", name="user11")[0][1]
    assert thread_id.startswith("11:")
    response = client.post("/api/chat", json={"message": "plan it", "thread_id": thread_id}, headers=login(client, "user1"))
    assert response.status_code == 403


@pytest.mark.integration
def test_real_app_starts_on_the_neon_pool(monkeypatch):
    """Startup opens the pool and runs setup(); reading a thread borrows a pooled connection. No LLM call."""
    monkeypatch.setenv("FAKE_GRAPH", "false")
    with TestClient(app) as real:
        assert real.get("/api/health").json() == {"status": "ok"}
        state = app.state.graph.get_state({"configurable": {"thread_id": "api-test-unused-thread"}})
        assert state.values == {}


def test_daily_limit_counts_agent_runs_only(client):
    client.app.state.daily_limit = 2  # set after startup; each test's client starts with fresh in-memory usage
    chat(client, "hill station")  # discover: 1
    chat(client, "ask me")  # clarify: not counted
    chat(client, "plan it")  # plan: 2
    response = client.post("/api/chat", json={"message": "ask me"}, headers=login(client))
    assert response.status_code == 429  # every turn refused at the limit, even a clarifying one
    assert response.json()["detail"] == "You've used all 2 plans for today. Come back after midnight (IST) for more."
    assert names(chat(client, "hill station", name="Priya"))[-1] == "candidates"  # other users unaffected


class NoResultGraph:
    """An agent route that ends with only a reply: "I don't have data on X" or "nothing fits"."""
    def stream(self, *args, **kwargs):
        yield "updates", {"router": {"route": "plan"}}
        yield "updates", {"unknown_destination": {"messages": [AIMessage("I don't have data on Atlantis yet.")]}}


def test_only_turns_with_picks_or_a_plan_count(client):
    chat(client, "ask me")  # a question
    client.app.state.graph = NoResultGraph()
    chat(client, "plan it")  # routed to an agent, but the user got no picks or plan
    assert client.app.state.usage.runs_today(user_id(client, "Ravi")) == 0


class FailingGraph:
    """Routes to plan, then the Planner fails with this error."""
    def __init__(self, error: Exception):
        self.error = error

    def stream(self, *args, **kwargs):
        yield "updates", {"router": {"route": "plan"}}
        raise self.error


@pytest.mark.parametrize("error, shown", [
    # Every provider down: the last one's error is a fallback error (here Gemini's real 503 class).
    (GoogleAPIError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}}), PROVIDERS_BUSY),
    (RuntimeError("bug at 10.0.0.5"), "Something went wrong on our side. Please try again."),  # no details shown
])
def test_a_failed_turn_is_not_counted(client, error, shown):
    client.app.state.graph = FailingGraph(error)
    events = chat(client, "plan it")
    assert events[-2:] == [("route", "plan"), ("error", shown)]
    assert client.app.state.usage.runs_today(user_id(client, "Ravi")) == 0


def test_a_plan_is_saved_and_a_replan_replaces_it(client):
    headers = login(client)
    plan_events = chat(client, "plan it")
    thread_id, streamed = plan_events[0][1], plan_events[-1][1]
    chat(client, "plan it", thread_id)  # re-plan in the same chat
    chat(client, "ask me")  # a new chat with no plan saves nothing
    [trip] = client.get("/api/trips", headers=headers).json()
    assert trip["destination"] == "Shimla"
    saved = client.get(f"/api/trips/{trip['id']}", headers=headers).json()
    assert saved["thread_id"] == thread_id
    assert saved["plan"] == streamed  # same shape as the live itinerary event


def test_trips_are_private(client):
    chat(client, "plan it", name="Priya")
    trip_id = client.get("/api/trips", headers=login(client, "Priya")).json()[0]["id"]
    assert client.get("/api/trips", headers=login(client, "Ravi")).json() == []
    assert client.get(f"/api/trips/{trip_id}", headers=login(client, "Ravi")).status_code == 404
    assert client.get(f"/api/trips/{trip_id}").status_code == 401
    assert client.get("/api/trips/not-a-uuid", headers=login(client)).status_code == 422


def test_plan_event_carries_display_text_from_python(client):
    plan = chat(client, "plan it")[-1][1]
    assert plan["per_person_text"].startswith("about ₹") and plan["per_person_text"].endswith("per person")
    going, back = plan["legs"]
    assert going["title"].startswith("Getting there by") and back["title"].startswith("Coming back by")
    assert going["check_url"].startswith("https://") and going["source_text"]
    assert plan["unfixable"] is False and plan["unfixable_text"] is None


def test_tiny_budget_gives_an_unfixable_plan(client):
    """Fake mode's demo of the over-budget banner: the real Critic check on a ₹5,000 budget."""
    events = chat(client, "Shimla on a tiny budget")
    reply, plan = events[-2][1], events[-1][1]
    assert plan["unfixable"] is True
    assert plan["unfixable_text"]["headline"] == "This trip can't fit your budget."
    assert "raise the budget" in plan["unfixable_text"]["suggestion"]
    over = [p for p in plan["problems"] if p["severity"] == "fail" and not p["fixable"]]
    assert over and over[0]["check"] == "budget"
    assert reply.startswith(plan["unfixable_text"]["headline"])  # the chat reply says the same


VERCEL = "https://yatra.vercel.app"


def cors_client() -> TestClient:
    """A tiny app with our CORS setup; the real app reads ALLOWED_ORIGINS once, at import."""
    small = FastAPI()
    small.post("/api/chat")(lambda: {"ok": True})
    add_cors(small, [VERCEL])
    return TestClient(small)


def preflight(client: TestClient, origin: str):
    """What the browser sends before a cross-origin POST with an Authorization header."""
    return client.options("/api/chat", headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                                "Access-Control-Request-Headers": "authorization, content-type"})


def test_cors_allows_the_frontend_origin():
    response = preflight(cors_client(), VERCEL)
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == VERCEL
    assert "access-control-allow-credentials" not in response.headers  # token header, no cookies


def test_cors_exposes_retry_after_to_the_frontend():
    """The web app waits Retry-After seconds before retrying a 503; cross-origin, it can only read listed headers."""
    response = cors_client().post("/api/chat", headers={"Origin": VERCEL})
    assert response.headers["access-control-expose-headers"] == "Retry-After"


def test_cors_refuses_other_origins():
    response = preflight(cors_client(), "https://evil.example")
    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_allowed_origins_parsing(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", f" {VERCEL} , ,http://localhost:5173")
    assert allowed_origins() == [VERCEL, "http://localhost:5173"]
    monkeypatch.setenv("ALLOWED_ORIGINS", "")
    assert allowed_origins() == []


# ---- the database asleep (live: the first POST /api/chat after an idle spell was a raw 500 with PoolTimeout) ----

class DeadPool:
    """Stands in for the psycopg pool: connection() raises what the real one did (PoolTimeout), or lends a
    connection whose server is gone (Neon suspended), which fails on its first query."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    def connection(self):
        import contextlib

        error = self.error

        class Dead:
            def execute(self, *args, **kwargs):
                raise error

        if isinstance(error, PoolTimeout):
            raise error
        return contextlib.nullcontext(Dead())


@pytest.mark.parametrize("error", [
    PoolTimeout("couldn't get a connection after 30.00 sec"),
    OperationalError("consuming input failed: server closed the connection unexpectedly"),
], ids=["pool-timeout", "dead-connection"])
def test_database_asleep_before_the_stream_is_a_clean_503(client, error):
    from yatra.api.app import DB_WAKING
    from yatra.api.users import PostgresUsers

    headers = login(client)  # signed in while the database was up
    client.app.state.users = PostgresUsers(DeadPool(error))  # the sign-in check reads users on every request
    response = client.post("/api/chat", json={"message": "plan it"}, headers=headers)
    assert response.status_code == 503  # not a raw 500
    assert response.json() == {"detail": DB_WAKING}  # the UI shows detail as the message (web/src/api.js)
    assert response.headers["retry-after"] == "5"
    assert client.get("/api/trips", headers=headers).status_code == 503  # every route, not just chat


@pytest.mark.integration
def test_api_pool_replaces_a_connection_neon_dropped():
    """The root fix, on the real pool and Neon: a pooled connection whose socket the server side dropped (as when
    Neon suspends) fails the checkout check and is replaced, so the request still gets a working connection."""
    import os
    import socket
    import time

    from yatra.config import require
    from yatra.graph.build import api_pool

    with api_pool(require("DATABASE_URL")) as pool:
        with pool.connection() as conn:
            conn.execute("SELECT 1")
            dropped = conn
        # Shut the socket under the connection: it still looks open to psycopg, like a connection Neon closed.
        socket.socket(fileno=os.dup(dropped.pgconn.socket)).shutdown(socket.SHUT_RDWR)
        start = time.monotonic()
        with pool.connection() as conn:
            assert conn is not dropped
            assert conn.execute("SELECT 1 AS ok").fetchone() == {"ok": 1}
        assert time.monotonic() - start < 15  # well inside the pool's 30 s timeout
        assert pool.get_stats().get("connections_lost") == 1  # the checkout check caught it, not luck
