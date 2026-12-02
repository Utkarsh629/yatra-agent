"""The API with FAKE_GRAPH=true: real FastAPI, real SSE, real event mapping, real auth; no LLM, no database."""

import json

import pytest
from fastapi.testclient import TestClient

from yatra.api import fake_graph
from yatra.api.app import app
from yatra.api.auth import make_token
from yatra.api.fake_graph import fake_route

CODE, SECRET = "test-code", "test-secret"


@pytest.fixture(autouse=True)  # autouse: every test in this file gets these settings
def auth_settings(monkeypatch):
    monkeypatch.setenv("ACCESS_CODE", CODE)
    monkeypatch.setenv("SESSION_SECRET", SECRET)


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
    """Log in and return the header that later requests send."""
    response = client.post("/api/session", json={"code": CODE, "name": name})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['token']}"}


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
    assert events[0][1].startswith("ravi:")  # a new chat gets an id that names its owner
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


def test_session_normalizes_the_name(client):
    response = client.post("/api/session", json={"code": CODE, "name": "  Ravi  Kumar "})
    assert response.json()["name"] == "ravi kumar"


@pytest.mark.parametrize("body, status", [
    ({"code": "wrong", "name": "ravi"}, 401), ({"code": CODE, "name": "ravi:x"}, 422), ({"code": CODE, "name": ""}, 422),
])
def test_bad_logins_are_rejected(client, body, status):
    assert client.post("/api/session", json=body).status_code == status


@pytest.mark.parametrize("headers", [
    {},  # no token
    {"Authorization": "Bearer garbage"},
    {"Authorization": f"Bearer {make_token('ravi', 'another-secret')}"},  # tampered: not signed by this server
    {"Authorization": f"Bearer {make_token('ravi', SECRET, now=0)}"},  # expired in 1970
])
def test_chat_without_a_valid_token_is_401(client, headers):
    response = client.post("/api/chat", json={"message": "hi"}, headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_someone_elses_thread_is_403(client):
    thread_id = chat(client, "hill station", name="Priya")[0][1]
    response = client.post("/api/chat", json={"message": "plan it", "thread_id": thread_id}, headers=login(client, "Ravi"))
    assert response.status_code == 403


def test_a_name_that_is_a_prefix_of_another_cannot_take_its_thread(client):
    thread_id = chat(client, "hill station", name="ravi kumar")[0][1]  # "ravi kumar:..."
    response = client.post("/api/chat", json={"message": "plan it", "thread_id": thread_id}, headers=login(client, "ravi"))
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
    assert names(chat(client, "hill station", name="Priya"))[-1] == "candidates"  # other names unaffected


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
