"""The API with FAKE_GRAPH=true: real FastAPI, real SSE, real event mapping; no LLM, no database."""

import json

import pytest
from fastapi.testclient import TestClient

from yatra.api import fake_graph
from yatra.api.app import app
from yatra.api.fake_graph import fake_route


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


def chat(client: TestClient, message: str, thread_id: str | None = None) -> list[tuple[str, object]]:
    response = client.post("/api/chat", json={"message": message, "thread_id": thread_id})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return sse_events(response.text)


def names(events: list[tuple[str, object]]) -> list[str]:
    return [name for name, _ in events]


@pytest.mark.parametrize("text, route", [
    ("ask me something", "clarify"), ("Plan it", "plan"), ("2", "plan"), ("hill station in December", "discover"),
    ("12 days", "discover"),
])
def test_fake_route(text, route):
    assert fake_route(text) == route


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_discover_turn_streams_steps_then_reply_and_picks(client):
    events = chat(client, "hill station in December")
    assert names(events) == ["thread", "step", "route", "step", "step", "reply", "candidates"]
    assert events[0][1].startswith("web-")  # a new chat gets an id
    assert [c["name"] for c in events[-1][1]] == ["Shimla", "Mussoorie", "Nainital"]
    assert all(c["transport_total_inr"] for c in events[-1][1])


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
    assert client.post("/api/chat", json={"message": ""}).status_code == 422


@pytest.mark.integration
def test_real_app_starts_on_the_neon_pool(monkeypatch):
    """Startup opens the pool and runs setup(); reading a thread borrows a pooled connection. No LLM call."""
    monkeypatch.setenv("FAKE_GRAPH", "false")
    with TestClient(app) as real:
        assert real.get("/api/health").json() == {"status": "ok"}
        state = app.state.graph.get_state({"configurable": {"thread_id": "api-test-unused-thread"}})
        assert state.values == {}
