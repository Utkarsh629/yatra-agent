"""Saved-trip stores. The API-level tests (save on a plan turn, 404 for others) are in test_api.py."""

import uuid

import pytest

from yatra.api import fake_graph
from yatra.api.fake_graph import build_fake_graph
from yatra.api.trips import MemoryTrips, PostgresTrips
from yatra.events import turn_events


# Function scope on purpose: a module-scoped fixture is set up before conftest's autouse guard,
# so it would run the graph with tracing still on. PAUSE_S = 0 keeps it fast.
@pytest.fixture
def plan(monkeypatch) -> dict:
    """A fake plan: real dataset rows, real cost code."""
    monkeypatch.setattr(fake_graph, "PAUSE_S", 0)
    events = turn_events(build_fake_graph(), {"configurable": {"thread_id": "t"}}, "plan it")
    return next(e["data"] for e in events if e["event"] == "itinerary")


REQUEST = fake_graph.TRIP.model_dump(mode="json")  # the request the fake plan was made from


def check_store(store, plan: dict, ravi: int = 1, priya: int = 2, thread: str = "1:a") -> None:
    """The same behaviour from both stores. ravi and priya are user ids; Neon passes real test users."""
    store.save(ravi, thread, plan, None)  # a row without a request (rows saved before it was stored)
    [first] = store.list(ravi)
    # Rebuilt from the stored itinerary: leg times and the last-day text are there; the budget fields can't be.
    assert store.get(ravi, first["id"])["plan"] == {**plan, "budget_total_inr": None, "budget_text": None}
    store.save(ravi, thread, plan, REQUEST)  # re-plan in the same chat
    [again] = store.list(ravi)
    assert again["id"] == first["id"] and again["created_at"] == first["created_at"]  # replaced, not added
    assert (again["destination"], again["days"], again["people"]) == (
        plan["itinerary"]["destination"], len(plan["itinerary"]["days"]), plan["itinerary"]["cost"]["people"])

    store.save(priya, thread, {**plan, "problems": []}, None)  # another user can't overwrite it
    assert store.get(ravi, first["id"])["plan"] == plan  # with its request: exactly the live event
    assert store.get(ravi, first["id"])["thread_id"] == thread
    assert store.list(priya) == []
    assert store.get(priya, first["id"]) is None  # someone else's trip
    assert store.get(ravi, uuid.uuid4()) is None  # no such trip


def test_memory_trips(plan):
    check_store(MemoryTrips(), plan)


@pytest.mark.integration
def test_postgres_trips_on_neon(plan, neon_user):
    """Real `trips` table, no LLM. Two fresh test users; the fixture deletes their rows afterwards."""
    store, make_user = neon_user
    ravi, priya = make_user("ravi"), make_user("priya")
    check_store(PostgresTrips(store.pool), plan, ravi.id, priya.id, f"{ravi.id}:{uuid.uuid4().hex}")
