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


def check_store(store, plan: dict, ravi: str = "ravi", priya: str = "priya", thread: str = "ravi:1") -> None:
    """The same behaviour from both stores. Neon passes unique names so it never touches real rows."""
    store.save(ravi, thread, plan, {"origin": "Delhi"})
    [first] = store.list(ravi)
    store.save(ravi, thread, plan, None)  # re-plan in the same chat
    [again] = store.list(ravi)
    assert again["id"] == first["id"] and again["created_at"] == first["created_at"]  # replaced, not added
    assert (again["destination"], again["days"]) == (plan["itinerary"]["destination"], len(plan["itinerary"]["days"]))

    store.save(priya, thread, {**plan, "problems": []}, None)  # another name can't overwrite it
    assert store.get(ravi, first["id"])["plan"] == plan
    assert store.get(ravi, first["id"])["thread_id"] == thread
    assert store.list(priya) == []
    assert store.get(priya, first["id"]) is None  # someone else's trip
    assert store.get(ravi, uuid.uuid4()) is None  # no such trip


def test_memory_trips(plan):
    check_store(MemoryTrips(), plan)


@pytest.mark.integration
def test_postgres_trips_on_neon(plan):
    """Real `trips` table (needs sql/schema.sql re-run for the unique index), no LLM. Rows deleted after."""
    from psycopg_pool import ConnectionPool

    from yatra.config import require
    from yatra.graph.build import CONNECTION_KWARGS

    tag = uuid.uuid4().hex[:8]
    with ConnectionPool(require("DATABASE_URL"), kwargs=CONNECTION_KWARGS, min_size=1, max_size=1) as pool:
        try:
            check_store(PostgresTrips(pool), plan, f"test-ravi-{tag}", f"test-priya-{tag}", f"test-ravi-{tag}:1")
        finally:
            with pool.connection() as conn:
                conn.execute("DELETE FROM trips WHERE thread_id = %s", (f"test-ravi-{tag}:1",))
