"""The daily limit's pieces. The API-level 429 tests are in test_api.py."""

from datetime import date

import pytest

from yatra.api import usage
from yatra.api.usage import MemoryUsage, PostgresUsage, counts_toward_limit


@pytest.mark.parametrize("event, counts", [
    ("candidates", True), ("itinerary", True),  # picks or a plan reached the user
    ("route", False), ("step", False), ("reply", False), ("error", False),  # questions, "no data", failures
])
def test_counts_toward_limit(event, counts):
    assert counts_toward_limit(event) is counts


def test_memory_usage_counts_per_name_and_day(monkeypatch):
    store = MemoryUsage()
    monkeypatch.setattr(usage, "ist_today", lambda: date(2026, 12, 2))
    store.add_run(1)  # user ids
    store.add_run(1)
    store.add_run(2)
    assert (store.runs_today(1), store.runs_today(2), store.runs_today(3)) == (2, 1, 0)
    monkeypatch.setattr(usage, "ist_today", lambda: date(2026, 12, 3))  # midnight IST passed
    assert store.runs_today(1) == 0


@pytest.mark.integration
def test_postgres_usage_counts_on_neon(neon_user):
    """Real `usage` table, no LLM. A fresh test user; the fixture deletes its rows afterwards."""
    store, make_user = neon_user
    user, counter = make_user(), PostgresUsage(store.pool)
    assert counter.runs_today(user.id) == 0
    counter.add_run(user.id)  # INSERT
    counter.add_run(user.id)  # ON CONFLICT ... + 1
    assert counter.runs_today(user.id) == 2
