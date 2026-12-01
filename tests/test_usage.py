"""The daily limit's pieces. The API-level 429 tests are in test_api.py."""

import uuid
from datetime import date

import pytest

from yatra.api import usage
from yatra.api.usage import MemoryUsage, PostgresUsage, counts_toward_limit


@pytest.mark.parametrize("route, counts", [("discover", True), ("plan", True), ("clarify", False), ("unchanged", False)])
def test_counts_toward_limit(route, counts):
    assert counts_toward_limit(route) is counts


def test_memory_usage_counts_per_name_and_day(monkeypatch):
    store = MemoryUsage()
    monkeypatch.setattr(usage, "ist_today", lambda: date(2026, 12, 2))
    store.add_run("ravi")
    store.add_run("ravi")
    store.add_run("priya")
    assert (store.runs_today("ravi"), store.runs_today("priya"), store.runs_today("anu")) == (2, 1, 0)
    monkeypatch.setattr(usage, "ist_today", lambda: date(2026, 12, 3))  # midnight IST passed
    assert store.runs_today("ravi") == 0


@pytest.mark.integration
def test_postgres_usage_counts_on_neon():
    """Real `usage` table, no LLM. A unique name keeps runs independent; the row is deleted after."""
    from psycopg_pool import ConnectionPool

    from yatra.config import require
    from yatra.graph.build import CONNECTION_KWARGS

    name = f"test-{uuid.uuid4().hex[:8]}"
    with ConnectionPool(require("DATABASE_URL"), kwargs=CONNECTION_KWARGS, min_size=1, max_size=1) as pool:
        store = PostgresUsage(pool)
        try:
            assert store.runs_today(name) == 0
            store.add_run(name)  # INSERT
            store.add_run(name)  # ON CONFLICT ... + 1
            assert store.runs_today(name) == 2
        finally:
            with pool.connection() as conn:
                conn.execute("DELETE FROM usage WHERE user_name = %s", (name,))
