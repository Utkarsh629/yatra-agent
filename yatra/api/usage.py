"""The daily limit: turns that gave the user picks or a plan, per user per IST day.

Two stores with the same two methods: Postgres (the `usage` table) for the real app, and an in-memory
dict for FAKE_GRAPH mode, so the 429 path runs in unit tests and the UI can be built against it.
"""

from collections import Counter
from datetime import date, datetime
from zoneinfo import ZoneInfo

from psycopg_pool import ConnectionPool

IST = ZoneInfo("Asia/Kolkata")


def counts_toward_limit(event: str) -> bool:
    """Only a turn that delivers picks or a plan counts. Questions, "I don't have data on X", "nothing fits"
    and failed turns are free: the user got nothing to use, whatever the turn cost us."""
    return event in ("candidates", "itinerary")


def ist_today() -> date:
    """Computed in Python and passed to SQL, so both stores use the same day boundary (midnight IST)."""
    return datetime.now(IST).date()


class PostgresUsage:
    def __init__(self, pool: ConnectionPool) -> None:
        self.pool = pool

    def runs_today(self, user_id: int) -> int:
        with self.pool.connection() as conn:  # borrows a connection; returns it to the pool on exit
            row = conn.execute("SELECT plans FROM usage WHERE user_id = %s AND day = %s",
                               (user_id, ist_today())).fetchone()
        return row["plans"] if row else 0  # the pool's connections return dict rows

    def add_run(self, user_id: int) -> None:
        # One statement: the database does the +1, so two turns finishing together can't lose a count.
        with self.pool.connection() as conn:
            conn.execute("""INSERT INTO usage (user_id, day, plans) VALUES (%s, %s, 1)
                            ON CONFLICT (user_id, day) DO UPDATE SET plans = usage.plans + 1""",
                         (user_id, ist_today()))


class MemoryUsage:
    """FAKE_GRAPH mode only: forgotten when the server restarts."""

    def __init__(self) -> None:
        self.counts: Counter[tuple[int, date]] = Counter()  # a dict whose missing keys read as 0

    def runs_today(self, user_id: int) -> int:
        return self.counts[(user_id, ist_today())]

    def add_run(self, user_id: int) -> None:
        self.counts[(user_id, ist_today())] += 1
