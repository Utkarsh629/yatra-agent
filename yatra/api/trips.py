"""Saved trips (F10): one per chat, upserted each time a plan is finalized, so a re-plan replaces it.

Stores the streamed itinerary event's own JSON (itinerary + problems) and the trip request. Reading rebuilds the
event with itinerary_event(), so a saved trip has the same shape as a live one and cost text still comes from Python;
a trip saved before a field existed gets it too (a row without a request has no budget fields).
Two stores with the same methods, like usage.py: Postgres for the real app, a dict for FAKE_GRAPH mode.
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from yatra.critic import Problem
from yatra.events import itinerary_event
from yatra.itinerary import Itinerary
from yatra.models import TripRequest

logger = logging.getLogger(__name__)

LIST_LIMIT = 50


def to_plan(itinerary: dict, problems: list[dict], request: dict | None = None) -> dict[str, Any]:
    """Stored JSON -> the itinerary event's data (itinerary, problems, unfixable, cost_text, budget fields).
    shortcut: an old row that no longer fits the Itinerary model raises (a 500); add a migration or
    skip such rows if the model changes after people have saved trips."""
    return itinerary_event(Itinerary.model_validate(itinerary), [Problem.model_validate(p) for p in problems],
                           TripRequest.model_validate(request) if request else None)["data"]


class PostgresTrips:
    def __init__(self, pool: ConnectionPool) -> None:
        self.pool = pool

    def save(self, user_id: int, thread_id: str, plan: dict, request: dict | None) -> None:
        # ON CONFLICT: a re-plan in the same chat replaces the trip, keeping its id and created_at.
        # The WHERE is a database-level ownership guard: never overwrite another user's row.
        with self.pool.connection() as conn:
            written = conn.execute(
                """INSERT INTO trips (id, user_id, thread_id, request, itinerary, problems)
                   VALUES (%s, %s, %s, %s, %s, %s)
                   ON CONFLICT (thread_id) DO UPDATE
                   SET request = EXCLUDED.request, itinerary = EXCLUDED.itinerary, problems = EXCLUDED.problems
                   WHERE trips.user_id = EXCLUDED.user_id""",
                (uuid.uuid4(), user_id, thread_id, Jsonb(request), Jsonb(plan["itinerary"]), Jsonb(plan["problems"])),
            ).rowcount
        if written == 0:
            logger.warning("Trip not saved: thread %s belongs to another user, not %s", thread_id, user_id)

    def list(self, user_id: int) -> list[dict]:
        """Newest first: id, destination, days, people, created_at (read out of the JSON, no extra columns)."""
        with self.pool.connection() as conn:
            return conn.execute(
                """SELECT id, itinerary->>'destination' AS destination,
                          jsonb_array_length(itinerary->'days') AS days,
                          (itinerary->'cost'->>'people')::int AS people, created_at
                   FROM trips WHERE user_id = %s ORDER BY created_at DESC LIMIT %s""",
                (user_id, LIST_LIMIT),
            ).fetchall()

    def get(self, user_id: int, trip_id: uuid.UUID) -> dict | None:
        """None if the trip doesn't exist or isn't this user's: the API answers 404 for both."""
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT id, thread_id, created_at, request, itinerary, problems FROM trips WHERE id = %s AND user_id = %s",
                (trip_id, user_id),
            ).fetchone()
        if row is None:
            return None
        return {"id": row["id"], "thread_id": row["thread_id"], "created_at": row["created_at"],
                "plan": to_plan(row["itinerary"], row["problems"], row["request"])}


class MemoryTrips:
    """FAKE_GRAPH mode only: forgotten when the server restarts. Keyed by thread_id, like the unique index."""

    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}

    def save(self, user_id: int, thread_id: str, plan: dict, request: dict | None) -> None:
        old = self.rows.get(thread_id)
        if old is not None and old["user_id"] != user_id:  # same guard as the SQL WHERE
            logger.warning("Trip not saved: thread %s belongs to another user, not %s", thread_id, user_id)
            return
        self.rows[thread_id] = {
            "id": old["id"] if old else uuid.uuid4(),
            "created_at": old["created_at"] if old else datetime.now(timezone.utc),
            "user_id": user_id, "thread_id": thread_id, "request": request,
            "itinerary": plan["itinerary"], "problems": plan["problems"],
        }

    def list(self, user_id: int) -> list[dict]:
        rows = sorted((r for r in self.rows.values() if r["user_id"] == user_id),
                      key=lambda r: r["created_at"], reverse=True)[:LIST_LIMIT]
        return [{"id": r["id"], "destination": r["itinerary"]["destination"], "days": len(r["itinerary"]["days"]),
                 "people": r["itinerary"]["cost"]["people"], "created_at": r["created_at"]} for r in rows]

    def get(self, user_id: int, trip_id: uuid.UUID) -> dict | None:
        for r in self.rows.values():
            if r["id"] == trip_id and r["user_id"] == user_id:
                return {"id": r["id"], "thread_id": r["thread_id"], "created_at": r["created_at"],
                        "plan": to_plan(r["itinerary"], r["problems"], r["request"])}
        return None
