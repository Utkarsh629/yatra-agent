"""The HTTP API: chat turns streamed as Server-Sent Events. Run: uv run uvicorn yatra.api.app:app --reload"""

import hmac
import logging
import os
import uuid
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import AfterValidator, BaseModel, Field

from yatra.api.auth import current_user, make_token, normalize_name
from yatra.api.trips import MemoryTrips, PostgresTrips
from yatra.api.usage import MemoryUsage, PostgresUsage, counts_toward_limit
from yatra.config import flag, require, setup_logging
from yatra.events import turn_events

logger = logging.getLogger(__name__)


@asynccontextmanager  # FastAPI runs the code before `yield` at startup and the rest at shutdown
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    setup_logging()
    # Read at startup, so a missing setting stops the server now and not at the first login.
    app.state.access_code = require("ACCESS_CODE")
    app.state.session_secret = require("SESSION_SECRET")
    app.state.daily_limit = int(os.getenv("DAILY_AGENT_RUNS", "20"))  # not a number -> fails at startup
    if flag("FAKE_GRAPH"):
        from yatra.api.fake_graph import build_fake_graph  # imported only when used
        logger.warning("FAKE_GRAPH=true: canned replies, no LLM calls, no database; usage counted in memory")
        app.state.graph = build_fake_graph()
        app.state.usage = MemoryUsage()
        app.state.trips = MemoryTrips()
        yield
    else:
        from psycopg_pool import ConnectionPool
        from yatra.graph.build import CONNECTION_KWARGS, build_graph, pooled_checkpointer
        # One pool for the checkpointer and the usage counter; `with` closes it at shutdown.
        # check= tests a connection before lending it: Neon closes idle connections when it suspends,
        # and without the check the first request after a quiet spell would fail.
        with ConnectionPool(require("DATABASE_URL"), kwargs=CONNECTION_KWARGS, min_size=1, max_size=5,
                            check=ConnectionPool.check_connection) as pool:
            app.state.graph = build_graph(pooled_checkpointer(pool))
            app.state.usage = PostgresUsage(pool)
            app.state.trips = PostgresTrips(pool)
            yield


app = FastAPI(title="Yatra Agent", lifespan=lifespan)


class SessionIn(BaseModel):
    code: str = Field(min_length=1, max_length=200)
    # AfterValidator runs normalize_name after the str check; its ValueError becomes a 422 reply.
    name: Annotated[str, AfterValidator(normalize_name)]


class SessionOut(BaseModel):
    token: str
    name: str


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2_000)
    thread_id: str | None = Field(default=None, max_length=100, description="None starts a new chat")


@app.get("/api/health")
def health() -> dict:
    """The UI calls this to wake a sleeping server; no database call, so it answers fast."""
    return {"status": "ok"}


@app.post("/api/session")
def session(body: SessionIn, request: Request) -> SessionOut:
    """Shared access code + a name -> a 7-day token. The UI sends it as "Authorization: Bearer <token>"."""
    if not hmac.compare_digest(body.code.encode(), request.app.state.access_code.encode()):
        raise HTTPException(401, "Wrong access code")
    return SessionOut(token=make_token(body.name, request.app.state.session_secret), name=body.name)


def owned_thread(body: ChatIn, user: Annotated[str, Depends(current_user)]) -> str:
    """The chat's thread id: a new "name:uuid", or the client's id if it belongs to this name, else 403.
    A dependency, not code in chat(): a generator's body only runs after the 200 and SSE headers are sent."""
    if body.thread_id is None:
        return f"{user}:{uuid.uuid4().hex}"
    if not body.thread_id.startswith(f"{user}:"):
        raise HTTPException(403, "This chat belongs to someone else")
    return body.thread_id


def within_limit(request: Request, user: Annotated[str, Depends(current_user)]) -> str:
    """429 before the stream starts. The route isn't known until intake runs, so at the limit every
    turn is refused, a clarifying one included; that also saves the intake LLM call."""
    limit = request.app.state.daily_limit
    if request.app.state.usage.runs_today(user) >= limit:
        raise HTTPException(429, f"You've used all {limit} plans for today. Come back after midnight (IST) for more.")
    return user


# A plain `def` (not async): the graph is synchronous, and FastAPI runs a sync generator in a worker
# thread, so a 30-second plan doesn't block other requests.
@app.post("/api/chat", response_class=EventSourceResponse)
def chat(body: ChatIn, request: Request, thread_id: Annotated[str, Depends(owned_thread)],
         user: Annotated[str, Depends(within_limit)]) -> Iterable[ServerSentEvent]:
    yield ServerSentEvent(data=thread_id, event="thread")  # first, so a new chat learns its id
    config = {"configurable": {"thread_id": thread_id}}
    for item in turn_events(request.app.state.graph, config, body.message):
        if item["event"] == "route" and counts_toward_limit(item["data"]):
            # shortcut: check and add are separate, so two turns sent at once at limit-1 both run;
            # the UI allows one turn at a time. Upgrade to one atomic "add if under limit" if that matters.
            try:
                request.app.state.usage.add_run(user)
            except Exception:  # a counting failure must not kill a plan the user is waiting for
                logger.warning("Could not count a run for %s", user, exc_info=True)
        if item["event"] == "itinerary":
            # Saved before it is sent: if the browser disconnects at the yield, the trip is still kept.
            save_trip(request, user, thread_id, item["data"])
        yield ServerSentEvent(data=item["data"], event=item["event"])


def save_trip(request: Request, user: str, thread_id: str, plan: dict) -> None:
    """One trip per chat: a re-plan replaces it. A failed save is logged; the user still gets the plan."""
    try:
        state = request.app.state
        values = state.graph.get_state({"configurable": {"thread_id": thread_id}}).values
        trip_request = values.get("request")  # set by intake earlier in the turn, so already checkpointed
        state.trips.save(user, thread_id, plan, trip_request.model_dump(mode="json") if trip_request else None)
    except Exception:
        logger.warning("Could not save the trip for %s", user, exc_info=True)


@app.get("/api/trips")
def list_trips(request: Request, user: Annotated[str, Depends(current_user)]) -> list[dict]:
    """This name's saved trips, newest first (at most 50)."""
    return request.app.state.trips.list(user)


@app.get("/api/trips/{trip_id}")
def get_trip(trip_id: uuid.UUID, request: Request, user: Annotated[str, Depends(current_user)]) -> dict:
    """One saved trip: {id, thread_id, created_at, plan}; plan has the itinerary event's shape.
    thread_id lets the UI continue the chat. Someone else's trip is a 404, the same as a missing one."""
    trip = request.app.state.trips.get(user, trip_id)
    if trip is None:
        raise HTTPException(404, "Trip not found")
    return trip
