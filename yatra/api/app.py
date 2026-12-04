"""The HTTP API: chat turns streamed as Server-Sent Events. Run: uv run uvicorn yatra.api.app:app --reload"""

import logging
import os
import uuid
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from yatra.api.auth import current_user, make_token, not_invited, verify_google_token
from yatra.api.trips import MemoryTrips, PostgresTrips
from yatra.api.usage import MemoryUsage, PostgresUsage, counts_toward_limit
from yatra.api.users import MemoryUsers, PostgresUsers, User, admin_emails
from yatra.config import flag, require, setup_logging
from yatra.events import turn_events

logger = logging.getLogger(__name__)


@asynccontextmanager  # FastAPI runs the code before `yield` at startup and the rest at shutdown
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    setup_logging()
    # Read at startup, so a missing setting stops the server now and not at the first sign-in.
    app.state.session_secret = require("SESSION_SECRET")
    app.state.google_client_id = require("GOOGLE_CLIENT_ID")
    app.state.admin_emails = admin_emails()
    if not app.state.admin_emails:
        logger.warning("ADMIN_EMAILS is empty: only emails on allowed_emails can sign in")
    app.state.daily_limit = int(os.getenv("DAILY_AGENT_RUNS", "20"))  # not a number -> fails at startup
    app.state.fake_mode = flag("FAKE_GRAPH")  # also switches on the dev sign-in (POST /api/session/dev)
    if app.state.fake_mode:
        from yatra.api.fake_graph import build_fake_graph  # imported only when used
        logger.warning("FAKE_GRAPH=true: canned replies, no LLM calls, no database; usage counted in memory")
        app.state.graph = build_fake_graph()
        app.state.usage = MemoryUsage()
        app.state.trips = MemoryTrips()
        app.state.users = MemoryUsers()
        yield
    else:
        from yatra.graph.build import api_pool, build_graph, pooled_checkpointer
        # One pool for the checkpointer, users, trips and usage; `with` opens it and closes it at shutdown.
        with api_pool(require("DATABASE_URL")) as pool:
            app.state.graph = build_graph(pooled_checkpointer(pool))
            app.state.usage = PostgresUsage(pool)
            app.state.trips = PostgresTrips(pool)
            app.state.users = PostgresUsers(pool)
            yield


def allowed_origins() -> list[str]:
    """ALLOWED_ORIGINS from .env (comma-separated), e.g. the Vercel URL. Empty in development."""
    return [origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", "").split(",") if origin.strip()]


def add_cors(app: FastAPI, origins: list[str]) -> None:
    """Lets the frontend on another origin (Vercel) call the API. No origins: no middleware; locally the
    Vite proxy makes it one origin. No cookies (the token is a header), so allow_credentials stays False."""
    if origins:
        # expose_headers: browsers hide Retry-After from cross-origin scripts unless listed; the web app reads it
        # to time its one automatic retry after a 503 (server waking up).
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                           allow_headers=["authorization", "content-type"], expose_headers=["Retry-After"])


app = FastAPI(title="Yatra Agent", lifespan=lifespan)
add_cors(app, allowed_origins())  # at import, not in the lifespan: middleware can't be added once the app starts

DB_WAKING = "Server is waking up, please try again in a few seconds."


@app.exception_handler(psycopg.OperationalError)  # PoolTimeout and a dropped connection are OperationalErrors
def database_unavailable(request: Request, error: psycopg.OperationalError) -> JSONResponse:
    """A database error before a response starts (sign-in check, daily limit, trips) becomes a 503 the UI shows,
    not a raw 500. Live: the first request after an idle spell got PoolTimeout while Neon woke up. Once a chat
    stream has started, turn_events turns errors into an error event instead."""
    lines = str(error).splitlines()
    logger.warning("Database unavailable on %s %s (%s: %s)", request.method, request.url.path,
                   type(error).__name__, lines[0][:200] if lines else "")
    return JSONResponse({"detail": DB_WAKING}, status_code=503, headers={"Retry-After": "5"})


class GoogleIn(BaseModel):
    credential: str = Field(min_length=1, max_length=4_096)  # the ID token (a JWT) from Google's button


class DevIn(BaseModel):
    email: str = Field(min_length=3, max_length=254, pattern=r"^[^@\s]+@[^@\s]+$")


class SessionUser(BaseModel):
    name: str
    email: str
    role: str


class SessionOut(BaseModel):
    token: str
    user: SessionUser


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2_000)
    thread_id: str | None = Field(default=None, max_length=100, description="None starts a new chat")


@app.get("/api/health")
def health() -> dict:
    """The UI calls this to wake a sleeping server; no database call, so it answers fast."""
    return {"status": "ok"}


@app.get("/api/config")
def config(request: Request) -> dict:
    """What the sign-in page needs. The Google client id is public (it's in every Google button)."""
    return {"google_client_id": request.app.state.google_client_id, "dev_login": request.app.state.fake_mode}


def start_session(request: Request, google_sub: str, email: str, name: str) -> SessionOut:
    """Invite check, then the user row, then our 7-day token. Not invited: no user row is created."""
    state = request.app.state
    email = email.lower()
    admin = email in state.admin_emails
    if not (admin or state.users.is_invited(email)):
        raise not_invited(requested=state.users.has_requested(email))
    user = state.users.sign_in(google_sub, email, name, "admin" if admin else "user")
    return SessionOut(token=make_token(str(user.id), state.session_secret),
                      user=SessionUser(name=user.display_name, email=user.email, role=user.role))


def display_name(claims: dict) -> str:
    return claims.get("name") or claims["email"].split("@")[0]


@app.post("/api/session/google")
def google_session(body: GoogleIn, request: Request) -> SessionOut:
    """Google ID token -> our token. The UI sends ours as "Authorization: Bearer <token>" afterwards."""
    claims = verify_google_token(body.credential, request.app.state.google_client_id)
    return start_session(request, claims["sub"], claims["email"], display_name(claims))


@app.post("/api/access-request")
def access_request(body: GoogleIn, request: Request) -> dict:
    """"Request access" from the invite-only screen. It takes the same Google ID token, so nobody can
    ask in someone else's name. Saved once per email; asking again changes nothing."""
    claims = verify_google_token(body.credential, request.app.state.google_client_id)
    request.app.state.users.request_access(claims["email"].lower(), display_name(claims))
    return {"status": "requested"}


@app.post("/api/session/dev")
def dev_session(body: DevIn, request: Request) -> SessionOut:
    """FAKE_GRAPH only: sign in as an email without Google, for building the UI. The invite check still
    applies. Checked on every call (not at import), so it can never be on in a real deployment."""
    if not request.app.state.fake_mode:
        raise HTTPException(404, "Not Found")
    email = body.email.lower()
    return start_session(request, f"dev:{email}", email, email.split("@")[0])


def owned_thread(body: ChatIn, user: Annotated[User, Depends(current_user)]) -> str:
    """The chat's thread id: a new "user_id:uuid", or the client's id if it is this user's, else 403.
    A dependency, not code in chat(): a generator's body only runs after the 200 and SSE headers are sent."""
    if body.thread_id is None:
        return f"{user.id}:{uuid.uuid4().hex}"
    if not body.thread_id.startswith(f"{user.id}:"):
        raise HTTPException(403, "This chat belongs to someone else")
    return body.thread_id


def within_limit(request: Request, user: Annotated[User, Depends(current_user)]) -> User:
    """429 before the stream starts. The route isn't known until intake runs, so at the limit every
    turn is refused, a clarifying one included; that also saves the intake LLM call."""
    limit = request.app.state.daily_limit
    if request.app.state.usage.runs_today(user.id) >= limit:
        raise HTTPException(429, f"You've used all {limit} plans for today. Come back after midnight (IST) for more.")
    return user


# A plain `def` (not async): the graph is synchronous, and FastAPI runs a sync generator in a worker
# thread, so a 30-second plan doesn't block other requests.
@app.post("/api/chat", response_class=EventSourceResponse)
def chat(body: ChatIn, request: Request, thread_id: Annotated[str, Depends(owned_thread)],
         user: Annotated[User, Depends(within_limit)]) -> Iterable[ServerSentEvent]:
    yield ServerSentEvent(data=thread_id, event="thread")  # first, so a new chat learns its id
    config = {"configurable": {"thread_id": thread_id}}
    counts, failed = False, False
    try:
        for item in turn_events(request.app.state.graph, config, body.message):
            counts = counts or counts_toward_limit(item["event"])
            if item["event"] == "error":
                failed = True
            if item["event"] == "itinerary":
                # Saved before it is sent: if the browser disconnects at the yield, the trip is still kept.
                save_trip(request, user.id, thread_id, item["data"])
            yield ServerSentEvent(data=item["data"], event=item["event"])
    finally:  # also runs when the browser disconnects: a turn the user walked away from still counts
        if counts and not failed:  # a failed turn (e.g. every provider down) isn't the user's fault
            count_run(request, user.id)


def count_run(request: Request, user_id: int) -> None:
    """Counted when the turn ends, so a failed turn costs nothing.
    shortcut: the limit check (before the turn) and this add are 30-45 s apart, so two turns started
    at once at limit-1 (two tabs) both run; the UI sends one turn at a time. Upgrade to one atomic
    "add if under limit" at the start, refunded on failure, if that matters."""
    try:
        request.app.state.usage.add_run(user_id)
    except Exception:  # a counting failure must not break the turn the user just got
        logger.warning("Could not count a run for user %s", user_id, exc_info=True)


def save_trip(request: Request, user_id: int, thread_id: str, plan: dict) -> None:
    """One trip per chat: a re-plan replaces it. A failed save is logged; the user still gets the plan."""
    try:
        state = request.app.state
        values = state.graph.get_state({"configurable": {"thread_id": thread_id}}).values
        trip_request = values.get("request")  # set by intake earlier in the turn, so already checkpointed
        state.trips.save(user_id, thread_id, plan, trip_request.model_dump(mode="json") if trip_request else None)
    except Exception:
        logger.warning("Could not save the trip for user %s", user_id, exc_info=True)


@app.get("/api/trips")
def list_trips(request: Request, user: Annotated[User, Depends(current_user)]) -> list[dict]:
    """This user's saved trips, newest first (at most 50)."""
    return request.app.state.trips.list(user.id)


@app.get("/api/trips/{trip_id}")
def get_trip(trip_id: uuid.UUID, request: Request, user: Annotated[User, Depends(current_user)]) -> dict:
    """One saved trip: {id, thread_id, created_at, plan}; plan has the itinerary event's shape.
    thread_id lets the UI continue the chat. Someone else's trip is a 404, the same as a missing one."""
    trip = request.app.state.trips.get(user.id, trip_id)
    if trip is None:
        raise HTTPException(404, "Trip not found")
    return trip
