"""The HTTP API: chat turns streamed as Server-Sent Events. Run: uv run uvicorn yatra.api.app:app --reload"""

import hmac
import logging
import uuid
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import AfterValidator, BaseModel, Field

from yatra.api.auth import current_user, make_token, normalize_name
from yatra.config import flag, require, setup_logging
from yatra.events import turn_events

logger = logging.getLogger(__name__)


@asynccontextmanager  # FastAPI runs the code before `yield` at startup and the rest at shutdown
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    setup_logging()
    # Read at startup, so a missing setting stops the server now and not at the first login.
    app.state.access_code = require("ACCESS_CODE")
    app.state.session_secret = require("SESSION_SECRET")
    if flag("FAKE_GRAPH"):
        from yatra.api.fake_graph import build_fake_graph  # imported only when used
        logger.warning("FAKE_GRAPH=true: canned replies, no LLM calls, no database")
        app.state.graph = build_fake_graph()
        yield
    else:
        from yatra.graph.build import build_graph, pooled_checkpointer
        with pooled_checkpointer() as saver:  # the pool stays open while the app runs
            app.state.graph = build_graph(saver)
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


# A plain `def` (not async): the graph is synchronous, and FastAPI runs a sync generator in a worker
# thread, so a 30-second plan doesn't block other requests.
@app.post("/api/chat", response_class=EventSourceResponse)
def chat(body: ChatIn, request: Request, thread_id: Annotated[str, Depends(owned_thread)]) -> Iterable[ServerSentEvent]:
    yield ServerSentEvent(data=thread_id, event="thread")  # first, so a new chat learns its id
    config = {"configurable": {"thread_id": thread_id}}
    for item in turn_events(request.app.state.graph, config, body.message):
        yield ServerSentEvent(data=item["data"], event=item["event"])
