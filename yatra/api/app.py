"""The HTTP API: chat turns streamed as Server-Sent Events. Run: uv run uvicorn yatra.api.app:app --reload"""

import logging
import uuid
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from yatra.config import flag, setup_logging
from yatra.events import turn_events

logger = logging.getLogger(__name__)


@asynccontextmanager  # FastAPI runs the code before `yield` at startup and the rest at shutdown
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    setup_logging()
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


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2_000)
    thread_id: str | None = Field(default=None, max_length=100, description="None starts a new chat")


@app.get("/api/health")
def health() -> dict:
    """The UI calls this to wake a sleeping server; no database call, so it answers fast."""
    return {"status": "ok"}


# A plain `def` (not async): the graph is synchronous, and FastAPI runs a sync generator in a worker
# thread, so a 30-second plan doesn't block other requests.
@app.post("/api/chat", response_class=EventSourceResponse)
def chat(body: ChatIn, request: Request) -> Iterable[ServerSentEvent]:
    # shortcut: the client picks thread_id and anyone can continue any chat; step 20 binds threads to names.
    thread_id = body.thread_id or f"web-{uuid.uuid4().hex}"
    yield ServerSentEvent(data=thread_id, event="thread")  # first, so a new chat learns its id
    config = {"configurable": {"thread_id": thread_id}}
    for item in turn_events(request.app.state.graph, config, body.message):
        yield ServerSentEvent(data=item["data"], event=item["event"])
