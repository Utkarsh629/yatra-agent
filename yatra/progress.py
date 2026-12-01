"""Progress reports from inside a graph run. yatra/events.py turns them into `step` events."""

from typing import Any

from langgraph.config import get_stream_writer


def report(payload: dict[str, Any]) -> None:
    """Send a payload on LangGraph's "custom" stream. Outside a graph run (unit tests, direct
    calls) there is no stream, so do nothing; inside one it's a no-op unless "custom" is streamed."""
    try:
        writer = get_stream_writer()
    except RuntimeError:  # LangGraph: "Called get_config outside of a runnable context"
        return
    writer(payload)


def report_step(text: str) -> None:
    """Sent at the start of a slow node, so the user sees progress during the wait, not after it."""
    report({"step": text})
