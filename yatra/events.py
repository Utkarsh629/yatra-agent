"""Turns one chat turn's graph run into UI events. The terminal chat and the SSE API share them.

An event is {"event": name, "data": payload}:
  step        progress text ("Searching trains Delhi → Shimla…")
  route       the router's decision (the API counts discover/plan runs against the daily limit)
  reply       the AI message text; every turn ends with one
  candidates  Discovery's checked picks
  itinerary   the plan finalize showed: itinerary, open problems, unfixable flag, cost text
  error       the turn failed; the user should try again
"""

import logging
from collections.abc import Iterable, Iterator
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from yatra.critic import Problem
from yatra.itinerary import Itinerary
from yatra.llm import log_failure

logger = logging.getLogger(__name__)

Event = dict[str, Any]


def event(name: str, data: Any) -> Event:
    return {"event": name, "data": data}


def tool_step(name: str, args: dict) -> str:
    """Progress text for a tool call. args come from the LLM, so a field may be missing."""
    if name in ("search_trains", "search_flights"):
        mode = "trains" if name == "search_trains" else "flights"
        return f"Searching {mode} {args.get('origin', '?')} → {args.get('destination', '?')}…"
    if name == "search_destinations":
        return "Searching places that match…"
    return f"Running {name}…"


def itinerary_event(itinerary: Itinerary, problems: list[Problem]) -> Event:
    return event("itinerary", {
        "itinerary": itinerary.model_dump(mode="json"),  # mode="json": plain JSON types only
        "problems": [problem.model_dump() for problem in problems],
        "unfixable": any(p.severity == "fail" and not p.fixable for p in problems),  # same rule as finalize
        "cost_text": itinerary.cost.total_text(),  # money text stays in Python
    })


def to_events(chunks: Iterable[tuple[str, Any]]) -> Iterator[Event]:
    """Map graph.stream(stream_mode=["updates", "custom"]) chunks to events. Steps come from "custom"
    (sent while a node runs); results come from "updates" (sent when it ends). Only this turn's
    updates are used, never the saved state: it still holds the last turn's candidates and plan."""
    best: tuple[Itinerary, list[Problem]] | None = None  # this turn's best attempt, from the Critic
    for mode, chunk in chunks:
        if mode == "custom":  # sent by yatra/progress.py: a slow node starting, or a tool call
            text = chunk["step"] if "step" in chunk else tool_step(chunk["tool"], chunk["args"])
            yield event("step", text)
            continue
        for node, update in chunk.items():  # "updates": {node name: what the node returned}
            update = update or {}
            if node == "router":
                yield event("route", update["route"])
            elif node == "critic":
                best = (update["best_itinerary"], update["best_critique"])
            for message in update.get("messages", []):
                if isinstance(message, AIMessage):
                    yield event("reply", message.text)
            if node == "discovery" and update.get("candidates"):
                yield event("candidates", [c.model_dump(mode="json") for c in update["candidates"]])
            if node == "finalize" and best is not None:
                yield itinerary_event(*best)


def turn_events(graph: CompiledStateGraph, config: RunnableConfig, text: str) -> Iterator[Event]:
    """Run one chat turn and yield its events as they happen. A failed run becomes an error event."""
    yield event("step", "Reading your message…")  # sent at once: the first LLM call takes a second or two
    # We pass only the new message; the checkpointer restores the rest of the state.
    chunks = graph.stream({"messages": [HumanMessage(text)]}, config, stream_mode=["updates", "custom"])
    try:
        yield from to_events(chunks)  # the graph runs while we iterate, so its errors surface here
    except Exception as error:  # boundary: any failure becomes a message, never a crash
        log_failure(logger, "Chat turn failed", error)
        yield event("error", "Something went wrong on our side. Please try again.")
