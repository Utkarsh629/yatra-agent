"""Turns one chat turn's graph run into UI events. The terminal chat and the SSE API share them.

An event is {"event": name, "data": payload}:
  step        progress text ("Searching trains Delhi → Shimla…")
  route       the router's decision (for traces and evals; the daily limit counts picks and plans sent)
  reply       the AI message text; every turn ends with one
  candidates  Discovery's checked picks: {picks: [candidate + reason + cost_text, total_text, breakdown_text], note, footnote, assumptions}
  itinerary   the plan finalize showed: itinerary, open problems, unfixable flag + push-back text,
              and display text built in Python (cost per person and total, each transport leg)
  error       the turn failed; the user should try again
"""

import logging
import time
from collections.abc import Iterable, Iterator
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from yatra.critic import UNFIXABLE_HEADLINE, UNFIXABLE_SUGGESTION, Problem
from yatra.itinerary import Itinerary, leg_view
from yatra.models import TripRequest
from yatra.tools.transport import last_day_note
from yatra.llm import FALLBACK_ERRORS, log_failure
from yatra.tools.destinations import PickInfo, cost_text, pick_breakdown_text, pick_total_text

logger = logging.getLogger(__name__)

PROVIDERS_BUSY = "Our AI providers are busy right now. Please try again in a few minutes."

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


def candidates_payload(candidates: list, info: PickInfo) -> dict:
    """The candidates event's data: each pick with its server-made money text, plus the reply's other pieces."""
    return {
        "picks": [{**c.model_dump(mode="json"), "cost_text": cost_text(c), "total_text": pick_total_text(c),
                   "breakdown_text": pick_breakdown_text(c)} for c in candidates],
        **info.model_dump(),  # note, footnote, assumptions: the same pieces as the reply text
    }


def itinerary_event(itinerary: Itinerary, problems: list[Problem], request: TripRequest | None = None) -> Event:
    """request: this turn's TripRequest, for the budget fields (None: they are None, and the UI hides them).
    Fields after "legs" were added for the boarding pass; trips saved before them lack them."""
    budget = request.total_budget() if request else None
    unfixable = any(p.severity == "fail" and not p.fixable for p in problems)  # same rule as finalize
    return event("itinerary", {
        "itinerary": itinerary.model_dump(mode="json"),  # mode="json": plain JSON types only
        "problems": [problem.model_dump() for problem in problems],
        "unfixable": unfixable,
        # Same words as finalize's reply; None when the plan fits.
        "unfixable_text": {"headline": UNFIXABLE_HEADLINE, "suggestion": UNFIXABLE_SUGGESTION} if unfixable else None,
        # Money and leg text stay in Python, so the UI shows exactly what the terminal shows.
        "cost_text": itinerary.cost.total_text(),
        "per_person_text": itinerary.cost.per_person_text(),
        "legs": [leg_view("Getting there", itinerary.outbound).model_dump(),
                 leg_view("Coming back", itinerary.return_trip, back=True).model_dump()],
        "budget_total_inr": budget,
        "budget_text": itinerary.cost.budget_text(budget) if budget else None,
        # The plan's own last-day assumption (last_day_note), shown under the last day. None when the plan was made
        # under an older rule (its assumptions say something else): the UI must never contradict the plan.
        "last_day_text": note if (note := last_day_note(itinerary.return_trip)) in itinerary.assumptions else None,
    })


def plan_from_state(values: dict) -> dict:
    """A thread's finished plan as itinerary event data (used to export the sample trip).
    Raises ValueError when the thread has no plan, so a sample is never made from nothing."""
    itinerary = values.get("best_itinerary")
    if itinerary is None:
        raise ValueError("This thread has no finished plan. Finish a plan in the chat first.")
    return itinerary_event(itinerary, values.get("best_critique", []), values.get("request"))["data"]


def to_events(chunks: Iterable[tuple[str, Any]]) -> Iterator[Event]:
    """Map graph.stream(stream_mode=["updates", "custom"]) chunks to events. Steps come from "custom"
    (sent while a node runs); results come from "updates" (sent when it ends). Only this turn's
    updates are used, never the saved state: it still holds the last turn's candidates and plan."""
    best: tuple[Itinerary, list[Problem]] | None = None  # this turn's best attempt, from the Critic
    request: TripRequest | None = None  # this turn's request: Intake sets it (the fake graph's router does)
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
            if update.get("request") is not None:
                request = update["request"]
            for message in update.get("messages", []):
                if isinstance(message, AIMessage):
                    yield event("reply", message.text)
            if node == "discovery" and update.get("candidates"):
                yield event("candidates", candidates_payload(update["candidates"], update.get("pick_info") or PickInfo()))
            if node == "finalize" and best is not None:
                yield itinerary_event(*best, request)


TURN_DEADLINE_S = 150.0


class TurnDeadlineExceeded(BaseException):
    """BaseException, like asyncio's CancelledError: the nodes' graceful `except Exception` (skip the review,
    skip the fix) must not swallow it and carry on calling models past the deadline."""


class TurnDeadline(BaseCallbackHandler):
    """Checked before every LLM call in the turn (callbacks in the graph config reach nested calls).
    A call already running when the deadline passes is not interrupted: it ends or hits its own timeout
    (llm.PROVIDER_TIMEOUT_S). Cutting it off would leave a background run still writing to the chat's state."""
    raise_error = True  # LangChain swallows callback errors unless the handler asks otherwise

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.ends = time.monotonic() + seconds

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        if time.monotonic() >= self.ends:
            raise TurnDeadlineExceeded(f"turn passed its {self.seconds:.0f}s deadline")


def turn_events(graph: CompiledStateGraph, config: RunnableConfig, text: str) -> Iterator[Event]:
    """Run one chat turn and yield its events as they happen. A failed run becomes an error event."""
    yield event("step", "Reading your message…")  # sent at once: the first LLM call takes a second or two
    config = {**config, "callbacks": [*(config.get("callbacks") or []), TurnDeadline(TURN_DEADLINE_S)]}
    # We pass only the new message; the checkpointer restores the rest of the state.
    chunks = graph.stream({"messages": [HumanMessage(text)]}, config, stream_mode=["updates", "custom"])
    try:
        yield from to_events(chunks)  # the graph runs while we iterate, so its errors surface here
    except TurnDeadlineExceeded as error:
        logger.warning("Chat turn stopped: %s", error)
        yield event("error", PROVIDERS_BUSY)
    except FALLBACK_ERRORS as error:  # every provider unavailable (quota, 503, network): expected, so one line
        log_failure(logger, "Chat turn failed: no provider available", error)
        yield event("error", PROVIDERS_BUSY)
    except Exception:  # boundary: any failure becomes a message, never a crash
        # Unexpected, so the full traceback at ERROR (log_failure keeps it for DEBUG, which production
        # never shows). The user gets the generic text only: no error details leave the server.
        logger.exception("Chat turn failed")
        yield event("error", "Something went wrong on our side. Please try again.")
