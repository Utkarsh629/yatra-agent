"""Router: plain code, no LLM. Decides the next step from what the request already holds."""

from typing import Literal

from yatra.graph.state import TripState
from yatra.models import TripRequest, destinations_by_name

Detail = Literal["group_size", "budget", "trip_type", "days", "origin"]
Route = Literal["clarify", "discover", "plan", "unchanged", "unknown"]

# Order = the order Clarify asks in. Group size comes before budget because a per-person
# budget needs it. Discovery doesn't need days (search assumes 4, labeled) or origin.
DISCOVER_NEEDS: list[Detail] = ["group_size", "budget", "trip_type"]
PLAN_NEEDS: list[Detail] = ["group_size", "budget", "days", "origin"]


def is_known(request: TripRequest, detail: Detail) -> bool:
    if detail == "group_size":
        return request.group_size is not None or len(request.members) > 0
    if detail == "budget":
        return request.budget_total_inr is not None or request.budget_per_person_inr is not None
    if detail == "trip_type":
        return request.trip_type is not None or request.vibe is not None  # either one is enough to search
    return getattr(request, detail) is not None  # days, origin: plain fields


def missing_details(request: TripRequest, asked: list[str]) -> list[Detail]:
    """Required details still unknown, in asking order. A detail already asked once is not
    asked again: the next steps continue with a labeled assumption instead."""
    needs = PLAN_NEEDS if request.destination else DISCOVER_NEEDS
    return [d for d in needs if not is_known(request, d) and d not in asked]


def decide_route(request: TripRequest, asked: list[str], planned: TripRequest | None = None) -> Route:
    """planned: the request the current itinerary was built for (None if there is no itinerary).
    If nothing changed since then (e.g. the user said "thanks"), re-planning would only burn quota."""
    if planned is not None and request == planned:  # Pydantic == compares every field
        return "unchanged"
    # A named place we have no data on is said at once, before any question: asking five questions
    # first and only then saying "no data" wastes the user's time.
    if request.destination and request.destination.strip().lower() not in destinations_by_name():
        return "unknown"
    if missing_details(request, asked):
        return "clarify"
    if request.destination:
        return "plan"
    return "discover"


def router(state: TripState) -> dict:
    """LangGraph node. Stores the route in state so it shows up in traces (and later in SSE steps)."""
    request = state.get("request") or TripRequest()
    return {"route": decide_route(request, state.get("asked", []), state.get("planned_request"))}
