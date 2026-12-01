"""Router: plain code, no LLM. Decides the next step from what the request already holds."""

from typing import Literal

from yatra.graph.state import TripState
from yatra.models import TripRequest

Detail = Literal["group_size", "budget", "trip_type", "days", "origin"]
Route = Literal["clarify", "discover", "plan"]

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


def decide_route(request: TripRequest, asked: list[str]) -> Route:
    if missing_details(request, asked):
        return "clarify"
    if request.destination:
        return "plan"
    return "discover"


def router(state: TripState) -> dict:
    """LangGraph node. Stores the route in state so it shows up in traces (and later in SSE steps)."""
    return {"route": decide_route(state.get("request") or TripRequest(), state.get("asked", []))}
