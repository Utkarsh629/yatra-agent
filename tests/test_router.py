import pytest
from langchain_core.messages import HumanMessage

from yatra.graph.build import build_graph
from yatra.graph.router import decide_route, missing_details
from yatra.models import Member, TripRequest

# A request with everything Discovery needs, and one with everything the Planner needs.
DISCOVER_READY = {"group_size": 4, "budget_total_inr": 60_000, "trip_type": "hill"}
PLAN_READY = {"destination": "Goa", "group_size": 4, "budget_total_inr": 30_000, "days": 4, "origin": "Pune"}


# ---- unit tests: routing rules (no network) ----

def test_hill_station_in_december_goes_to_discover_without_days():
    # "Hill station in December, ₹60k for 4 people": days default to 4 in search, so don't ask.
    request = TripRequest(trip_type="hill", month=12, budget_total_inr=60_000, group_size=4)
    assert missing_details(request, asked=[]) == []
    assert decide_route(request, asked=[]) == "discover"


@pytest.mark.parametrize("fields, expected_missing", [
    ({}, ["group_size", "budget", "trip_type"]),
    (DISCOVER_READY, []),
    (DISCOVER_READY | {"trip_type": None, "vibe": "peaceful, snow"}, []),  # vibe stands in for type
    (DISCOVER_READY | {"group_size": None}, ["group_size"]),
    (DISCOVER_READY | {"budget_total_inr": None}, ["budget"]),
    (DISCOVER_READY | {"budget_total_inr": None, "budget_per_person_inr": 15_000}, []),
    (DISCOVER_READY | {"trip_type": None}, ["trip_type"]),
    # destination known: days and origin become required, type no longer is
    ({"destination": "Goa"}, ["group_size", "budget", "days", "origin"]),
    (PLAN_READY, []),
    (PLAN_READY | {"days": None}, ["days"]),
    (PLAN_READY | {"origin": None}, ["origin"]),
])
def test_missing_details_depend_on_route(fields, expected_missing):
    assert missing_details(TripRequest.model_validate(fields), asked=[]) == expected_missing


def test_members_count_as_group_size():
    request = TripRequest.model_validate(DISCOVER_READY | {"group_size": None, "members": [Member(label="Dad")]})
    assert missing_details(request, asked=[]) == []


@pytest.mark.parametrize("fields, expected_route", [
    ({}, "clarify"),
    (DISCOVER_READY, "discover"),
    (PLAN_READY, "plan"),
    (PLAN_READY | {"origin": None}, "clarify"),
    # A named place we have no data on is said at once, before any missing detail is asked for.
    ({"destination": "Atlantis"}, "unknown"),
    (PLAN_READY | {"destination": "Atlantis"}, "unknown"),
    (PLAN_READY | {"destination": "Bangalore"}, "plan"),  # an old name for Bengaluru, which we have
])
def test_decide_route(fields, expected_route):
    assert decide_route(TripRequest.model_validate(fields), asked=[]) == expected_route


def test_each_detail_is_asked_only_once():
    request = TripRequest.model_validate(DISCOVER_READY | {"budget_total_inr": None})
    assert decide_route(request, asked=["budget"]) == "discover"  # proceeds without a budget
    assert missing_details(TripRequest(), asked=["group_size"]) == ["budget", "trip_type"]


# ---- integration test: real Gemini Intake feeding the router ----

@pytest.mark.integration
def test_hill_station_in_december_routes_to_discover_end_to_end():
    graph = build_graph()  # no checkpointer: one turn only
    state = graph.invoke({"messages": [HumanMessage("Hill station in December, ₹60k for 4 people")]})
    assert state["route"] == "discover", state["request"]
    assert state["request"].month == 12
