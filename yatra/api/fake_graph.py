"""FAKE_GRAPH=true: a stand-in graph with the real node names, so the API and UI can be built and
tested with no LLM calls and no database. It streams the same events as the real graph.

What the message says picks the route: "ask..." → a clarifying question; "plan..." or a pick
number (1-4) → a plan; "tiny budget" anywhere → a plan on a ₹5,000 budget, which the real Critic
check finds unfixable (for the over-budget banner); anything else → destination picks.

Nothing here is made up about a place: picks, costs, fares and problems come from the real data
files and the real plain-code functions. Only the activity titles are placeholders, labeled fake."""

import re
import time

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from yatra.critic import check_itinerary
from yatra.graph.build import CHECKPOINT_SERDE
from yatra.graph.nodes.critic import finalize
from yatra.graph.nodes.discovery import Pick, clean_reason, format_reply, pick_info, with_reasons
from yatra.graph.state import TripState
from yatra.itinerary import Activity, DayPlan, PlannerDraft, build_itinerary
from yatra.models import TripRequest, destinations_by_name
from yatra.progress import report, report_step
from yatra.tools.destinations import DEFAULT_DAYS, Candidate, add_transport
from yatra.tools.transport import search_transport

PAUSE_S = 0.5  # long enough to watch the steps stream in the UI
PLACES = ("shimla", "mussoorie", "nainital")
TRIP = TripRequest(origin="Delhi", destination="Shimla", days=3, group_size=4, budget_total_inr=60_000)
TINY_TRIP = TRIP.model_copy(update={"budget_total_inr": 5_000})  # far below Shimla's ground cost alone


def fake_route(text: str) -> str:
    lowered = text.strip().lower()
    if "tiny budget" in lowered:
        return "plan"
    if lowered.startswith("ask"):
        return "clarify"
    if lowered.startswith("plan") or re.fullmatch(r"[1-4]", lowered):  # fullmatch: the whole text
        return "plan"
    return "discover"


def router(state: TripState) -> dict:
    text = state["messages"][-1].text
    return {"route": fake_route(text), "request": TINY_TRIP if "tiny budget" in text.lower() else TRIP}


def clarify(state: TripState) -> dict:
    return {"messages": [AIMessage("(fake) How many days is the trip?")]}


def discovery(state: TripState) -> dict:
    report_step("Finding destinations that fit…")
    time.sleep(PAUSE_S)
    report({"tool": "search_destinations", "args": {"query": "hill station"}})
    time.sleep(PAUSE_S)
    people, days = 4, DEFAULT_DAYS
    candidates = [
        Candidate(**place.model_dump(), estimated_ground_cost_inr=place.cost_per_person_per_day_inr * people * days)
        for place in (destinations_by_name()[name] for name in PLACES)
    ]
    candidates, notes = add_transport(candidates, "Delhi", None, people, TRIP.budget_total_inr)
    # An empty reason falls back to the place's own description, as in the real node.
    kept = [(Pick(name=c.name, reason=""), c) for c in candidates]
    kept = [(pick.model_copy(update={"reason": clean_reason(pick, c)}), c) for pick, c in kept]
    note = "(fake mode: no LLM was called)"
    return {"messages": [AIMessage(format_reply(kept, notes, note))], "candidates": with_reasons(kept),
            "pick_info": pick_info(kept, notes, note)}


def fake_draft(options) -> PlannerDraft:
    def act(start: str, end: str, n: int) -> Activity:
        return Activity(start=start, end=end, title=f"Fake activity {n}", effort="easy", suits=[])
    return PlannerDraft(
        outbound_option_id=options[0].id, return_option_id=options[0].id, notes="(fake mode: placeholder activities)",
        days=[
            DayPlan(day=1, title="Arrival", activities=[act("15:00", "17:00", 1)]),
            DayPlan(day=2, title="Full day", activities=[act("10:00", "12:00", 2), act("14:00", "16:00", 3)]),
            DayPlan(day=3, title="Departure", activities=[act("09:00", "11:00", 4)]),
        ],
    )


def planner(state: TripState) -> dict:
    shimla = destinations_by_name()["shimla"]
    report_step(f"Planning your trip to {shimla.name}…")
    time.sleep(PAUSE_S)
    request = state["request"]
    report({"tool": "search_trains", "args": {"origin": request.origin, "destination": shimla.name}})
    options = search_transport("train", request.origin, shimla).options
    time.sleep(PAUSE_S)
    itinerary = build_itinerary(fake_draft(options), options, shimla, request)
    return {"itinerary": itinerary, "transport_options": options}


def critic(state: TripState) -> dict:
    report_step("Checking the plan…")
    time.sleep(PAUSE_S)
    itinerary = state["itinerary"]
    problems = check_itinerary(itinerary, state["request"], destinations_by_name()["shimla"], state["transport_options"])
    return {"critique": problems, "best_itinerary": itinerary, "best_critique": problems}


def build_fake_graph() -> CompiledStateGraph:
    builder = StateGraph(TripState)
    for name, node in [("router", router), ("clarify", clarify), ("discovery", discovery),
                       ("planner", planner), ("critic", critic), ("finalize", finalize)]:
        builder.add_node(name, node)
    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", lambda state: state["route"], {
        "clarify": "clarify", "discover": "discovery", "plan": "planner",
    })
    builder.add_edge("planner", "critic")
    builder.add_edge("critic", "finalize")  # finalize is the real node: plain code
    for end in ("clarify", "discovery", "finalize"):
        builder.add_edge(end, END)
    return builder.compile(checkpointer=InMemorySaver(serde=CHECKPOINT_SERDE))  # in memory: no database
