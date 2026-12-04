"""Turn events: graph stream chunks → step / route / reply / candidates / itinerary / error (no network)."""

from typing import TypedDict

import pytest

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import START, StateGraph

from yatra.agents import run_tool_call
from yatra.critic import fail, warn
from yatra import events as events_module
from yatra.events import PROVIDERS_BUSY, itinerary_event, plan_from_state, to_events, tool_step, turn_events
from yatra.graph.nodes import planner as planner_module
from yatra.graph.nodes.planner import fix_step, planner
from yatra.graph.state import TripState
from yatra.itinerary import Activity, DayPlan, PlannerDraft, build_itinerary
from yatra.models import TripRequest, destinations_by_name
from yatra.tools.destinations import Candidate, PickInfo
from yatra.tools.transport import search_transport

SHIMLA = destinations_by_name()["shimla"]
TRIP = TripRequest(origin="Delhi", destination="Shimla", days=2, group_size=2, budget_total_inr=40_000)
OPTIONS = search_transport("train", "Delhi", SHIMLA).options
DRAFT = PlannerDraft(outbound_option_id=OPTIONS[0].id, return_option_id=OPTIONS[0].id, notes=None, days=[
    DayPlan(day=n, title=f"Day {n}", activities=[
        Activity(start="11:00", end="13:00", title="Mall Road walk", effort="easy", suits=[]),
    ]) for n in (1, 2)
])
PLAN = build_itinerary(DRAFT, OPTIONS, SHIMLA, TRIP)
PICK = Candidate(
    name="Test Hill", state="Test State", type="hill", best_months=[4], avoid_months=[],
    cost_per_person_per_day_inr=1_000, description="A test hill station.", lat=11.4, lon=76.7,
    airport_km=None, station_km=None, estimated_ground_cost_inr=8_000, unsure=[],
)


def names(events: list[dict]) -> list[str]:
    return [e["event"] for e in events]


def test_tool_step_text():
    assert tool_step("search_trains", {"origin": "Delhi", "destination": "Shimla"}) == "Searching trains Delhi → Shimla…"
    assert tool_step("search_flights", {}) == "Searching flights ? → ?…"  # LLM left the args out
    assert tool_step("search_destinations", {"query": "hills"}) == "Searching places that match…"


def test_clarify_turn_is_route_and_reply_only():
    events = list(to_events([
        ("updates", {"intake": {"request": TRIP}}),
        ("updates", {"router": {"route": "clarify"}}),
        ("updates", {"clarify": {"messages": [AIMessage("How many days?")], "asked": ["days"]}}),
    ]))
    assert events == [{"event": "route", "data": "clarify"}, {"event": "reply", "data": "How many days?"}]


def test_discover_turn_sends_tool_step_reply_and_candidates():
    events = list(to_events([
        ("updates", {"router": {"route": "discover"}}),
        ("custom", {"step": "Finding destinations that fit…"}),
        ("custom", {"tool": "search_destinations", "args": {"query": "hills"}}),
        ("updates", {"discovery": {
            "messages": [AIMessage("1. Test Hill")],
            "candidates": [PICK.model_copy(update={"reason": "Cool and quiet."})],
            "pick_info": PickInfo(note="Relaxed the month.", footnote="* Estimates.", assumptions=["4 days."]),
        }}),
    ]))
    assert names(events) == ["route", "step", "step", "reply", "candidates"]
    data = events[-1]["data"]
    [pick] = data["picks"]
    assert (pick["name"], pick["reason"]) == ("Test Hill", "Cool and quiet.")
    assert pick["cost_text"] == "about ₹8,000 for the group"  # built in Python, as in the reply
    assert (pick["total_text"], pick["breakdown_text"]) == ("₹8,000 for the group", None)  # only the stay is priced
    assert (data["note"], data["footnote"], data["assumptions"]) == ("Relaxed the month.", "* Estimates.", ["4 days."])


def test_plan_turn_sends_the_best_attempt_once_at_finalize():
    still_open = warn("pace", "Day 1 may be tiring.")
    events = list(to_events([
        ("updates", {"router": {"route": "plan"}}),
        ("custom", {"step": "Planning your trip to Shimla…"}),
        ("updates", {"planner": {"itinerary": PLAN, "messages": []}}),
        ("custom", {"step": "Checking the plan…"}),
        ("updates", {"critic": {"critique": [fail("days", "Day 3 missing.")], "best_itinerary": PLAN,
                                "best_critique": [fail("days", "Day 3 missing.")]}}),
        ("custom", {"step": "Fixing: Day 3 missing…"}),
        ("updates", {"planner_fix": {"itinerary": PLAN, "attempts": 1}}),
        ("custom", {"step": "Checking the fixed plan…"}),
        ("updates", {"critic": {"critique": [still_open], "best_itinerary": PLAN, "best_critique": [still_open]}}),
        ("updates", {"finalize": {"messages": [AIMessage("Your plan…")]}}),
    ]))
    assert names(events) == ["route", "step", "step", "step", "step", "reply", "itinerary"]
    payload = events[-1]["data"]
    assert payload["problems"] == [still_open.model_dump()]  # from the last Critic run, not the first
    assert payload["unfixable"] is False
    assert payload["cost_text"] == PLAN.cost.total_text()
    assert payload["itinerary"]["destination"] == "Shimla"


def test_unfixable_budget_is_flagged():
    over = fail("budget", "Needs ₹90,000.", fixable=False)
    events = list(to_events([
        ("updates", {"critic": {"critique": [over], "best_itinerary": PLAN, "best_critique": [over]}}),
        ("updates", {"finalize": {"messages": [AIMessage("This trip can't fit your budget.")]}}),
    ]))
    assert events[-1]["data"]["unfixable"] is True


@tool
def lookup(origin: str, destination: str) -> str:
    """Test tool."""
    return "found"


class Messages(TypedDict, total=False):
    messages: list


def test_tool_call_reaches_the_stream_and_is_silent_outside_a_graph():
    call = {"name": "search_trains", "args": {"origin": "Delhi", "destination": "Shimla"}, "id": "1", "type": "tool_call"}
    tools = {"search_trains": lookup.model_copy(update={"name": "search_trains"})}
    assert run_tool_call(tools, call).content == "found"  # no graph run: no stream, no error

    def node(state: Messages) -> dict:
        run_tool_call(tools, call)
        return {"messages": [AIMessage("done")]}

    graph = StateGraph(Messages).add_node("agent", node).add_edge(START, "agent").compile()
    events = list(to_events(graph.stream({"messages": []}, stream_mode=["updates", "custom"])))
    assert events[0] == {"event": "step", "data": "Searching trains Delhi → Shimla…"}
    assert events[-1] == {"event": "reply", "data": "done"}


def test_failed_run_ends_with_an_error_event(caplog):
    def broken(state: Messages) -> dict:
        raise RuntimeError("database down at 10.0.0.5")

    graph = StateGraph(Messages).add_node("intake", broken).add_edge(START, "intake").compile()
    caplog.set_level("INFO", logger="yatra")  # production level: the traceback must show without DEBUG
    events = list(turn_events(graph, {}, "Goa trip"))
    assert names(events) == ["step", "error"]
    assert "database down" not in str(events)  # no details leak to the user
    record = next(r for r in caplog.records if r.getMessage() == "Chat turn failed")
    assert record.levelname == "ERROR" and record.exc_info[0] is RuntimeError


def test_turn_deadline_ends_with_the_busy_message(monkeypatch, caplog):
    """Each model call takes 0.2 s against a 0.3 s deadline: the second call starts in time, the third doesn't.
    The node swallows errors the way the Critic's review does; the deadline must still stop it."""
    monkeypatch.setattr(events_module, "TURN_DEADLINE_S", 0.3)
    slow = FakeListChatModel(responses=["ok"], sleep=0.2)
    calls = []

    def node(state: Messages) -> dict:
        for _ in range(5):
            try:
                calls.append(slow.invoke("hi").text)  # no config passed: the deadline reaches it via the graph
            except Exception:  # a node's graceful "carry on without this step"
                pass
        return {"messages": [AIMessage("done late")]}

    graph = StateGraph(Messages).add_node("agent", node).add_edge(START, "agent").compile()
    events = list(turn_events(graph, {}, "Goa trip"))

    assert events[-1] == {"event": "error", "data": PROVIDERS_BUSY}
    assert calls == ["ok", "ok"]
    assert "Chat turn stopped: turn passed its 0s deadline" in caplog.text


def test_fix_step_names_the_first_problem():
    assert fix_step(["Day 2 has 6 activities; max 4.", "Day 3 missing."]) == "Fixing: Day 2 has 6 activities; max 4 (+1 more)…"
    assert fix_step(["Day 3 missing."]) == "Fixing: Day 3 missing…"
    assert fix_step([]) == "Fixing the plan…"


def test_node_start_step_arrives_before_its_tool_steps(fake_llm):
    replies = iter([
        AIMessage("", tool_calls=[{"name": "search_trains", "args": {"origin": "Delhi", "destination": "Shimla"},
                                   "id": "1", "type": "tool_call"}]),
        AIMessage("3A fits."),
    ])
    fake_llm(planner_module, reply=lambda prompt: next(replies), structured=lambda prompt: DRAFT)
    graph = StateGraph(TripState).add_node("planner", planner).add_edge(START, "planner").compile()
    request = TRIP.model_copy(update={"transport": "train"})

    chunks = graph.stream({"messages": [HumanMessage("plan it")], "request": request},
                          stream_mode=["updates", "custom"])
    steps = [e["data"] for e in to_events(chunks) if e["event"] == "step"]
    assert steps == ["Planning your trip to Shimla…", "Searching trains Delhi → Shimla…"]


def test_plan_from_state_builds_the_event_data():
    problem = warn("timing", "Day 1 starts soon after arrival.")
    data = plan_from_state({"best_itinerary": PLAN, "best_critique": [problem]})
    assert data == itinerary_event(PLAN, [problem])["data"]
    assert data["itinerary"]["destination"] == "Shimla"


def test_itinerary_event_adds_the_boarding_pass_fields():
    """Additive fields, from the same Python the plan text uses: nothing existing renamed or removed."""
    data = itinerary_event(PLAN, [], TRIP)["data"]
    assert {"itinerary", "problems", "unfixable", "unfixable_text", "cost_text", "per_person_text", "legs"} < set(data)
    assert data["budget_total_inr"] == 40_000
    assert data["budget_text"] == PLAN.cost.budget_text(40_000)
    assert data["last_day_text"] in PLAN.assumptions  # the very same sentence
    assert all(leg["departs"] and leg["arrives"] for leg in data["legs"])
    no_request = itinerary_event(PLAN, [])["data"]
    assert (no_request["budget_total_inr"], no_request["budget_text"]) == (None, None)


def test_streamed_and_exported_plans_carry_the_turns_budget():
    streamed = list(to_events([
        ("updates", {"intake": {"request": TRIP}}),
        ("updates", {"critic": {"best_itinerary": PLAN, "best_critique": []}}),
        ("updates", {"finalize": {"messages": [AIMessage("Shimla plan")]}}),
    ]))[-1]
    assert streamed["event"] == "itinerary" and streamed["data"]["budget_total_inr"] == 40_000
    exported = plan_from_state({"best_itinerary": PLAN, "best_critique": [], "request": TRIP})
    assert exported == streamed["data"]


def test_a_trip_saved_before_the_boarding_pass_still_loads():
    """The pre-change sample (a real plan, 2026-12-02): stored JSON without departs_at / runs_days etc. Rebuilt on
    read, it gets leg times and the last-day text; with no request stored, the budget fields are None (UI hides)."""
    import json
    from pathlib import Path
    from yatra.api.trips import to_plan
    old = json.loads((Path(__file__).parent / "fixtures" / "trip-before-boarding-pass.json").read_text())["plan"]
    assert "departs" not in old["legs"][0] and "budget_text" not in old
    plan = to_plan(old["itinerary"], old["problems"])
    assert plan["itinerary"]["destination"] == "Shimla" and len(plan["itinerary"]["days"]) == 5
    assert (plan["legs"][0]["departs"], plan["legs"][0]["arrives"]) == ("~22:00", "~04:00 (+1)")  # Delhi -> Kalka
    assert (plan["budget_total_inr"], plan["budget_text"]) == (None, None)
    # Its last-day assumption predates last_day_note ("...the last day ends by 16:00."): no note, nothing contradicted.
    assert plan["last_day_text"] is None
    # Leg text is rebuilt with today's wording (as for every saved trip), and the times agree with it.
    assert plan["legs"][1]["departs"] == "~19:00" and "around 19:00 (assumed)" in plan["legs"][1]["lines"][1]["text"]


def test_plan_from_state_refuses_a_thread_without_a_plan():
    with pytest.raises(ValueError, match="no finished plan"):
        plan_from_state({"candidates": []})
