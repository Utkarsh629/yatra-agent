"""Every LLM call sends its static content first and the per-request content last: the system prompt is the
same text for any trip, user or language, so Groq's prompt cache (an exact prefix match over the system
prompt and tool definitions) can reuse it. Each test builds a call's prompt for two very different requests."""

from datetime import date

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from tests.test_critic_loop import draft, state_for
from tests.test_planner import SHIMLA_TRIP, two_day_draft
from yatra.graph.nodes import critic as critic_module
from yatra.graph.nodes import discovery as discovery_module
from yatra.graph.nodes import planner as planner_module
from yatra.graph.nodes.critic import Review, review
from yatra.graph.nodes.discovery import DiscoveryResult, discovery
from yatra.graph.nodes.intake import build_prompt
from yatra.graph.nodes.planner import planner, planner_fix
from yatra.models import Member, TripRequest, destinations_by_name

GOA = TripRequest(origin="Mumbai", destination="Goa", days=5, group_size=2, budget_total_inr=40_000, pace="packed",
                  members=[Member(label="Mom", diet="jain")], transport="flight")


def system_prompts(prompts: list[list]) -> set[str]:
    """The system prompt of each captured call (each must start with one)."""
    assert all(isinstance(p[0], SystemMessage) for p in prompts)
    return {p[0].content for p in prompts}


def leaked(system: str, *values: str) -> list[str]:
    return [v for v in values if v in system]


def test_intake_keeps_the_chat_as_a_prefix_across_turns():
    turn_one = [HumanMessage("Goa jaana hai 4 din")]
    turn_two = [*turn_one, AIMessage("Kitne log?"), HumanMessage("4")]
    first = build_prompt(TripRequest(), turn_one, date(2026, 12, 1))
    second = build_prompt(TripRequest(destination="Goa", days=4), turn_two, date(2026, 12, 2))
    assert first[0] == second[0]  # identical system prompt
    assert second[:2] == first[:2]  # system + the first turn: an exact prefix of the next turn's prompt
    assert "2026-12-02" in second[-1].content and '"days":4' in second[-1].content  # this turn's context, last


def test_planner_search_and_fix_system_prompts_are_static(fake_llm):
    prompts = []

    def capture(prompt):
        prompts.append(prompt)
        return AIMessage("no search")

    def capture_draft(prompt):
        prompts.append(prompt)
        return two_day_draft(None, None)

    fake_llm(planner_module, reply=capture, structured=capture_draft)
    planner({"messages": [HumanMessage("plan it")], "request": SHIMLA_TRIP.model_copy(update={"pace": "relaxed"})})
    planner({"messages": [HumanMessage("Goa chalo")], "request": GOA, "language": "hinglish"})
    search = system_prompts(prompts)
    assert len(search) == 1, "the Planner's system prompt changed with the trip"
    assert not leaked(search.pop(), "Shimla", "Goa", "Kalka", "relaxed", "packed", "Dad", "Mom", "Hinglish")

    prompts.clear()
    fake_llm(planner_module, structured=lambda prompt: prompts.append(prompt) or draft())
    for request, language in ((SHIMLA_TRIP, "english"), (SHIMLA_TRIP.model_copy(update={"days": 3, "pace": "packed"}), "hinglish")):
        planner_fix(state_for(draft(), request, critique=[], attempts=0, language=language))
    fix = system_prompts(prompts)
    assert len(fix) == 1, "planner_fix's system prompt changed with the trip"
    assert not leaked(fix.pop(), "Shimla", "Kalka", "packed", "Dad", "Hinglish")


def test_discovery_system_prompt_is_static(fake_llm):
    prompts = []

    def capture(prompt):
        prompts.append(prompt)
        return AIMessage("no search")

    fake_llm(discovery_module, reply=capture, structured=lambda prompt: DiscoveryResult(picks=[]))
    discovery({"messages": [HumanMessage("hills")], "request": TripRequest(group_size=4, budget_total_inr=60_000)})
    discovery({"messages": [HumanMessage("beach")], "language": "hinglish",
               "request": TripRequest(members=[Member(label="Dad", mobility="limited")], budget_per_person_inr=9_000,
                                      trip_type="beach", month=1)})
    system = system_prompts(prompts)
    assert len(system) == 1, "Discovery's system prompt changed with the request"
    assert not leaked(system.pop(), "60000", "beach", "Dad", "Hinglish")


def test_review_system_prompt_is_static(monkeypatch):
    prompts = []

    class Capture:
        def invoke(self, prompt):
            prompts.append(prompt)
            return Review(findings=[])

    monkeypatch.setattr(critic_module, "get_structured", lambda kind, schema: Capture())
    for trip, place in ((SHIMLA_TRIP, "shimla"), (GOA, "goa")):
        itinerary = state_for(draft(), trip)["itinerary"]
        review(itinerary, trip, destinations_by_name()[place])
    system = system_prompts(prompts)
    assert len(system) == 1, "the review's system prompt changed with the destination"
    assert not leaked(system.pop(), "Shimla", "Goa", "Mall Road")
