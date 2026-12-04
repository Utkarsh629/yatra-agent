import json

import pytest
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from yatra.graph.build import CHECKPOINT_SERDE, build_graph
from yatra.graph.nodes import discovery as discovery_module
from yatra.graph.nodes.discovery import (
    DiscoveryResult, Pick, discovery, format_reply, group_rule, keep_valid_picks, pick_info, search_results,
    strip_money, trip_facts, with_reasons,
)
from yatra.models import Member, TripRequest
from yatra.tools import destinations as destinations_module
from tests.conftest import FakeLLM
from yatra.tools.destinations import (
    Candidate, PickInfo, SearchResult, make_search_tool, pick_breakdown_text, pick_total_text,
)


def candidate(name: str, cost: int = 20_000, avoid_months: list[int] | None = None) -> Candidate:
    return Candidate(
        name=name, state="Test State", type="hill", best_months=[4], avoid_months=avoid_months or [],
        cost_per_person_per_day_inr=1_000, description="A test hill station with views.",
        lat=11.4, lon=76.7, airport_km=None, station_km=None,
        estimated_ground_cost_inr=cost, unsure=["family_notes"],
    )


OOTY, MUNNAR, SHIMLA = candidate("Ooty"), candidate("Munnar"), candidate("Shimla", avoid_months=[12])
SEARCH = SearchResult(candidates=[OOTY, MUNNAR, SHIMLA], assumptions=["Trip length not given; assumed 4 days."])


# ---- unit tests: plain-code parts (no network) ----

def test_trip_facts_assumes_group_of_two_when_unknown():
    facts, assumptions = trip_facts(TripRequest(budget_per_person_inr=10_000, trip_type="hill"))
    assert facts == {"group_size": 2, "budget_total_inr": 20_000, "type": "hill"}
    assert assumptions == ["Group size not given; assumed 2 people.", "Trip length not given; assumed 4 days."]


def test_trip_facts_uses_members_and_skips_unknowns():
    facts, assumptions = trip_facts(TripRequest(members=[Member(label="Dad"), Member(label="me")], month=12, days=5))
    assert facts["group_size"] == 2 and facts["month"] == 12
    assert "budget_total_inr" not in facts
    assert assumptions == []


def test_keep_valid_picks_applies_code_checks():
    picks = [
        Pick(name="Atlantis", reason="made up"),       # not in results
        Pick(name="shimla", reason="off-season"),      # avoid month 12
        Pick(name=" ooty ", reason="good"),            # case and spaces don't matter
        Pick(name="Ooty", reason="duplicate"),
        Pick(name="Munnar", reason="good too"),
    ]
    kept, assumptions = keep_valid_picks(picks, [SEARCH], month=12, budget=None)
    assert [c.name for _, c in kept] == ["Ooty", "Munnar"]
    assert kept[0][0].reason == "good"
    assert assumptions == SEARCH.assumptions * 2  # duplicates are removed when formatting


@pytest.mark.parametrize("language, kept_reason", [
    ("english", "A test hill station with views."),  # the code check: the dataset's own sentence instead
    ("hinglish", "Bacchon ke liye accha hai, thandi jagah hai."),
])
def test_a_hinglish_reason_is_replaced_for_an_english_user(language, kept_reason):
    picks = [Pick(name="Ooty", reason="Bacchon ke liye accha hai, thandi jagah hai.")]
    kept, _ = keep_valid_picks(picks, [SEARCH], month=None, budget=None, language=language)
    assert kept[0][0].reason == kept_reason


def test_keep_valid_picks_drops_over_budget():
    # 70% of 25,000 = 17,500 for ground costs; Ooty's estimate is 20,000.
    kept, _ = keep_valid_picks([Pick(name="Ooty", reason="r")], [SEARCH], month=None, budget=25_000)
    assert kept == []


def test_keep_valid_picks_caps_at_four():
    many = SearchResult(candidates=[candidate(f"Place {i}") for i in range(6)], assumptions=[])
    picks = [Pick(name=f"Place {i}", reason="r") for i in range(6)]
    kept, _ = keep_valid_picks(picks, [many], month=None, budget=None)
    assert len(kept) == 4


def test_format_reply_numbers_labels_and_dedupes():
    reply = format_reply([(Pick(name="Ooty", reason="Cool in December."), OOTY)], ["A", "A", "B"], note=None)
    assert "1. Ooty, Test State (hill): about ₹20,000 for the group*" in reply
    assert "   Cool in December." in reply
    assert "trains/flights are extra" in reply
    assert reply.count("- A") == 1 and "- B" in reply
    assert "Reply with a number" in reply


def test_format_reply_when_nothing_fits():
    reply = format_reply([], [], note="Budget too small for 6 people.")
    assert reply.startswith("Budget too small for 6 people.")
    assert "None of the destinations I know fit" in reply
    assert "Reply with a number" not in reply


def test_tool_gives_model_json_and_code_the_object(monkeypatch):
    monkeypatch.setattr(destinations_module, "search_destinations", lambda *args: SEARCH)
    call = {"name": "search_destinations", "args": {"query": "hills", "group_size": 4}, "id": "1", "type": "tool_call"}
    message = make_search_tool(TripRequest()).invoke(call)
    assert message.artifact is SEARCH
    content = json.loads(message.content)
    assert [c["name"] for c in content["candidates"]] == ["Ooty", "Munnar", "Shimla"]
    assert "unsure" not in content["candidates"][0]
    assert "family_notes" not in content["candidates"][0]  # no members described: hidden

    with_members = make_search_tool(TripRequest(members=[Member(label="Dad", age_group="senior")])).invoke(call)
    assert "family_notes" in json.loads(with_members.content)["candidates"][0]


def test_tool_passes_origin_and_transport_from_the_request_not_the_llm(monkeypatch):
    seen = []
    monkeypatch.setattr(destinations_module, "search_destinations", lambda *args: seen.append(args[1:]) or SEARCH)
    call = {"name": "search_destinations", "args": {"query": "hills", "group_size": 4}, "id": "1", "type": "tool_call"}
    make_search_tool(TripRequest(origin="Delhi", transport="train")).invoke(call)
    assert seen == [("Delhi", "train")]


@pytest.mark.parametrize("reason, expected", [
    ("Cool in December. Stay costs ₹8,000 a night.", "Cool in December."),
    ("Rs. 5,000 for two. Toy train rides.", "Toy train rides."),
    ("Rs 5000 a day! Snow views.", "Snow views."),
    ("About 9,000 INR per head. Quiet lakes.", "Quiet lakes."),
    ("Short hours of driving. Hers is the best lake view.", "Short hours of driving. Hers is the best lake view."),
    ("Only ₹4,000 per person.", ""),
])
def test_strip_money_drops_sentences_with_amounts(reason, expected):
    assert strip_money(reason) == expected


def test_all_money_reason_falls_back_to_the_description():
    kept, _ = keep_valid_picks([Pick(name="Ooty", reason="Only ₹20k for four.")], [SEARCH], None, None)
    assert kept[0][0].reason == "A test hill station with views."  # OOTY's description, from the data


def test_days_assumption_shown_even_when_the_llm_passes_days(fake_llm, monkeypatch):
    monkeypatch.setattr(destinations_module, "search_destinations", lambda *args: SearchResult(candidates=[OOTY], assumptions=[]))
    replies = iter([
        AIMessage("", tool_calls=[{"name": "search_destinations", "args": {"query": "hills", "group_size": 4, "days": 4},
                                   "id": "1", "type": "tool_call"}]),
        AIMessage("Ooty."),
    ])
    fake_llm(discovery_module, reply=lambda prompt: next(replies),
             structured=lambda prompt: DiscoveryResult(picks=[Pick(name="Ooty", reason="Cool.")]))
    result = discovery({"messages": [HumanMessage("hills")], "request": TripRequest(group_size=4)})
    assert result["messages"][0].content.count("Trip length not given; assumed 4 days.") == 1


def test_keep_valid_picks_strips_money_from_reasons():
    kept, _ = keep_valid_picks([Pick(name="Ooty", reason="Cool in December. Just ₹20k.")], [SEARCH], None, None)
    assert kept[0][0].reason == "Cool in December."


def test_group_rule_names_only_members_that_exist():
    assert "don't mention any" in group_rule(TripRequest(group_size=4))
    assert "don't mention any" in group_rule(TripRequest(members=[Member(label="friend")]))
    seniors = group_rule(TripRequest(members=[Member(label="Dad", age_group="senior", mobility="limited")]))
    assert "seniors" in seniors and "limited mobility" in seniors
    assert "kids" not in seniors and "eaters" not in seniors
    family = group_rule(TripRequest(members=[Member(label="Riya", age_group="child", diet="veg")]))
    assert "kids" in family and "veg eaters" in family and "seniors" not in family


def test_format_reply_shows_travel_cost_when_priced():
    priced = OOTY.model_copy(update={"transport_total_inr": 9_000, "transport_mode": "train"})
    reply = format_reply([(Pick(name="Ooty", reason=""), priced)], [], note=None)
    assert "about ₹20,000 stay + ₹9,000 by train both ways = ₹29,000 for the group*" in reply
    assert "trains/flights are extra" not in reply
    assert "\n   \n" not in reply  # an empty reason gets no line

    long_road = priced.model_copy(update={"transport_road_km": 250})
    reply = format_reply([(Pick(name="Ooty", reason="r"), long_road)], [], note=None)
    assert "by train + 250 km road both ways" in reply


def test_search_results_reads_only_tool_artifacts():
    messages = [HumanMessage("hi"), ToolMessage("{}", tool_call_id="1", artifact=SEARCH), ToolMessage("err", tool_call_id="2")]
    assert search_results(messages) == [SEARCH]


# ---- unit test: the node and graph, with fake LLM and fake search (no network) ----

def test_discovery_node_end_to_end_with_fakes(fake_llm, monkeypatch):
    monkeypatch.setattr(destinations_module, "search_destinations", lambda *args: SEARCH)
    agent_replies = iter([  # iter(): each next() gives the following reply
        AIMessage("", tool_calls=[{"name": "search_destinations", "args": {"query": "hills", "group_size": 4},
                                   "id": "1", "type": "tool_call"}]),
        AIMessage("Ooty and Munnar look best."),
    ])
    fake_llm(
        discovery_module,
        reply=lambda prompt: next(agent_replies),
        structured=lambda prompt: DiscoveryResult(picks=[Pick(name="Ooty", reason="r1"), Pick(name="Atlantis", reason="r2")]),
    )
    result = discovery({"messages": [HumanMessage("hills")], "request": TripRequest(group_size=4, trip_type="hill")})
    assert [c.name for c in result["candidates"]] == ["Ooty"]  # Atlantis was invented: dropped
    assert "1. Ooty" in result["messages"][0].content
    assert "assumed 4 days" in result["messages"][0].content


def test_discovery_restarts_whole_run_on_groq_when_gemini_fails_mid_loop(monkeypatch):
    monkeypatch.setattr(destinations_module, "search_destinations", lambda *args: SEARCH)
    search_call = AIMessage("", tool_calls=[{"name": "search_destinations", "args": {"query": "hills", "group_size": 4},
                                             "id": "1", "type": "tool_call"}])
    gemini_replies = iter([search_call])

    def gemini_reply(prompt):
        reply = next(gemini_replies, None)  # None once the iterator is used up
        if reply is None:  # Gemini's 2nd call, mid-loop: quota gone
            raise ModelRateLimitError("429")
        return reply

    groq_prompts = []
    groq_replies = iter([search_call, AIMessage("Ooty is best.")])

    def groq_reply(prompt):
        groq_prompts.append(list(prompt))
        return next(groq_replies)

    def pick_ooty(prompt):
        return DiscoveryResult(picks=[Pick(name="Ooty", reason="r1")])

    def gemini_final_answer(prompt):
        # The search found places, so the loop stops early (found_places) and Gemini's next call is
        # the structured final answer: that is where the quota runs out now.
        raise ModelRateLimitError("429")

    monkeypatch.setattr(discovery_module, "get_models", lambda kind: {
        "gemini": FakeLLM(reply=gemini_reply, structured=gemini_final_answer),
        "groq": FakeLLM(reply=groq_reply, structured=pick_ooty),
    })
    result = discovery({"messages": [HumanMessage("hills")], "request": TripRequest(group_size=4)})
    assert len(groq_prompts[0]) == 3  # Groq started fresh: system, user message, trip context; nothing from Gemini
    assert [c.name for c in result["candidates"]] == ["Ooty"]


# ---- integration tests: real Gemini + Neon ----

@pytest.mark.integration
def test_hill_station_in_december_then_pick_first():
    graph = build_graph(InMemorySaver(serde=CHECKPOINT_SERDE))
    config = {"configurable": {"thread_id": "discovery-test"}}

    state = graph.invoke({"messages": [HumanMessage("Hill station in December from Delhi, ₹60k for 4 people")]}, config)
    print(state["messages"][-1].text)  # visible with pytest -s: judge the reasons yourself
    assert state["route"] == "discover"
    candidates = state["candidates"]
    assert 3 <= len(candidates) <= 4
    assert all(c.type == "hill" and 12 not in c.avoid_months for c in candidates)
    assert all(c.transport_total_inr is not None for c in candidates)  # origin known: travel priced in code
    assert all(c.estimated_ground_cost_inr + c.transport_total_inr <= 60_000 for c in candidates)

    state = graph.invoke({"messages": [HumanMessage("pehla wala")]}, config)
    assert state["request"].destination.lower() == candidates[0].name.lower()
    assert state["route"] == "clarify"  # planning also needs days and origin
    assert state["asked"][-1] == "days"


def test_pick_info_holds_what_the_reply_says_around_the_picks():
    info = pick_info([(Pick(name="Ooty", reason="r"), OOTY)], ["A", "A", "B"], note="Relaxed the month.")
    assert info == PickInfo(note="Relaxed the month.", footnote=info.footnote, assumptions=["A", "B"])
    assert info.footnote.startswith("* Estimate for stay")  # no transport priced: trains/flights extra
    priced = OOTY.model_copy(update={"transport_total_inr": 9_000, "transport_mode": "train"})
    assert pick_info([(Pick(name="Ooty", reason=""), priced)], [], None).footnote.startswith("* Estimates.")
    assert pick_info([], [], None).footnote is None  # nothing picked: nothing to explain


def test_with_reasons_puts_each_reason_on_its_pick():
    picks = with_reasons([(Pick(name="Ooty", reason="Cool in December."), OOTY), (Pick(name="Munnar", reason=""), MUNNAR)])
    assert [(c.name, c.reason) for c in picks] == [("Ooty", "Cool in December."), ("Munnar", None)]
    assert OOTY.reason is None  # model_copy: the search result itself is unchanged


def test_pick_info_survives_the_checkpointer():
    info = PickInfo(note="n", footnote="f", assumptions=["a"])
    assert CHECKPOINT_SERDE.loads_typed(CHECKPOINT_SERDE.dumps_typed(info)) == info


def test_pick_total_and_breakdown_texts():
    priced = OOTY.model_copy(update={"estimated_ground_cost_inr": 40_000, "transport_total_inr": 5_080,
                                     "transport_mode": "train"})
    assert pick_total_text(priced) == "₹45,080 for the group"
    assert pick_breakdown_text(priced) == "₹40,000 stay + ₹5,080 by train both ways"
    unpriced = OOTY.model_copy(update={"estimated_ground_cost_inr": 40_000})
    assert (pick_total_text(unpriced), pick_breakdown_text(unpriced)) == ("₹40,000 for the group", None)
