import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from yatra.graph.build import CHECKPOINT_SERDE, build_graph
from yatra.graph.nodes import intake as intake_module
from yatra.graph.nodes import planner as planner_module
from yatra.graph.nodes.clarify import QUESTIONS, clarify
from yatra.itinerary import Activity, DayPlan, PlannerDraft
from yatra.language import is_hinglish
from yatra.models import TripRequest

GOA = TripRequest(destination="Goa")  # destination known; group, budget, days, origin missing
ONE_DAY_DRAFT = PlannerDraft(outbound_option_id=None, return_option_id=None, notes=None, days=[
    DayPlan(day=1, title="Beach", activities=[Activity(start="10:00", end="12:00", title="Beach walk", effort="easy", suits=[])]),
])


# ---- unit tests: the Clarify node (plain code, no LLM) ----

def test_asks_every_missing_detail_in_one_message_one_line_each():
    result = clarify({"messages": [HumanMessage("Goa trip")], "request": GOA, "language": "english"})
    text = result["messages"][0].content
    lines = text.splitlines()
    assert lines[0].startswith("A few quick questions")
    assert lines[1:] == [f"- {QUESTIONS['english'][d]}" for d in ("group_size", "budget", "days", "origin")]
    assert result["asked"] == ["group_size", "budget", "days", "origin"]


def test_hinglish_user_gets_hinglish_questions():
    result = clarify({"messages": [HumanMessage("Goa jaana hai")], "request": GOA, "language": "hinglish"})
    assert "- Kitne log ja rahe hain?" in result["messages"][0].content.splitlines()


def test_one_missing_detail_is_one_plain_question():
    known = GOA.model_copy(update={"group_size": 2, "budget_total_inr": 30_000, "days": 3})
    result = clarify({"messages": [HumanMessage("Goa")], "request": known})  # no language yet: English
    assert result["messages"][0].content == "Which city will you be starting from?"


def test_skips_details_already_asked():
    result = clarify({"messages": [HumanMessage("no idea")], "request": GOA, "asked": ["group_size", "budget"]})
    assert result["asked"] == ["group_size", "budget", "days", "origin"]
    assert "How many people" not in result["messages"][0].content


# ---- unit tests: the whole graph over several turns, with fake LLMs (no network) ----

def run_turns(fake_llm, requests: list[TripRequest], messages: list[str]) -> list[dict]:
    """One graph turn per message; Intake returns the next request each turn. Returns the state after each."""
    extracted = iter(requests)
    fake_llm(intake_module, structured=lambda prompt: next(extracted))
    fake_llm(planner_module, structured=lambda prompt: ONE_DAY_DRAFT)
    graph = build_graph(InMemorySaver(serde=CHECKPOINT_SERDE))
    config = {"configurable": {"thread_id": "test"}}
    return [graph.invoke({"messages": [HumanMessage(text)]}, config) for text in messages]


def test_graph_asks_everything_once_then_plans(fake_llm):
    # Intake keeps extracting the same request, as if the user never answers.
    states = run_turns(fake_llm, [GOA, GOA], ["pata nahi", "pata nahi"])
    assert [s["route"] for s in states] == ["clarify", "plan"]  # one question turn, not one per detail
    assert states[-1]["asked"] == ["group_size", "budget", "days", "origin"]


def test_vague_start_asks_all_discover_details_in_english(fake_llm):
    """The live bug: "ask me" got one question per turn, and later a Hinglish one."""
    [state] = run_turns(fake_llm, [TripRequest()], ["ask me"])
    reply = state["messages"][-1].content
    assert state["route"] == "clarify" and state["asked"] == ["group_size", "budget", "trip_type"]
    assert state["language"] == "english" and not is_hinglish(reply)


def test_unknown_destination_is_said_the_turn_it_is_named(fake_llm):
    """Named while questions are still open: the reply is the "no data" one, not another question."""
    named = TripRequest(group_size=2, destination="Atlantis")
    states = run_turns(fake_llm, [TripRequest(), named], ["ask me", "2 of us, Atlantis"])
    assert [s["route"] for s in states] == ["clarify", "unknown"]
    assert states[-1]["messages"][-1].content.startswith("I don't have data on Atlantis yet.")
    assert states[-1]["request"].destination is None  # dropped, so the next turn doesn't stop on it again


def test_old_city_name_is_a_known_destination(fake_llm):
    """The live bug: "Bangalore" got "I don't have data", though Bengaluru is in the dataset."""
    named = TripRequest(group_size=2, budget_total_inr=40_000, destination="Bangalore")
    [state] = run_turns(fake_llm, [named], ["Bangalore for 2, budget 40k"])
    assert state["route"] == "clarify"  # days and origin missing, then it plans Bengaluru
    assert state["asked"] == ["days", "origin"]


# ---- integration test: real Gemini ----

@pytest.mark.integration
def test_real_question_for_missing_detail():
    state = build_graph().invoke({"messages": [HumanMessage("Goa jaana hai, budget 30k")]})
    assert state["route"] == "clarify"
    question = state["messages"][-1].text
    assert question.strip().endswith("?"), question
    print(question)  # visible with pytest -s: judge the wording yourself
