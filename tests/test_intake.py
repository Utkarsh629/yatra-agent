from datetime import date

import groq
import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from tests.conftest import groq_bad_request
from yatra.graph.nodes import intake as intake_module
from yatra.graph.nodes.intake import build_prompt, intake
from yatra.models import Member, TripRequest


# ---- unit tests: TripRequest (no network) ----

def test_total_budget_prefers_stated_total():
    assert TripRequest(budget_total_inr=30_000, budget_per_person_inr=5_000, group_size=4).total_budget() == 30_000


def test_total_budget_multiplies_per_person_by_group_size():
    assert TripRequest(budget_per_person_inr=15_000, group_size=4).total_budget() == 60_000


def test_total_budget_falls_back_to_member_count():
    members = [Member(label="Dad", age_group="senior"), Member(label="me")]
    assert TripRequest(budget_per_person_inr=10_000, members=members).total_budget() == 20_000


def test_total_budget_unknown_without_group_or_budget():
    assert TripRequest(budget_per_person_inr=10_000).total_budget() is None
    assert TripRequest(group_size=4).total_budget() is None


@pytest.mark.parametrize("bad", [{"month": 13}, {"days": 0}, {"group_size": 0}, {"budget_total_inr": -5}])
def test_invalid_request_rejected(bad):
    with pytest.raises(ValidationError):
        TripRequest.model_validate(bad)


# ---- unit tests: the node, with a fake LLM (no network) ----

def test_prompt_carries_previous_request_and_today():
    prompt = build_prompt(TripRequest(destination="Goa"), [HumanMessage("make it 5 days")], date(2026, 12, 1))
    assert '"destination":"Goa"' in prompt[-1].content  # this turn's context goes last (prompt caching)
    assert "Today is 2026-12-01" in prompt[-1].content
    assert prompt[1].content == "make it 5 days"


@pytest.mark.parametrize("messages, language", [
    (["ask me"], "english"),
    (["Ooty jaana hai 4 din"], "hinglish"),
    (["Goa jaana hai", "4"], "hinglish"),  # a bare answer keeps the language decided earlier
    (["Plan a trip for us", "Bangalore"], "english"),  # the live bug: English in got a Hinglish question
    (["पहाड़ जाना है"], "hinglish"),
])
def test_intake_decides_the_reply_language_in_code(fake_llm, messages, language):
    fake_llm(intake_module, structured=lambda prompt: TripRequest())
    history = [m for text in messages for m in (HumanMessage(text), AIMessage("A question?"))][:-1]
    assert intake({"messages": history})["language"] == language


def test_intake_returns_llm_request(fake_llm):
    fake_llm(intake_module, structured=lambda prompt: TripRequest(destination="Goa", days=4))
    result = intake({"messages": [HumanMessage("Goa 4 din")]})
    assert result["request"] == TripRequest(destination="Goa", days=4)


def test_intake_retries_once_then_keeps_previous_request(fake_llm):
    calls = []

    def always_broken(prompt):
        calls.append(prompt)
        raise OutputParserException("not JSON")

    fake_llm(intake_module, structured=always_broken)
    previous = TripRequest(destination="Goa")
    result = intake({"messages": [HumanMessage("hmm")], "request": previous})
    assert result["request"] == previous
    assert len(calls) == 2  # first try + one retry


def test_intake_retries_groq_tool_use_failed(fake_llm):
    replies = iter([groq_bad_request("tool_use_failed"), TripRequest(destination="Goa")])

    def flaky(prompt):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    fake_llm(intake_module, structured=flaky)
    assert intake({"messages": [HumanMessage("Goa")]})["request"] == TripRequest(destination="Goa")


def test_intake_surfaces_other_bad_requests(fake_llm):
    def bad_request(prompt):
        raise groq_bad_request("invalid_api_key_format")

    fake_llm(intake_module, structured=bad_request)
    with pytest.raises(groq.BadRequestError):  # a real setup bug: don't hide it behind "keep previous"
        intake({"messages": [HumanMessage("Goa")]})


def test_intake_keeps_previous_when_llm_returns_nothing(fake_llm):
    fake_llm(intake_module, structured=lambda prompt: None)
    previous = TripRequest(days=3)
    assert intake({"messages": [HumanMessage("ok")], "request": previous})["request"] == previous


# ---- integration tests: real Gemini ----

def run_turns(*turns: str) -> TripRequest:
    state = {"messages": []}
    for turn in turns:
        state["messages"].append(HumanMessage(turn))
        state.update(intake(state))
    return state["request"]


@pytest.mark.integration
def test_hinglish_extraction():
    request = run_turns("Goa jaana hai 4 din, budget 30k")
    assert "goa" in request.destination.lower()
    assert request.days == 4
    assert request.total_budget() == 30_000


@pytest.mark.integration
def test_per_head_budget_and_preferences():
    request = run_turns("Shimla trip for 4 friends in December, 15k per head, train only")
    assert request.budget_per_person_inr == 15_000
    assert request.group_size == 4
    assert request.month == 12
    assert request.transport == "train"
    assert request.total_budget() == 60_000


@pytest.mark.integration
def test_members_with_needs():
    request = run_turns("Family trip from Delhi: me, my wife, our 8 year old son and Dad who can't walk much. All veg.")
    dad = [m for m in request.members if m.mobility == "limited"]
    assert len(dad) == 1 and dad[0].age_group == "senior"
    assert any(m.age_group == "child" for m in request.members)
    assert all(m.diet in ("veg", "jain") for m in request.members)


@pytest.mark.integration
def test_follow_up_turn_updates_and_keeps_fields():
    request = run_turns("Goa jaana hai 4 din, budget 30k", "actually make it 5 days")
    assert request.days == 5
    assert "goa" in request.destination.lower()
    assert request.total_budget() == 30_000


# ---- the days backstop: a trip length the user gave in any turn is never lost ----

def chat(*turns: str) -> list:
    """Alternating assistant/user turns, assistant first ("" skips a turn)."""
    return [(AIMessage if i % 2 == 0 else HumanMessage)(t) for i, t in enumerate(turns) if t]


@pytest.mark.parametrize("messages, days", [
    # The live thread: questions asked one per turn, "4" sent twice, Flash-Lite dropped it both times.
    (chat("How many people are traveling?", "1", "What's your budget?", "7000",
          "How many days do you plan to spend in Bangalore?", "4") + [HumanMessage("4")]
     + chat("Which city will you be starting from?", "chennai"), 4),
    (chat("", "Goa, 5 days please", "How many people are travelling?", "2"), 5),
    (chat("", "Ooty jaana hai 3 din", "Kitne log?", "4"), 3),
    (chat("", "4-day trip to Goa", "", "", "", "actually make it 6 days"), 6),  # the latest wins
    (chat("A few quick questions:\n- How many people are travelling?\n- How many days is the trip?", "4"), None),  # ambiguous
    (chat("How many people are travelling?", "4"), None),  # a number answering another question
    (chat("How many days is the trip?", "45"), None),  # outside TripRequest's bounds
    (chat("", "Goa for a week"), 7),
    (chat("", "one week in Manali"), 7),
    (chat("How many days is the trip?", "1 week"), 7),
    (chat("", "Ooty ek hafta ke liye"), 7),
    (chat("", "a weekend in Lonavala"), 2),
    (chat("", "weekend trip, 3 days"), 3),  # a number of days wins over "weekend"
    (chat("", "we leave in a week"), None),  # when they leave, not how long
    (chat("", "next week, somewhere cool"), None),
    (chat("", "2 weeks in Kerala"), 14),
    (chat("How many days is the trip?", "3 weeks"), 21),
    (chat("", "5 weeks across the north"), 30),  # capped at TripRequest's 30
    (chat("", "we leave in 2 weeks"), None),
])
def test_days_from_chat(messages, days):
    assert intake_module.days_from_chat(messages) == days


def test_intake_keeps_days_the_llm_dropped(fake_llm):
    fake_llm(intake_module, structured=lambda prompt: TripRequest(origin="Chennai", destination="Bangalore"))
    state = {"request": TripRequest(destination="Bangalore"),
             "messages": chat("How many days is the trip?", "4", "Which city will you be starting from?", "chennai")}
    assert intake(state)["request"].days == 4


def test_intake_respects_days_taken_back(fake_llm):
    """The LLM cleared days the request held: the user took them back, so the backstop doesn't refill them."""
    fake_llm(intake_module, structured=lambda prompt: TripRequest(destination="Goa"))
    state = {"request": TripRequest(destination="Goa", days=4), "messages": chat("", "Goa 4 days", "", "not sure about days yet")}
    assert intake(state)["request"].days is None
