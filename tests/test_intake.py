from datetime import date

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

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

class FakeLLM:
    """Stands in for ChatGoogleGenerativeAI: with_structured_output returns `reply_fn` as a Runnable."""
    def __init__(self, reply_fn):
        self.reply_fn = reply_fn

    def with_structured_output(self, schema):
        return RunnableLambda(self.reply_fn)


def use_fake_llm(monkeypatch, reply_fn):
    monkeypatch.setattr(intake_module, "get_llm", lambda kind: FakeLLM(reply_fn))


def test_prompt_carries_previous_request_and_today():
    prompt = build_prompt(TripRequest(destination="Goa"), [HumanMessage("make it 5 days")], date(2026, 12, 1))
    assert '"destination":"Goa"' in prompt[0].content
    assert "Today is 2026-12-01" in prompt[0].content
    assert prompt[1].content == "make it 5 days"


def test_intake_returns_llm_request(monkeypatch):
    use_fake_llm(monkeypatch, lambda prompt: TripRequest(destination="Goa", days=4))
    result = intake({"messages": [HumanMessage("Goa 4 din")]})
    assert result == {"request": TripRequest(destination="Goa", days=4)}


def test_intake_retries_once_then_keeps_previous_request(monkeypatch):
    calls = []

    def always_broken(prompt):
        calls.append(prompt)
        raise OutputParserException("not JSON")

    use_fake_llm(monkeypatch, always_broken)
    previous = TripRequest(destination="Goa")
    result = intake({"messages": [HumanMessage("hmm")], "request": previous})
    assert result == {"request": previous}
    assert len(calls) == 2  # first try + one retry


def test_intake_keeps_previous_when_llm_returns_nothing(monkeypatch):
    use_fake_llm(monkeypatch, lambda prompt: None)
    previous = TripRequest(days=3)
    assert intake({"messages": [HumanMessage("ok")], "request": previous}) == {"request": previous}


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
