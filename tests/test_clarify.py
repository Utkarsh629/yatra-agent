import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from yatra.graph.build import CHECKPOINT_SERDE, build_graph
from yatra.graph.nodes import clarify as clarify_module
from yatra.graph.nodes import intake as intake_module
from yatra.graph.nodes import planner as planner_module
from yatra.graph.nodes.clarify import QUESTIONS, clarify
from yatra.itinerary import Activity, DayPlan, PlannerDraft
from yatra.models import TripRequest

GOA = TripRequest(destination="Goa")  # destination known; group, budget, days, origin missing
ONE_DAY_DRAFT = PlannerDraft(outbound_option_id=None, return_option_id=None, notes=None, days=[
    DayPlan(day=1, title="Beach", activities=[Activity(start="10:00", end="12:00", title="Beach walk", effort="easy", suits=[])]),
])


def gemini3_reply(text: str) -> AIMessage:
    # Gemini 3 replies arrive as a list of content blocks, not a plain string.
    return AIMessage(content=[{"type": "text", "text": text}])


# ---- unit tests: the Clarify node, with a fake LLM (no network) ----

def test_asks_first_missing_detail_as_plain_text(fake_llm):
    prompts = []

    def reply(prompt):
        prompts.append(prompt)
        return gemini3_reply("  Kitne log ja rahe hain?  ")

    fake_llm(clarify_module, reply=reply)
    result = clarify({"messages": [HumanMessage("Goa jaana hai")], "request": GOA})
    assert result["messages"][0].content == "Kitne log ja rahe hain?"
    assert result["asked"] == ["group_size"]
    assert QUESTIONS["group_size"] in prompts[0][0].content


def test_skips_details_already_asked(fake_llm):
    fake_llm(clarify_module, reply=lambda prompt: gemini3_reply("Budget kitna hai?"))
    result = clarify({"messages": [HumanMessage("pata nahi")], "request": GOA, "asked": ["group_size"]})
    assert result["asked"] == ["group_size", "budget"]


def test_llm_failure_uses_fixed_question(fake_llm):
    def broken(prompt):
        raise RuntimeError("429 quota exceeded")

    fake_llm(clarify_module, reply=broken)
    result = clarify({"messages": [HumanMessage("Goa jaana hai")], "request": GOA})
    assert result["messages"][0].content == QUESTIONS["group_size"]


def test_empty_reply_uses_fixed_question(fake_llm):
    fake_llm(clarify_module, reply=lambda prompt: gemini3_reply("   "))
    result = clarify({"messages": [HumanMessage("Goa jaana hai")], "request": GOA})
    assert result["messages"][0].content == QUESTIONS["group_size"]


# ---- unit tests: the whole graph over several turns, with fake LLMs (no network) ----

def test_graph_asks_each_detail_once_then_plans(fake_llm):
    # Intake keeps extracting the same request, as if the user never answers.
    fake_llm(intake_module, structured=lambda prompt: GOA)
    fake_llm(clarify_module, reply=lambda prompt: gemini3_reply("A question?"))
    # The 5th turn reaches the Planner: a fake one, which writes a one-day plan without tools (no origin).
    fake_llm(planner_module, structured=lambda prompt: ONE_DAY_DRAFT)
    graph = build_graph(InMemorySaver(serde=CHECKPOINT_SERDE))
    config = {"configurable": {"thread_id": "test"}}

    routes = []
    for _ in range(5):
        state = graph.invoke({"messages": [HumanMessage("pata nahi")]}, config)
        routes.append(state["route"])
    # 4 details missing for a plan: each asked once, then the graph moves on.
    assert routes == ["clarify", "clarify", "clarify", "clarify", "plan"]
    assert state["asked"] == ["group_size", "budget", "days", "origin"]
    assert len(state["messages"]) == 10  # 5 user turns + 4 questions + the plan, kept by the checkpointer


# ---- integration test: real Gemini ----

@pytest.mark.integration
def test_real_question_for_missing_detail():
    state = build_graph().invoke({"messages": [HumanMessage("Goa jaana hai, budget 30k")]})
    assert state["route"] == "clarify"
    question = state["messages"][-1].text
    assert question.strip().endswith("?"), question
    print(question)  # visible with pytest -s: judge the wording yourself
