import pytest
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from tests.conftest import FakeLLM
from tests.test_llm import GEMINI_400, GEMINI_503
from pydantic import BaseModel

from yatra.agents import run_tool_agent, run_with_fallback


class Answer(BaseModel):
    total: int


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@tool
def broken(x: int) -> int:
    """Always fails."""
    raise RuntimeError("database down")


class ScriptedLLM:
    """Replies from a fixed list, one per call, and records what it was sent."""
    def __init__(self, replies: list[AIMessage]):
        self.replies = list(replies)
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        return self.replies.pop(0)


def call(name: str, args: dict, call_id: str) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def tool_messages(messages):
    return [m for m in messages if isinstance(m, ToolMessage)]


def test_answer_without_tools_stops_after_one_call():
    llm = ScriptedLLM([AIMessage("done")])
    messages = run_tool_agent(llm, [add], [HumanMessage("hi")], max_tool_calls=3)
    assert [m.content for m in messages] == ["hi", "done"]
    assert llm.calls == 1


def test_tool_result_goes_back_to_model():
    llm = ScriptedLLM([AIMessage("", tool_calls=[call("add", {"a": 1, "b": 2}, "1")]), AIMessage("it's 3")])
    messages = run_tool_agent(llm, [add], [HumanMessage("1+2?")], max_tool_calls=3)
    assert tool_messages(messages)[0].content == "3"
    assert tool_messages(messages)[0].tool_call_id == "1"
    assert messages[-1].content == "it's 3"


def test_stops_at_the_cap_even_if_model_keeps_calling():
    llm = ScriptedLLM([AIMessage("", tool_calls=[call("add", {"a": 1, "b": 1}, str(i))]) for i in range(10)])
    messages = run_tool_agent(llm, [add], [HumanMessage("loop")], max_tool_calls=3)
    assert llm.calls == 3
    assert len(tool_messages(messages)) == 3
    assert all(m.status == "success" for m in tool_messages(messages))


def test_calls_over_the_cap_in_one_reply_get_an_error_answer():
    llm = ScriptedLLM([AIMessage("", tool_calls=[call("add", {"a": 1, "b": 1}, "1"), call("add", {"a": 2, "b": 2}, "2")])])
    messages = run_tool_agent(llm, [add], [HumanMessage("two at once")], max_tool_calls=1)
    first, second = tool_messages(messages)
    assert first.status == "success" and second.status == "error"
    assert second.tool_call_id == "2"  # every tool call still gets an answer


def test_tool_failures_become_error_messages():
    llm = ScriptedLLM([
        AIMessage("", tool_calls=[
            call("broken", {"x": 1}, "1"),          # tool raises
            call("nope", {}, "2"),                  # unknown tool
            call("add", {"a": "not a number"}, "3"),  # invalid arguments
        ]),
        AIMessage("sorry, tools failed"),
    ])
    # Failed calls count toward the cap too (else bad arguments could loop forever), so leave room for 4.
    messages = run_tool_agent(llm, [add, broken], [HumanMessage("try")], max_tool_calls=4)
    results = tool_messages(messages)
    assert [m.status for m in results] == ["error", "error", "error"]
    assert "database down" in results[0].content
    assert "Unknown tool" in results[1].content
    assert messages[-1].content == "sorry, tools failed"  # the model got to respond


def test_callers_list_is_not_changed():
    original = [HumanMessage("hi")]
    run_tool_agent(ScriptedLLM([AIMessage("done")]), [add], original, max_tool_calls=3)
    assert len(original) == 1


# ---- run_with_fallback ----

def test_fallback_restarts_on_next_provider():
    seen = []

    def run(provider, llm):
        seen.append(provider)
        if provider == "gemini":
            raise ModelRateLimitError("429")
        return "done on groq"

    assert run_with_fallback({"gemini": None, "groq": None}, run) == "done on groq"
    assert seen == ["gemini", "groq"]


def test_fallback_logs_one_warning_line_and_traceback_only_at_debug(caplog):
    def run(provider, llm):
        if provider == "gemini":
            raise ModelRateLimitError("429 quota exceeded\n...long provider details...")
        return "ok"

    caplog.set_level("DEBUG", logger="yatra.agents")
    run_with_fallback({"gemini": None, "groq": None}, run)
    warning = next(r for r in caplog.records if r.levelname == "WARNING")
    assert warning.exc_info is None and "\n" not in warning.getMessage()
    assert "ModelRateLimitError: 429 quota exceeded" in warning.getMessage()
    assert any(r.levelname == "DEBUG" and r.exc_info for r in caplog.records)


def test_fallback_surfaces_other_errors_at_once():
    seen = []

    def run(provider, llm):
        seen.append(provider)
        raise ValueError("bad request: a bug in our setup")

    with pytest.raises(ValueError):
        run_with_fallback({"gemini": None, "groq": None}, run)
    assert seen == ["gemini"]  # never tried Groq: a fallback would hide the bug


def test_fallback_raises_when_last_provider_fails():
    def run(provider, llm):
        raise ModelRateLimitError("429")

    with pytest.raises(ModelRateLimitError):
        run_with_fallback({"gemini": None, "groq": None}, run)


# ---- enough(): stop the loop once the results suffice ----

def test_enough_stops_without_an_extra_model_call():
    replies = iter([AIMessage("", tool_calls=[{"name": "add", "args": {"a": 1, "b": 2}, "id": "1", "type": "tool_call"}])])
    llm = FakeLLM(reply=lambda prompt: next(replies))  # a 2nd call would raise StopIteration
    got_a_result = lambda messages: any(isinstance(m, ToolMessage) for m in messages)
    messages = run_tool_agent(llm, [add], [HumanMessage("1+2?")], max_tool_calls=3, enough=got_a_result)
    assert messages[-1].content == "3"  # ended on the tool result: no "done" turn


def test_planner_searches_in_code_what_the_model_missed_or_got_wrong():
    from yatra.graph.nodes.planner import missing_searches
    from yatra.tools.transport import search_flights_tool, search_trains_tool

    tools = [search_trains_tool, search_flights_tool]
    trains = ToolMessage("{}", tool_call_id="1", name="search_trains", status="success")
    failed_flights = ToolMessage("Tool error", tool_call_id="2", name="search_flights", status="error")
    assert [name for name, _, _ in missing_searches(tools, [trains], "Delhi", "Goa")] == ["search_flights"]
    # an error answer (e.g. a station name as the destination) is searched again, with the right names
    [(name, content, result)] = missing_searches(tools, [trains, failed_flights], "Delhi", "Goa")
    assert name == "search_flights" and result.options and all(o.mode == "flight" for o in result.options)
    assert missing_searches(tools, [trains, ToolMessage("{}", tool_call_id="3", name="search_flights")], "Delhi", "Shimla") == []


def test_complete_adds_messages_before_the_final_answer():
    from yatra.agents import run_agent_to_schema
    replies = iter([AIMessage("", tool_calls=[{"name": "add", "args": {"a": 1, "b": 2}, "id": "1", "type": "tool_call"}])])
    finals = []
    llm = FakeLLM(reply=lambda prompt: next(replies), structured=lambda prompt: finals.append(prompt) or Answer(total=3))
    conversation, answer = run_agent_to_schema(
        "fake", llm, [add], [HumanMessage("1+2?")], 3, Answer, "Answer now.",
        enough=lambda messages: True, complete=lambda messages: [HumanMessage("extra facts")],
    )
    assert answer == Answer(total=3)
    assert [m.content for m in finals[0][-3:]] == ["3", "extra facts", "Answer now."]  # one round, then the extras


def test_fallback_restarts_on_gemini_503():
    seen = []

    def run(provider, llm):
        seen.append(provider)
        if provider == "gemini":
            raise GEMINI_503
        return "done on groq"

    assert run_with_fallback({"gemini": None, "groq": None}, run) == "done on groq"
    assert seen == ["gemini", "groq"]


def test_fallback_surfaces_gemini_400_at_once():
    seen = []

    def run(provider, llm):
        seen.append(provider)
        raise GEMINI_400

    with pytest.raises(type(GEMINI_400)):
        run_with_fallback({"gemini": None, "groq": None}, run)
    assert seen == ["gemini"]
