"""The graph's Gemini path, as production reaches it: LLM_PROVIDER=groq-first, Groq out of quota, Gemini answers.

Only the two network calls are faked (the groq SDK's create, google-genai's generate_content). Everything between
runs for real: get_models, per-call and whole-run fallback, the tool loop, and ChatGoogleGenerativeAI's own request
building and response parsing. So a schema, tool or message change that only Gemini's client rejects fails here,
not first in production."""

import json

import groq
import httpx
import pytest
from google.genai import errors as genai_errors
from google.genai import models as genai_models
from google.genai import types
from groq.resources.chat import completions as groq_completions
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from yatra.graph.build import CHECKPOINT_SERDE, build_graph
from yatra.llm import LITE_NOTE
from yatra.tools import destinations as destinations_module
from yatra.tools.destinations import Candidate, SearchResult

OOTY = Candidate(
    name="Ooty", state="Tamil Nadu", type="hill", best_months=[4], avoid_months=[], cost_per_person_per_day_inr=1_000,
    description="A hill station with tea gardens.", lat=11.4, lon=76.7, airport_km=None, station_km=None,
    estimated_ground_cost_inr=20_000, unsure=[],
)


def gemini_reply(part: types.Part) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[part]), finish_reason="STOP")],
        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=10, candidates_token_count=5),
    )


class GeminiServer:
    def __init__(self):
        self.requests: list[tuple[str, types.GenerateContentConfig]] = []  # (model, config) per call
        self.busy: set[str] = set()  # models that answer 503 "high demand", as Flash did in production


@pytest.fixture
def groq_first_with_groq_out_of_quota(monkeypatch) -> GeminiServer:
    for name, value in {"LLM_PROVIDER": "groq-first", "LLM_CACHE": "false", "GOOGLE_API_KEY": "test-value",
                        "GROQ_API_KEY": "test-value", "GROQ_MODEL": "openai/gpt-oss-120b",
                        "GEMINI_FLASH_MODEL": "gemini-flash-test", "GEMINI_LITE_MODEL": "gemini-lite-test"}.items():
        monkeypatch.setenv(name, value)

    def groq_429(self, *args, **kwargs):
        response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))
        raise groq.RateLimitError("Rate limit reached ... tokens per day (TPD)", response=response, body=None)

    server = GeminiServer()

    def gemini(self, *, model, contents, config=None):
        server.requests.append((model, config))
        if model in server.busy:
            raise genai_errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}})
        # Dispatch on the request's shape (prompts mention field names too, so text matching misleads).
        schema = json.dumps(config.response_json_schema or (config.response_schema and config.response_schema.model_dump(
            exclude_none=True)) or {}, default=str)
        if config.tools:  # Discovery's tool loop
            assert not schema.strip("{}"), "Gemini got tools and a response schema in one request"
            return gemini_reply(types.Part(function_call=types.FunctionCall(
                name="search_destinations", args={"query": "hill station", "group_size": 3})))
        if "picks" in schema:  # Discovery's final, structured answer
            return gemini_reply(types.Part(text=json.dumps({"picks": [{"name": "Ooty", "reason": "Cool tea hills."}]})))
        if "budget_total_inr" in schema:  # Intake
            return gemini_reply(types.Part(text=json.dumps(
                {"origin": "Chennai", "trip_type": "hill", "days": 7, "group_size": 3, "budget_total_inr": 80_000})))
        raise AssertionError(f"unexpected Gemini request: {config}")

    monkeypatch.setattr(groq_completions.Completions, "create", groq_429)
    monkeypatch.setattr(genai_models.Models, "generate_content", gemini)
    monkeypatch.setattr(destinations_module, "search_destinations", lambda *args: SearchResult(candidates=[OOTY], assumptions=[]))
    return server


MESSAGE = "Hill from Chennai, 7 days, 3 people, 80000 budget"  # the production turn that failed


def discover(text: str) -> dict:
    graph = build_graph(InMemorySaver(serde=CHECKPOINT_SERDE))
    return graph.invoke({"messages": [HumanMessage(text)]}, {"configurable": {"thread_id": "t"}})


def test_discover_turn_completes_on_gemini_when_groq_is_out_of_quota(groq_first_with_groq_out_of_quota, caplog):
    state = discover(MESSAGE)

    assert [c.name for c in state["candidates"]] == ["Ooty"]
    assert state["messages"][-1].content.startswith("Here are 1 options")
    models = [model for model, _ in groq_first_with_groq_out_of_quota.requests]
    assert models == ["gemini-lite-test", "gemini-flash-test", "gemini-flash-test"]  # Intake, tool call, final answer
    assert "Agent run on groq failed; restarting on the next provider" in caplog.text  # Discovery's whole-run fallback
    assert LITE_NOTE not in state["pick_info"].assumptions


def test_discover_turn_falls_back_to_flash_lite_when_flash_is_busy(groq_first_with_groq_out_of_quota):
    """The production failure: Groq out of quota and Flash 503 "high demand". Flash-Lite now answers."""
    server = groq_first_with_groq_out_of_quota
    server.busy.add("gemini-flash-test")
    state = discover(MESSAGE)

    assert [c.name for c in state["candidates"]] == ["Ooty"]
    # Intake (lite), Flash's 503 (its retries happen in the SDK's HTTP layer, below this fake), then the agent run
    # restarted on Flash-Lite: tool call, final answer
    assert [model for model, _ in server.requests] == [
        "gemini-lite-test", "gemini-flash-test", "gemini-lite-test", "gemini-lite-test"]
    lite_note = "Made with a lighter model because our main AI is busy."  # the same line as on plans (test_critic_loop)
    assert lite_note in state["pick_info"].assumptions
    assert f"- {lite_note}" in state["messages"][-1].content  # the chat text lists it with the other assumptions
