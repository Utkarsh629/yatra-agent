"""Shared test helpers. pytest loads conftest.py automatically; fixtures here need no import."""

import groq
import httpx
import pytest
from langchain_core.runnables import RunnableLambda
from langsmith import utils as langsmith_utils


class FakeLLM:
    """Stands in for ChatGoogleGenerativeAI.
    structured(prompt): what with_structured_output(...).invoke returns (Intake).
    reply(prompt): what .invoke returns (Clarify, and the tool-calling agent after bind_tools)."""

    def __init__(self, structured=None, reply=None):
        self.structured = structured
        self.reply = reply

    def with_structured_output(self, schema, **options):  # options: e.g. Groq's method/strict, ignored
        return RunnableLambda(self.structured)  # a Runnable, so .with_retry() works like the real one

    def bind_tools(self, tools):
        return self  # the fake's replies already decide which tools get called

    def invoke(self, prompt):
        return self.reply(prompt)


@pytest.fixture(autouse=True)  # autouse: applies to every test without being named
def no_real_llm_in_unit_tests(request, monkeypatch):
    """Unit tests run without API keys, so a test that reaches a real model by mistake fails at once
    ("Missing setting ...") instead of silently spending Gemini/Groq quota. They also never send
    LangSmith traces. Integration tests keep their keys and the tracing setting from .env."""
    if request.node.get_closest_marker("integration") is None:
        for key in ("GOOGLE_API_KEY", "GROQ_API_KEY"):
            monkeypatch.setenv(key, "")  # require() treats empty as missing
        monkeypatch.setenv("LANGSMITH_TRACING", "false")
        # LangSmith checks the older *_TRACING_V2 names first; remove them so they can't override.
        for key in ("LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
            monkeypatch.delenv(key, raising=False)
    # LangSmith caches env reads (lru_cache), so clear it before and after: each test sees its own settings.
    langsmith_utils.get_env_var.cache_clear()
    yield  # the test runs here; monkeypatch restores the environment afterwards
    langsmith_utils.get_env_var.cache_clear()


@pytest.fixture
def fake_llm(monkeypatch):
    """Usage: fake_llm(module, structured=..., reply=...) replaces get_llm, get_structured and
    get_models inside that module. raising=False: a module imports only the ones it uses."""
    def install(module, **behaviour):
        fake = FakeLLM(**behaviour)
        monkeypatch.setattr(module, "get_llm", lambda kind: fake, raising=False)
        monkeypatch.setattr(module, "get_structured", lambda kind, schema: fake.with_structured_output(schema), raising=False)
        monkeypatch.setattr(module, "get_models", lambda kind: {"fake": fake}, raising=False)
    return install


def groq_bad_request(code: str) -> groq.BadRequestError:
    """A real Groq 400 error, shaped like the one the API sends (the code sits inside the message)."""
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))
    message = f"Error code: 400 - {{'error': {{'message': 'failed', 'type': 'invalid_request_error', 'code': '{code}'}}}}"
    return groq.BadRequestError(message, response=response, body={"error": {"code": code}})
