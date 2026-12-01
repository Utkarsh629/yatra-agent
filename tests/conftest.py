"""Shared test helpers. pytest loads conftest.py automatically; fixtures here need no import."""

import groq
import httpx
import pytest
from langchain_core.runnables import RunnableLambda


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
