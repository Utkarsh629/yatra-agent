"""Shared test helpers. pytest loads conftest.py automatically; fixtures here need no import."""

import pytest
from langchain_core.runnables import RunnableLambda


class FakeLLM:
    """Stands in for ChatGoogleGenerativeAI.
    structured(prompt): what with_structured_output(...).invoke returns (Intake).
    reply(prompt): what .invoke returns (Clarify, and the tool-calling agent after bind_tools)."""

    def __init__(self, structured=None, reply=None):
        self.structured = structured
        self.reply = reply

    def with_structured_output(self, schema):
        return RunnableLambda(self.structured)  # a Runnable, so .with_retry() works like the real one

    def bind_tools(self, tools):
        return self  # the fake's replies already decide which tools get called

    def invoke(self, prompt):
        return self.reply(prompt)


@pytest.fixture
def fake_llm(monkeypatch):
    """Usage: fake_llm(module, structured=..., reply=...) replaces get_llm inside that module."""
    def install(module, **behaviour):
        monkeypatch.setattr(module, "get_llm", lambda kind: FakeLLM(**behaviour))
    return install
