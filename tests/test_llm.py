import logging

import pytest
from langchain_core.exceptions import ModelRateLimitError, OutputParserException
from langchain_core.runnables import RunnableLambda
from langchain_google_genai.chat_models import GoogleAPIError, GoogleInvalidRequestError

from tests.conftest import BAD_REPLY_ERRORS, GROQ_DOWN_ERRORS, FakeLLM, groq_bad_request
from yatra import llm as llm_module
from yatra.agents import run_with_fallback
from yatra.llm import (
    document_text, embed_in_chunks, get_llm, get_models, get_structured, is_bad_generation, log_failure, query_text, structured,
)
from yatra.models import TripRequest


def test_embedding_text_formats():
    # Exact formats from the Gemini docs; docs and queries must stay consistent.
    assert document_text("Ooty", "Hill station") == "title: Ooty | text: Hill station"
    assert query_text("hills in December") == "task: search result | query: hills in December"


# ---- provider fallback (no network: building a model doesn't call the API) ----

@pytest.fixture
def fake_keys(monkeypatch):
    for name in ("GOOGLE_API_KEY", "GROQ_API_KEY", "GEMINI_FLASH_MODEL"):
        monkeypatch.setenv(name, "test-value")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")


def fail(error: Exception):
    def raise_it(prompt):
        raise error
    return RunnableLambda(raise_it)


def test_gemini_first_then_groq(fake_keys, monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    models = get_models("flash")
    assert list(models) == ["gemini", "groq"]
    assert models["gemini"].max_retries == 2


def test_llm_provider_groq_first_falls_back_to_gemini_then_lite_for_agents(fake_keys, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq-first")
    monkeypatch.setenv("GEMINI_LITE_MODEL", "gemini-lite-test")
    agents = get_models("flash")
    assert list(agents) == ["groq", "gemini", "gemini-lite"]  # Flash-Lite only as the agents' last resort
    assert agents["gemini"].model != agents["gemini-lite"].model == "gemini-lite-test"
    assert list(get_models("lite")) == ["groq", "gemini"]  # lite calls already use Lite on Gemini


def test_llm_provider_groq_skips_gemini(fake_keys, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert list(get_models("flash")) == ["groq"]


def test_unknown_provider_rejected(fake_keys, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(RuntimeError, match="LLM_PROVIDER"):
        get_models("flash")


def test_rate_limit_falls_back_to_groq(monkeypatch):
    monkeypatch.setattr(llm_module, "get_models", lambda kind: {
        "gemini": fail(ModelRateLimitError("429")), "groq": RunnableLambda(lambda prompt: "from groq"),
    })
    assert get_llm("lite").invoke("hi") == "from groq"


def test_groq_model_without_strict_mode_rejected(fake_keys, monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")  # tool calling, but no strict mode
    with pytest.raises(RuntimeError, match="GROQ_MODEL='llama-3.3-70b-versatile'"):
        get_models("flash")


def test_groq_structured_output_uses_strict_json_schema(fake_keys):
    groq_model = get_models("flash")["groq"]
    request_format = structured("groq", groq_model, TripRequest).first.kwargs["response_format"]
    assert request_format["type"] == "json_schema"
    assert request_format["json_schema"]["strict"] is True


# ---- groq-first (production): Groq unavailable -> Gemini; a bad reply never switches provider ----

def raises(error: Exception):
    def raise_it(*args):
        raise error
    return raise_it


def assert_falls_back_through_every_path(monkeypatch, error: Exception) -> None:
    """Per call (get_llm: Intake, Clarify), structured (get_structured), and whole run (run_with_fallback: agents)."""
    monkeypatch.setattr(llm_module, "get_models", lambda kind: {
        "groq": fail(error), "gemini": RunnableLambda(lambda prompt: "from gemini"),
    })
    assert get_llm("lite").invoke("hi") == "from gemini"
    monkeypatch.setattr(llm_module, "get_models", lambda kind: {
        "groq": FakeLLM(structured=raises(error)), "gemini": FakeLLM(structured=lambda prompt: TripRequest(destination="Goa")),
    })
    assert get_structured("lite", TripRequest).invoke("hi") == TripRequest(destination="Goa")
    run = lambda provider, llm: raises(error)() if provider == "groq" else "done on gemini"
    assert run_with_fallback({"groq": None, "gemini": None}, run) == "done on gemini"


@pytest.mark.parametrize("error", GROQ_DOWN_ERRORS, ids=lambda e: type(e).__name__)
def test_groq_first_falls_back_to_gemini_when_groq_is_down(monkeypatch, error):
    assert_falls_back_through_every_path(monkeypatch, error)


@pytest.mark.parametrize("error", BAD_REPLY_ERRORS, ids=lambda e: type(e).__name__)
def test_bad_model_reply_does_not_switch_provider(monkeypatch, error):
    gemini_calls = []
    gemini = lambda prompt: gemini_calls.append(prompt)
    monkeypatch.setattr(llm_module, "get_models", lambda kind: {"groq": fail(error), "gemini": RunnableLambda(gemini)})
    with pytest.raises(type(error)):
        get_llm("lite").invoke("hi")
    monkeypatch.setattr(llm_module, "get_models", lambda kind: {
        "groq": FakeLLM(structured=raises(error)), "gemini": FakeLLM(structured=gemini),
    })
    with pytest.raises(type(error)):
        get_structured("lite", TripRequest).invoke("hi")
    with pytest.raises(type(error)):
        run_with_fallback({"groq": None, "gemini": None},
                          lambda provider, llm: raises(error)() if provider == "groq" else gemini("run"))
    assert gemini_calls == []  # retried with feedback by the caller, never handed to another model


def test_structured_output_falls_back_to_groq(monkeypatch):
    def rate_limited(prompt):
        raise ModelRateLimitError("429")

    monkeypatch.setattr(llm_module, "get_models", lambda kind: {
        "gemini": FakeLLM(structured=rate_limited),
        "groq": FakeLLM(structured=lambda prompt: TripRequest(destination="Goa")),
    })
    assert get_structured("lite", TripRequest).invoke("hi") == TripRequest(destination="Goa")


@pytest.mark.parametrize("error, retry", [
    (OutputParserException("not JSON"), True),
    (groq_bad_request("tool_use_failed"), True),
    (groq_bad_request("json_validate_failed"), True),
    (groq_bad_request("model_not_found"), False),  # our setup is wrong: retrying won't help
    (ValueError("bug"), False),
])
def test_is_bad_generation(error, retry):
    assert is_bad_generation(error) is retry


def test_other_errors_do_not_fall_back(monkeypatch):
    monkeypatch.setattr(llm_module, "get_models", lambda kind: {
        "gemini": fail(ValueError("bad request")), "groq": RunnableLambda(lambda prompt: "from groq"),
    })
    with pytest.raises(ValueError):
        get_llm("lite").invoke("hi")


@pytest.mark.parametrize("error, shown", [
    (RuntimeError("429 quota exceeded\nlong details"), "(RuntimeError: 429 quota exceeded)"),
    (RuntimeError(""), "(RuntimeError: )"),  # an empty message must not crash the logging
])
def test_log_failure_is_one_line_with_traceback_only_at_debug(caplog, error, shown):
    caplog.set_level("DEBUG", logger="test")
    log_failure(logging.getLogger("test"), "Review failed", error)
    warning, debug = caplog.records
    assert warning.levelname == "WARNING" and warning.exc_info is None
    assert warning.getMessage() == f"Review failed {shown}"
    assert debug.levelname == "DEBUG" and debug.exc_info is not None


# The classes langchain-google-genai really raises: ServerError (5xx) -> GoogleAPIError, 400 -> GoogleInvalidRequestError.
GEMINI_503 = GoogleAPIError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}})
GEMINI_400 = GoogleInvalidRequestError("400 FAILED_PRECONDITION: User location is not supported")


def test_gemini_503_falls_back_to_groq(monkeypatch):
    monkeypatch.setattr(llm_module, "get_models", lambda kind: {
        "gemini": fail(GEMINI_503), "groq": RunnableLambda(lambda prompt: "from groq"),
    })
    assert get_llm("lite").invoke("hi") == "from groq"


def test_gemini_400_does_not_fall_back(monkeypatch):
    groq_calls = []
    monkeypatch.setattr(llm_module, "get_models", lambda kind: {
        "gemini": fail(GEMINI_400), "groq": RunnableLambda(lambda prompt: groq_calls.append(prompt)),
    })
    with pytest.raises(GoogleInvalidRequestError):
        get_llm("lite").invoke("hi")
    assert groq_calls == []  # a bad request is our bug: a fallback would hide it


class FakeEmbeddings:
    def __init__(self, fail_on_call: int | None = None):
        self.calls: list[list[str]] = []
        self.fail_on_call = fail_on_call

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        if len(self.calls) == self.fail_on_call:
            raise ModelRateLimitError("429")
        return [[float(len(t))] for t in texts]


def test_embed_in_chunks_pauses_between_chunks_and_reports_progress():
    fake, pauses, lines = FakeEmbeddings(), [], []
    texts = [f"t{i}" for i in range(127)]
    vectors = embed_in_chunks(fake, texts, 50, 61, report=lines.append, sleep=pauses.append)
    assert [len(c) for c in fake.calls] == [50, 50, 27]
    assert pauses == [61, 61]  # between chunks only, not before the first
    assert lines == ["embedded 50/127…", "embedded 100/127…", "embedded 127/127…"]
    assert vectors == [[float(len(t))] for t in texts]  # order kept


def test_embed_in_chunks_raises_on_a_failed_chunk():
    lines = []
    with pytest.raises(ModelRateLimitError):
        embed_in_chunks(FakeEmbeddings(fail_on_call=2), ["a"] * 120, 50, 61, report=lines.append, sleep=lambda s: None)
    assert lines == ["embedded 50/120…"]  # nothing returned, so the caller never writes


# ---- a retry tells the model what was wrong ----

def test_retry_sends_the_validation_error_back():
    """Eval run 20261203-2e5efb, tight-goa: the same prompt again replays the same bad answer from the LLM cache
    (and gives the model nothing new), so the retry adds the error. Not the completion: it's long."""
    from langchain_core.messages import HumanMessage
    from langchain_core.runnables import RunnableLambda

    from yatra.llm import invoke_with_feedback
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        if len(prompts) == 1:
            raise OutputParserException('Failed to parse PlannerDraft from completion {"days": "LONG"}. Got: 1 validation '
                                        "error for PlannerDraft\ndays.0.activities.0\n  Night walk: ends at 00:30, not after its start 23:30")
        return "ok"

    assert invoke_with_feedback(RunnableLambda(answer), [HumanMessage("plan")], attempts=2) == "ok"
    assert len(prompts[1]) == 2 and prompts[0] == [HumanMessage("plan")]
    retry = prompts[1][-1].content
    assert "ends at 00:30, not after its start 23:30" in retry and "LONG" not in retry


def test_retry_gives_up_and_skips_other_errors():
    from langchain_core.runnables import RunnableLambda

    from yatra.llm import invoke_with_feedback
    calls = []

    def bad(prompt):
        calls.append(prompt)
        raise OutputParserException("still bad")

    with pytest.raises(OutputParserException):
        invoke_with_feedback(RunnableLambda(bad), [], attempts=2)
    assert len(calls) == 2

    def down(prompt):
        calls.append(prompt)
        raise RuntimeError("429")

    with pytest.raises(RuntimeError):
        invoke_with_feedback(RunnableLambda(down), [], attempts=2)
    assert len(calls) == 3  # a rate limit isn't retried here
