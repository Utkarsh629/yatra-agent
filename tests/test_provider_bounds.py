"""Each provider attempt is bounded (timeout, one SDK retry) and the fallback chain moves on quickly.

The real Groq and Gemini clients talk to a local fake server (GROQ_BASE_URL / GOOGLE_GEMINI_BASE_URL), so
the SDKs' own timeout and retry code runs: only the network on the other side is fake. The SDKs' backoff
sleeps are patched to zero (Groq's requested wait is recorded), so the only real waits are the timeouts."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import groq
import pytest
from google.genai import _api_client as genai_api_client
from groq import _base_client as groq_base_client

from yatra import llm as llm_module
from yatra.agents import run_with_fallback
from pydantic import BaseModel

from yatra.llm import (
    FALLBACK_ERRORS, GROQ_STRUCTURED_MAX_TOKENS, GROQ_STRUCTURED_RETRY_MAX_TOKENS, get_models, get_structured,
    invoke_with_feedback, is_bad_generation, is_truncated, structured,
)

TIMEOUT_S = 0.1  # stands in for PROVIDER_TIMEOUT_S (45 s)
SLOW_S = 0.5  # a stalled request: longer than the timeout
GEMINI_OK = {"candidates": [{"content": {"role": "model", "parts": [{"text": "from lite"}]}, "finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2}}
# Groq's real 400 for an answer cut off by max_completion_tokens (captured live, 2026-12-04).
GROQ_TRUNCATED = {"error": {"message": "Failed to generate JSON. Please adjust your prompt. See 'failed_generation' for "
                                       "more details.", "type": "invalid_request_error", "code": "json_validate_failed",
                            "failed_generation": "max completion tokens reached before generating a valid document"}}
GROQ_JSON_OK = {"id": "x", "object": "chat.completion", "created": 0, "model": "openai/gpt-oss-120b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"city":"Leh"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
# behaviour -> (status, error message, extra headers)
ERRORS = {
    "429-day": (429, "Rate limit reached on tokens per day (TPD): Limit 200000", {}),
    "429-minute": (429, "Rate limit reached on tokens per minute (TPM): Limit 8000", {"retry-after": "30"}),
    "429-minute-long": (429, "Rate limit reached on tokens per minute (TPM): Limit 8000", {"retry-after": "90"}),
    "429-minute-short": (429, "Rate limit reached on tokens per minute (TPM): Limit 8000", {"retry-after": "2"}),
    # Captured live 2026-12-04: one request bigger than the whole TPM limit is a 413 (with a retry-after).
    "413-too-large": (413, "Request too large for model `openai/gpt-oss-120b` on tokens per minute (TPM): "
                           "Limit 8000, Requested 18082, please reduce your message size and try again.", {"retry-after": "76"}),
    "503": (503, "This model is currently experiencing high demand.", {}),
}


class FakeProviders(ThreadingHTTPServer):
    daemon_threads = True  # a still-sleeping "slow" reply must not block shutdown

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        # "groq" or a Gemini model name -> "ok" | "slow" | a key of ERRORS | a list of those, one per request
        self.behaviour: dict[str, str | list[str]] = {}
        self.hits: list[str] = []
        self.bodies: list[dict] = []  # every request body, in order

    def hits_on(self, name: str) -> int:
        return self.hits.count(name)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep test output quiet
        pass

    def do_POST(self):
        self.server.bodies.append(json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}"))
        # Groq: /openai/v1/chat/completions; Gemini: /v1beta/models/<model>:generateContent
        name = "groq" if "chat/completions" in self.path else self.path.split("models/")[1].split(":")[0]
        self.server.hits.append(name)
        behaviour = self.server.behaviour.get(name, "ok")
        if isinstance(behaviour, list):
            behaviour = behaviour.pop(0)
        if behaviour == "slow":
            time.sleep(SLOW_S)
        status, message, headers = ERRORS.get(behaviour, (200, "", {}))
        if behaviour == "groq-truncated":
            status, body = 400, GROQ_TRUNCATED
        elif behaviour == "groq-json":
            body = GROQ_JSON_OK
        elif behaviour == "groq-review":  # an empty sense review: {"findings": []}
            body = {**GROQ_JSON_OK, "choices": [{**GROQ_JSON_OK["choices"][0],
                                                 "message": {"role": "assistant", "content": '{"findings":[]}'}}]}
        else:
            body = GEMINI_OK if status == 200 else {"error": {"code": status, "message": message, "status": "UNAVAILABLE"}}
        payload = json.dumps(body).encode()
        try:
            self.send_response(status)
            for header, value in {"content-type": "application/json", "content-length": str(len(payload)),
                                  **headers}.items():
                self.send_header(header, value)
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):  # the client already timed out and left
            pass


@pytest.fixture
def groq_first(monkeypatch):
    for name, value in {"LLM_PROVIDER": "groq-first", "LLM_CACHE": "false", "GROQ_API_KEY": "test-value",
                        "GOOGLE_API_KEY": "test-value", "GROQ_MODEL": "openai/gpt-oss-120b",
                        "GEMINI_FLASH_MODEL": "flash", "GEMINI_LITE_MODEL": "lite"}.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def groq_waits(monkeypatch) -> list[float]:
    """The waits the groq SDK chose before each retry; it then sleeps 0 s."""
    waits = []
    original = groq_base_client.SyncAPIClient._calculate_retry_timeout
    monkeypatch.setattr(groq_base_client.SyncAPIClient, "_calculate_retry_timeout",
                        lambda self, *args: waits.append(original(self, *args)) or 0.0)
    return waits


@pytest.fixture
def providers(groq_first, groq_waits, monkeypatch):
    monkeypatch.setattr(genai_api_client, "_RETRY_INITIAL_DELAY", 0.0)  # read when a client is built
    monkeypatch.setattr(genai_api_client, "_RETRY_JITTER", 0.0)
    monkeypatch.setattr(llm_module, "PROVIDER_TIMEOUT_S", TIMEOUT_S)
    server = FakeProviders()
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setenv("GROQ_BASE_URL", url)
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", url)
    yield server
    server.shutdown()
    server.server_close()


def test_clients_are_configured_with_the_bounds(groq_first):
    groq, gemini, lite = get_models("flash").values()
    assert (groq.max_retries, groq.request_timeout) == (1, 45.0)  # one SDK retry (SDK default 2), 45 s per request
    assert (gemini.max_retries, gemini.timeout) == (2, 45.0)  # max_retries is total attempts here: one retry
    assert (lite.max_retries, lite.timeout) == (2, 45.0)


@pytest.mark.parametrize("provider, model, behaviour", [
    ("groq", "groq", "429-minute"), ("groq", "groq", "slow"),
    ("gemini", "flash", "503"), ("gemini", "flash", "slow"),
])
def test_one_provider_gives_up_after_one_retry_with_a_fallback_error(providers, provider, model, behaviour):
    providers.behaviour[model] = behaviour
    llm = get_models("flash")[provider]
    start = time.monotonic()
    with pytest.raises(FALLBACK_ERRORS):  # so the chain moves on (a raw Gemini timeout used to escape it)
        llm.invoke("hi")
    assert providers.hits_on(model) == 2  # the first attempt and one SDK retry, no more
    assert time.monotonic() - start < 2 * TIMEOUT_S + 0.5  # two bounded attempts, no backoff wait


def test_groq_daily_quota_is_not_retried(providers):
    providers.behaviour["groq"] = "429-day"
    with pytest.raises(FALLBACK_ERRORS, match="tokens per day"):
        get_models("flash")["groq"].invoke("hi")
    assert providers.hits_on("groq") == 1  # straight to the next provider: the quota resets tomorrow


def test_groq_retry_after_is_capped_at_ten_seconds(providers, groq_waits):
    providers.behaviour["groq"] = "429-minute"  # retry-after: 30
    with pytest.raises(FALLBACK_ERRORS):
        get_models("flash")["groq"].invoke("hi")
    assert groq_waits == [10.0]


def test_fallback_reaches_lite_within_the_bounds_and_logs_each_failure(providers, caplog):
    """The live failure: Groq out of its daily quota, then Flash stalled. Flash-Lite now answers at once
    after Flash's two bounded attempts, and each failure is a WARNING with provider, error type and time."""
    providers.behaviour.update({"groq": "429-day", "flash": "slow"})
    caplog.set_level("WARNING", logger="yatra")
    start = time.monotonic()
    answer = run_with_fallback(get_models("flash"), lambda provider, llm: (provider, llm.invoke("hi").text))
    elapsed = time.monotonic() - start

    assert answer == ("gemini-lite", "from lite")
    assert [providers.hits_on(m) for m in ("groq", "flash", "lite")] == [1, 2, 1]
    assert elapsed < 2 * TIMEOUT_S + 0.5
    failures = [r.getMessage() for r in caplog.records if r.getMessage().startswith("LLM call on")]
    assert failures[0].startswith("LLM call on groq failed after") and "RateLimitError" in failures[0]
    assert failures[1].startswith("LLM call on gemini failed after") and "Timeout" in failures[1]


# ---- eval pacing: the retry-after cap is configurable (production 10 s, evals 60 s) ----

@pytest.mark.parametrize("behaviour, wait", [("429-minute", 30.0), ("429-minute-long", 60.0)])
def test_eval_cap_waits_the_full_retry_after_up_to_60s(providers, groq_waits, monkeypatch, behaviour, wait):
    monkeypatch.setenv("LLM_MAX_RETRY_WAIT_S", "60")  # what scripts/run_evals.py sets
    providers.behaviour["groq"] = behaviour
    with pytest.raises(FALLBACK_ERRORS):
        get_models("flash")["groq"].invoke("hi")
    assert groq_waits == [wait]


def test_daily_quota_still_fails_at_once_with_the_eval_cap(providers, monkeypatch):
    monkeypatch.setenv("LLM_MAX_RETRY_WAIT_S", "60")
    providers.behaviour["groq"] = "429-day"
    with pytest.raises(FALLBACK_ERRORS, match="tokens per day"):
        get_models("flash")["groq"].invoke("hi")
    assert providers.hits_on("groq") == 1


# ---- a structured answer cut off by max_completion_tokens (impossible-leh, eval 20261203-23a680) ----

class Answer(BaseModel):
    city: str


def test_cut_off_answer_is_retried_once_with_a_higher_limit(providers):
    providers.behaviour["groq"] = ["groq-truncated", "groq-json"]
    result = structured("groq", get_models("flash")["groq"], Answer).invoke("Where?")
    assert result == Answer(city="Leh")
    sent = [(b["max_tokens"], b["reasoning_effort"], b["response_format"]["json_schema"]["strict"]) for b in providers.bodies]
    assert sent == [(GROQ_STRUCTURED_MAX_TOKENS, "low", True), (GROQ_STRUCTURED_RETRY_MAX_TOKENS, "low", True)]


def test_cut_off_answer_is_not_a_provider_fallback_error(providers):
    """Cut off twice: the error surfaces as a bad generation. Gemini is never asked (not a provider outage),
    and invoke_with_feedback doesn't add a third and fourth call (the higher limit already failed)."""
    providers.behaviour["groq"] = ["groq-truncated", "groq-truncated"]
    with pytest.raises(groq.BadRequestError) as caught:
        invoke_with_feedback(get_structured("flash", Answer), ["Where?"], 2)
    assert is_bad_generation(caught.value) and is_truncated(caught.value)
    assert not isinstance(caught.value, FALLBACK_ERRORS)
    assert providers.hits == ["groq", "groq"]


def test_other_bad_requests_are_not_retried_with_a_higher_limit(providers):
    providers.behaviour["groq"] = ["429-day"]  # any non-truncation error passes straight through
    with pytest.raises(FALLBACK_ERRORS):
        structured("groq", get_models("flash")["groq"], Answer).invoke("Where?")
    assert providers.hits_on("groq") == 1


# ---- patient mode (evals): per-minute 429s are retried inside the call (eval 20261204-9f30bb gave up) ----

@pytest.fixture
def patient_clock(providers, monkeypatch) -> list[float]:
    """Eval mode on Groq alone, on a fake clock: each wait is recorded and advances the clock, so a 12 s wait
    takes no real time and the 75 s budget is checked exactly."""
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_RETRY_MODE", "patient")
    now, waits = [0.0], []
    monkeypatch.setattr(llm_module.PatientTransport, "clock", staticmethod(lambda: now[0]))

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(llm_module.PatientTransport, "sleep", staticmethod(sleep))
    return waits


def test_patient_mode_rides_out_three_per_minute_429s_with_no_degraded_event(providers, patient_clock, caplog):
    """The eval failure: TPM 429s on the sense review. Now each waits max(retry-after 2 s, 12 s) and the review runs."""
    import logging

    from tests.test_critic_loop import draft, state_for
    from tests.test_evals import load_runner
    from tests.test_planner import SHIMLA_TRIP
    from yatra.graph.nodes.critic import review
    from yatra.models import destinations_by_name

    providers.behaviour["groq"] = ["429-minute-short"] * 3 + ["groq-review"]
    caplog.set_level("WARNING", logger="yatra")
    degradations, app = load_runner().DegradationLog(), logging.getLogger("yatra")
    app.addHandler(degradations)
    try:
        problems = review(state_for(draft(), SHIMLA_TRIP)["itinerary"], SHIMLA_TRIP, destinations_by_name()["shimla"])
    finally:
        app.removeHandler(degradations)
    assert problems == []  # the review ran (a skipped one returns a "sense check was unavailable" warning)
    assert degradations.events == []
    assert patient_clock == [12.0, 12.0, 12.0] and providers.hits_on("groq") == 4
    assert [r.getMessage() for r in caplog.records if "waiting" in r.getMessage()] == [
        f"Groq per-minute limit (429): waiting 12s, retry {n}/5" for n in (1, 2, 3)]  # each wait is logged


def test_patient_mode_stops_at_the_75s_budget_without_an_extra_sdk_retry(providers, patient_clock):
    providers.behaviour["groq"] = ["429-minute"] * 4  # retry-after 30: 30 + 30, and a third 30 would pass 75 s
    with pytest.raises(FALLBACK_ERRORS):
        structured("groq", get_models("flash")["groq"], Answer).invoke("Where?")
    assert patient_clock == [30.0, 30.0]
    assert providers.hits_on("groq") == 3  # x-should-retry: false on give-up, so the SDK doesn't add a fourth


def test_patient_mode_stops_after_five_retries(providers, patient_clock):
    providers.behaviour["groq"] = ["429-minute-short"] * 7
    with pytest.raises(FALLBACK_ERRORS):
        get_models("flash")["groq"].invoke("hi")
    assert patient_clock == [12.0] * 5 and providers.hits_on("groq") == 6


def test_patient_mode_still_stops_at_once_on_the_daily_quota(providers, patient_clock):
    providers.behaviour["groq"] = "429-day"
    with pytest.raises(FALLBACK_ERRORS, match="tokens per day"):
        get_models("flash")["groq"].invoke("hi")
    assert patient_clock == [] and providers.hits_on("groq") == 1


def test_fast_mode_is_unchanged(providers, groq_waits, monkeypatch):
    """Production: no transport retries; the SDK's one retry with the 10 s cap, then the next provider."""
    monkeypatch.delenv("LLM_RETRY_MODE", raising=False)
    providers.behaviour["groq"] = "429-minute"
    with pytest.raises(FALLBACK_ERRORS):
        get_models("flash")["groq"].invoke("hi")
    assert groq_waits == [10.0] and providers.hits_on("groq") == 2


def test_patient_mode_does_not_retry_a_request_bigger_than_the_tpm_limit(providers, patient_clock):
    """Waiting can't help: the request alone exceeds the per-minute limit. Groq answers 413; neither the
    transport (429 only) nor the SDK (408/409/429/5xx only) retries it, and it is no fallback error."""
    import groq
    providers.behaviour["groq"] = "413-too-large"
    with pytest.raises(groq.APIStatusError, match="Request too large") as caught:
        get_models("flash")["groq"].invoke("hi")
    assert caught.value.status_code == 413 and not isinstance(caught.value, FALLBACK_ERRORS)
    assert patient_clock == [] and providers.hits_on("groq") == 1


def test_a_413_during_the_sense_review_marks_the_row_degraded_as_request_too_large(providers, patient_clock):
    """Production behaviour is unchanged (the review is skipped with a warning); the eval row says why."""
    import logging

    from tests.test_critic_loop import draft, state_for
    from tests.test_evals import case, load_runner, plan
    from tests.test_planner import SHIMLA_TRIP
    from yatra.evals import baseline_outcome, score, summarize
    from yatra.graph.nodes.critic import review
    from yatra.models import destinations_by_name

    providers.behaviour["groq"] = "413-too-large"
    degradations, app = load_runner().DegradationLog(), logging.getLogger("yatra")
    app.addHandler(degradations)
    try:
        problems = review(state_for(draft(), SHIMLA_TRIP)["itinerary"], SHIMLA_TRIP, destinations_by_name()["shimla"])
    finally:
        app.removeHandler(degradations)
    assert [(p.severity, p.check) for p in problems] == [("warn", "review")]  # skipped, as in production
    [event] = degradations.events
    assert (event["event"], event["step"]) == ("request_too_large", "review_unavailable")
    assert providers.hits_on("groq") == 1  # not retried

    metrics = {**score(case(), baseline_outcome(case(), plan())), "latency_s": 1.0, "error": None,
               "tokens_in": 1, "tokens_out": 1, "tokens_cached": 0, "degraded": degradations.events}
    text = summarize([{"case_id": "a", "system": "yatra", "metrics": metrics}], "t")
    assert "| a | yatra | ✓ | – | request_too_large |" in text  # listed, with its own label
    assert "| yatra | – | – | 1 |" in text  # left out of the passed and clean rates; counted as 1 degraded
