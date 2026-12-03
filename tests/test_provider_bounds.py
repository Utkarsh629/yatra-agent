"""Each provider attempt is bounded (timeout, one SDK retry) and the fallback chain moves on quickly.

The real Groq and Gemini clients talk to a local fake server (GROQ_BASE_URL / GOOGLE_GEMINI_BASE_URL), so
the SDKs' own timeout and retry code runs: only the network on the other side is fake. The SDKs' backoff
sleeps are patched to zero (Groq's requested wait is recorded), so the only real waits are the timeouts."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from google.genai import _api_client as genai_api_client
from groq import _base_client as groq_base_client

from yatra import llm as llm_module
from yatra.agents import run_with_fallback
from yatra.llm import FALLBACK_ERRORS, get_models

TIMEOUT_S = 0.1  # stands in for PROVIDER_TIMEOUT_S (45 s)
SLOW_S = 0.5  # a stalled request: longer than the timeout
GEMINI_OK = {"candidates": [{"content": {"role": "model", "parts": [{"text": "from lite"}]}, "finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2}}
# behaviour -> (status, error message, extra headers)
ERRORS = {
    "429-day": (429, "Rate limit reached on tokens per day (TPD): Limit 200000", {}),
    "429-minute": (429, "Rate limit reached on tokens per minute (TPM): Limit 8000", {"retry-after": "30"}),
    "503": (503, "This model is currently experiencing high demand.", {}),
}


class FakeProviders(ThreadingHTTPServer):
    daemon_threads = True  # a still-sleeping "slow" reply must not block shutdown

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.behaviour: dict[str, str] = {}  # "groq" or a Gemini model name -> "ok" | "slow" | a key of ERRORS
        self.hits: list[str] = []

    def hits_on(self, name: str) -> int:
        return self.hits.count(name)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep test output quiet
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        # Groq: /openai/v1/chat/completions; Gemini: /v1beta/models/<model>:generateContent
        name = "groq" if "chat/completions" in self.path else self.path.split("models/")[1].split(":")[0]
        self.server.hits.append(name)
        behaviour = self.server.behaviour.get(name, "ok")
        if behaviour == "slow":
            time.sleep(SLOW_S)
        status, message, headers = ERRORS.get(behaviour, (200, "", {}))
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
