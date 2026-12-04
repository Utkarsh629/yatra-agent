"""Model factories. Model names always come from .env, never from code."""

import logging
import os
import re
import time
from collections.abc import Callable
from functools import cache
from typing import Literal

import uuid

import groq
import httpx
# Private, like GROQ_STRICT_MODELS below: the exact transport errors google-genai retries (httpx and httpx2
# TimeoutException / ConnectError). langchain-google-genai doesn't map them, so a Gemini timeout arrives raw.
from google.genai._api_client import _HTTPX_TRANSIENT_EXC as GEMINI_TRANSPORT_ERRORS
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import (
    ModelAPIError, ModelConnectionError, ModelRateLimitError, ModelTimeoutError, OutputParserException,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
# Private, but it is the exact list langchain-groq checks: using it keeps our check in step with the
# installed version. If an upgrade renames it, this import fails loudly at startup.
from langchain_groq.chat_models import _STRICT_STRUCTURED_OUTPUT_MODELS as GROQ_STRICT_MODELS
from pydantic import BaseModel

from yatra.config import require
from yatra.llm_cache import SQLiteChatCache

EMBED_DIM = 768  # must match vector(768) in sql/schema.sql
CACHE_PATH = ".llm_cache.db"  # gitignored

MODEL_SETTINGS = {"flash": "GEMINI_FLASH_MODEL", "lite": "GEMINI_LITE_MODEL"}
PROVIDERS = ("gemini", "groq", "groq-first")  # see get_models
# groq-first's last resort for the agents (Flash calls): Flash-Lite answered while Flash was 503 "high demand".
LITE_PROVIDER = "gemini-lite"
LITE_NOTE = "Made with a lighter model because our main AI is busy."  # one wording for picks and plans

# Errors that mean "this provider is unavailable right now": try the next one. Rate limit (429), server
# error (5xx, e.g. Gemini's 503 UNAVAILABLE "high demand"), connection, timeout. Any other 4xx (bad key,
# bad request) is a bug in our setup and should surface, not be hidden by a fallback.
# langchain-groq 1.2.1 doesn't map errors to LangChain's Model*Error types (it raises the groq SDK's own),
# so without them a Groq 429 in groq-first (production) never reached Gemini. APITimeoutError subclasses
# APIConnectionError; InternalServerError is every 5xx. BadRequestError (incl. tool_use_failed) and parse
# errors are deliberately absent: a bad reply is retried with feedback, not a reason to switch provider.
FALLBACK_ERRORS = (
    ModelRateLimitError, ModelAPIError, ModelConnectionError, ModelTimeoutError,
    groq.RateLimitError, groq.InternalServerError, groq.APIConnectionError,
    *GEMINI_TRANSPORT_ERRORS,
)
# Bounds on each provider attempt, so our own fallback chain moves on quickly. Unbounded, Gemini had no
# timeout at all (google-genai passes timeout=None to httpx) and Groq waited up to 60 s per retry-after.
PROVIDER_TIMEOUT_S = 45.0  # per HTTP request
GROQ_RETRIES = 1  # SDK retries after the first attempt (SDK default 2)
# The SDK honours retry-after up to 60 s; longer than this cap, it retries sooner and we fall back instead.
# Production fails fast (10 s); the eval runner sets 60 so a per-minute 429 waits inside the call
# rather than skipping planner_fix or the sense review.
DEFAULT_MAX_RETRY_WAIT_S = 10.0


def max_retry_wait_s() -> float:
    """Read on every 429 (not at import), so scripts/run_evals.py can raise it before the first call."""
    return float(os.getenv("LLM_MAX_RETRY_WAIT_S") or DEFAULT_MAX_RETRY_WAIT_S)


# A quota that resets tomorrow: retrying is pointless. Groq: "tokens per day (TPD)"; Gemini: "...PerDay...".
DAILY_QUOTA = re.compile(r"per day|PerDay|\bTPD\b|\bRPD\b", re.I)
# langchain-google-genai's max_retries is the total attempts (1 = no retry): 2 = one retry. Once the daily
# quota is gone every retry is another 429, so retrying long only delays the switch to the next provider.
GEMINI_RETRIES = 2

logger = logging.getLogger(__name__)


class ProviderFailureLog(BaseCallbackHandler):
    """Logs every failed LLM call when it happens: provider, error type, seconds spent. Fallbacks swallow the
    error, so without this a slow chain (a timeout, then a 503, then the next provider) is silent."""

    def __init__(self, provider: str) -> None:
        self.provider = provider
        self.started: dict[uuid.UUID, float] = {}

    def on_chat_model_start(self, serialized, messages, *, run_id: uuid.UUID, **kwargs) -> None:
        self.started[run_id] = time.monotonic()

    def on_llm_end(self, response, *, run_id: uuid.UUID, **kwargs) -> None:
        self.started.pop(run_id, None)

    def on_llm_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs) -> None:
        elapsed = time.monotonic() - self.started.pop(run_id, time.monotonic())
        lines = str(error).splitlines()
        logger.warning("LLM call on %s failed after %.1fs (%s: %s)", self.provider, elapsed,
                       type(error).__name__, lines[0][:200] if lines else "")


@cache  # one shared cache object per process (functools.cache = memoize this function)
def _response_cache() -> SQLiteChatCache:
    return SQLiteChatCache(CACHE_PATH)


def groq_retry_policy(response: httpx.Response) -> None:
    """httpx response hook: runs before the groq SDK decides whether and when to retry. A daily-quota 429
    gets x-should-retry: false (the SDK obeys it), so we fall back at once; retry-after is capped."""
    if response.status_code == 429:
        response.read()  # an error body is small; the SDK reads the same cached content afterwards
        if DAILY_QUOTA.search(response.text):
            response.headers["x-should-retry"] = "false"
            return
    cap_s = max_retry_wait_s()
    for name, cap in (("retry-after", cap_s), ("retry-after-ms", cap_s * 1000)):
        value = response.headers.get(name)
        if value is None:
            continue
        try:
            too_long = float(value) > cap
        except ValueError:  # an HTTP-date: could be far off
            too_long = True
        if too_long:
            response.headers[name] = str(cap)


# LLM_RETRY_MODE=patient (set by scripts/run_evals.py): a per-minute (TPM) Groq 429 is retried in the
# transport, waiting max(retry-after, 12 s) each time, up to 5 retries and 75 s per call. Groq's TPM
# retry-after is a few seconds, so the SDK's one retry (any mode) landed in the same exhausted minute and the
# call gave up: planner_fix and the review were skipped in eval 20261204-9f30bb. Production ("fast", the
# default) keeps the SDK's single retry and the 10 s cap: fall back to the next provider instead of waiting.
PATIENT_RETRIES = 5
PATIENT_MIN_WAIT_S = 12.0
PATIENT_BUDGET_S = 75.0


def patient() -> bool:
    return os.getenv("LLM_RETRY_MODE", "fast") == "patient"  # read per request: run_evals sets it at start


class PatientTransport(httpx.HTTPTransport):
    """Retries a per-minute 429 inside one SDK attempt (patient mode only). A daily-quota 429 or any other
    response passes straight up. clock and sleep are class attributes so tests can run on a fake clock."""

    clock = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)
    waited_s = 0.0  # every 429 sleep in this process; the eval runner resets it per case (rate_limit_wait_s)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        start, retries = self.clock(), 0
        while True:
            response = super().handle_request(request)
            if response.status_code != 429 or not patient():
                return response
            response.read()
            if DAILY_QUOTA.search(response.text):
                return response  # groq_retry_policy marks it not retryable: fall back or stop the run
            wait = max(retry_after_header_s(response), PATIENT_MIN_WAIT_S)
            if retries == PATIENT_RETRIES or self.clock() - start + wait > PATIENT_BUDGET_S:
                logger.warning("Groq per-minute limit: giving up after %d retries, %.0fs", retries, self.clock() - start)
                response.headers["x-should-retry"] = "false"  # the budget is spent: no extra SDK retry
                return response
            retries += 1
            logger.warning("Groq per-minute limit (429): waiting %.0fs, retry %d/%d", wait, retries, PATIENT_RETRIES)
            response.close()
            self.sleep(wait)
            PatientTransport.waited_s += wait  # on the class: one total across the cached client's transports


def retry_after_header_s(response: httpx.Response) -> float:
    """Groq's retry-after in seconds (retry-after-ms first: it is the more precise); 0 when absent or unreadable."""
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        try:
            return float(response.headers[name]) * scale
        except (KeyError, ValueError):
            continue
    return 0.0


@cache  # one connection pool per process: get_models builds a new ChatGroq on every call
def _groq_http_client() -> httpx.Client:
    return httpx.Client(transport=PatientTransport(), event_hooks={"response": [groq_retry_policy]})


def get_models(kind: Literal["flash", "lite"]) -> dict[str, BaseChatModel]:
    """The models to try, in order, keyed by provider name (dicts keep insertion order).
    Flash for the agents, Flash-Lite for simple single calls. Groq has one model for both kinds.
    LLM_PROVIDER: gemini (default) = Gemini, then Groq; groq-first = Groq, then Gemini (production:
    Gemini's free tier is ~20 Flash requests a day), and for flash, Flash-Lite last (LITE_PROVIDER);
    groq = Groq only, e.g. integration tests without Gemini quota."""
    provider = os.getenv("LLM_PROVIDER", "gemini")
    if provider not in PROVIDERS:
        raise RuntimeError(f"LLM_PROVIDER must be one of {PROVIDERS}, got {provider!r}.")
    use_cache = os.getenv("LLM_CACHE", "false").lower() == "true"  # dev/evals only
    response_cache = _response_cache() if use_cache else None

    # ls_provider ("google_genai" / "groq") lands in each call's LangSmith metadata automatically.
    groq_model = require("GROQ_MODEL")
    if groq_model not in GROQ_STRICT_MODELS:  # langchain-groq would silently drop strict mode
        raise RuntimeError(
            f"GROQ_MODEL={groq_model!r} has no strict structured output in langchain-groq. "
            f"Use one of: {', '.join(sorted(GROQ_STRICT_MODELS))}."
        )
    groq = ChatGroq(
        model=groq_model, api_key=require("GROQ_API_KEY"), cache=response_cache,
        max_retries=GROQ_RETRIES, timeout=PROVIDER_TIMEOUT_S, http_client=_groq_http_client(),
        callbacks=[ProviderFailureLog("groq")],
        # Reasoning tokens count as output and against Groq's tokens-per-minute limit. Allowed values
        # depend on the model (gpt-oss: low / medium / high, default medium); unset = Groq's default.
        reasoning_effort=os.getenv("GROQ_REASONING_EFFORT") or None,
    )
    if provider == "groq":
        return {"groq": groq}

    def gemini_model(model_kind: str, name: str) -> ChatGoogleGenerativeAI:
        return ChatGoogleGenerativeAI(
            model=require(MODEL_SETTINGS[model_kind]), max_retries=GEMINI_RETRIES, timeout=PROVIDER_TIMEOUT_S,
            cache=response_cache, callbacks=[ProviderFailureLog(name)],
        )

    gemini = gemini_model(kind, "gemini")
    if provider == "groq-first":
        if kind == "flash":  # the agents: a weaker answer beats none (the Critic's code checks still run)
            return {"groq": groq, "gemini": gemini, LITE_PROVIDER: gemini_model("lite", LITE_PROVIDER)}
        return {"groq": groq, "gemini": gemini}
    return {"gemini": gemini, "groq": groq}


def get_llm(kind: Literal["flash", "lite"]) -> Runnable:
    """A model whose every call falls back from Gemini to Groq (per-call fallback).
    For single-call nodes (Intake, Clarify). .bind_tools() and .with_structured_output() still work:
    the fallback wrapper applies them to every model in the chain."""
    primary, *fallbacks = get_models(kind).values()  # unpacking: first item, then a list of the rest
    return primary.with_fallbacks(fallbacks, exceptions_to_handle=FALLBACK_ERRORS)


# Groq structured answers: gpt-oss's reasoning tokens count against max_completion_tokens, and with no
# limit set (Groq's server default) and default (medium) reasoning a PlannerDraft was cut off in eval
# 20261203-23a680: 400 json_validate_failed, "max completion tokens reached before generating a valid
# document". Groq charges the per-minute budget for tokens used, not for this limit (checked live), so a
# high limit costs nothing unless the answer needs it.
GROQ_STRUCTURED_MAX_TOKENS = 8192
GROQ_STRUCTURED_RETRY_MAX_TOKENS = 16384  # one retry after a cut-off answer
GROQ_STRUCTURED_REASONING = "low"  # the thinking happened in the tool loop; this step writes JSON
TRUNCATED = "max completion tokens reached"


def is_truncated(error: BaseException) -> bool:
    """A Groq answer cut off by max_completion_tokens (the text sits in the 400's failed_generation)."""
    return isinstance(error, groq.BadRequestError) and TRUNCATED in str(error)


def structured(provider: str, model: BaseChatModel, schema: type[BaseModel]) -> Runnable:
    """Structured output, done the way each provider handles best.
    Groq's default (a forced tool call) sometimes answers in plain JSON instead and fails with
    tool_use_failed; strict json_schema uses constrained decoding, so the reply always fits the schema.
    Groq also gets an explicit output limit and low reasoning, and a cut-off answer is retried once with
    a higher limit (resending the same limit would be cut off again)."""
    if provider != "groq":
        return model.with_structured_output(schema)

    def with_limit(max_tokens: int) -> Runnable:
        # model_copy keeps the shared HTTP client; ChatGroq reads these two fields on every request.
        limited = model.model_copy(update={"max_tokens": max_tokens, "reasoning_effort": GROQ_STRUCTURED_REASONING})
        # model_copy also copies LangChain's memoised serialization (the cached_property _serialized) once the base
        # model has run (the agents' tool loop), so the LLM cache key kept the base settings: rebuild it from these.
        limited.__dict__.pop("_serialized", None)
        return limited.with_structured_output(schema, method="json_schema", strict=True)

    normal, roomy = with_limit(GROQ_STRUCTURED_MAX_TOKENS), with_limit(GROQ_STRUCTURED_RETRY_MAX_TOKENS)

    def invoke(messages, config):
        try:
            return normal.invoke(messages, config)
        except groq.BadRequestError as error:
            if not is_truncated(error):
                raise
            logger.warning("%s answer cut off at %d tokens; retrying once with %d", schema.__name__,
                           GROQ_STRUCTURED_MAX_TOKENS, GROQ_STRUCTURED_RETRY_MAX_TOKENS)
            log_retry(error)
            return roomy.invoke(messages, config)

    return RunnableLambda(invoke, name=f"{schema.__name__} (groq structured)")


def get_structured(kind: Literal["flash", "lite"], schema: type[BaseModel]) -> Runnable:
    """Per-call fallback for structured output: each provider gets its own method, then the
    two structured runnables are chained (a single with_fallbacks would force one method on both)."""
    primary, *fallbacks = [structured(provider, model, schema) for provider, model in get_models(kind).items()]
    return primary.with_fallbacks(fallbacks, exceptions_to_handle=FALLBACK_ERRORS)


# Groq 400 codes for a malformed generation (not a malformed request), so a retry can succeed.
BAD_GENERATION_CODES = ("tool_use_failed", "json_validate_failed")


def is_bad_generation(error: BaseException) -> bool:
    """True if the model produced an unusable reply: worth retrying, unlike a real bad request."""
    if isinstance(error, OutputParserException):
        return True
    # The SDK has no error-code attribute; the code is in the message (the response body as text).
    return isinstance(error, groq.BadRequestError) and any(code in str(error) for code in BAD_GENERATION_CODES)


RETRY_ERROR_CHARS = 600  # enough for a few validation errors; the prompt stays small (Groq ~8K tokens/min)


def invoke_with_feedback(runnable: Runnable, messages: list, attempts: int, config: dict | None = None):
    """invoke, and on an unusable reply try again with the error added to the prompt. Resending the same
    prompt would give the model nothing new, and with LLM_CACHE on it replays the same bad answer.
    Other errors (rate limits etc.) raise at once, for the caller's fallback."""
    for attempt in range(1, attempts + 1):
        try:
            return runnable.invoke(messages, config=config)
        except Exception as error:
            # A cut-off answer was already retried with a higher limit (structured); feedback can't shorten it.
            if attempt == attempts or not is_bad_generation(error) or is_truncated(error):
                raise
            # LangChain's parse error quotes the whole completion before "Got:"; keep just the reason.
            log_retry(error)
            reason = str(error).split(". Got: ", 1)[-1][:RETRY_ERROR_CHARS]
            messages = [*messages, HumanMessage(f"Your last answer could not be used: {reason}\nAnswer again, fixing that.")]
    raise AssertionError("unreachable: attempts >= 1")


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    # Reads GOOGLE_API_KEY from the environment. Cosine distance (<=>) ignores vector length,
    # so search works whether or not the model normalizes truncated vectors.
    return GoogleGenerativeAIEmbeddings(
        model=require("GEMINI_EMBED_MODEL"),
        output_dimensionality=EMBED_DIM,
        # gemini-embedding-2 doesn't use task_type (task goes in the text, see below), but
        # LangChain falls back to RETRIEVAL_DOCUMENT/QUERY when this is empty. UNSPECIFIED
        # is the API's "no task type" value.
        task_type="TASK_TYPE_UNSPECIFIED",
    )


def embed_in_chunks(
    embeddings: GoogleGenerativeAIEmbeddings, texts: list[str], chunk_size: int, pause_s: float,
    report: Callable[[str], None], sleep: Callable[[float], None] = time.sleep,
) -> list[list[float]]:
    """Embed texts a chunk at a time with a pause between chunks, to stay under a per-minute request
    limit (each text counts as one request). Raises on the first failure, so the caller writes nothing.
    sleep is a parameter so tests don't wait."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), chunk_size):
        if start > 0:  # no pause before the first chunk
            sleep(pause_s)
        vectors.extend(embeddings.embed_documents(texts[start:start + chunk_size]))
        report(f"embedded {len(vectors)}/{len(texts)}…")
    return vectors


# gemini-embedding-2 expects the task as a text prefix; stored docs and queries must
# use these two formats consistently (Gemini embeddings docs, "Task types with Embeddings 2").
def document_text(title: str, text: str) -> str:
    return f"title: {title} | text: {text}"


def query_text(query: str) -> str:
    return f"task: search result | query: {query}"


# Warnings for "carried on without a step" (graceful in production). The eval runner reads them to mark a
# row degraded (yatra/evals.py DEGRADATIONS), so the app and the evals share these exact strings.
FIX_SKIPPED = "planner_fix failed; finalizing with the current plan"
REVIEW_SKIPPED = "Sense review failed; continuing without it"
PROVIDER_FALLBACK = "Agent run on {provider} failed; restarting on the next provider"
# An unusable model answer the app worked around: also degraded in an eval, whatever the error type.
INTAKE_KEPT_PREVIOUS = "Intake output unusable; keeping the previous request"
FINAL_UNUSABLE = "Agent final answer unusable after retries: {schema}"
# Not a degradation: a retry of an unusable answer (feedback or a higher token limit). Evals count them.
BAD_GENERATION_RETRY = "Unusable answer; retrying"


def error_detail(error: BaseException) -> str:
    """One line for the log. A Groq bad generation gives its own message, whose end names the JSON path that
    failed ("jsonschema: '/pace' does not validate ..."); str(error) would bury it after the request echo."""
    body = getattr(error, "body", None)
    inner = body.get("error", body) if isinstance(body, dict) else None
    if is_bad_generation(error) and isinstance(inner, dict) and inner.get("message"):
        return f"{inner.get('code')}: {' '.join(str(inner['message']).split())}"[:400]
    lines = str(error).splitlines()
    return lines[0][:200] if lines else ""


def log_retry(error: BaseException) -> None:
    logger.warning("%s (%s: %s)", BAD_GENERATION_RETRY, type(error).__name__, error_detail(error))


def log_failure(logger: logging.Logger, message: str, error: BaseException) -> None:
    """One warning line for a handled failure; the traceback only at DEBUG. Provider errors
    (e.g. Gemini 429s) run to many lines, so only the first line of the error is kept."""
    logger.warning("%s (%s: %s)", message, type(error).__name__, error_detail(error))
    logger.debug("Traceback for: %s", message, exc_info=error)
