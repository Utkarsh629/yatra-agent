"""Run the eval cases through Yatra and/or the one-prompt baseline, store each result in eval_runs,
and print a markdown summary.

Run: uv run python scripts/run_evals.py --system both --cases shimla-kalka,missing-budget --provider groq
Resume a run (skips cases already stored without an error or a degradation): add --run-id <id printed at the start>.
Reuse an earlier run's baseline rows instead of re-running the baseline: add --copy-baseline-from <run id>."""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
import uuid
from datetime import date
from pathlib import Path

import groq
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_config
import psycopg
from psycopg.types.json import Jsonb

from yatra.config import setup_logging
from yatra.db import connect
from yatra.evals import (
    BASELINE_PROMPT, BaselinePlan, Case, baseline_outcome, critic_findings, degraded_event, load_audit, load_cases,
    score, summarize, yatra_outcome,
)
from yatra.events import to_events
from yatra.graph.build import CHECKPOINT_SERDE, build_graph
from yatra.llm import BAD_GENERATION_RETRY, DAILY_QUOTA, PROVIDERS, PatientTransport, get_structured, invoke_with_feedback

RATE_LIMIT_RETRIES = 3
DEFAULT_WAIT_S = 60.0  # when the error has no retry-after header
# Evals only: a per-minute Groq 429 is retried patiently inside the call (yatra.llm.PatientTransport: up to 5
# retries, each at least 12 s, 75 s per call), so planner_fix and the sense review run instead of being
# skipped. Production keeps the fast mode: one SDK retry, 10 s cap, then the next provider.
EVAL_RETRY_MODE = "patient"
DEFAULT_PAUSE_S = 60.0  # between runs, so each starts with a fresh per-minute token budget


class DailyQuotaExceeded(Exception):
    pass


def git_sha() -> str:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    return f"{sha}-dirty" if dirty else sha


def configure_env(provider: str) -> None:
    """Read by yatra.llm on every call."""
    os.environ["LLM_PROVIDER"] = provider
    os.environ["LLM_CACHE"] = "true"
    os.environ["LLM_RETRY_MODE"] = EVAL_RETRY_MODE


def pacer(pause_s: float, sleep=time.sleep):
    """Returns before_run(): call it before each run; it waits pause_s before every run but the first.
    sleep is a parameter so tests don't wait."""
    first = True

    def before_run() -> None:
        nonlocal first
        if not first and pause_s > 0:
            print(f"    pausing {pause_s:.0f}s for a fresh per-minute budget", flush=True)
            sleep(pause_s)
        first = False

    return before_run


def retry_after_s(error: BaseException) -> float:
    for e in (error, error.__cause__):  # LangChain's error, or the SDK error it wraps
        response = getattr(e, "response", None)
        header = response.headers.get("retry-after") if response is not None else None
        if header:
            try:
                return float(header)
            except ValueError:
                pass
    return DEFAULT_WAIT_S


def with_rate_limit_retries(run):
    """Per-minute limit: wait retry-after and run the whole case again (the LLM cache replays the calls
    that already finished). A daily quota error stops the run: resume tomorrow with --run-id."""
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        try:
            return run()
        except (ModelRateLimitError, groq.RateLimitError) as error:
            if DAILY_QUOTA.search(str(error)):
                raise DailyQuotaExceeded(str(error).splitlines()[0][:200]) from error
            if attempt == RATE_LIMIT_RETRIES:
                raise
            wait = retry_after_s(error)
            print(f"    rate limited; waiting {wait:.0f}s (retry {attempt + 1}/{RATE_LIMIT_RETRIES})", flush=True)
            time.sleep(wait)


def current_node() -> str | None:
    """The graph node running now (LangGraph puts it in the run's config metadata); None outside a graph run."""
    try:
        return get_config().get("metadata", {}).get("langgraph_node")
    except RuntimeError:
        return None


class DegradationLog(logging.Handler):
    """Collects the app's "carried on without a step" warnings while one case runs (see evals.DEGRADATIONS),
    and its retries of unusable answers (llm.BAD_GENERATION_RETRY). log_failure() and log_retry() log them as
    ("%s (%s: %s)", message, error type, error detail). emit runs in the logging call's context: current_node works."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.events: list[dict] = []
        self.retries: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        if isinstance(record.args, tuple) and len(record.args) == 3:
            message, error_type, detail = (str(a) for a in record.args)
            if message == BAD_GENERATION_RETRY:
                self.retries.append({"node": current_node(), "error": f"{error_type}: {detail}"[:400]})
            elif event := degraded_event(message, error_type, detail):
                self.events.append({**event, "node": current_node()})


def run_yatra(case: Case, usage: UsageMetadataCallbackHandler):
    graph = build_graph(InMemorySaver(serde=CHECKPOINT_SERDE))  # fresh state each attempt; no Neon checkpoints
    config = {"configurable": {"thread_id": f"eval-{case.id}-{uuid.uuid4().hex[:6]}"}, "callbacks": [usage]}

    reached_planner, critic_attempts, applied_fixes = False, [], 0

    def tapped(chunks):
        """Passes the stream through, noting the Planner, each Critic run's findings (state keeps only the last)
        and each fix that returned a new plan (a skipped fix only uses up the attempts)."""
        nonlocal reached_planner, applied_fixes
        for mode, chunk in chunks:
            if mode == "updates":
                for node, update in chunk.items():
                    reached_planner |= node == "planner"
                    if node == "critic":
                        critic_attempts.append(critic_findings((update or {}).get("critique", [])))
                    if node == "planner_fix" and (update or {}).get("itinerary") is not None:
                        applied_fixes += 1
            yield mode, chunk

    def turn(text: str) -> str | None:
        """One chat turn; returns its route. to_events, not turn_events: errors must raise here, not become text."""
        route = None
        chunks = graph.stream({"messages": [HumanMessage(text)]}, config, stream_mode=["updates", "custom"])
        for item in to_events(tapped(chunks)):
            if item["event"] == "route":
                route = item["data"]
        return route

    degradations = DegradationLog()
    app_logger = logging.getLogger("yatra")
    app_logger.addHandler(degradations)
    try:
        routes = [turn(text) for text in [case.message, *case.follow_ups]]  # the case's own turns, in order
        values = graph.get_state(config).values
        if routes[-1] == "discover" and values.get("candidates"):  # non-interactive: take the first pick
            turn(f"Let's go with {values['candidates'][0].name}")
            values = graph.get_state(config).values
    finally:
        app_logger.removeHandler(degradations)
    outcome = yatra_outcome(values, routes[0], reached_planner, critic_attempts, applied_fixes, degradations.events,
                            routes)
    outcome.extra |= {"bad_generation_retries": len(degradations.retries), "bad_generations": degradations.retries}
    return outcome


def run_baseline(case: Case, usage: UsageMetadataCallbackHandler):
    # The same one retry on an unparseable reply that Intake gets.
    plan = invoke_with_feedback(get_structured("flash", BaselinePlan),
                                [SystemMessage(BASELINE_PROMPT), HumanMessage("\n".join([case.message, *case.follow_ups]))],
                                2, {"callbacks": [usage]})
    return baseline_outcome(case, plan)


RUNNERS = {"yatra": run_yatra, "baseline": run_baseline}


# ---- the database: a short connection per operation ----
# One connection held for the whole run sat idle through LLM calls, patient retries and pauses, and Neon closed
# it: eval 20261204-9f30bb crashed saving tight-goa ("server closed the connection unexpectedly").

DB_RETRY_WAIT_S = 3.0  # before the one reconnect: a suspended Neon compute takes a few seconds to wake
UNSAVED_DIR = Path(__file__).parent.parent / "data" / "evals" / "unsaved"  # gitignored


def db_sleep(seconds: float) -> None:
    time.sleep(seconds)  # a module function, so tests replace it (and connect) without waiting


def with_db(work):
    """work(conn) on a fresh autocommit connection, closed afterwards. A dropped or cold connection
    (OperationalError) gets one reconnect and retry; a second failure raises."""
    for attempt in (1, 2):
        try:
            with connect() as conn:
                conn.autocommit = True
                return work(conn)
        except psycopg.OperationalError as error:
            if attempt == 2:
                raise
            print(f"    database connection failed ({first_line(error)}); reconnecting…", flush=True)
            db_sleep(DB_RETRY_WAIT_S)
    raise AssertionError("unreachable: the loop returns or raises")


def first_line(error: BaseException) -> str:
    lines = str(error).splitlines()
    return lines[0][:200] if lines else type(error).__name__


def write_row(conn, row: dict) -> None:
    with conn.transaction():  # replace an earlier errored row for this case (a retry repeats both, so it stays one row)
        conn.execute("DELETE FROM eval_runs WHERE run_id = %s AND case_id = %s AND system = %s",
                     (row["run_id"], row["case_id"], row["system"]))
        conn.execute(
            "INSERT INTO eval_runs (run_id, git_sha, provider, model, case_id, system, metrics) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            (row["run_id"], row["git_sha"], row["provider"], row["model"], row["case_id"], row["system"],
             Jsonb(row["metrics"])),
        )


def unsaved_path(row: dict) -> Path:
    return UNSAVED_DIR / f"{row['run_id']}-{row['case_id']}-{row['system']}.json"


def save_row(row: dict) -> bool:
    """Store one result. A finished case is never lost to a database hiccup: if the write still fails after
    the reconnect, the row goes to data/evals/unsaved/ (saved by the next resume) and the run continues."""
    try:
        with_db(lambda conn: write_row(conn, row))
        return True
    except psycopg.Error as error:
        path = unsaved_path(row)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"    !! NOT SAVED to the database ({type(error).__name__}: {first_line(error)}); "
              f"row kept in {path} (saved on resume)", flush=True)
        return False


def unsaved_rows(run_id: str) -> list[tuple[Path, dict]]:
    return [(path, json.loads(path.read_text(encoding="utf-8")))
            for path in sorted(UNSAVED_DIR.glob(f"{run_id}-*.json"))]


def flush_unsaved(run_id: str) -> None:
    """On resume: store rows an earlier run kept on disk, so their cases count as done (no LLM quota spent)."""
    for path, row in unsaved_rows(run_id):
        if save_row(row):
            path.unlink()
            print(f"  saved {path.name} from an earlier run", flush=True)


def done_runs(run_id: str) -> set[tuple[str, str]]:
    """(case, system) pairs already stored without an error or a degradation: resume skips them."""
    return with_db(lambda conn: {(c, s) for c, s in conn.execute(
        "SELECT case_id, system FROM eval_runs WHERE run_id = %s AND metrics->>'error' IS NULL "
        "AND jsonb_array_length(COALESCE(metrics->'degraded', '[]')) = 0", (run_id,))})


def copy_baseline(conn, source: str, run_id: str, case_ids: list[str]) -> int:
    """Copy source's baseline rows for these cases into run_id (each keeps its own git sha and model, and
    records copied_from). A case already in run_id is left alone. Returns how many rows were copied."""
    return conn.execute(
        "INSERT INTO eval_runs (run_id, git_sha, provider, model, case_id, system, metrics) "
        "SELECT %(run)s, git_sha, provider, model, case_id, system, metrics || jsonb_build_object('copied_from', %(src)s::text) "
        "FROM eval_runs s WHERE run_id = %(src)s AND system = 'baseline' AND case_id = ANY(%(cases)s) "
        "AND NOT EXISTS (SELECT 1 FROM eval_runs t WHERE t.run_id = %(run)s AND t.system = 'baseline' AND t.case_id = s.case_id)",
        {"run": run_id, "src": source, "cases": case_ids},
    ).rowcount


def run_case(case: Case, system: str) -> tuple[dict, str | None]:
    """Scored metrics plus the model name(s) the calls reported."""
    def attempt():
        usage = UsageMetadataCallbackHandler()  # per attempt: a retry replays cached calls, counted once
        start = time.perf_counter()
        PatientTransport.waited_s = 0.0  # this attempt's 429 waits only
        outcome = RUNNERS[system](case, usage)
        return outcome, usage, time.perf_counter() - start

    try:
        outcome, usage, latency = with_rate_limit_retries(attempt)
    except DailyQuotaExceeded:
        raise
    except Exception as error:  # one broken case shouldn't stop the run; it is stored and retried on resume
        lines = str(error).splitlines()
        return {"error": f"{type(error).__name__}: {lines[0][:300] if lines else ''}", "passed": False}, None
    tokens = usage.usage_metadata.values()
    metrics = {**score(case, outcome), "latency_s": round(latency, 2), "error": None,
               "rate_limit_wait_s": round(PatientTransport.waited_s, 1),  # part of latency_s spent in patient 429 waits
               "tokens_in": sum(t["input_tokens"] for t in tokens), "tokens_out": sum(t["output_tokens"] for t in tokens),
               # Part of tokens_in served from the provider's prompt cache (Groq: prompt_tokens_details.cached_tokens).
               "tokens_cached": sum(t.get("input_token_details", {}).get("cache_read") or 0 for t in tokens)}
    return metrics, ",".join(sorted(usage.usage_metadata)) or None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", choices=["yatra", "baseline", "both"], default="both")
    parser.add_argument("--cases", help="comma-separated case ids (default: all)")
    parser.add_argument("--provider", choices=PROVIDERS, default="groq",
                        help="default groq: one provider, so a 429 can't silently switch models mid-run")
    parser.add_argument("--run-id", help="resume this run: cases already stored without an error are skipped")
    parser.add_argument("--pause-s", type=float, default=DEFAULT_PAUSE_S,
                        help=f"seconds to wait between runs (default {DEFAULT_PAUSE_S:.0f}; 0 = none)")
    parser.add_argument("--copy-baseline-from", metavar="RUN_ID",
                        help="copy this run's baseline rows into the run instead of re-running the baseline")
    args = parser.parse_args()

    configure_env(args.provider)
    setup_logging()

    cases = load_cases()
    if args.cases:
        wanted = args.cases.split(",")
        unknown = set(wanted) - {c.id for c in cases}
        if unknown:
            sys.exit(f"Unknown case ids: {', '.join(sorted(unknown))}")
        cases = [c for c in cases if c.id in wanted]
    systems = ["baseline", "yatra"] if args.system == "both" else [args.system]
    run_id = args.run_id or f"{date.today():%Y%m%d}-{uuid.uuid4().hex[:6]}"
    sha = git_sha()
    print(f"run {run_id} · git {sha} · provider {args.provider}  (resume: --run-id {run_id})\n", flush=True)

    if args.copy_baseline_from:
        copied = with_db(lambda conn: copy_baseline(conn, args.copy_baseline_from, run_id, [c.id for c in cases]))
        print(f"copied {copied} baseline rows from run {args.copy_baseline_from}\n", flush=True)
    flush_unsaved(run_id)
    done = done_runs(run_id)  # degraded rows are not in it: they run again
    before_run = pacer(args.pause_s)
    try:
        for case in cases:
            for system in systems:
                if (case.id, system) in done:
                    print(f"  {case.id} / {system}: done earlier, skipped")
                    continue
                before_run()  # skipped (done earlier) runs used no quota: no pause for them
                print(f"  {case.id} / {system}…", flush=True)
                metrics, model = run_case(case, system)
                # A fresh connection per write: none is held across the LLM work above (Neon drops idle ones).
                save_row({"run_id": run_id, "git_sha": sha, "provider": args.provider, "model": model,
                          "case_id": case.id, "system": system, "metrics": metrics})
                verdict = metrics["error"] or ("pass" if metrics["passed"] else "fail")
                print(f"    {verdict}", flush=True)
    except DailyQuotaExceeded as error:
        print(f"\nDaily quota used up ({error}). Resume tomorrow with: --run-id {run_id}\n")
    rows = with_db(lambda conn: [{"case_id": c, "system": s, "metrics": m} for c, s, m in conn.execute(
        "SELECT case_id, system, metrics FROM eval_runs WHERE run_id = %s ORDER BY id", (run_id,))])
    rows += [{key: row[key] for key in ("case_id", "system", "metrics")} for _, row in unsaved_rows(run_id)]
    print(summarize(rows, f"Eval run {run_id} · git {sha} · {args.provider}", load_audit()))


if __name__ == "__main__":
    main()
