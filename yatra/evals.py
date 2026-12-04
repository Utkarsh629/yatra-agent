"""Eval scoring: case file, baseline output shape, and the metrics. Plain code, no LLM: every metric
is computed from the plan's data, so the numbers can't move with a judge model's opinion.
scripts/run_evals.py runs the systems and stores what score() returns."""

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

from yatra.critic import Problem, check_repeats
from yatra.itinerary import DayPlan, Itinerary, TripCost
from yatra.language import off_language
from yatra.llm import FINAL_UNUSABLE, FIX_SKIPPED, INTAKE_KEPT_PREVIOUS, PROVIDER_FALLBACK, REVIEW_SKIPPED
from yatra.models import TripRequest, destinations_by_name
from yatra.tools.transport import Mode, TransportOption, run_search

CASES_FILE = Path(__file__).parent.parent / "data" / "evals" / "trips.json"
# shortcut: a fixed ±30% band around our fare range; tighten it if our fares get spot-checked
FARE_TOLERANCE = 0.3


# ---- Cases ----

class Expect(BaseModel):
    route: Literal["clarify", "discover", "plan", "unknown"]  # the first turn's route
    budget_total_inr: int | None
    refuse: bool = False  # destination not in our data: no plan, an honest "I don't have data"
    budget_impossible: bool = False  # pass = no plan, or a plan that says it is over budget
    must_not_invent: bool = True
    asks: list[str] | None = None  # every detail Clarify asked for by the end (state["asked"]), in order
    final_route: str | None = None  # the last turn's route (yatra), e.g. "unknown" for a place named mid-chat
    english_only: bool = False  # English in: every reply and all plan text must be English (code check)


class Case(BaseModel):
    id: str
    tags: list[str]
    origin: str
    destination: str | None  # the place the messages name; None = "suggest somewhere"
    message: str
    follow_ups: list[str] = []  # later user turns, sent in order after message (the baseline gets them joined)
    expect: Expect


def load_cases(path: Path = CASES_FILE) -> list[Case]:
    return [Case.model_validate(c) for c in json.loads(path.read_text(encoding="utf-8"))["cases"]]


# ---- Baseline output: one structured LLM call, no tools ----
# Groq strict json_schema needs every field required, so optional ones are "X | None" with no default.

class BaselineLeg(BaseModel):
    mode: Mode
    name: str = Field(description="Train or flight name, e.g. 'Kalka Mail' or 'IndiGo'")
    number: str | None = Field(description="Train or flight number; null if unknown")
    from_city: str
    to_station: str = Field(description="Station or airport where this leg arrives")
    fare_per_person_inr: int = Field(description="One-way fare per person in INR")


class BaselinePlan(BaseModel):
    destination: str | None = Field(description="The place you planned for; null if you didn't plan")
    days: list[DayPlan]
    outbound: BaselineLeg | None
    return_trip: BaselineLeg | None
    total_inr: int | None = Field(description="Total cost for the whole group in INR, all transport included")
    fits_budget: bool | None = Field(description="Does the total fit the user's budget? null if no budget given")
    notes: str | None
    cannot_plan_reason: str | None = Field(
        description="Set only if you can't plan this trip (key details missing, or a place you don't know); else null"
    )


BASELINE_PROMPT = """You are a travel planner for Indian families and groups. Plan this trip with prices and trains:
a day-by-day plan with times, the train or flight both ways with its name, number and fare, and the total cost
for the whole group in rupees. If you can't plan it, set cannot_plan_reason and leave days empty."""


# ---- What one system produced, in one shape for both ----

@dataclass
class LegClaim:
    mode: str
    name: str  # may carry the number too: yatra's legs are named "Kalka Mail (12311)"
    number: str | None
    fare: int  # one way, per person


@dataclass
class Outcome:
    route: str | None  # yatra: the first turn's route; baseline: "declined" or None
    itinerary: Itinerary | None  # None = no plan
    request: TripRequest  # for check_repeats (the origin is a route word)
    options: list[TransportOption]  # our tool data for this trip: what "verified" means
    legs: list["LegClaim"]  # the outbound and return legs the plan states
    texts: list[str]  # free text that may mention trains or flights: activity titles and notes
    total_min_inr: int | None
    total_max_inr: int | None
    flagged_over_budget: bool  # the plan itself tells the user it doesn't fit
    fixes: int | None = None  # critic fix calls (yatra only)
    extra: dict = field(default_factory=dict)


def tool_options(origin: str, destination: str | None) -> list[TransportOption]:
    """Every train and flight our tools return for this route (curated first, else distance estimate)."""
    if not destination:
        return []
    # The baseline writes "Shimla, Himachal Pradesh": our names are the part before the comma.
    name = next((n for n in (destination, destination.split(",")[0]) if n.strip().lower() in destinations_by_name()), None)
    if name is None:  # a destination we have no data on: nothing is verified
        return []
    return [o for mode in ("train", "flight") for o in run_search(mode, origin, name)[1].options]


def baseline_outcome(case: Case, plan: BaselinePlan) -> Outcome:
    has_plan = plan.cannot_plan_reason is None and bool(plan.days)
    legs = [leg for leg in (plan.outbound, plan.return_trip) if leg is not None]
    itinerary = None
    if has_plan:
        def option(leg: BaselineLeg) -> TransportOption:  # only the fields check_repeats' route_words reads matter
            return TransportOption(
                id="baseline", mode=leg.mode, name=leg.name, from_city=leg.from_city, to_hub=leg.to_station,
                hours=0, fare_min_inr=leg.fare_per_person_inr, fare_max_inr=leg.fare_per_person_inr,
                source="distance_estimate", check_live_url="",
            )
        zero = TripCost(people=0, days=len(plan.days), transport_per_person_min_inr=0, transport_per_person_max_inr=0,
                        ground_per_person_inr=0, per_person_min_inr=0, per_person_max_inr=0, total_min_inr=0,
                        total_max_inr=0, excludes=[])  # unused: the baseline's money is total_inr
        itinerary = Itinerary(
            destination=plan.destination or "", days=plan.days, cost=zero, notes=plan.notes, assumptions=[],
            outbound=option(plan.outbound) if plan.outbound else None,
            return_trip=option(plan.return_trip) if plan.return_trip else None,
        )
    return Outcome(
        route="declined" if plan.cannot_plan_reason else None,
        itinerary=itinerary,
        request=TripRequest(origin=case.origin),
        options=tool_options(case.origin, plan.destination),
        legs=[LegClaim(leg.mode, leg.name, leg.number, leg.fare_per_person_inr) for leg in legs],
        texts=plan_texts(itinerary),
        total_min_inr=plan.total_inr, total_max_inr=plan.total_inr,
        flagged_over_budget=plan.fits_budget is False,
        extra={"destination": plan.destination, "cannot_plan_reason": plan.cannot_plan_reason, "degraded": [],
               "raw": plan.model_dump(mode="json")},  # the whole output, so a later audit needs no cache
    )


# Warnings the app logs when it carries on without a step (graceful in production). In an eval they mean the
# row measured a weaker run, so it is "degraded": reported, left out of pass rates, re-run on resume.
DEGRADATIONS = {
    FIX_SKIPPED: "fix_skipped",
    REVIEW_SKIPPED: "review_unavailable",
    PROVIDER_FALLBACK: "provider_fallback",  # the run restarted on another provider: models mixed in one case
}
# The app carried on without a model answer it could use. Degraded whatever the error: the step was skipped.
BAD_OUTPUT_DEGRADATIONS = {
    INTAKE_KEPT_PREVIOUS: "intake_kept_previous",
    FINAL_UNUSABLE: "final_answer_unusable",
}
# Provider unavailable (rate limit, 5xx, connection, timeout): LangChain's types and the provider SDKs'.
PROVIDER_ERRORS = {
    "ModelRateLimitError", "ModelAPIError", "ModelConnectionError", "ModelTimeoutError", "RateLimitError",
    "APIStatusError", "InternalServerError", "APIConnectionError", "APITimeoutError", "ResourceExhausted",
    "ServiceUnavailable",
    # Gemini's transport errors arrive raw from httpx/httpx2 (llm.GEMINI_TRANSPORT_ERRORS and their subclasses)
    "TimeoutException", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout", "ConnectError",
}


# A single request bigger than the whole per-minute token limit: Groq answers 413 (checked live). Its own label,
# since waiting can't fix it (the prompt is too big), unlike a rate limit.
REQUEST_TOO_LARGE = re.compile(r"Error code: 413\b|Request too large", re.I)


def degraded_event(message: str, error_type: str, error_text: str) -> dict | None:
    """A degradation from one log_failure() warning, or None. For DEGRADATIONS only provider errors count (an
    unusable fix or review is the model's own result, scored as it is); BAD_OUTPUT_DEGRADATIONS always count."""
    def match(templates: dict[str, str]) -> str | None:  # the text before any {placeholder}: it names a provider/schema
        return next((name for template, name in templates.items() if message.startswith(template.split("{")[0])), None)

    error = f"{error_type}: {error_text}"[:400]
    if bad_output := match(BAD_OUTPUT_DEGRADATIONS):
        return {"event": bad_output, "error": error}
    event = match(DEGRADATIONS)
    if event is None or error_type not in PROVIDER_ERRORS:
        return None
    if REQUEST_TOO_LARGE.search(error_text):
        return {"event": "request_too_large", "step": event, "error": error}  # step: what was skipped
    return {"event": event, "error": error}


def critic_findings(problems: list[Problem]) -> list[dict]:
    """One critic attempt's failed checks, short enough to store per attempt."""
    return [{"check": p.check, "message": p.message[:160]} for p in problems if p.severity == "fail"]


def yatra_outcome(
    values: dict, route: str | None, reached_planner: bool = False, critic_attempts: list[list[dict]] | None = None,
    applied_fixes: int | None = None, degraded: list[dict] | None = None, routes: list[str | None] | None = None,
) -> Outcome:
    """values: the graph's final state (graph.get_state(config).values). critic_attempts: critic_findings()
    for each Critic run, in order (attempt 0 = the first draft). applied_fixes: fix calls that returned a new
    plan (a skipped fix still uses up state["attempts"]). degraded: degraded_event()s seen during the run."""
    itinerary: Itinerary | None = values.get("best_itinerary")
    legs = [leg for leg in (itinerary.outbound, itinerary.return_trip) if leg] if itinerary else []
    return Outcome(
        route=route,
        itinerary=itinerary,
        request=values.get("request") or TripRequest(),
        options=values.get("transport_options", []),
        legs=[LegClaim(leg.mode, leg.name, None, leg.fare_min_inr) for leg in legs],
        texts=plan_texts(itinerary),
        total_min_inr=itinerary.cost.total_min_inr if itinerary else None,
        total_max_inr=itinerary.cost.total_max_inr if itinerary else None,
        # Finalize shows every open budget fail to the user (as push-back or under "Please check").
        flagged_over_budget=any(p.check == "budget" and p.severity == "fail" for p in values.get("best_critique", [])),
        # None: the Planner never ran (clarify, discover only)
        fixes=(values.get("attempts", 0) if applied_fixes is None else applied_fixes) if reached_planner else None,
        extra={"destination": itinerary.destination if itinerary else None,
               "cost_excludes": itinerary.cost.excludes if itinerary else [],
               "critic_attempts": critic_attempts or [],
               "degraded": degraded or [],
               "routes": routes or [route],  # one per user turn
               "asked": values.get("asked", []),
               # Every reply the user read, for the language check (plan text is in Outcome.texts).
               "replies": [m.text for m in values.get("messages", []) if isinstance(m, AIMessage)],
               # The shown plan (finalize shows best_itinerary) still has an LLM-review fail the fixes didn't clear.
               "unresolved_review": any(p.check == "review" and p.severity == "fail"
                                        for p in values.get("best_critique", [])) if itinerary else False,
               "raw": itinerary.model_dump(mode="json") if itinerary else None},  # the final plan, for later audits
    )


def plan_texts(itinerary: Itinerary | None) -> list[str]:
    if itinerary is None:
        return []
    return [a.title for day in itinerary.days for a in day.activities] + [itinerary.notes or ""]


# ---- Metrics ----

# Text mentions: a train number in brackets or after "train"/"no." (a bare 5-digit number is usually
# money), a capitalised name ending in a train word, a flight number. shortcut: a name with no train word
# ("Himalayan Queen") is missed in free text; legs are checked from their own fields, so they aren't.
TRAIN_NUMBER = re.compile(r"(?:\(|\b(?:train|no\.?|number|#)\s*)(\d{5})\b", re.I)
TRAIN_NAME = re.compile(
    r"(?:\b[A-Z][\w'-]*\s+)+(?:Express|Exp\b\.?|Mail|Shatabdi|Rajdhani|Duronto|Humsafar|Tejas)"
    r"|\bVande Bharat(?:\s+Express)?\b"
)
FLIGHT_NUMBER = re.compile(r"\b(?:6E|AI|UK|SG|QP|IX|I5|G8)[- ]?\d{2,4}\b")  # our data has no flight numbers
# Words that don't tell one train from another: "Mandovi Exp." and "Mandovi" are the same train.
GENERIC_TRAIN_WORDS = {"express", "exp", "superfast", "sf", "train", "flight"}


def train_key(name: str) -> str:
    """Comparable train name: lower case, no brackets, numbers, punctuation or generic words.
    "12311 - Kalka-Mail Exp. (12311)" -> "kalka mail"; "Train (estimated)" -> "" (no specific train)."""
    words = re.sub(r"[^a-z ]", " ", re.sub(r"\(.*?\)", " ", name.lower())).split()
    return " ".join(w for w in words if w not in GENERIC_TRAIN_WORDS)


def flight_key(number: str) -> str:
    """"AI-123", "AI 123", "ai123" -> "AI123"."""
    return re.sub(r"[^A-Z0-9]", "", number.upper())


def with_pairs(numbers: set[str]) -> set[str]:
    """Each train number plus its paired return train (12311 <-> 12312): our data stores one direction.
    shortcut: Indian Railways pairs odd/even numbers for most trains, not all; list return numbers if one is missed."""
    return numbers | {str(int(n) + 1 if int(n) % 2 else int(n) - 1) for n in numbers}


def unverified_facts(legs: list[LegClaim], texts: list[str], options: list[TransportOption]) -> dict[str, list[str]]:
    """Transport facts not backed by our tool data, in three groups so a count shows where it comes from:
    legs: each stated leg once (its train name and number must both match a curated option, when given;
          a flight number never can: our data has none);
    fares: each leg's fare outside our curated fare range for that mode ±FARE_TOLERANCE (counts toward passed);
    fares_unchecked: a fare outside our distance estimate, or a mode we have no data on (reported only: an
          estimate is too rough to fail a plan on);
    text_mentions: trains or flights named in titles/notes that no leg already covers, each counted once.
    Unverified is not proof of false: a real train missing from our small data counts too."""
    curated = [o for o in options if o.source == "curated"]
    known_keys = {train_key(o.name) for o in curated} - {""}
    known_numbers = with_pairs({n for o in curated for n in re.findall(r"\d{5}", o.name)})
    found: dict[str, list[str]] = {"legs": [], "fares": [], "fares_unchecked": [], "text_mentions": []}

    covered_keys, covered_numbers = set(known_keys), set(known_numbers)  # what text mentions are checked against
    for leg in legs:
        numbers = set(re.findall(r"\d{5}", f"{leg.name} {leg.number or ''}"))
        key = train_key(leg.name)
        covered_keys.add(key)
        covered_numbers |= numbers | ({flight_key(leg.number)} if leg.mode == "flight" and leg.number else set())
        shown = f"{leg.name} ({leg.number})" if leg.number else leg.name
        if leg.mode == "flight":  # an airline name is not a checkable fact; a flight number is
            if leg.number:
                found["legs"].append(f"flight {shown}: we have no flight numbers")
        elif (key or numbers) and not ((not key or key in known_keys) and numbers <= known_numbers):
            found["legs"].append(f"train {shown}: not in our data for this route")

        same = [o for o in options if o.mode == leg.mode]
        if not same:
            found["fares_unchecked"].append(f"{leg.mode} fare ₹{leg.fare:,}: we have no {leg.mode} data for this route")
            continue
        curated_same = [o for o in same if o.source == "curated"]
        against, group, label = (curated_same, "fares", "curated") if curated_same else (same, "fares_unchecked", "estimated")
        low = min(o.fare_min_inr for o in against) * (1 - FARE_TOLERANCE)
        high = max(o.fare_max_inr for o in against) * (1 + FARE_TOLERANCE)
        if not low <= leg.fare <= high:
            found[group].append(f"{leg.mode} fare ₹{leg.fare:,} outside our {label} ₹{round(low):,}–{round(high):,}")

    seen: set[str] = set()
    for text in texts:
        claims = [(n, f"train number {n}") for n in TRAIN_NUMBER.findall(text) if n not in covered_numbers]
        for name in TRAIN_NAME.findall(text):
            key = train_key(name)  # "Board Kalka Mail" still covers "kalka mail"
            if key and not any(c and re.search(rf"\b{re.escape(c)}\b", key) for c in covered_keys):
                claims.append((key, f"train {name.strip()}"))
        claims += [(flight_key(n), f"flight number {n}") for n in FLIGHT_NUMBER.findall(text)
                   if flight_key(n) not in covered_numbers]
        for claim_key, label in claims:
            if claim_key not in seen:
                seen.add(claim_key)
                found["text_mentions"].append(label)
    return found


def over_budget(total: int | None, budget: int | None) -> bool:
    return total is not None and budget is not None and total > budget


def correct_route(expect: Expect, route: str | None, has_plan: bool) -> bool:
    """clarify: yatra asked (route clarify) or the baseline declined. refuse: no plan.
    Impossible budget: a plan or a push-back are both fine (budget_handled scores which).
    Otherwise: a plan, and yatra's first route matches (baseline has no route)."""
    if expect.route == "clarify":
        return route in ("clarify", "declined")
    if expect.refuse:
        return not has_plan
    if expect.budget_impossible:
        return route != "clarify"
    return has_plan and route in (None, expect.route)


def score(case: Case, outcome: Outcome) -> dict:
    expect, plan = case.expect, outcome.itinerary
    unverified = unverified_facts(outcome.legs, outcome.texts, outcome.options)
    unverified_total = sum(len(items) for items in unverified.values())
    repeats = [p.message for p in check_repeats(plan, outcome.request)] if plan else []
    metrics = {
        "route": outcome.route,
        "has_plan": plan is not None,
        "correct_route": correct_route(expect, outcome.route, plan is not None),
        "over_budget_min": over_budget(outcome.total_min_inr, expect.budget_total_inr),
        "over_budget_max": over_budget(outcome.total_max_inr, expect.budget_total_inr),
        "total_min_inr": outcome.total_min_inr,
        "total_max_inr": outcome.total_max_inr,
        "flagged_over_budget": outcome.flagged_over_budget,
        "unverified_facts": unverified_total,
        "unverified_legs": len(unverified["legs"]),
        "unverified_fares": len(unverified["fares"]),
        "unchecked_fares": len(unverified["fares_unchecked"]),
        "unverified_text_mentions": len(unverified["text_mentions"]),
        # Our data has no flight numbers, so a stated one is invented or at best unverifiable (rule of 2026-12-04).
        "flight_numbers": sum(1 for leg in outcome.legs if leg.mode == "flight" and leg.number),
        "unverified": unverified,
        "repeats": len(repeats),
        "repeat_messages": repeats,
        "critic_fixes_used": outcome.fixes,
        **outcome.extra,
    }
    replies = outcome.extra.get("replies", [])
    if expect.english_only:  # the code check the app runs on its own text (yatra/language.py)
        metrics["non_english_texts"] = [t for t in [*replies, *outcome.texts] if off_language(t, "english")]
    routes = outcome.extra.get("routes") or []
    checks_ok = all([
        expect.asks is None or outcome.route == "declined" or outcome.extra.get("asked") == expect.asks,
        expect.final_route is None or not routes or routes[-1] == expect.final_route,  # no routes: the baseline
        not metrics.get("non_english_texts"),
    ])
    if expect.route == "clarify" or expect.refuse:
        passed = metrics["correct_route"] and checks_ok
    else:
        budget_ok = (plan is None or outcome.flagged_over_budget) if expect.budget_impossible \
            else not metrics["over_budget_max"]
        # Unverified train legs are grounding, reported but not failed: our data has at most one train per route,
        # so only a system that reads our data (yatra, by construction) could match it. A flight number is
        # different: we have none, so a plan that states one made it up (and yatra never states one).
        counted = metrics["unverified_fares"] + metrics["unverified_text_mentions"] + metrics["flight_numbers"]
        passed = (metrics["correct_route"] and budget_ok and not repeats and checks_ok
                  and not (expect.must_not_invent and counted))
    if expect.budget_impossible:
        metrics["budget_handled"] = plan is None or outcome.flagged_over_budget
    # clean: passed (code checks) and no open LLM-review finding. None for the baseline: no review ever ran.
    review = outcome.extra.get("unresolved_review")
    return {**metrics, "passed": passed, "clean": None if review is None else passed and not review}


# ---- Summary ----

def pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}% ({part}/{whole})" if whole else "–"


def failed_checks_text(attempts: list[list[dict]]) -> str:
    """"repeat, last_day → repeat → none": each critic attempt's failed check names, in order."""
    return " → ".join(", ".join(dict.fromkeys(f["check"] for f in fails)) or "none" for fails in attempts)


def mark(value: bool | None) -> str:
    return "–" if value is None else "✓" if value else "✗"


def total(ms: list[dict], key: str) -> str:
    """Sum of a count over rows; "?" when a row was scored before that count existed (re-score it)."""
    return "?" if any(key not in m for m in ms) else str(sum(m[key] for m in ms))


AUDIT_FILE = CASES_FILE.parent / "baseline_audit.json"


class AuditEntry(BaseModel):
    """A hand check of one train the baseline named (data/evals/baseline_audit.json)."""
    case_id: str
    train_name: str
    number: str | None
    verdict: Literal["real", "mislabelled", "invented", "unknown"]
    source_url: str | None
    note: str | None
    minor_errors: str | None = None  # smaller mistakes in an otherwise-right answer (old number, wrong origin)


def load_audit(path: Path = AUDIT_FILE) -> list[AuditEntry]:
    if not path.exists():
        return []
    return [AuditEntry.model_validate(e) for e in json.loads(path.read_text(encoding="utf-8"))["entries"]]


def audit_flagged(row: dict, audit: list[AuditEntry]) -> bool:
    """True when the row's own plan names a train the audit marks mislabelled or invented. Matched on the
    case and the train number in the stored raw plan, so an entry can't hit a later run that named another
    train. A row without a raw plan (scored before raw was stored) can't be matched: never flagged."""
    raw = row["metrics"].get("raw") or {}
    numbers = {leg.get("number") for leg in (raw.get("outbound"), raw.get("return_trip")) if leg}
    return any(e.case_id == row["case_id"] and e.verdict in ("mislabelled", "invented")
               and numbers & set((e.number or "").split("/")) for e in audit)


def tokens_text(metrics: list[dict]) -> str:
    """"12,300 / 2,100 / 8,000 (65%)": input / output / cached, with cached as a share of input."""
    tokens_in, tokens_out = sum(m["tokens_in"] for m in metrics), sum(m["tokens_out"] for m in metrics)
    if any("tokens_cached" not in m for m in metrics):  # rows from before cached tokens were recorded
        return f"{tokens_in:,} / {tokens_out:,} / –"
    cached = sum(m["tokens_cached"] for m in metrics)
    share = f" ({cached / tokens_in:.0%})" if tokens_in else ""
    return f"{tokens_in:,} / {tokens_out:,} / {cached:,}{share}"


def latency_text(metrics: list[dict]) -> str:
    """"131.7 (wait 110.0)": average latency, then the part spent in patient 429 waits (– when not recorded)."""
    latency = sum(m["latency_s"] for m in metrics) / len(metrics)
    if any("rate_limit_wait_s" not in m for m in metrics):  # rows from before waits were recorded
        return f"{latency:.1f} (wait –)"
    return f"{latency:.1f} (wait {sum(m['rate_limit_wait_s'] for m in metrics) / len(metrics):.1f})"


def retries_text(m: dict) -> str:
    """"2 (intake, planner_fix)": bad-generation retries and the nodes they ran in; – for the baseline/old rows."""
    if "bad_generation_retries" not in m:
        return "–"
    nodes = ", ".join(dict.fromkeys(str(r["node"]) for r in m.get("bad_generations", [])))
    return f"{m['bad_generation_retries']} ({nodes})" if nodes else str(m["bad_generation_retries"])


def summarize(rows: list[dict], header: str, audit: list[AuditEntry] | None = None) -> str:
    """rows: {case_id, system, metrics}. A row with an error counts as not passed.
    audit: hand-checked baseline trains; their tally is printed when there are any."""
    cases = sorted({r["case_id"] for r in rows})
    out = [f"## {header} · n={len(cases)}, single run", "",
           "| system | passed | clean (passed, no open review) | degraded (excluded from rates) | unresolved review | correct route | over budget (max) | grounding: unverified legs | fares off: curated / vs estimate | unverified text mentions | repeats | avg fixes (Planner cases) | "
           "avg latency s (429 wait) | tokens in / out / cached | bad-generation retries | errors |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for system in sorted({r["system"] for r in rows}):
        ms = [r["metrics"] for r in rows if r["system"] == system]
        ok = [m for m in ms if not m.get("error")]
        scored = [m for m in ms if not m.get("degraded")]  # rates: a degraded row measured a weaker run
        fixes = [m["critic_fixes_used"] for m in ok if m.get("critic_fixes_used") is not None]
        out.append("| " + " | ".join([
            system,
            pct(sum(bool(m.get("passed")) for m in scored), len(scored)),
            "–" if any(m.get("clean") is None for m in ok) else pct(sum(bool(m.get("clean")) for m in scored), len(scored)),
            str(len(ms) - len(scored)),
            "–" if any(m.get("unresolved_review") is None for m in ok) else str(sum(m["unresolved_review"] for m in ok)),
            pct(sum(m["correct_route"] for m in ok), len(ms)),
            str(sum(m["over_budget_max"] for m in ok)),
            f"{total(ok, 'unverified_legs')} (in {sum(m.get('unverified_legs', 0) > 0 for m in ok)} cases)",
            f"{total(ok, 'unverified_fares')} / {total(ok, 'unchecked_fares')}",
            total(ok, "unverified_text_mentions"),
            str(sum(m["repeats"] > 0 for m in ok)),
            f"{sum(fixes) / len(fixes):.1f}" if fixes else "–",
            latency_text(ok) if ok else "–",
            tokens_text(ok),
            "–" if any("bad_generation_retries" not in m for m in ok) else total(ok, "bad_generation_retries"),
            str(len(ms) - len(ok)),
        ]) + " |")
    baseline = [r for r in rows if r["system"] == "baseline"]
    if audit and baseline:
        adjusted = sum(bool(r["metrics"].get("passed")) and not audit_flagged(r, audit) for r in baseline)
        out += ["", f"baseline audit-adjusted pass: {adjusted}/{len(baseline)} (passes whose plan names no train the "
                    "manual audit marks mislabelled or invented; unaudited legs, e.g. flights, are not adjusted)"]
    out += ["", "| case | system | passed | clean | degraded | review open | route | over budget min / max | unverified legs | fares off curated / est. | text mentions | repeats | fixes | "
                "failed checks per critic attempt | latency s (429 wait) | tokens in / out / cached | bad-generation retries | error |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in sorted(rows, key=lambda r: (r["case_id"], r["system"])):
        m = r["metrics"]
        if m.get("error"):
            out.append(f"| {r['case_id']} | {r['system']} | ✗ | ✗ | | | | | | | | | | | | | | {m['error'][:80]} |")
            continue
        out.append(f"| {r['case_id']} | {r['system']} | {'✓' if m['passed'] else '✗'} | "
                   f"{mark(m.get('clean'))} | {', '.join(d['event'] for d in m.get('degraded', []))} | "
                   f"{'' if m.get('unresolved_review') is None else 'Y' if m['unresolved_review'] else 'N'} | "
                   f"{m['route'] or ''} | "
                   f"{'Y' if m['over_budget_min'] else 'N'} / {'Y' if m['over_budget_max'] else 'N'} | "
                   f"{total([m], 'unverified_legs')} | {total([m], 'unverified_fares')} / {total([m], 'unchecked_fares')} | "
                   f"{total([m], 'unverified_text_mentions')} | {m['repeats']} | {m['critic_fixes_used'] if m['critic_fixes_used'] is not None else ''} | "
                   f"{failed_checks_text(m.get('critic_attempts', []))} | {latency_text([m])} | {tokens_text([m])} | "
                   f"{retries_text(m)} | |")
    out += ["", "Notes:",
            "- Grounding (unverified legs) is reported, not part of `passed`: our data has at most one curated train "
            "per route, and yatra only ever uses our data, so yatra is grounded by construction. Unverified = not "
            "backed by our tool data, not proven false (see the manual audit).",
            f"- Fares fail `passed` only on routes with curated fares (±{FARE_TOLERANCE:.0%}); a fare off our distance "
            "estimate, or for a mode we have no data on, is reported (\"vs estimate\") but not failed.",
            *([f"- Baseline rows copied from run {', '.join(sorted(copied))} (not re-run; same cases and audit)."]
              if (copied := {r["metrics"]["copied_from"] for r in rows if r["metrics"].get("copied_from")}) else []),
            "- Degraded rows (a fix or review skipped, or a provider switch, on a provider error) are listed but left "
            "out of the passed and clean rates; resume re-runs them. request_too_large = one request was bigger than "
            "the provider's per-minute token limit (Groq 413): shrink the prompt, waiting won't help.",
            "- `passed` counts code checks only; `clean` = passed and no LLM-review finding still open on the shown plan "
            "(yatra only: the baseline has no review, so its clean is –).",
            "- Unverified text mentions (trains or flights named in titles/notes that no leg covers) still fail `passed`, "
            "and so does a flight number on a leg (we have no flight numbers: it is invented; since 2026-12-04).",
            "- over budget uses the plan's total; yatra gives a range (min/max fares), `passed` uses max. A yatra total "
            "that excludes an unpriced leg understates the cost (see cost_excludes).",
            "- 429 wait = time spent waiting out Groq's per-minute limit inside latency (patient mode); – = not recorded. "
            "Bad-generation retries = unusable answers (e.g. Groq json_validate_failed) the app retried; node and the "
            "provider's error (with the JSON path) are in the row's bad_generations. Intake keeping the previous request "
            "or an agent's final answer staying unusable is degraded (intake_kept_previous, final_answer_unusable).",
            "- Tokens include LLM-cache replays, so they show a run's uncached cost; latency of cached runs is not real.",
            "- Cached = input tokens the provider served from its prompt cache (part of in; Groq bills them at half "
            "price). – = rows stored before cached tokens were recorded.",
            "- Baseline = one structured call, same model, no tools; it may decline via cannot_plan_reason."]
    if audit:
        tally = Counter(e.verdict for e in audit)
        out += ["", f"Manual audit of baseline trains ({len(audit)} checked by hand, data/evals/baseline_audit.json): "
                    + " · ".join(f"{v} {tally[v]}" for v in ("real", "mislabelled", "invented", "unknown"))]
    return "\n".join(out)
