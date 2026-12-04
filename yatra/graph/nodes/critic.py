"""Critic node: code checks, then (only if those pass) one Flash-Lite sense review. Routes to the
fix call or to finalize, which writes the one reply the user sees."""

import json
import logging
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from yatra.critic import UNFIXABLE_HEADLINE, UNFIXABLE_SUGGESTION, Problem, check_itinerary, fail, warn
from yatra.graph.nodes.planner import MAX_FIX_ATTEMPTS, find_destination, format_itinerary
from yatra.graph.state import TripState
from yatra.itinerary import Itinerary
from yatra.llm import REVIEW_SKIPPED, get_structured, log_failure
from yatra.models import Destination, TripRequest
from yatra.progress import report_step

logger = logging.getLogger(__name__)

REVIEW_MODEL = "lite"  # DESIGN: the review is a judgement call on a finished plan; Flash-Lite is enough

# Static (the system prompt); the destination, trip and plan go in the last message (Groq prompt caching).
REVIEW_INSTRUCTIONS = """You check a family trip plan for India for clear mistakes only.
Report a finding only if it is clearly wrong, in one of these ways:
- wrong for the season or weather of the travel month (see best and avoid months);
- unsuitable for a listed member (e.g. a steep trek for someone with limited mobility, or a seafood or
  meat food tour that includes a veg or jain member);
- a place that is not in or near the destination;
- travel within a day that cannot work in the time given;
- an accessibility claim (wheelchair access, step-free, "flat", "no stairs", lifts) that the destination
  notes don't state.
Report only concrete problems: one that contradicts the destination facts, timing that cannot work,
or a seasonal closure. Don't guess: if you would need "may", "likely", "usually" or "can be" to say it,
leave it out. Don't comment on cost, transport choice, taste or style. Each finding names the day number
and copies the activity title exactly. If the plan is fine, return an empty list.
The destination, trip and plan are in the last message as JSON."""


class ReviewFinding(BaseModel):
    # Groq strict mode: every field required; null stands for "not given".
    day: int | None = Field(description="Day number the mistake is on")
    activity: str | None = Field(description="The activity's title, copied exactly from the plan")
    problem: str = Field(description="What is clearly wrong, and why")


class Review(BaseModel):
    findings: list[ReviewFinding] = Field(description="Clear mistakes only; an empty list if the plan is fine")


def count_fails(problems: list[Problem]) -> int:
    return sum(1 for p in problems if p.severity == "fail")  # sum of 1s = how many match


def rank(problems: list[Problem]) -> tuple[int, int]:
    """Lower is better: code-check fails first (facts and our own rules), then LLM-review fails (judgement)."""
    review = sum(1 for p in problems if p.severity == "fail" and p.check == "review")
    return count_fails(problems) - review, review


# A guess, not a fact: the user checks it ("Please check") instead of the fix call acting on it. Only lowercase
# "may": "May" is the month. shortcut: a word list misses other hedges; extend it from eval findings.
HEDGE = re.compile(r"\b(?:may|[Mm]ight|[Ll]ikely|[Uu]sually|[Cc]an be|[Pp]ossibly|[Pp]robably)\b")


def to_problem(finding: ReviewFinding, itinerary: Itinerary) -> Problem:
    """A finding that names a real day and activity can be fixed: a fixable fail, unless it is hedged
    (a warning that keeps its place). A vague one (no day, or an activity not in the plan) gives the fix
    call nothing to act on: a warning."""
    day = next((d for d in itinerary.days if d.day == finding.day), None)  # next(..., None): first match or None
    wanted = (finding.activity or "").strip().lower()
    named = day is not None and wanted != "" and any(
        wanted in a.title.lower() or a.title.lower() in wanted for a in day.activities
    )
    if named:
        message = f"Day {finding.day}: '{finding.activity}': {finding.problem}"
        return warn("review", message) if HEDGE.search(finding.problem) else fail("review", message)
    return warn("review", finding.problem)


def review(itinerary: Itinerary, request: TripRequest, destination: Destination) -> list[Problem]:
    facts = {
        "destination": destination.model_dump(include={"name", "type", "best_months", "avoid_months", "family_notes"}),
        "month": request.month,
        "members": [member.model_dump() for member in request.members],
        "days": [day.model_dump() for day in itinerary.days],
    }
    prompt = [
        SystemMessage(REVIEW_INSTRUCTIONS),
        HumanMessage("Check the plan. Destination and trip (JSON):\n"
                     + json.dumps(facts, ensure_ascii=False, separators=(",", ":"))),
    ]
    try:
        result = get_structured(REVIEW_MODEL, Review).invoke(prompt)
    except Exception as error:
        # Rate limit on every provider (Groq's tokens-per-minute during retries), or an unusable reply:
        # the code checks already passed, so finish without the review rather than fail the plan.
        log_failure(logger, REVIEW_SKIPPED, error)
        return [warn("review", "The sense check was unavailable this time.")]
    return [to_problem(finding, itinerary) for finding in result.findings]


def critic(state: TripState) -> dict:
    report_step("Checking the fixed plan…" if state.get("attempts") else "Checking the plan…")
    request = state.get("request") or TripRequest()
    itinerary = state["itinerary"]
    destination = find_destination(request)
    problems = check_itinerary(itinerary, request, destination, state.get("transport_options", []),
                               state.get("language", "english"))
    if count_fails(problems) == 0:  # the review costs an LLM call: only on plans the code accepts
        problems += review(itinerary, request, destination)

    # Keep the best attempt (a fix can make things worse); on a tie the later one, which answered more feedback.
    best, best_problems = state.get("best_itinerary"), state.get("best_critique", [])
    if best is None or rank(problems) <= rank(best_problems):
        best, best_problems = itinerary, problems
    return {"critique": problems, "best_itinerary": best, "best_critique": best_problems}


def after_critic(state: TripState) -> str:
    """Plain-code routing: fix while a fixable fail is open and attempts remain. An unfixable fail (an impossible
    budget) doesn't stop the fixes: the plan under "If you can stretch the budget" should still be sound."""
    fixable = any(p.severity == "fail" and p.fixable for p in state.get("critique", []))
    return "fix" if fixable and state.get("attempts", 0) < MAX_FIX_ATTEMPTS else "final"


def finalize(state: TripState) -> dict:
    """The one reply for a plan: the best attempt, with whatever is still open listed for the user."""
    itinerary = state["best_itinerary"]
    problems = state.get("best_critique", [])
    unfixable = [p for p in problems if p.severity == "fail" and not p.fixable]

    lines = []
    if unfixable:  # push back first (the impossible-request case), then still be useful
        lines.append(UNFIXABLE_HEADLINE)
        lines.extend(p.message for p in unfixable)
        lines.append(UNFIXABLE_SUGGESTION + "\n")
        lines.append("If you can stretch the budget:\n")
    lines.append(format_itinerary(itinerary))
    # Fails still open after the retries are shown like warnings: the user decides.
    open_items = [p.message for p in problems if p not in unfixable]
    if open_items:
        lines.append("\nPlease check:")
        lines.extend(f"- {message}" for message in open_items)
    return {"messages": [AIMessage("\n".join(lines))]}
