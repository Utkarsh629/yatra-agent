"""Discovery node: a tool-using agent shortlists destinations; plain code checks and formats its picks."""

import json
import logging
import re

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

from yatra.agents import run_agent_to_schema, run_with_fallback
from yatra.graph.state import TripState
from yatra.language import Language, language_rule, off_language
from yatra.llm import LITE_NOTE, LITE_PROVIDER, get_models
from yatra.models import TripRequest
from yatra.progress import report_step
from yatra.tools.destinations import (
    DEFAULT_DAYS, Candidate, PickInfo, SearchResult, cost_text, fits_budget, make_search_tool,
)

logger = logging.getLogger(__name__)

DISCOVERY_MODEL = "flash"  # DESIGN: agents use Flash
MAX_TOOL_CALLS = 3
MAX_PICKS = 4

# Static (the system prompt): per-request content goes in TRIP_CONTEXT, sent last, so Groq's prompt cache
# (exact prefix match) can reuse the system prompt and the tool definition across requests.
INSTRUCTIONS = f"""You help an Indian family or friend group choose where to travel.
Use the search_destinations tool, starting with the trip facts in the last message as filters.
If a search returns nothing, you may search again without the type or month filter (say so in your
note), but never raise or drop the budget. At most {MAX_TOOL_CALLS} searches.
Then choose the best 3-4 results for THIS group, best first, and explain each in one or two sentences.
Use only facts from the search results. Never write prices or amounts: code shows the cost next
to each pick. Never suggest a place that is not in the results."""

TRIP_CONTEXT = """{group_rule}
{language_rule}

Trip facts (JSON):
{facts}"""

FINAL_ASK = "Now give your final picks."

# A sentence with money in it is dropped from a reason: code owns every amount (DESIGN decision 16).
# \b = word boundary, so "hours" or "Hers" don't match "rs".
MONEY = re.compile(r"₹|\bRs\b|\bINR\b")


class Pick(BaseModel):
    name: str = Field(description="Exactly as written in the search results")
    reason: str = Field(description="One or two sentences, using only facts from the search results")


class DiscoveryResult(BaseModel):
    picks: list[Pick] = Field(description="The best 3-4 destinations, best first; empty if nothing fits")
    note: str | None = Field(default=None, description="Say if you relaxed a filter or nothing fits, and why")


def trip_facts(request: TripRequest) -> tuple[dict, list[str]]:
    """The search filters, worked out in code (not by the LLM), plus the assumptions behind them."""
    group_size, group_note = request.people()
    assumptions = [group_note] if group_note else []
    if request.days is None:  # stated here, in code: the LLM may pass days=4 to the tool, which hides it there
        assumptions.append(f"Trip length not given; assumed {DEFAULT_DAYS} days.")
    budget = request.total_budget()
    if budget is None and request.budget_per_person_inr is not None:  # per-person budget, assumed group
        budget = request.budget_per_person_inr * group_size

    facts = {
        "group_size": group_size,
        "budget_total_inr": budget,
        "days": request.days,
        "month": request.month,
        "type": request.trip_type,
        "what_they_want": request.vibe,
        "members": [member.model_dump() for member in request.members],
    }
    # A dict comprehension: keep only the facts we actually know.
    return {key: value for key, value in facts.items() if value not in (None, [])}, assumptions


def group_rule(request: TripRequest) -> str:
    """Built from the request, like the Planner's group_rules: a rule naming absent members (kids,
    seniors) made the model write about them anyway."""
    kinds = []
    for age, word in (("child", "kids"), ("senior", "seniors")):
        if any(m.age_group == age for m in request.members):
            kinds.append(word)
    if any(m.mobility == "limited" for m in request.members):
        kinds.append("someone with limited mobility")
    kinds.extend(sorted({f"{m.diet} eaters" for m in request.members if m.diet in ("veg", "jain")}))
    if not kinds:
        return "No kids, seniors, diet or mobility needs were described: don't mention any."
    return (f"The group has {', '.join(kinds)}. Mention only these needs; family_notes describe who a "
            "place suits in general, so use them only where they match this group.")


def sentences(text: str) -> list[str]:
    # Split at the space after . ! or ? ((?<=...) looks behind), but not after "Rs." ((?<!...)).
    return [s for s in re.split(r"(?<=[.!?])(?<!Rs\.)\s+", text.strip()) if s]


def strip_money(reason: str) -> str:
    """Drop every sentence that mentions money; keep the rest of the reason."""
    return " ".join(s for s in sentences(reason) if not MONEY.search(s))


def clean_reason(pick: Pick, candidate: Candidate, language: Language = "english") -> str:
    """The reason without money; if nothing is left, or it isn't in the reply language (the code check on
    Discovery's text), the first money-free sentence of the destination's own description from the dataset."""
    reason = strip_money(pick.reason)
    if reason and not off_language(reason, language):
        return reason
    if reason:
        logger.warning("Replaced %s's reason: not in %s", candidate.name, language)
    return next((s for s in sentences(candidate.description) if not MONEY.search(s)), "")


def search_results(messages: list[AnyMessage]) -> list[SearchResult]:
    """Every SearchResult the tool returned during the agent run (the artifact the model never sees)."""
    return [m.artifact for m in messages if isinstance(m, ToolMessage) and isinstance(m.artifact, SearchResult)]


def keep_valid_picks(
    picks: list[Pick], results: list[SearchResult], month: int | None, budget: int | None,
    language: Language = "english",
) -> tuple[list[tuple[Pick, Candidate]], list[str]]:
    """Code checks on the agent's picks: must be a place the tool returned, in season, within budget;
    money is removed from the reason. Returns the kept (pick, candidate) pairs and the assumptions
    of the searches they came from."""
    kept: list[tuple[Pick, Candidate]] = []
    assumptions: list[str] = []
    for pick in picks:
        found = [(c, r) for r in results for c in r.candidates if c.name.lower() == pick.name.strip().lower()]
        if not found:
            logger.warning("Dropped pick %r: not in the search results", pick.name)
            continue
        candidate, result = found[0]
        if month is not None and month in candidate.avoid_months:
            logger.warning("Dropped pick %r: off-season in month %d", candidate.name, month)
            continue
        if not fits_budget(candidate, budget):
            logger.warning("Dropped pick %r: over budget", candidate.name)
            continue
        if any(c.name == candidate.name for _, c in kept):
            continue  # the model listed it twice
        kept.append((pick.model_copy(update={"reason": clean_reason(pick, candidate, language)}), candidate))
        assumptions.extend(result.assumptions)
    return kept[:MAX_PICKS], assumptions


def found_places(messages: list[AnyMessage]) -> bool:
    """Discovery's enough() check: stop the tool loop once a search returned at least one place.
    An empty search keeps the loop going, so the model can retry with relaxed filters."""
    return any(result.candidates for result in search_results(messages))


def pick_info(kept: list[tuple[Pick, Candidate]], assumptions: list[str], note: str | None) -> PickInfo:
    footnote = None
    if any(c.transport_total_inr is not None for _, c in kept):
        footnote = "* Estimates. Stay includes food, local travel and entry fees."
    elif kept:
        footnote = "* Estimate for stay, food, local travel and entry fees; trains/flights are extra."
    # dict.fromkeys drops duplicates but keeps the first-seen order (a set would scramble it).
    return PickInfo(note=note, footnote=footnote, assumptions=list(dict.fromkeys(assumptions)))


def with_reasons(kept: list[tuple[Pick, Candidate]]) -> list[Candidate]:
    """The picks as saved in state and sent to the UI, each carrying its checked reason."""
    return [c.model_copy(update={"reason": pick.reason or None}) for pick, c in kept]


def format_reply(kept: list[tuple[Pick, Candidate]], assumptions: list[str], note: str | None) -> str:
    """The terminal/chat text, built from the same pieces the UI gets (pick_info, cost_text)."""
    info = pick_info(kept, assumptions, note)
    lines = [info.note, ""] if info.note else []
    if not kept:
        lines.append("None of the destinations I know fit this trip. Try a bigger budget, another month or another type of place.")
    else:
        lines.append(f"Here are {len(kept)} options:\n")
        for number, (pick, c) in enumerate(kept, start=1):  # enumerate gives (index, item) pairs
            lines.append(f"{number}. {c.name}, {c.state} ({c.type}): {cost_text(c)}*")
            if pick.reason:  # empty only if the description had no money-free sentence either
                lines.append(f"   {pick.reason}")
        lines.append(f"\n{info.footnote}")
    if info.assumptions:
        lines.append("Assumptions:")
        lines.extend(f"- {a}" for a in info.assumptions)
    if kept:
        lines.append("\nReply with a number or a name to pick one.")
    return "\n".join(lines)


def discovery(state: TripState) -> dict:
    report_step("Finding destinations that fit…")
    request = state.get("request") or TripRequest()
    language = state.get("language", "english")
    facts, assumptions = trip_facts(request)

    # The latest user message keeps nuance the extracted facts may miss.
    prompt = [
        SystemMessage(INSTRUCTIONS),
        state["messages"][-1],
        HumanMessage(TRIP_CONTEXT.format(group_rule=group_rule(request), language_rule=language_rule(language),
                                         facts=json.dumps(facts, ensure_ascii=False))),
    ]
    search_tool = make_search_tool(request)  # origin and transport fixed in code, not by the LLM
    # Whole-run fallback (see run_with_fallback): a failed provider restarts from the original prompt.
    provider, conversation, result = run_with_fallback(
        get_models(DISCOVERY_MODEL),
        lambda provider, llm: (provider, *run_agent_to_schema(
            provider, llm, [search_tool], prompt, MAX_TOOL_CALLS, DiscoveryResult, FINAL_ASK,
            found_places,
        )),
    )
    result = result or DiscoveryResult(picks=[])  # unusable final answer: treat as "nothing fits"
    if result.note and off_language(result.note, language):  # the code check: the note is optional, drop it
        logger.warning("Dropped Discovery's note: not in %s", language)
        result = result.model_copy(update={"note": None})

    kept, search_assumptions = keep_valid_picks(
        result.picks, search_results(conversation), request.month, facts.get("budget_total_inr"), language,
    )
    all_assumptions = assumptions + search_assumptions + ([LITE_NOTE] if provider == LITE_PROVIDER else [])
    reply = format_reply(kept, all_assumptions, result.note)
    return {"messages": [AIMessage(reply)], "candidates": with_reasons(kept),
            "pick_info": pick_info(kept, all_assumptions, result.note)}
