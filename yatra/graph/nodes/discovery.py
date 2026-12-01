"""Discovery node: a tool-using agent shortlists destinations; plain code checks and formats its picks."""

import json
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

from yatra.agents import run_tool_agent
from yatra.graph.state import TripState
from yatra.llm import FALLBACK_ERRORS, get_models, is_bad_generation, structured
from yatra.models import TripRequest
from yatra.tools.destinations import STAY_SHARE_OF_BUDGET, Candidate, SearchResult, search_destinations_tool

logger = logging.getLogger(__name__)

DISCOVERY_MODEL = "flash"  # DESIGN: agents use Flash
MAX_TOOL_CALLS = 3
MAX_PICKS = 4
DEFAULT_GROUP_SIZE = 2  # used only if the user never answered Clarify's group-size question
FINAL_ATTEMPTS = 2  # structured final answer: first try + one retry

INSTRUCTIONS = """You help an Indian family or friend group choose where to travel.
Use the search_destinations tool, starting with the trip facts below as filters.
If a search returns nothing, you may search again without the type or month filter (say so in your
note), but never raise or drop the budget. At most {max_calls} searches.
Then choose the best 3-4 results for THIS group, best first, and explain each in one or two sentences.
Use only facts from the search results (season, family notes, description). Don't restate the cost:
it is shown next to each pick. Mention kids, seniors or diet only if the trip facts list such members.
Never suggest a place that is not in the results.

Trip facts (JSON):
{facts}"""

FINAL_ASK = "Now give your final picks."


class Pick(BaseModel):
    name: str = Field(description="Exactly as written in the search results")
    reason: str = Field(description="One or two sentences, using only facts from the search results")


class DiscoveryResult(BaseModel):
    picks: list[Pick] = Field(description="The best 3-4 destinations, best first; empty if nothing fits")
    note: str | None = Field(default=None, description="Say if you relaxed a filter or nothing fits, and why")


def trip_facts(request: TripRequest) -> tuple[dict, list[str]]:
    """The search filters, worked out in code (not by the LLM), plus the assumptions behind them."""
    assumptions = []
    group_size = request.group_size or len(request.members)
    if group_size == 0:
        group_size = DEFAULT_GROUP_SIZE
        assumptions.append(f"Group size not given; assumed {DEFAULT_GROUP_SIZE} people.")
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


def search_results(messages: list[AnyMessage]) -> list[SearchResult]:
    """Every SearchResult the tool returned during the agent run (the artifact the model never sees)."""
    return [m.artifact for m in messages if isinstance(m, ToolMessage) and isinstance(m.artifact, SearchResult)]


def keep_valid_picks(
    picks: list[Pick], results: list[SearchResult], month: int | None, budget: int | None
) -> tuple[list[tuple[Pick, Candidate]], list[str]]:
    """Code checks on the agent's picks: must be a place the tool returned, in season, within budget.
    Returns the kept (pick, candidate) pairs and the assumptions of the searches they came from."""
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
        if budget is not None and candidate.estimated_ground_cost_inr > budget * STAY_SHARE_OF_BUDGET:
            logger.warning("Dropped pick %r: over budget", candidate.name)
            continue
        if any(c.name == candidate.name for _, c in kept):
            continue  # the model listed it twice
        kept.append((pick, candidate))
        assumptions.extend(result.assumptions)
    return kept[:MAX_PICKS], assumptions


def format_reply(kept: list[tuple[Pick, Candidate]], assumptions: list[str], note: str | None) -> str:
    lines = [note, ""] if note else []
    if not kept:
        lines.append("None of the destinations I know fit this trip. Try a bigger budget, another month or another type of place.")
    else:
        lines.append(f"Here are {len(kept)} options:\n")
        for number, (pick, c) in enumerate(kept, start=1):  # enumerate gives (index, item) pairs
            lines.append(f"{number}. {c.name}, {c.state} ({c.type}): about ₹{c.estimated_ground_cost_inr:,} for the group*")
            lines.append(f"   {pick.reason}")
        lines.append("\n* Estimate for stay, food, local travel and entry fees; trains/flights are extra.")
    if assumptions:
        lines.append("Assumptions:")
        # dict.fromkeys drops duplicates but keeps the first-seen order (a set would scramble it).
        lines.extend(f"- {a}" for a in dict.fromkeys(assumptions))
    if kept:
        lines.append("\nReply with a number or a name to pick one.")
    return "\n".join(lines)


def run_discovery(
    provider: str, llm: BaseChatModel, prompt: list[AnyMessage]
) -> tuple[list[AnyMessage], DiscoveryResult]:
    """One full agent run on one model: the tool loop, then the structured final answer.
    The final answer uses the same model (no per-call fallback), so providers never mix in one run."""
    conversation = run_tool_agent(llm, [search_destinations_tool], prompt, MAX_TOOL_CALLS)
    finisher = structured(provider, llm, DiscoveryResult).with_retry(
        retry_if_exception_type=is_bad_generation, stop_after_attempt=FINAL_ATTEMPTS,
        wait_exponential_jitter=False,
    )
    try:
        result = finisher.invoke([*conversation, HumanMessage(FINAL_ASK)])
    except Exception as error:
        if not is_bad_generation(error):
            raise  # rate limits etc. reach discovery(), which restarts on the next provider
        logger.warning("Discovery final answer unusable after %d attempts", FINAL_ATTEMPTS)
        result = None
    return conversation, result or DiscoveryResult(picks=[])


def discovery(state: TripState) -> dict:
    request = state.get("request") or TripRequest()
    facts, assumptions = trip_facts(request)

    # The latest user message keeps nuance the extracted facts may miss.
    prompt = [
        SystemMessage(INSTRUCTIONS.format(max_calls=MAX_TOOL_CALLS, facts=json.dumps(facts, ensure_ascii=False))),
        state["messages"][-1],
    ]
    # Whole-run fallback: if Gemini fails mid-loop, restart from the original prompt on the next
    # provider, so Groq never sees Gemini's content blocks or thought signatures.
    models = list(get_models(DISCOVERY_MODEL).items())  # [(provider, model), ...]
    for attempt, (provider, llm) in enumerate(models, start=1):
        try:
            conversation, result = run_discovery(provider, llm, prompt)
            break
        except FALLBACK_ERRORS:
            if attempt == len(models):
                raise  # no provider left
            logger.warning("Discovery on %s failed; restarting on the next provider", provider, exc_info=True)

    kept, search_assumptions = keep_valid_picks(
        result.picks, search_results(conversation), request.month, facts.get("budget_total_inr")
    )
    reply = format_reply(kept, assumptions + search_assumptions, result.note)
    return {"messages": [AIMessage(reply)], "candidates": [candidate for _, candidate in kept]}
