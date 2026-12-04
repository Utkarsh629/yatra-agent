"""Planner node: a tool-using agent drafts the day-by-day plan; plain code attaches real fares and costs it."""

import difflib
import json
import logging
import re

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from yatra.agents import FINAL_ATTEMPTS, run_agent_to_schema, run_with_fallback
from yatra.graph.state import TripState
from yatra.itinerary import (
    DEFAULT_PACE, LAST_DAY_ENDS_BY, MAX_ACTIVITIES_PER_DAY, Itinerary, PlannerDraft, build_itinerary,
    leg_text, light_day_limit,
)
from yatra.language import language_rule
from yatra.llm import (
    FIX_SKIPPED, LITE_NOTE, LITE_PROVIDER, get_models, invoke_with_feedback, log_failure, structured,
)
from yatra.models import Destination, TripRequest, destinations_by_name
from yatra.progress import report, report_step
from yatra.tools.destinations import DEFAULT_DAYS
from yatra.tools.transport import (
    TransportResult, distance_km, for_model, load_cities, load_rates, run_search, search_flights_tool,
    search_trains_tool,
)

logger = logging.getLogger(__name__)

PLANNER_MODEL = "flash"  # DESIGN: agents use Flash
MAX_TOOL_CALLS = 4  # one round: trains and/or flights (a model may repeat a call)
MAX_FIX_ATTEMPTS = 2  # DESIGN: the Critic sends a plan back at most twice

INTRO = "You plan a day-by-day trip in India for a family or friend group.\n\n"

SEARCH_STEP = """First search transport with the tools you have, from the origin to the destination in the trip facts
(one search per tool is enough). Then write the plan:
"""

FIX_STEP = """A checker found problems in the plan below. Fix only these problems and return the full plan.
The transport options from the earlier search are listed with it: choose from them, there is no new search.
The rules still apply:
"""

# Shared by the Planner and planner_fix, so the two can never drift apart. Static text only (the system
# prompt): everything about this trip goes in TRIP_CONTEXT, sent last, so Groq's prompt cache (exact prefix
# match) can reuse the system prompt and tool definitions across requests.
RULES = """- Day 1 is the arrival day and the last day is the departure day; both count in the trip's days.
- Day 1 starts no earlier than the chosen outbound option's "day1_starts_from" time (arrival plus
  time to settle in). If that option has "overnight": true, day 1 is a light day (limit under "This trip").
  If it has "late_arrival": true, day 1 has no activities (an empty list): the family arrives at night.
- On the last day, every activity ends by the chosen return option's "last_day_ends_by" (it leaves time for the
  road to the station or airport and the train or flight home); never later than {cutoff}.
- Don't list the journey as activities: arriving, departing, and transfers between the station or airport
  and the destination (named under "This trip") are already in the plan's transport. Plan only time at the
  destination. A sightseeing ride (e.g. a heritage train) is fine as an activity on a middle day.
- A day trip out of town: the activity's start-end must include the drive there and back.
  Hill roads are slow: allow at most {road_kmph} km/h, so 40 km each way is close to 3 hours of driving.
- Visit each place once: don't repeat an activity or a named place (a market, a road, a viewpoint)
  on another day. An easy stroll on the arrival or departure evening is fine.
- Never state accessibility facts (wheelchair access, step-free, "flat", "no stairs", lifts) unless
  the destination notes say so. Describe the effort instead: "short walk", "mostly by car", "some steps".
- Keep to the pace limit under "This trip" (activities a day).
  Don't list meals, hotel check-in or rest as activities.
- Times are 24-hour HH:MM, and activities on one day never overlap.
- Never assume ages or needs the user didn't state. Destination notes about seniors or kids
  apply only if such members are listed.
- Notes are only tips specific to this trip; don't repeat these rules or say what the plan leaves out.
- Use the destination notes; suggest only real places in or near the destination.
- Choose transport by copying an option id from the search results, for going and for coming back
  (the same id is fine). Use only option ids that appear in the tool results. Prefer options that
  fit the budget. Between two about equally good options, prefer the one without "runs" (it runs
  daily); a train with "runs" that is clearly better is fine. Never write prices.
"""

# The per-request part, sent as the last message before the conversation continues.
TRIP_CONTEXT = """This trip:
- {days} days: day 1 is the arrival day, day {days} is the departure day.
- Pace "{pace}": at most {max_activities} activities a day; a light day 1 (overnight arrival) has at most {light_max} activities.
- The journey's transfers are between {hubs} and {destination}.
{group_rules}- {language_rule}

Trip facts (JSON):
{facts}"""


def rules_text() -> str:
    """The static rules: the same text for every trip (constants and data-file rates only)."""
    return RULES.format(cutoff=LAST_DAY_ENDS_BY, road_kmph=round(load_rates().last_mile.hill_speed_kmph))


FINAL_ASK = "Now write the final plan."

UNCHANGED_REPLY = (
    "Your plan is above. Tell me what to change (days, budget, pace, who's coming or the destination) "
    "and I'll re-plan."
)


TRIP_TYPES = "hills, beach, heritage, spiritual, wildlife or a city"


def places_near(name: str, count: int = 3) -> list[str]:
    """Our destinations nearest to a place we know only as a city (origin_cities.json has its lat/lon)."""
    supported, nearby = load_cities()
    city = next((c for c in [*supported, *nearby]
                 if name.strip().lower() in {c.name.lower(), *(a.lower() for a in c.aliases)}), None)
    if city is None:
        return []
    places = {d.name: d for d in destinations_by_name().values()}.values()  # each place once (aliases repeat it)
    return [d.name for d in sorted(places, key=lambda d: distance_km(city.lat, city.lon, d.lat, d.lon))[:count]]


def unknown_destination_reply(name: str) -> str:
    """Said in the same turn the place is named, before any question: a close name, else places near it,
    else the kinds of trip we can suggest from."""
    known = destinations_by_name()
    # Fuzzy match on names and aliases. 0.7, not difflib's default 0.6: with ~130 names, 0.6 let in weak
    # look-alikes ("Shimlaa" also matched Kohima, "Manalli" Majuli).
    close = list(dict.fromkeys(known[c].name for c in difflib.get_close_matches(name.lower(), known, n=5, cutoff=0.7)))
    if close:
        return f"I don't have data on {name} yet. Did you mean {' or '.join(close[:3])}?"
    near = places_near(name)
    if near:
        return (f"I don't have data on {name} yet. Places I know near it: {', '.join(near)}. Or tell me the kind "
                f"of trip you want ({TRIP_TYPES}) and I'll suggest places.")
    return (f"I don't have data on {name} yet. Tell me the kind of trip you want ({TRIP_TYPES}) "
            "and I'll suggest places I know.")


def unknown_destination(state: TripState) -> dict:
    """Router's unknown-destination route (code, no LLM). The place is dropped from the request, so the next
    turn doesn't stop on it again; the old plan is cleared, as the Planner did when it found an unknown place."""
    request = state["request"]
    return {"messages": [AIMessage(unknown_destination_reply(request.destination or "that place"))],
            "request": request.model_copy(update={"destination": None}),
            "itinerary": None, "planned_request": None}


def tools_for(request: TripRequest) -> list[BaseTool]:
    if request.origin is None:
        return []  # nowhere to search from: both legs end up unpriced, and the total says so
    if request.transport == "train":
        return [search_trains_tool]
    if request.transport == "flight":
        return [search_flights_tool]
    return [search_trains_tool, search_flights_tool]


def trip_facts(request: TripRequest, destination: Destination, days: int, pace: str) -> dict:
    """Only what the Planner needs: compact facts keep each call small (Groq's free tier is ~8K tokens/min)."""
    people, _ = request.people()
    facts = {
        "destination": destination.model_dump(include={
            "name", "state", "type", "best_months", "avoid_months", "nearest_airport", "nearest_station",
            "family_notes", "description",
        }),
        "origin": request.origin,
        "days": days,
        "month": request.month,
        "people": people,
        "members": [member.model_dump() for member in request.members],
        "pace": pace,
        "budget_total_inr": request.total_budget(),
        "transport_preference": request.transport,
    }
    return {key: value for key, value in facts.items() if value not in (None, [])}


TOOL_MODES = {search_trains_tool.name: "train", search_flights_tool.name: "flight"}


def one_round(messages: list[AnyMessage]) -> bool:
    """The Planner's enough(): stop after the model's first round of tool calls. A later turn only ever
    wrote a long plain-text plan before the structured answer (eval run 20261203-2e5efb, ~2K tokens)."""
    return True


def missing_searches(
    tools: list[BaseTool], messages: list[AnyMessage], origin: str, destination: str,
) -> list[tuple[str, str, TransportResult]]:
    """(tool name, model text, result) for each offered search with no successful result in messages
    (skipped, or called with a wrong name). Run in code with the trip's own names. The search reads
    static data, so calling this again on the same messages gives the same results."""
    done = {m.name for m in messages if isinstance(m, ToolMessage) and m.status == "success"}
    return [(tool.name, *run_search(TOOL_MODES[tool.name], origin, destination))
            for tool in tools if tool.name not in done]


def transport_results(messages: list[AnyMessage]) -> list[TransportResult]:
    """Every TransportResult the tools returned during the run (the artifact the model never sees)."""
    return [m.artifact for m in messages if isinstance(m, ToolMessage) and isinstance(m.artifact, TransportResult)]


def format_itinerary(itinerary: Itinerary) -> str:
    cost = itinerary.cost
    lines = [f"{itinerary.destination}: {cost.days}-day plan for {cost.people}\n"]
    lines += leg_text("Getting there", itinerary.outbound)
    lines += leg_text("Coming back", itinerary.return_trip, back=True)
    for day in itinerary.days:
        lines.append(f"\nDay {day.day}: {day.title}")
        for a in day.activities:
            suits = f", suits {', '.join(a.suits)}" if a.suits else ""
            lines.append(f"  {a.start}–{a.end} {a.title} ({a.effort}{suits})")
    lines.append(f"\nCost: {cost.per_person_text()}; {cost.total_text()}.")
    if itinerary.notes:
        lines.append(f"Notes: {itinerary.notes}")
    lines.append("Assumptions:")
    lines.extend(f"- {a}" for a in itinerary.assumptions)
    return "\n".join(lines)


def find_destination(request: TripRequest) -> Destination | None:
    return destinations_by_name().get((request.destination or "").strip().lower())


def plan_setup(request: TripRequest, destination: Destination, language: str = "english") -> tuple[str, list[str]]:
    """The trip context (this trip's numbers, member rules, language, facts) and the assumptions behind the
    defaults it applies. The static rules are rules_text(), in the system prompt."""
    assumptions = []
    days = request.days
    if days is None:
        days = DEFAULT_DAYS
        assumptions.append(f"Trip length not given; planned {DEFAULT_DAYS} days.")
    pace = request.pace
    if pace is None:
        pace = DEFAULT_PACE
        assumptions.append(f"Pace not given; planned at a {DEFAULT_PACE} pace.")
    if request.origin is None:
        assumptions.append("Starting city not given; transport not priced.")

    facts = trip_facts(request, destination, days, pace)
    context = TRIP_CONTEXT.format(
        days=days, pace=pace, max_activities=MAX_ACTIVITIES_PER_DAY[pace], light_max=light_day_limit(pace),
        hubs=hub_names(destination), destination=destination.name, group_rules=group_rules(request),
        language_rule=language_rule(language), facts=json.dumps(facts, ensure_ascii=False, separators=(",", ":")),
    )
    return context, assumptions


def hub_names(destination: Destination) -> str:
    """The station/airport the journey uses, as the prompt names them: "Kalka or Chandigarh".
    The dataset fields are prose ("Kalka (mainline railhead, about 80 km by road); ..."): keep the name."""
    hubs = [re.split(r"[(;,]", hub)[0].strip() for hub in (destination.nearest_station, destination.nearest_airport) if hub]
    return " or ".join(dict.fromkeys(hubs)) or "the station or airport"


def group_rules(request: TripRequest) -> str:
    """Member rules only for needs the user stated: rules about absent members made the model invent them."""
    if not request.members:
        return '- No members were described: leave "suits" empty, and don\'t assume any special needs.\n'
    lines = ['- Every day has something for each member: put their labels in "suits" (empty = everyone).\n']
    if any(m.mobility == "limited" for m in request.members):
        lines.append("- Members with limited mobility need easy activities (little walking, no steep steps).\n")
    if any(m.diet in ("veg", "jain") for m in request.members):
        lines.append("- Some members are veg or jain: say in notes where they can eat, "
                     "and plan no food activity they can't join.\n")
    return "".join(lines)


# A new plan starts with an empty critique history (see the Critic node).
FRESH_CRITIQUE = {"attempts": 0, "critique": [], "best_itinerary": None, "best_critique": []}


def planner(state: TripState) -> dict:
    """Drafts and stores the itinerary; the Critic checks it and finalize writes the reply.
    Replies itself only when there is no plan to check (unknown destination, unusable draft)."""
    request = state.get("request") or TripRequest()
    destination = find_destination(request)
    if destination is None:  # no LLM call: we can't cost a place we have no data on
        # Clear any earlier plan, so the Critic doesn't re-check and re-show a stale one.
        return {"messages": [AIMessage(unknown_destination_reply(request.destination or "that place"))],
                "itinerary": None, "planned_request": None}

    report_step(f"Planning your trip to {destination.name}…")
    context, assumptions = plan_setup(request, destination, state.get("language", "english"))
    # Static system prompt first, per-request content last (prompt caching). The latest message keeps nuance.
    prompt = [SystemMessage(INTRO + SEARCH_STEP + rules_text()), state["messages"][-1], HumanMessage(context)]
    tools = tools_for(request)

    def add_missing(messages: list[AnyMessage]) -> list[AnyMessage]:
        # A plain message, not a made-up tool call: Gemini 3 rejects function calls without its thought signature.
        found = missing_searches(tools, messages, request.origin, destination.name)
        for name, _, _ in found:
            report({"tool": name, "args": {"origin": request.origin, "destination": destination.name}})
        return [HumanMessage(f"{name} results, searched for you:\n{content}") for name, content, _ in found]

    provider, conversation, draft = run_with_fallback(
        get_models(PLANNER_MODEL),
        lambda provider, llm: (provider, *run_agent_to_schema(
            provider, llm, tools, prompt, MAX_TOOL_CALLS, PlannerDraft, FINAL_ASK, one_round, add_missing,
        )),
    )
    if draft is None or not draft.days:
        # Clear the old plan too, so the next message re-plans instead of hitting the no-change guard.
        return {"messages": [AIMessage("Sorry, I couldn't build a plan this time. Please try again.")],
                "itinerary": None, "planned_request": None}

    results = transport_results(conversation)
    if tools:  # the searches add_missing ran in code (their results aren't tool messages)
        results += [result for _, _, result in missing_searches(tools, conversation, request.origin, destination.name)]
    # A dict keyed by id drops repeats if the model searched the same thing twice.
    options = list({o.id: o for result in results for o in result.options}.values())
    for result in results:
        assumptions.extend(result.assumptions)
    if provider == LITE_PROVIDER:
        assumptions.append(LITE_NOTE)

    return {
        "itinerary": build_itinerary(draft, options, destination, request, assumptions),
        "transport_options": options,
        "planned_request": request,
        **FRESH_CRITIQUE,  # ** unpacks the dict's keys into this one
    }


def fix_step(fails: list[str]) -> str:
    """Progress text for a fix call: the first problem, and how many more."""
    if not fails:
        return "Fixing the plan…"
    more = f" (+{len(fails) - 1} more)" if len(fails) > 1 else ""
    return f"Fixing: {fails[0].rstrip('.')}{more}…"


def planner_fix(state: TripState) -> dict:
    """One structured call (no tool loop) that fixes the Critic's fails, choosing transport from the
    options saved from the Planner's search. Per-call fallback is safe: the prompt is our own text."""
    request = state["request"]
    itinerary = state["itinerary"]
    options = state.get("transport_options", [])
    attempts = state.get("attempts", 0) + 1
    # Only what a plan change can fix: an impossible budget stays in the push-back, not in the fix prompt.
    fails = [p.message for p in state.get("critique", []) if p.severity == "fail" and p.fixable]
    report_step(fix_step(fails))
    destination = find_destination(request)
    context, _ = plan_setup(request, destination, state.get("language", "english"))

    current = PlannerDraft(
        outbound_option_id=itinerary.outbound.id if itinerary.outbound else None,
        return_option_id=itinerary.return_trip.id if itinerary.return_trip else None,
        days=itinerary.days, notes=itinerary.notes,
    )
    work = {
        "problems": fails,
        "plan": current.model_dump(),
        "transport_options": [for_model(option) for option in options],
    }
    prompt = [SystemMessage(INTRO + FIX_STEP + rules_text()), HumanMessage(context),
              HumanMessage(json.dumps(work, ensure_ascii=False, separators=(",", ":")))]
    try:
        # Whole-run fallback (one call here) rather than per call: it tells us which provider answered.
        provider, draft = run_with_fallback(get_models(PLANNER_MODEL), lambda provider, llm: (
            provider, invoke_with_feedback(structured(provider, llm, PlannerDraft), prompt, FINAL_ATTEMPTS)))
    except Exception as error:
        # Rate limit on every provider, or still unusable: keep the plan we have. Using up the
        # attempts sends the Critic straight to finalize, which shows the open problems as warnings.
        log_failure(logger, FIX_SKIPPED, error)
        return {"attempts": MAX_FIX_ATTEMPTS}
    if not draft.days:
        logger.warning("planner_fix returned an empty plan; finalizing with the current plan")
        return {"attempts": MAX_FIX_ATTEMPTS}
    # Same saved options as the Planner's: an id the search never returned is dropped again.
    lite = [LITE_NOTE] if provider == LITE_PROVIDER else []
    fixed = build_itinerary(draft, options, destination, request, itinerary.assumptions + lite)
    return {"itinerary": fixed, "attempts": attempts}


def plan_unchanged(state: TripState) -> dict:
    """Router's no-change guard: nothing to re-plan, so answer without any LLM call."""
    return {"messages": [AIMessage(UNCHANGED_REPLY)]}
