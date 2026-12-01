"""Planner node: a tool-using agent drafts the day-by-day plan; plain code attaches real fares and costs it."""

import difflib
import json
import logging

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from yatra.agents import FINAL_ATTEMPTS, run_agent_to_schema, run_with_fallback
from yatra.graph.state import TripState
from yatra.itinerary import (
    DEFAULT_PACE, LAST_DAY_ENDS_BY, MAX_ACTIVITIES_PER_DAY, Itinerary, PlannerDraft, build_itinerary,
    light_day_limit,
)
from yatra.llm import get_models, get_structured, is_bad_generation, log_failure
from yatra.models import Destination, TripRequest, destinations_by_name
from yatra.progress import report_step
from yatra.tools.destinations import DEFAULT_DAYS
from yatra.tools.transport import (
    TransportOption, TransportResult, assumed_departure, flights_url, for_model, mode_label,
    search_flights_tool, search_trains_tool,
)

logger = logging.getLogger(__name__)

PLANNER_MODEL = "flash"  # DESIGN: agents use Flash
MAX_TOOL_CALLS = 4  # trains and/or flights, with headroom for one retry
MAX_FIX_ATTEMPTS = 2  # DESIGN: the Critic sends a plan back at most twice

INTRO = "You plan a day-by-day trip in India for a family or friend group.\n\n"

SEARCH_STEP = """First search transport with the tools you have, from the origin to the destination in the trip facts
(one search per tool is enough). Then write the plan:
"""

FIX_STEP = """A checker found problems in the plan below. Fix only these problems and return the full plan.
The transport options from the earlier search are listed with it: choose from them, there is no new search.
The rules still apply:
"""

# Shared by the Planner and planner_fix, so the two can never drift apart.
RULES = """- Day 1 is the arrival day and day {days} is the departure day; both count in the {days} days.
- Day 1 starts no earlier than the chosen outbound option's "day1_starts_from" time (arrival plus
  time to settle in). If that option has "overnight": true, day 1 has at most {light_max} activities.
- On day {days}, every activity ends by {cutoff}: the return departure time is unknown.
- Travel to and from the destination is not an activity; plan only time at the destination.
  Getting to a day-trip spot counts as part of that activity's time.
- Pace "{pace}": at most {max_activities} activities a day.
  Don't list meals, hotel check-in or rest as activities.
- Times are 24-hour HH:MM, and activities on one day never overlap.
{group_rules}- Never assume ages or needs the user didn't state. Destination notes about seniors or kids
  apply only if such members are listed.
- Notes are only tips specific to this trip; don't repeat these rules or say what the plan leaves out.
- Use the destination notes; suggest only real places in or near {destination}.
- Choose transport by copying an option id from the search results, for going and for coming back
  (the same id is fine). Use only option ids that appear in the tool results. Prefer options that
  fit the budget. Never write prices.

Trip facts (JSON):
{facts}"""

FINAL_ASK = "Now write the final plan."

UNCHANGED_REPLY = (
    "Your plan is above. Tell me what to change (days, budget, pace, who's coming or the destination) "
    "and I'll re-plan."
)


def unknown_destination_reply(name: str) -> str:
    known = destinations_by_name()
    close = difflib.get_close_matches(name.lower(), known, n=3, cutoff=0.6)  # fuzzy match on names
    if close:
        return f"I don't have data on {name} yet. Did you mean {' or '.join(known[c].name for c in close)}?"
    return (f"I don't have data on {name} yet. Tell me what kind of trip you want (hills, beach, "
            "heritage...) and I'll suggest places I know.")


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


def searched_every_tool(tools: list[BaseTool]):
    """The Planner's enough() check: stop the tool loop once each offered tool has returned results,
    instead of spending a model call on a plain-text "done". An error answer (e.g. a station name
    passed as the destination) doesn't count, so the model still gets to correct itself."""
    wanted = {tool.name for tool in tools}

    def enough(messages: list[AnyMessage]) -> bool:
        succeeded = {m.name for m in messages if isinstance(m, ToolMessage) and m.status == "success"}
        return wanted <= succeeded  # <= on sets: "is a subset of"

    return enough


def transport_results(messages: list[AnyMessage]) -> list[TransportResult]:
    """Every TransportResult the tools returned during the run (the artifact the model never sees)."""
    return [m.artifact for m in messages if isinstance(m, ToolMessage) and isinstance(m.artifact, TransportResult)]


def fare_text(option: TransportOption) -> str:
    if option.fare_min_inr == option.fare_max_inr:
        return f"₹{option.fare_min_inr:,}"
    return f"₹{option.fare_min_inr:,}–{option.fare_max_inr:,}"


def leg_text(label: str, option: TransportOption | None, back: bool = False) -> list[str]:
    """Options are always searched origin -> destination; back=True reads one in reverse (the
    road leg first, then the train or flight from the hub home)."""
    if option is None:
        return [f"{label}: not priced (no data)."]
    travel_class = f", {option.travel_class}" if option.travel_class else ""
    departs = f", departs {option.slot or assumed_departure(option)}"
    route = f"from {option.to_hub} to {option.from_city}" if back else f"to {option.to_hub}"
    main = (f"{option.name}{travel_class}{departs}, about {option.hours:g} h {route}, "
            f"{fare_text(option)} per person (estimated).")
    road = option.last_mile
    label = f"{label} by {mode_label(option.mode, road.km if road else None)}"
    if road is None:
        lines = [f"{label}: {main}"]
    else:
        road_text = f"about {road.km} km by road (~{road.hours:g} h, ₹{road.fare_per_person_inr:,} per person, estimated)"
        if back:
            lines = [f"{label}: first {road_text} to {option.to_hub}.", f"  Then {main}"]
        else:
            lines = [f"{label}: {main}", f"  Then {road_text}."]
    # The flights link searches origin -> destination; the IRCTC link has no direction.
    url = flights_url(option.to_hub, option.from_city) if back and option.mode == "flight" else option.check_live_url
    lines.append(f"  Check live prices: {url}")
    return lines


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
    per_person = (f"₹{cost.per_person_min_inr:,}" if cost.per_person_min_inr == cost.per_person_max_inr
                  else f"₹{cost.per_person_min_inr:,}–{cost.per_person_max_inr:,}")
    lines.append(f"\nCost: about {per_person} per person; {cost.total_text()}.")
    if itinerary.notes:
        lines.append(f"Notes: {itinerary.notes}")
    lines.append("Assumptions:")
    lines.extend(f"- {a}" for a in itinerary.assumptions)
    return "\n".join(lines)


def find_destination(request: TripRequest) -> Destination | None:
    return destinations_by_name().get((request.destination or "").strip().lower())


def plan_setup(request: TripRequest, destination: Destination) -> tuple[str, list[str]]:
    """The rules text (with trip facts) and the assumptions behind the defaults it applies."""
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
    assumptions.append(f"Return departure time unknown; the last day ends by {LAST_DAY_ENDS_BY}.")

    facts = trip_facts(request, destination, days, pace)
    rules = RULES.format(
        days=days, cutoff=LAST_DAY_ENDS_BY, pace=pace, max_activities=MAX_ACTIVITIES_PER_DAY[pace],
        light_max=light_day_limit(pace),
        group_rules=group_rules(request),
        destination=destination.name, facts=json.dumps(facts, ensure_ascii=False, separators=(",", ":")),
    )
    return rules, assumptions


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
    rules, assumptions = plan_setup(request, destination)
    prompt = [SystemMessage(INTRO + SEARCH_STEP + rules), state["messages"][-1]]  # latest message keeps nuance
    tools = tools_for(request)

    conversation, draft = run_with_fallback(
        get_models(PLANNER_MODEL),
        lambda provider, llm: run_agent_to_schema(
            provider, llm, tools, prompt, MAX_TOOL_CALLS, PlannerDraft, FINAL_ASK, searched_every_tool(tools)
        ),
    )
    if draft is None or not draft.days:
        # Clear the old plan too, so the next message re-plans instead of hitting the no-change guard.
        return {"messages": [AIMessage("Sorry, I couldn't build a plan this time. Please try again.")],
                "itinerary": None, "planned_request": None}

    results = transport_results(conversation)
    # A dict keyed by id drops repeats if the model searched the same thing twice.
    options = list({o.id: o for result in results for o in result.options}.values())
    for result in results:
        assumptions.extend(result.assumptions)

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
    fails = [p.message for p in state.get("critique", []) if p.severity == "fail"]
    report_step(fix_step(fails))
    destination = find_destination(request)
    rules, _ = plan_setup(request, destination)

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
    prompt = [SystemMessage(INTRO + FIX_STEP + rules),
              HumanMessage(json.dumps(work, ensure_ascii=False, separators=(",", ":")))]
    fixer = get_structured(PLANNER_MODEL, PlannerDraft).with_retry(
        retry_if_exception_type=is_bad_generation, stop_after_attempt=FINAL_ATTEMPTS, wait_exponential_jitter=False,
    )
    try:
        draft = fixer.invoke(prompt)
    except Exception as error:
        # Rate limit on every provider, or still unusable: keep the plan we have. Using up the
        # attempts sends the Critic straight to finalize, which shows the open problems as warnings.
        log_failure(logger, "planner_fix failed; finalizing with the current plan", error)
        return {"attempts": MAX_FIX_ATTEMPTS}
    if not draft.days:
        logger.warning("planner_fix returned an empty plan; finalizing with the current plan")
        return {"attempts": MAX_FIX_ATTEMPTS}
    # Same saved options as the Planner's: an id the search never returned is dropped again.
    fixed = build_itinerary(draft, options, destination, request, itinerary.assumptions)
    return {"itinerary": fixed, "attempts": attempts}


def plan_unchanged(state: TripState) -> dict:
    """Router's no-change guard: nothing to re-plan, so answer without any LLM call."""
    return {"messages": [AIMessage(UNCHANGED_REPLY)]}
