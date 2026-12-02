"""Destination search: hard filters in SQL, then rank the survivors by meaning (pgvector)."""

from typing import Any

from langchain_core.tools import BaseTool, tool
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from yatra.db import connect
from yatra.itinerary import leg_cost
from yatra.llm import get_embeddings, query_text
from yatra.models import Destination, DestinationType, Month, TripRequest
from yatra.tools.transport import City, Mode, TransportOption, mode_label, resolve_origin, search_transport

STAY_SHARE_OF_BUDGET = 0.7  # without train/flight prices, ~30% of the budget is kept for them
DEFAULT_DAYS = 4
SHORTLIST_SIZE = 8


class DestinationSearch(BaseModel):
    """Search inputs. Validated here because the Discovery agent (an LLM) fills them in."""
    query: str = Field(min_length=1, description="What the group wants, in plain words")
    group_size: int = Field(ge=1, le=20)
    budget_total_inr: int | None = Field(default=None, gt=0, description="None = no budget filter")
    days: int | None = Field(default=None, ge=1, le=30)
    month: Month | None = None
    type: DestinationType | None = None


class Candidate(Destination):
    # cost_per_person_per_day_inr × group_size × days; excludes long-distance transport
    estimated_ground_cost_inr: int
    # Cheapest train/flight from the origin, both ways, for the group. None = no origin or no data.
    # Defaults keep checkpoints saved before these fields existed loadable.
    transport_total_inr: int | None = None
    transport_mode: Mode | None = None
    transport_road_km: int | None = None  # road leg from the station/airport, if any
    reason: str | None = None  # why Discovery picked it (money-free); set only on Discovery's final picks


class PickInfo(BaseModel):
    """What Discovery says around its picks; the terminal reply and the UI show the same pieces."""
    note: str | None = None  # the agent's own caveat, e.g. a relaxed filter
    footnote: str | None = None  # how to read the estimates; None when there are no picks
    assumptions: list[str] = []  # deduplicated, first-seen order


def pick_total_text(c: Candidate) -> str:
    """The group total for one pick: "₹45,080 for the group" (stay, plus travel when priced)."""
    return f"₹{c.estimated_ground_cost_inr + (c.transport_total_inr or 0):,} for the group"


def pick_breakdown_text(c: Candidate) -> str | None:
    """What the total is made of; None when only the stay is priced (the total says it all)."""
    if c.transport_total_inr is None:
        return None
    by = mode_label(c.transport_mode, c.transport_road_km)
    return f"₹{c.estimated_ground_cost_inr:,} stay + ₹{c.transport_total_inr:,} by {by} both ways"


def cost_text(c: Candidate) -> str:
    """A pick's cost in one line, as the chat reply shows it (money text stays in Python)."""
    breakdown = pick_breakdown_text(c)
    return f"about {breakdown} = {pick_total_text(c)}" if breakdown else f"about {pick_total_text(c)}"


def fits_budget(candidate: Candidate, budget: int | None) -> bool:
    """One budget rule for the search tool and the Discovery code check. With a transport price:
    ground + transport must fit. Without one: ground must fit in ~70%, the rest kept for travel."""
    if budget is None:
        return True
    if candidate.transport_total_inr is None:
        return candidate.estimated_ground_cost_inr <= budget * STAY_SHARE_OF_BUDGET
    return candidate.estimated_ground_cost_inr + candidate.transport_total_inr <= budget


def cheapest_round_trip(
    origin: str, transport: str | None, destination: Destination, people: int
) -> tuple[int, TransportOption] | None:
    """Cheapest option for the preferred mode(s), at its lowest listed fare plus any road leg, both
    ways (return assumed to cost the same), for the whole group. Same mode choice as the Planner.
    Returns (group total, the cheapest option)."""
    modes: tuple[Mode, ...] = (transport,) if transport in ("train", "flight") else ("train", "flight")
    options = [option for mode in modes for option in search_transport(mode, origin, destination).options]
    if not options:
        return None
    # leg_cost = (min, max) per person, fare + road leg; key= picks the option with the lowest min
    cheapest = min(options, key=lambda option: leg_cost(option)[0])
    return leg_cost(cheapest)[0] * 2 * people, cheapest


def is_origin(name: str, origin: str, city: City | None, origin_note: str | None) -> bool:
    """True if the place is the user's own origin city: the name they typed, or the supported city
    it names exactly (an alias like "Bangalore" -> Bengaluru). A nearby city's mapped city
    (Nashik -> Mumbai) is not the origin, so Mumbai stays."""
    names = {origin.strip().lower()}
    if city is not None and origin_note is None:  # no note = an exact match, not a nearby mapping
        names |= {city.name.lower(), *(alias.lower() for alias in city.aliases)}
    return name.lower() in names


def add_transport(
    candidates: list[Candidate], origin: str, transport: str | None, people: int, budget: int | None
) -> tuple[list[Candidate], list[str]]:
    """Price travel to each place in code and keep those that fit the budget with it.
    A place with no travel data falls back to the 30% rule. The origin city itself is dropped
    (no trip from Delhi to Delhi). Returns kept places and assumptions."""
    city, origin_note = resolve_origin(origin)
    notes = [origin_note] if origin_note else []
    kept = []
    for candidate in candidates:
        if is_origin(candidate.name, origin, city, origin_note):
            continue
        trip = cheapest_round_trip(origin, transport, candidate, people) if city else None
        if trip is not None:
            total, option = trip
            candidate = candidate.model_copy(update={
                "transport_total_inr": total, "transport_mode": option.mode,
                "transport_road_km": option.last_mile.km if option.last_mile else None,
            })
        elif city and budget is not None:
            notes.append(f"No train/flight data to {candidate.name}; kept about 30% of the budget for travel there.")
        if fits_budget(candidate, budget):
            kept.append(candidate)
    if any(c.transport_total_inr is not None for c in kept):
        notes.append(f"Trains/flights: cheapest option from {city.name}, both ways, at the lowest listed fare (estimated).")
    elif city is None and budget is not None:
        notes.append("Kept about 30% of the budget for trains/flights.")
    return kept, notes


class SearchResult(BaseModel):
    candidates: list[Candidate]
    assumptions: list[str]  # shown to the user so every estimate is labeled


def build_filters(search: DestinationSearch, priced_travel: bool = False) -> tuple[dict, list[str]]:
    """Turn a search into SQL parameters plus the assumptions behind them. Pure, no I/O.
    priced_travel: the origin is known, so travel is priced per place afterwards (add_transport)
    and SQL only drops places whose ground cost alone is over the budget."""
    assumptions = []
    days = search.days
    if days is None:
        days = DEFAULT_DAYS
        assumptions.append(f"Trip length not given; assumed {DEFAULT_DAYS} days.")

    max_ground_cost = None
    if search.budget_total_inr is None:
        assumptions.append("No budget filter applied.")
    elif priced_travel:
        max_ground_cost = search.budget_total_inr
    else:
        max_ground_cost = int(search.budget_total_inr * STAY_SHARE_OF_BUDGET)
        assumptions.append(
            f"Kept about 30% of the budget for trains/flights: stay, food, local travel and "
            f"entry fees must fit in ₹{max_ground_cost:,} for the group."
        )

    if search.month is None:
        assumptions.append("No travel month given; season was not checked.")

    params = {
        "type": search.type,
        "month": search.month,
        "people": search.group_size,
        "days": days,
        "max_ground_cost": max_ground_cost,
    }
    return params, assumptions


# A NULL parameter switches its filter off, so one query covers every combination.
SEARCH_SQL = """
SELECT name, state, type, best_months, avoid_months, cost_per_person_per_day_inr,
       nearest_airport, nearest_station, lat, lon, airport_km, station_km, family_notes, description,
       cost_per_person_per_day_inr * %(people)s * %(days)s AS estimated_ground_cost_inr
FROM destinations
WHERE (%(type)s::text IS NULL OR type = %(type)s::text)
  AND (%(month)s::int IS NULL OR NOT (%(month)s::int = ANY(avoid_months)))
  AND (%(max_ground_cost)s::int IS NULL
       OR cost_per_person_per_day_inr * %(people)s * %(days)s <= %(max_ground_cost)s::int)
ORDER BY
  -- in-season places first (true sorts after false, hence DESC); no month -> all false, no effect
  COALESCE(%(month)s::int = ANY(best_months), false) DESC,
  embedding <=> %(query_vector)s
LIMIT %(limit)s
"""


def search_destinations(
    search: DestinationSearch, origin: str | None = None, transport: str | None = None
) -> SearchResult:
    """With an origin, travel is priced per place in code and the budget filter includes it;
    without one, the SQL filter keeps ~30% of the budget for travel."""
    priced_travel = origin is not None
    params, assumptions = build_filters(search, priced_travel)
    params["query_vector"] = Vector(get_embeddings().embed_query(query_text(search.query)))
    # LIMIT NULL = no limit: the transport filter runs in Python, so cutting first could leave too few.
    # shortcut: fetches every filtered row (~130 in the table); move the filter into SQL if it grows to thousands.
    params["limit"] = None if priced_travel else SHORTLIST_SIZE

    with connect() as conn:
        register_vector(conn)
        rows = conn.cursor(row_factory=dict_row).execute(SEARCH_SQL, params).fetchall()

    candidates = [Candidate.model_validate(row) for row in rows]
    if priced_travel:
        candidates, notes = add_transport(candidates, origin, transport, search.group_size, search.budget_total_inr)
        assumptions.extend(notes)
    return SearchResult(candidates=candidates[:SHORTLIST_SIZE], assumptions=assumptions)


def make_search_tool(request: TripRequest) -> BaseTool:
    """The search tool for one request. The origin and transport preference are fixed here, in
    code (a closure: the inner function remembers them), so the LLM can't drop or change them."""
    hidden = {"unsure", "lat", "lon"}  # our spot-check bookkeeping and transport maths: not for the model
    if not request.members:
        hidden.add("family_notes")  # "great for kids and seniors" got echoed as if it described this group

    # LangChain validates the model's arguments against DestinationSearch and passes them as
    # keyword arguments (**fields collects them into a dict).
    # content_and_artifact: the model reads the JSON text; our code reads the SearchResult object.
    @tool("search_destinations", args_schema=DestinationSearch, response_format="content_and_artifact")
    def search_destinations_tool(**fields: Any) -> tuple[str, SearchResult]:
        """Search Indian destinations. Hard filters: type, travel month (skips off-season places)
        and budget. Results come in-season first, then by how well they match the query."""
        result = search_destinations(DestinationSearch(**fields), request.origin, request.transport)
        content = result.model_dump_json(exclude={"candidates": {"__all__": hidden}})
        return content, result

    return search_destinations_tool
