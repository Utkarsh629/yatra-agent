"""Destination search: hard filters in SQL, then rank the survivors by meaning (pgvector)."""

from typing import Any

from langchain_core.tools import tool
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from yatra.db import connect
from yatra.llm import get_embeddings, query_text
from yatra.models import Destination, DestinationType, Month

STAY_SHARE_OF_BUDGET = 0.7  # ~30% of the budget is kept for long-distance transport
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


class SearchResult(BaseModel):
    candidates: list[Candidate]
    assumptions: list[str]  # shown to the user so every estimate is labeled


def build_filters(search: DestinationSearch) -> tuple[dict, list[str]]:
    """Turn a search into SQL parameters plus the assumptions behind them. Pure, no I/O."""
    assumptions = []
    days = search.days
    if days is None:
        days = DEFAULT_DAYS
        assumptions.append(f"Trip length not given; assumed {DEFAULT_DAYS} days.")

    max_ground_cost = None
    if search.budget_total_inr is None:
        assumptions.append("No budget filter applied.")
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


def search_destinations(search: DestinationSearch) -> SearchResult:
    params, assumptions = build_filters(search)
    params["query_vector"] = Vector(get_embeddings().embed_query(query_text(search.query)))
    params["limit"] = SHORTLIST_SIZE

    with connect() as conn:
        register_vector(conn)
        rows = conn.cursor(row_factory=dict_row).execute(SEARCH_SQL, params).fetchall()

    return SearchResult(
        candidates=[Candidate.model_validate(row) for row in rows],
        assumptions=assumptions,
    )


# The agent-facing version. LangChain validates the model's arguments against DestinationSearch
# and passes them as keyword arguments (**fields collects them into a dict).
# content_and_artifact: the model reads the JSON text; our code reads the SearchResult object.
@tool("search_destinations", args_schema=DestinationSearch, response_format="content_and_artifact")
def search_destinations_tool(**fields: Any) -> tuple[str, SearchResult]:
    """Search Indian destinations. Hard filters: type, travel month (skips off-season places)
    and budget. Results come in-season first, then by how well they match the query."""
    result = search_destinations(DestinationSearch(**fields))
    # "unsure" is our own spot-check bookkeeping and lat/lon are for transport maths; the model
    # needs neither, and leaving them out saves tokens.
    content = result.model_dump_json(exclude={"candidates": {"__all__": {"unsure", "lat", "lon"}}})
    return content, result
