import pytest
from pydantic import ValidationError

from yatra.itinerary import leg_cost
from yatra.models import destinations_by_name
from yatra.tools.destinations import (
    Candidate, DestinationSearch, add_transport, build_filters, cheapest_round_trip, fits_budget, search_destinations,
)
from yatra.tools.transport import search_transport

SHIMLA = destinations_by_name()["shimla"]


def candidate(ground: int, transport: int | None = None) -> Candidate:
    return Candidate(**SHIMLA.model_dump(), estimated_ground_cost_inr=ground, transport_total_inr=transport)


# ---- unit tests: filter building (no network) ----

def test_defaults_days_and_labels_assumptions():
    params, assumptions = build_filters(DestinationSearch(query="hills", group_size=4))
    assert params["days"] == 4
    assert params["max_ground_cost"] is None and params["month"] is None
    assert any("assumed 4 days" in a for a in assumptions)
    assert any("No budget filter" in a for a in assumptions)
    assert any("season was not checked" in a for a in assumptions)


def test_budget_keeps_30_percent_for_transport():
    search = DestinationSearch(query="hills", group_size=4, budget_total_inr=60_000, days=5, month=12)
    params, assumptions = build_filters(search)
    assert params["max_ground_cost"] == 42_000
    assert params["days"] == 5
    assert len(assumptions) == 1  # only the budget assumption; days and month were given


def test_known_origin_leaves_only_a_loose_ground_filter_in_sql():
    search = DestinationSearch(query="hills", group_size=4, budget_total_inr=60_000, days=5, month=12)
    params, assumptions = build_filters(search, priced_travel=True)
    assert params["max_ground_cost"] == 60_000  # travel is priced per place in code afterwards
    assert assumptions == []


def test_fits_budget_uses_travel_price_when_known_else_30_percent():
    assert fits_budget(candidate(40_000, transport=15_000), 60_000)
    assert not fits_budget(candidate(40_000, transport=25_000), 60_000)
    assert not fits_budget(candidate(45_000), 60_000)  # no travel price: ground must fit in 42,000
    assert fits_budget(candidate(45_000), None)


def test_cheapest_round_trip_is_lowest_fare_both_ways_for_the_group():
    options = search_transport("train", "Delhi", SHIMLA).options
    cheapest = min(leg_cost(o)[0] for o in options)  # from the real data, not a number typed here
    total, option = cheapest_round_trip("Delhi", "train", SHIMLA, 4)
    assert total == cheapest * 2 * 4 and option.mode == "train"


def test_cheapest_round_trip_without_data_is_none():
    assert cheapest_round_trip("Atlantis", None, SHIMLA, 4) is None


def test_add_transport_drops_places_over_budget_with_travel():
    total, _ = cheapest_round_trip("Delhi", "train", SHIMLA, 4)
    fits, over = candidate(60_000 - total), candidate(60_000 - total + 1)
    kept, notes = add_transport([fits, over], "Delhi", "train", 4, 60_000)
    assert [c.estimated_ground_cost_inr for c in kept] == [fits.estimated_ground_cost_inr]
    assert kept[0].transport_total_inr == total and kept[0].transport_mode == "train"
    assert any("cheapest option from Delhi" in n for n in notes)


def named(name: str) -> Candidate:
    return candidate(10_000).model_copy(update={"name": name})


@pytest.mark.parametrize("origin, dropped, kept", [
    ("Delhi", "Delhi", "Shimla"),
    (" bangalore ", "Bengaluru", "Mysuru"),  # an alias names the same city
    ("Lucknow", "Lucknow", "Delhi"),  # a nearby city: itself is dropped, the city it maps to is not
    ("Nashik", "Nashik", "Mumbai"),
])
def test_add_transport_drops_the_origin_city_only(origin, dropped, kept):
    places, _ = add_transport([named(dropped), named(kept)], origin, None, 2, None)
    assert [c.name for c in places] == [kept]


def test_add_transport_unknown_origin_falls_back_to_30_percent():
    kept, notes = add_transport([candidate(42_000), candidate(42_001)], "Atlantis", None, 4, 60_000)
    assert [c.estimated_ground_cost_inr for c in kept] == [42_000]
    assert any("No transport data for travel from Atlantis" in n for n in notes)
    assert any("30% of the budget" in n for n in notes)


@pytest.mark.parametrize("bad", [
    {"group_size": 0},
    {"month": 13},
    {"budget_total_inr": -1},
    {"type": "desert"},
    {"query": ""},
])
def test_invalid_search_rejected(bad):
    with pytest.raises(ValidationError):
        DestinationSearch.model_validate({"query": "hills", "group_size": 4} | bad)


# ---- integration tests: real Neon + Gemini query embedding ----

@pytest.mark.integration
def test_month_filter_drops_avoid_month_destinations():
    result = search_destinations(DestinationSearch(query="beach holiday", group_size=4, month=7, type="beach"))
    assert all(c.type == "beach" for c in result.candidates)
    assert all(7 not in c.avoid_months for c in result.candidates)


@pytest.mark.integration
def test_best_season_destinations_ranked_first():
    # In September few places are in season, and they aren't beaches, so similarity
    # alone would rank them low; the season rule must lift them to the top.
    result = search_destinations(DestinationSearch(query="beach holiday", group_size=2, month=9))
    in_season = [9 in c.best_months for c in result.candidates]
    assert any(in_season), "test data should include an in-season place"
    assert not all(in_season), "test data should include an off-season place"
    # once an off-season candidate appears, no in-season one may follow it
    assert in_season == sorted(in_season, reverse=True)


@pytest.mark.integration
def test_no_month_means_no_season_filter():
    result = search_destinations(DestinationSearch(query="beach holiday", group_size=4, type="beach"))
    assert any(7 in c.avoid_months for c in result.candidates)  # monsoon-avoid beaches still present


@pytest.mark.integration
def test_budget_filter_drops_expensive_destinations():
    base = {"query": "hill station", "group_size": 4, "month": 12, "type": "hill"}
    capped = search_destinations(DestinationSearch(**base, budget_total_inr=60_000))
    uncapped = search_destinations(DestinationSearch(**base))

    assert capped.candidates, "expected some hill stations within ₹60k for 4"
    assert all(c.estimated_ground_cost_inr <= 42_000 for c in capped.candidates)
    assert any(c.estimated_ground_cost_inr > 42_000 for c in uncapped.candidates)


@pytest.mark.integration
def test_known_origin_prices_travel_for_every_place():
    search = DestinationSearch(query="hill station", group_size=4, month=12, type="hill", budget_total_inr=60_000)
    result = search_destinations(search, origin="Delhi")
    assert result.candidates, "expected some hill stations within ₹60k for 4 from Delhi"
    assert all(c.estimated_ground_cost_inr + c.transport_total_inr <= 60_000 for c in result.candidates)
