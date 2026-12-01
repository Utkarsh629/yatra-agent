import pytest
from pydantic import ValidationError

from yatra.tools.destinations import DestinationSearch, build_filters, search_destinations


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
