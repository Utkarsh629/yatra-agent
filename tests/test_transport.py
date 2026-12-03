import pytest

from yatra.models import destinations_by_name
from yatra.tools.transport import (
    DistanceEstimate, distance_km, for_model, load_cities, load_flight_routes, load_rates,
    load_train_routes, resolve_origin, run_search, search_transport,
)


def dest(name: str):
    return destinations_by_name()[name.lower()]


def city(name: str):
    found, _ = resolve_origin(name)
    return found


# ---- resolve_origin ----

def test_supported_city_and_alias_pass_through():
    assert resolve_origin("Delhi") == (city("Delhi"), None)
    found, note = resolve_origin("  bangalore ")
    assert found.name == "Bengaluru" and note is None


def test_nearby_city_maps_to_nearest_supported_with_label():
    found, note = resolve_origin("Nashik")
    assert found.name == "Mumbai"
    assert note == "Prices estimated from Mumbai, the nearest city with data to Nashik."


def test_unknown_city_is_not_priced():
    result = search_transport("train", "Atlantis", dest("Goa"))
    assert result.options == []
    assert result.assumptions == ["No transport data for travel from Atlantis; transport is not priced."]


# ---- distance and estimates ----

def test_distance_delhi_mumbai():
    assert distance_km(28.61, 77.21, 19.08, 72.88) == pytest.approx(1150, rel=0.03)


def test_curated_route_wins_over_estimate():
    result = search_transport("train", "Delhi", dest("Shimla"))
    assert {o.source for o in result.options} == {"curated"}
    assert {o.travel_class for o in result.options} == {"SL", "3A", "2A"}
    assert result.options[0].name == "Kalka Mail (12311)"
    assert result.assumptions == []


def test_falls_back_to_estimate_with_label():
    result = search_transport("train", "Chennai", dest("Jaipur"))
    assert {o.source for o in result.options} == {"distance_estimate"}
    assert "fares estimated from distance" in result.assumptions[0]


def test_no_trains_to_andaman():
    result = search_transport("train", "Chennai", dest("Andaman Islands"))
    assert result.options == []
    assert result.assumptions == ["No train options found from Chennai to Andaman Islands."]


def test_no_flight_estimate_for_short_hops():
    estimate = DistanceEstimate(load_rates())
    assert estimate.search("flight", city("Bengaluru"), dest("Mysuru")) == []  # about 130 km


def test_last_mile_added_only_when_hub_is_far():
    estimate = DistanceEstimate(load_rates())
    shimla = estimate.search("train", city("Mumbai"), dest("Shimla"))[0]  # Kalka is 80 km away
    jaipur = estimate.search("train", city("Mumbai"), dest("Jaipur"))[0]  # station 3 km away
    assert shimla.last_mile.km == 80 and shimla.last_mile.fare_per_person_inr == 80 * 5
    assert jaipur.last_mile is None


def test_curated_route_station_km_overrides_destination():
    [option, *_] = search_transport("train", "Bengaluru", dest("Ooty")).options
    assert option.to_hub == "Coimbatore"
    assert option.last_mile.km == 85  # Coimbatore -> Ooty, not the dataset's Mettupalayam 50 km


class BrokenProvider:
    def search(self, mode, origin, destination):
        raise RuntimeError("data source down")


def test_broken_provider_is_skipped():
    providers = (BrokenProvider(), DistanceEstimate(load_rates()))
    result = search_transport("train", "Delhi", dest("Goa"), providers)
    assert result.options and result.options[0].source == "distance_estimate"


def test_tool_content_is_compact_for_the_model():
    content, result = run_search("train", "Delhi", "shimla")
    assert '"id":"train-delhi-shimla-12311-3a"' in content
    assert '"then_road_hours"' in content  # Kalka -> Shimla road leg, so the model can time day 1
    for internal in ("check_live_url", "source", "from_city", "fare_per_person_inr", ": "):
        assert internal not in content
    assert result.options[0].check_live_url  # code still gets everything


def test_tool_rejects_unknown_destination():
    with pytest.raises(ValueError, match="Unknown destination"):
        run_search("train", "Delhi", "Atlantis")


# ---- data files ----

def test_routes_use_supported_origins_and_known_destinations():
    supported = {c.name for c in load_cities()[0]}
    for route in [*load_train_routes(), *load_flight_routes()]:
        assert route.origin in supported, route
        assert route.destination.lower() in destinations_by_name(), route


def test_flight_ranges_are_ordered():
    for route in load_flight_routes():
        assert route.fare_min_inr < route.fare_max_inr, route


# Calibration: the estimate must stay within 30% of every curated fare, or the fallback would
# show prices far from the routes we did check. If this fails, tune data/transport_rates.json.
TOLERANCE = 0.30


@pytest.mark.parametrize("route", load_train_routes(), ids=lambda r: f"{r.origin}-{r.destination}")
def test_train_estimate_close_to_curated(route):
    if route.calibration_excluded:
        # A skip (not a silent filter): pytest prints the reason in every run's summary (-rs in pyproject).
        pytest.skip(f"Calibration excluded: {route.calibration_excluded}")
    options = DistanceEstimate(load_rates()).search("train", city(route.origin), dest(route.destination))
    estimated = {o.travel_class: o.fare_min_inr for o in options}
    for travel_class, curated in route.fares_inr.items():
        assert estimated[travel_class] == pytest.approx(curated, rel=TOLERANCE), travel_class


@pytest.mark.parametrize("route", load_flight_routes(), ids=lambda r: f"{r.origin}-{r.destination}")
def test_flight_estimate_close_to_curated(route):
    [option] = DistanceEstimate(load_rates()).search("flight", city(route.origin), dest(route.destination))
    estimated_mid = (option.fare_min_inr + option.fare_max_inr) / 2
    curated_mid = (route.fare_min_inr + route.fare_max_inr) / 2
    assert estimated_mid == pytest.approx(curated_mid, rel=TOLERANCE)


def test_mandovi_express_is_verified_and_arrives_late():
    """Checked by the author: 10103 dep CSMT 07:10, arr Madgaon 21:45 (travelkhana); return 10104 (erail)."""
    [route] = [r for r in load_train_routes() if r.number == "10103"]
    assert route.unsure == ["fares_inr"] and route.source
    option = search_transport("train", "Mumbai", dest("Goa")).options[0]
    assert option.return_name == "Mandovi Express (10104)"
    assert for_model(option).get("late_arrival") is True  # ~21:45 arrival: day 1 stays empty
