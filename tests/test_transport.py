import pytest

from yatra.models import TripRequest, destinations_by_name
from pydantic import ValidationError

from yatra.critic import check_arrival_day
from yatra.itinerary import Activity, DayPlan, Itinerary, leg_view, trip_cost
from yatra.tools.transport import (
    CLASS_NAMES, SEAT_CLASSES, DistanceEstimate, TrainRoute, day_one_start, distance_km, for_model, journey_end, journey_hours,
    last_day_end, last_day_note,
    load_cities, load_flight_routes, load_rates, load_train_routes, resolve_origin, run_search, search_transport,
)


def test_every_train_class_has_a_full_name():
    """Curated routes (data/train_routes.json) and the distance estimate's classes (rates): the boarding pass shows
    "3A (AC 3 tier)", never a bare code."""
    curated = {travel_class for route in load_train_routes() for travel_class in route.fares_inr}
    estimated = set(load_rates().train)
    assert curated and estimated
    assert curated | estimated <= CLASS_NAMES.keys(), (curated | estimated) - CLASS_NAMES.keys()
    assert all(name.startswith(f"{code} (") for code, name in CLASS_NAMES.items())  # "code (name)", like CC's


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
    berths = {c: fare for c, fare in route.fares_inr.items() if c not in SEAT_CLASSES}
    if not berths:
        pytest.skip("Seat classes only (2S/CC/EC): the distance estimate prices sleeper berths, nothing to compare")
    for travel_class, curated in berths.items():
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


# ---- Chennai <-> Bengaluru: day trains with seat classes and exact times (checked by the user, fares not) ----

def chennai_bengaluru(number: str, travel_class: str):
    options = search_transport("train", "Chennai", dest("Bengaluru")).options
    return next(o for o in options if number in o.name and o.travel_class == travel_class)


def test_chennai_bengaluru_trains_offer_seat_classes_only():
    options = search_transport("train", "Chennai", dest("Bengaluru")).options
    assert sorted((o.name, o.travel_class) for o in options) == [
        ("Brindavan Express (12639)", "2S"), ("Brindavan Express (12639)", "CC"),
        ("Shatabdi Express (12007)", "CC"), ("Shatabdi Express (12007)", "EC"),
    ]
    assert all(o.source == "curated" and o.last_mile is None for o in options)  # KSR Bengaluru is in town
    assert {r.number for r in load_train_routes() if r.unsure == ["fares_inr"] and r.source} >= {"12007", "12008", "12639", "12640"}


def test_exact_times_drive_day_one_and_the_planner_data():
    brindavan = chennai_bengaluru("12639", "CC")
    _, arrival, earliest = day_one_start(brindavan)  # the timetable's 14:00 (not 07:40 + 6.3 h), then 1 h to settle in
    assert (round(arrival), round(earliest)) == (14 * 60, 15 * 60)
    data = for_model(brindavan)
    assert (data["departs"], data["day1_starts_from"], data["last_day_ends_by"]) == ("07:40", "15:00", "14:15")
    # Without a timetable arrival: departure + hours, as before.
    assert journey_end(brindavan.model_copy(update={"arrives_at": None})) == (0, 13 * 60 + 58)
    assert "runs" not in data  # daily
    assert for_model(chennai_bengaluru("12007", "EC"))["runs"] == "6 days a week"


def test_brindavan_return_at_1515_ends_the_last_day_by_1415():
    """12640 leaves KSR Bengaluru at 15:15; 1 h at the station: the last day ends by 14:15, not the 16:00 cap."""
    brindavan = chennai_bengaluru("12639", "CC")
    assert last_day_end(brindavan) == 14 * 60 + 15
    assert last_day_note(brindavan) == ("Last day ends by 14:15, leaving time to check out and reach the station; "
                                        "the return train leaves at 15:15.")


def test_leg_lines_show_exact_times_class_names_and_running_days():
    shatabdi = chennai_bengaluru("12007", "CC").model_copy()
    going = leg_view("Getting there", shatabdi).lines[0].text
    assert going.startswith("Shatabdi Express (12007), CC (AC chair car), departs 06:00, runs 6 days a week, "
                            "check your date, about 5 h to KSR Bengaluru")
    back = leg_view("Coming back", shatabdi.model_copy(update={"name": "Shatabdi Express (12008)"}), back=True)
    assert back.lines[0].text.startswith("Shatabdi Express (12008), CC (AC chair car), departs 16:15, runs 6 days")
    assert "2S (second sitting), departs 07:40" in leg_view("x", chennai_bengaluru("12639", "2S")).lines[0].text
    assert "EC (executive chair car)" in leg_view("x", chennai_bengaluru("12007", "EC")).lines[0].text


def test_exact_departure_makes_the_arrival_check_a_fail_not_a_warning():
    brindavan = chennai_bengaluru("12639", "CC")
    day1 = DayPlan(day=1, title="Arrive", activities=[
        Activity(start="12:00", end="13:00", title="Lalbagh", effort="easy", suits=[])])
    plan = Itinerary(destination="Bengaluru", days=[day1], outbound=brindavan, return_trip=brindavan,
                     cost=trip_cost(dest("Bengaluru"), 1, 1, brindavan, brindavan), notes=None, assumptions=[])
    assert [(p.severity, p.check) for p in check_arrival_day(plan, TripRequest(days=1))] == [("fail", "arrival_day")]


def test_bengaluru_to_chennai_arrives_late_and_names_the_return_train():
    options = search_transport("train", "Bengaluru", dest("Chennai")).options
    assert {o.return_name for o in options} == {"Shatabdi Express (12007)", "Brindavan Express (12639)"}
    assert all(for_model(o).get("late_arrival") for o in options)  # 21:15 / ~21:33: day 1 stays empty


@pytest.mark.parametrize("bad", ["25:00", "6:00", "06:60"])
def test_exact_times_are_validated(bad):
    with pytest.raises(ValidationError):
        TrainRoute(origin="A", destination="B", station="S", train="T", number="1", slot="morning",
                   departs_at=bad, hours=1, fares_inr={"CC": 1})


# ---- boarding-pass times (leg_view.departs / arrives): the same hours the leg text and the Critic use ----

def test_leg_times_follow_the_leg_text():
    from yatra.itinerary import leg_times
    brindavan = chennai_bengaluru("12639", "CC")
    # Checked timetable arrivals (arrives_at / return_arrives_at): exact, no "~" (6.3 h alone would say ~13:58).
    assert leg_times(brindavan) == ("07:40", "14:00")
    assert leg_times(brindavan, back=True) == ("15:15", "21:15")  # 12640's own times, not 15:15 + 6.3 h
    kalka = next(o for o in search_transport("train", "Delhi", dest("Shimla")).options if o.travel_class == "3A")
    assert kalka.arrives_at is None  # no timetable arrival: departure + hours, approximate
    # Station to station: Delhi ~22:00 -> Kalka ~04:00, not Shimla 06:30 (the 2.5 h road leg is excluded).
    assert kalka.last_mile.hours == 2.5
    assert leg_times(kalka) == ("~22:00", "~04:00 (+1)")
    assert leg_times(kalka, back=True) == ("~19:00", "~01:00 (+1)")  # Kalka -> Delhi; the road to Kalka comes before
    assert "around 19:00 (assumed)" in leg_view("Coming back", kalka, back=True).lines[1].text
    view = leg_view("Getting there", brindavan)
    assert (view.departs, view.arrives) == ("07:40", "14:00")
    assert (leg_view("Getting there", None).departs, leg_view("Getting there", None).arrives) == (None, None)


def test_only_the_checked_brindavan_rows_have_arrival_times():
    rows = [r for r in load_train_routes() if r.arrives_at or r.return_arrives_at]
    assert [(r.number, r.departs_at, r.arrives_at, r.return_departs_at, r.return_arrives_at) for r in rows] == [
        ("12639", "07:40", "14:00", "15:15", "21:15"),  # Chennai -> Bengaluru, 12640 back
        ("12640", "15:15", "21:15", "07:40", "14:00"),  # Bengaluru -> Chennai, 12639 back
    ]
    back = next(o for o in search_transport("train", "Bengaluru", dest("Chennai")).options if "12640" in o.name)
    from yatra.itinerary import leg_times
    assert (leg_times(back), leg_times(back, back=True)) == (("15:15", "21:15"), ("07:40", "14:00"))



def test_exact_arrival_after_midnight_counts_the_day():
    from yatra.itinerary import leg_times
    night = chennai_bengaluru("12639", "CC").model_copy(update={"departs_at": "22:00", "arrives_at": "04:18"})
    assert leg_times(night) == ("22:00", "04:18 (+1)")  # 22:00 + 6.3 h lands after midnight


def test_flight_times_leave_out_the_airport_overhead():
    """The flight's own times: departure + flight hours. The airport time stays in the door-to-door checks."""
    from yatra.itinerary import leg_times
    flight = search_transport("flight", "Delhi", dest("Leh")).options[0]
    overhead = load_rates().flight.overhead_hours
    assert flight.source == "distance_estimate" and flight.airport_hours == overhead == 0.5
    assert flight.hours == 1.0 and journey_hours(flight) == 1.5  # door to door: unchanged, airport time included
    assert leg_times(flight) == ("~08:00", "~09:00")
    assert leg_times(flight, back=True) == ("~19:00", "~20:00")
    assert journey_end(flight) == (0, 9.5 * 60)  # the day-1 check still lands at 09:30
    # The leg text says the flight time too, so it matches the times shown.
    assert "about 1 h to Leh" in leg_view("Getting there", flight).lines[0].text


def test_curated_flights_get_the_airport_time_in_the_day_one_check():
    """Eval case seniors-udaipur: Mumbai -> Udaipur, 1.3 h flight. Door to door gained the 0.5 h airport time."""
    from yatra.itinerary import leg_times
    flight = search_transport("flight", "Mumbai", dest("Udaipur")).options[0]
    assert flight.source == "curated" and (flight.hours, flight.airport_hours) == (1.3, 0.5)
    assert journey_hours(flight) == pytest.approx(1.8)
    assert for_model(flight)["day1_starts_from"] == "10:48"  # was 10:18: 08:00 + 1.3 + 0.5 + 1 h settling in
    assert leg_times(flight) == ("~08:00", "~09:18")  # the shown times stay the flight's own
