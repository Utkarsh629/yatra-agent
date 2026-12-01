import pytest
from pydantic import ValidationError

from yatra.graph.build import CHECKPOINT_SERDE
from yatra.itinerary import Activity, DayPlan, PlannerDraft, attach_options, build_itinerary, trip_cost
from yatra.models import Destination, Member, TripRequest
from yatra.tools.transport import LastMile, TransportOption

# Test data is built here, not read from data/, so spot-check edits to the dataset can't break it.
HILLPUR = Destination(
    name="Hillpur", state="Test State", type="hill", best_months=[4], avoid_months=[],
    cost_per_person_per_day_inr=2_500, nearest_airport=None, nearest_station="Foot Station",
    lat=31.1, lon=77.2, airport_km=None, station_km=80, description="A test hill station with views.",
)


def option(id: str, mode="train", fare_min=620, fare_max=620, last_mile_km: int | None = 80) -> TransportOption:
    road = LastMile(km=last_mile_km, fare_per_person_inr=last_mile_km * 5, hours=2.5) if last_mile_km else None
    return TransportOption(
        id=id, mode=mode, name="Test", from_city="Delhi", to_hub="Foot Station", hours=6,
        fare_min_inr=fare_min, fare_max_inr=fare_max, source="curated", check_live_url="https://example.com",
        last_mile=road,
    )


TRAIN = option("train-3a")
FLIGHT = option("flight", mode="flight", fare_min=4_500, fare_max=9_500, last_mile_km=None)


def activity(start="10:00", end="12:00", **changes) -> Activity:
    return Activity(start=start, end=end, title="Walk", effort="easy", suits=[], **changes)


def draft(outbound="train-3a", back="train-3a", days=3) -> PlannerDraft:
    plan = [DayPlan(day=n, title=f"Day {n}", activities=[activity()]) for n in range(1, days + 1)]
    return PlannerDraft(outbound_option_id=outbound, return_option_id=back, days=plan, notes=None)


# ---- trip_cost ----

def test_train_both_ways_with_last_mile():
    cost = trip_cost(HILLPUR, people=4, days=3, outbound=TRAIN, return_trip=TRAIN)
    # Each leg: 620 fare + 80 km × ₹5 road = 1,020. Both legs = 2,040. Ground: 2,500 × 3 = 7,500.
    assert cost.transport_per_person_min_inr == 2_040
    assert cost.ground_per_person_inr == 7_500
    assert cost.per_person_min_inr == cost.per_person_max_inr == 9_540
    assert cost.total_min_inr == 9_540 * 4  # works for a total or a per-person budget alike
    assert cost.excludes == []
    assert cost.total_text() == "about ₹38,160 for the group"


def test_flight_range_carries_to_totals():
    cost = trip_cost(HILLPUR, people=2, days=4, outbound=FLIGHT, return_trip=FLIGHT)
    # Both legs 9,000–19,000; ground 10,000 -> 19,000–29,000 per person.
    assert (cost.per_person_min_inr, cost.per_person_max_inr) == (19_000, 29_000)
    assert (cost.total_min_inr, cost.total_max_inr) == (38_000, 58_000)


def test_unpriced_leg_is_named_in_the_total():
    cost = trip_cost(HILLPUR, people=1, days=1, outbound=None, return_trip=TRAIN)
    assert cost.excludes == ["outbound transport: no data"]
    assert cost.total_text() == "about ₹3,520 for the group (excludes outbound transport: no data)"


# ---- attach_options / build_itinerary ----

def test_unknown_option_id_is_dropped():
    outbound, back = attach_options(draft(outbound="made-up-id"), [TRAIN, FLIGHT])
    assert outbound is None
    assert back is TRAIN


def test_mixed_modes_train_out_flight_back():
    itinerary = build_itinerary(draft(back="flight"), [TRAIN, FLIGHT], HILLPUR, TripRequest(group_size=2))
    assert itinerary.outbound.mode == "train" and itinerary.return_trip.mode == "flight"
    assert itinerary.cost.transport_per_person_min_inr == 1_020 + 4_500


def test_assumptions_are_labeled():
    itinerary = build_itinerary(draft(), [TRAIN], HILLPUR, TripRequest())
    text = " ".join(itinerary.assumptions)
    assert "assumed 2 people" in text
    assert "₹2,500 per person per day × 3 days" in text
    assert "Return fare" in text


# ---- TripRequest.people ----

@pytest.mark.parametrize("request_, expected", [
    (TripRequest(group_size=5, members=[Member(label="Dad")]), (5, None)),
    (TripRequest(members=[Member(label="Dad"), Member(label="me")]), (2, None)),
    (TripRequest(), (2, "Group size not given; assumed 2 people.")),
])
def test_people(request_, expected):
    assert request_.people() == expected


# ---- Activity validation ----

def test_time_is_normalised():
    assert activity(start="9:00").start == "09:00"


@pytest.mark.parametrize("start, end", [("25:00", "26:00"), ("noon", "13:00"), ("14:00", "13:00"), ("10:00", "10:00")])
def test_bad_times_rejected(start, end):
    with pytest.raises(ValidationError):
        activity(start=start, end=end)


# ---- Guards ----

def property_names(schema: dict) -> set[str]:
    """Every field name anywhere in a JSON schema, including nested models in $defs."""
    names = set(schema.get("properties", {}))
    for nested in schema.get("$defs", {}).values():
        names |= property_names(nested)
    return names


def test_llm_never_writes_money():
    # Decision 16: rupee amounts come only from tools and code, never from the model.
    assert not [name for name in property_names(PlannerDraft.model_json_schema()) if "inr" in name]


def test_itinerary_survives_checkpoint_serializer():
    itinerary = build_itinerary(draft(), [TRAIN], HILLPUR, TripRequest(group_size=3))
    assert CHECKPOINT_SERDE.loads_typed(CHECKPOINT_SERDE.dumps_typed(itinerary)) == itinerary
