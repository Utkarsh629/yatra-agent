import pytest

from yatra.critic import check_access_claims, check_arrival_day, check_budget, check_coverage, check_days, \
    check_itinerary, check_last_day, check_mobility, check_overlaps, check_pace, check_repeats, check_transfers, \
    check_transport, place_names, route_words
from yatra.itinerary import Activity, DayPlan, PlannerDraft, build_itinerary, leg_view
from yatra.models import Destination, Member, TripRequest
from yatra.tools.transport import (
    LastMile, TransportOption, departure_hour, for_model, journey_end, last_day_end, last_day_note,
    load_rates, return_departure, return_departure_text, road_speed,
)

# Made-up data (not data/), so spot-check edits can't break these tests.
HILLPUR = Destination(
    name="Hillpur", state="Test State", type="hill", best_months=[4], avoid_months=[],
    cost_per_person_per_day_inr=2_500, nearest_airport="Hill Airport", nearest_station="Foot Station",
    lat=31.1, lon=77.2, airport_km=20, station_km=80, description="A test hill station with views.",
)
# Overnight train: departs 22:00 (assumed), 6 h, then 2.5 h by road -> arrives about 06:30 next day.
TRAIN = TransportOption(
    id="train-3a", mode="train", name="Test Mail", travel_class="3A", from_city="Delhi", to_hub="Foot Station",
    slot="overnight", hours=6, fare_min_inr=620, fare_max_inr=620, source="curated",
    check_live_url="https://example.com", last_mile=LastMile(km=80, fare_per_person_inr=400, hours=2.5),
)
# No slot: assumed 08:00 departure, 2 h -> arrives 10:00 the same day.
FLIGHT = TransportOption(
    id="flight", mode="flight", name="Flight", from_city="Delhi", to_hub="Hill Airport", hours=2,
    fare_min_inr=4_500, fare_max_inr=9_500, source="curated", check_live_url="https://example.com",
)
OPTIONS = [TRAIN, FLIGHT]


def act(start: str, end: str, title: str = "Walk") -> Activity:
    return Activity(start=start, end=end, title=title, effort="easy", suits=[])


def easy_days(count: int) -> list[DayPlan]:
    # A different activity each day: the same title on every day would be a repeat (check_repeats).
    return [DayPlan(day=n, title=f"Day {n}", activities=[act("11:00", "13:00", f"Activity {n}")]) for n in range(1, count + 1)]


def itinerary(days=None, outbound="train-3a", back="train-3a", request=None, options=OPTIONS):
    draft = PlannerDraft(outbound_option_id=outbound, return_option_id=back, days=days or easy_days(3), notes=None)
    return build_itinerary(draft, options, HILLPUR, request or TripRequest(days=3, group_size=4))


def checks(problems) -> list[tuple[str, str]]:
    return [(p.severity, p.check) for p in problems]


# ---- a clean plan ----

def test_clean_plan_has_no_problems():
    request = TripRequest(days=3, group_size=4, budget_total_inr=60_000)
    assert check_itinerary(itinerary(request=request), request, HILLPUR, OPTIONS) == []


# ---- language: an English user's plan must be in English (the code check on the Planner's text) ----

@pytest.mark.parametrize("language, failed", [("english", True), ("hinglish", False)])
def test_hinglish_plan_text_fails_only_for_an_english_user(language, failed):
    request = TripRequest(days=3, group_size=4, budget_total_inr=60_000)
    days = easy_days(3)
    days[1] = DayPlan(day=2, title="Aaram ka din", activities=[act("11:00", "13:00", "Mall Road pe ghumna hai aur chai")])
    problems = check_itinerary(itinerary(days=days, request=request), request, HILLPUR, OPTIONS, language)
    assert (("fail", "language") in checks(problems)) is failed


def test_hindi_place_names_in_english_text_are_not_hinglish():
    request = TripRequest(days=3, group_size=4, budget_total_inr=60_000)
    days = easy_days(3)
    days[0] = DayPlan(day=1, title="Ganga aarti", activities=[act("11:00", "13:00", "Evening aarti at Har Ki Pauri")])
    problems = check_itinerary(itinerary(days=days, request=request), request, HILLPUR, OPTIONS, "english")
    assert ("fail", "language") not in checks(problems)


# ---- transport: invalid id is a fixable fail; no data is only a warning ----

def test_invalid_option_id_fails_and_lists_valid_ids():
    problems = check_transport(itinerary(outbound="made-up"), OPTIONS)
    assert checks(problems) == [("fail", "transport")]
    assert problems[0].fixable
    assert "train-3a, flight" in problems[0].message


def test_no_options_at_all_is_a_warning():
    problems = check_transport(itinerary(outbound=None, back=None, options=[]), [])
    assert checks(problems) == [("warn", "transport"), ("warn", "transport")]


# ---- budget ----

def test_straddling_the_budget_is_fixable_when_a_cheaper_option_fits_at_its_highest_fare():
    """Eval run 20261203-2e5efb, seniors-udaipur: flights at ₹90,000–1,30,000 against ₹1,10,000 only warned."""
    request = TripRequest(days=3, group_size=2, budget_total_inr=40_000)
    plan = itinerary(outbound="flight", back="flight", request=request)  # ₹16,500–26,500 per person
    [problem] = check_budget(plan, request, HILLPUR, OPTIONS)
    assert (problem.severity, problem.fixable) == ("fail", True)
    assert "₹33,000–53,000 for the group" in problem.message
    assert "Test Mail 3A" in problem.message and "₹19,080" in problem.message  # the train both ways stays under


def test_straddling_the_budget_warns_with_the_range_when_nothing_cheaper_fits():
    request = TripRequest(days=3, group_size=2, budget_total_inr=40_000)
    plan = itinerary(outbound="flight", back="flight", request=request, options=[FLIGHT])
    [problem] = check_budget(plan, request, HILLPUR, [FLIGHT])
    assert problem.severity == "warn" and "₹33,000–53,000 for the group" in problem.message


def test_over_budget_with_a_cheaper_option_is_fixable():
    request = TripRequest(days=3, group_size=2, budget_total_inr=30_000)
    plan = itinerary(outbound="flight", back="flight", request=request)  # at least ₹33,000
    [problem] = check_budget(plan, request, HILLPUR, OPTIONS)
    assert (problem.severity, problem.fixable) == ("fail", True)


def test_impossible_budget_is_unfixable_and_states_the_minimum():
    request = TripRequest(days=3, group_size=2, budget_total_inr=15_000)
    [problem] = check_budget(itinerary(request=request), request, HILLPUR, OPTIONS)
    assert (problem.severity, problem.fixable) == ("fail", False)
    # Cheapest: train both ways (2 × 1,020) + 2,500 × 3 days = 9,540 per person; × 2 people
    assert "about ₹19,080 for the group" in problem.message


def test_per_person_budget_with_unknown_group_compares_per_person():
    request = TripRequest(days=3, budget_per_person_inr=9_000)
    [problem] = check_budget(itinerary(request=request), request, HILLPUR, OPTIONS)
    assert not problem.fixable and "₹9,540 per person" in problem.message


# ---- days, overlaps, pace, last day ----

def test_wrong_day_count_fails():
    assert checks(check_days(itinerary(days=easy_days(2)), TripRequest(days=3))) == [("fail", "days")]


def test_overlap_fails():
    days = easy_days(3)
    days[1] = DayPlan(day=2, title="Busy", activities=[act("10:00", "12:00", "Fort"), act("11:30", "13:00", "Lake")])
    [problem] = check_overlaps(itinerary(days=days))
    assert problem.message == "Day 2: 'Lake' (11:30–13:00) overlaps 'Fort' (10:00–12:00)."


def test_run_4_day_2_breaks_the_moderate_pace():
    # Groq run 4 (Delhi -> Shimla): day 2 listed 8 activities, meals and rest included.
    day_2 = DayPlan(day=2, title="Toy Train", activities=[
        act("08:00", "09:00", "Breakfast at hotel"), act("09:30", "10:00", "Taxi to Kalka Railway Station"),
        act("10:30", "13:30", "Kalka-Shimla Toy Train ride"), act("13:45", "14:30", "Lunch on board"),
        act("14:45", "15:15", "Arrive Shimla, taxi back to hotel"), act("15:30", "16:30", "Rest / freshen up"),
        act("17:00", "18:30", "Visit Christ Church"), act("19:00", "20:30", "Dinner at Indian Coffee House"),
    ])
    days = easy_days(3)
    days[1] = day_2
    problems = check_pace(itinerary(days=days), TripRequest(days=3))  # no pace given: moderate, max 4
    assert [p.message for p in problems] == ["Day 2 has 8 activities; the moderate pace allows at most 4."]


def test_last_day_ends_in_time_for_the_road_and_the_return_train():
    """Return assumed 19:00, 2.5 h road to Foot Station, 1 h at the station: leave by 15:30."""
    days = easy_days(3)
    days[2] = DayPlan(day=3, title="Leave", activities=[act("13:00", "15:30", "Mall walk"), act("15:00", "16:00", "Ridge views")])
    problems = check_last_day(itinerary(days=days))
    assert checks(problems) == [("fail", "last_day")]
    assert problems[0].fixable
    assert problems[0].message == (
        "Day 3: 'Ridge views' ends at 16:00. Last day ends by 15:30: about 80 km (~2.5 h) to Foot Station, then 1 h "
        "at the station before the return train (assumed to leave around 19:00). End it earlier or move it to another day.")


def test_last_day_note_phrasing():
    """Live bug: the assumption read "The last day ends by 16:00: 1 h at the station ...; and never later than 16:00"."""
    in_town = TRAIN.model_copy(update={"last_mile": None})
    assert last_day_note(in_town) == ("Last day ends by 16:00, leaving time to check out and reach the station; "
                                      "the return train is assumed to leave around 19:00.")
    assert last_day_note(in_town.model_copy(update={"return_slot": "evening"})).endswith(
        "; the return train leaves around 18:00.")
    assert last_day_note(FLIGHT) == ("Last day ends by 16:00, leaving time to check out and reach the airport; "
                                     "the return flight is assumed to leave around 19:00.")
    assert last_day_note(TRAIN.model_copy(update={"to_hub": "Kalka (mainline railhead, about 80 km by road)"})) == (
        "Last day ends by 15:30: about 80 km (~2.5 h) to Kalka, then 1 h at the station before the return train "
        "(assumed to leave around 19:00).")
    assert last_day_note(TRAIN.model_copy(update={"return_slot": "evening"})).endswith("(leaves around 18:00).")
    assert last_day_note(None) == "Last day ends by 16:00 (the return journey is unknown)."


@pytest.mark.parametrize("leg", [
    TRAIN, FLIGHT, TRAIN.model_copy(update={"return_slot": "evening"}), TRAIN.model_copy(update={"slot": None}),
    FLIGHT.model_copy(update={"last_mile": LastMile(km=300, fare_per_person_inr=1500, hours=10)}),
])
def test_return_leg_text_and_last_day_share_one_departure(leg):
    """Live bug: "Coming back ... departs in the morning (assumed 08:00)" while the last day assumed a 19:00 return."""
    hour, _ = return_departure(leg)
    back = " ".join(line.text for line in leg_view("Coming back", leg, back=True).lines)
    assert f"departs {return_departure_text(leg)}," in back and f"{hour:02d}:00" in back
    assert f"around {hour:02d}:00" in last_day_note(leg)
    road = leg.last_mile.hours if leg.last_mile else 0
    assert last_day_end(leg) == max(0, min(16 * 60, (hour - road - (2 if leg.mode == "flight" else 1)) * 60))


def test_last_day_never_later_than_16_and_16_without_a_return_leg():
    in_town = TRAIN.model_copy(update={"last_mile": None})  # 19:00 - 0 h road - 1 h = 18:00, capped at 16:00
    assert last_day_end(in_town) == 16 * 60
    assert last_day_end(None) == 16 * 60
    days = easy_days(3)
    days[2] = DayPlan(day=3, title="Leave", activities=[act("14:30", "16:00", "Walk"), act("16:00", "17:00", "Tea")])
    assert checks(check_last_day(itinerary(days=days, back=None))) == [("fail", "last_day")]


def test_known_return_slot_and_flight_buffer():
    assert last_day_end(TRAIN.model_copy(update={"return_slot": "evening"})) == (18 - 2.5 - 1) * 60  # 14:30
    assert last_day_end(FLIGHT) == 16 * 60  # in town (no road leg): 19:00 - 2 h airport buffer = 17:00, capped
    far = FLIGHT.model_copy(update={"last_mile": LastMile(km=300, fare_per_person_inr=1500, hours=10)})
    assert last_day_end(far) == (19 - 10 - 2) * 60  # 07:00: the last day is for travel
    assert last_day_end(TRAIN.model_copy(update={"last_mile": LastMile(km=600, fare_per_person_inr=1, hours=20)})) == 0


def test_planner_is_told_the_same_last_day_time():
    assert for_model(TRAIN)["last_day_ends_by"] == "15:30"


@pytest.mark.parametrize("day_number, title, flagged", [
    (3, "Check-out and travel to Foot Station for departure", True),
    (3, "Drive to the station", True),
    (1, "Arrive at Foot Station, taxi to the hotel", True),
    (3, "Hotel check-out", False),  # no hub: not the transfer
    (3, "Walk on the Ridge", False),
    (2, "Drive to the station", False),  # a middle day is not a transfer day
])
def test_transfer_activities(day_number, title, flagged):
    days = easy_days(3)
    days[day_number - 1] = DayPlan(day=day_number, title="t", activities=[act("11:00", "12:00", title)])
    problems = check_transfers(itinerary(days=days))
    assert checks(problems) == ([("fail", "transfer")] if flagged else [])
    if flagged and day_number == 3:
        assert problems[0].message.endswith("(about 2.5 h by road). Remove it and end the day's activities by 15:30.")


def test_describing_words_are_not_places():
    """From eval run 20261203-2640c9: 'Himalayan' on days 2 and 3 was flagged as a repeated place."""
    assert place_names("Mahasu Peak viewpoint – short walk to panoramic Himalayan vista") == {"mahasu peak"}
    assert place_names("Scenic Colonial walk to Christ Church") == {"christ church"}
    days = easy_days(4)
    days[1] = DayPlan(day=2, title="t", activities=[act("11:00", "12:00", "Mahasu Peak – short walk to panoramic Himalayan vista")])
    days[2] = DayPlan(day=3, title="t", activities=[act("11:00", "12:00", "Jakhu Temple – climb to the giant Himalayan wolf statue")])
    assert check_repeats(itinerary(days=days, request=TripRequest(days=4, group_size=4)), TripRequest(days=4)) == []


def test_a_real_place_after_a_describing_word_still_repeats():
    days = easy_days(4)
    days[1] = DayPlan(day=2, title="t", activities=[act("11:00", "12:00", "Colonial walk on Mall Road")])
    days[2] = DayPlan(day=3, title="t", activities=[act("11:00", "12:00", "Mall Road shopping")])
    problems = check_repeats(itinerary(days=days, request=TripRequest(days=4, group_size=4)), TripRequest(days=4))
    assert checks(problems) == [("fail", "repeat")]


def test_road_speed_by_terrain():
    rates = load_rates().last_mile
    assert road_speed(HILLPUR, rates) == rates.hill_speed_kmph == 30
    plains = HILLPUR.model_copy(update={"type": "heritage", "name": "Plainpur"})
    assert road_speed(plains, rates) == rates.plains_speed_kmph == 50
    for name in ("Kedarnath", "Majuli", "Sundarbans", "Dandeli", "Kanha"):  # slow roads, not hill types
        assert road_speed(plains.model_copy(update={"name": name}), rates) == 30, name
    assert road_speed(plains.model_copy(update={"name": "Omkareshwar"}), rates) == 50


# ---- arrival day: fail only while still travelling; the rest rests on assumed times ----

def test_journey_end_times():
    assert journey_end(TRAIN) == (1, 6.5 * 60)  # 22:00 + 6 h + 2.5 h = 06:30 next day
    assert journey_end(FLIGHT) == (0, 10 * 60)  # 08:00 + 2 h = 10:00 same day


# A long journey with no slot (e.g. Bengaluru -> Goa by estimated train, 12.5 h incl. road).
LONG_ESTIMATED_TRAIN = TransportOption(
    id="train-est", mode="train", name="Train (estimated)", travel_class="SL", from_city="Bengaluru",
    to_hub="Goa", hours=11.5, fare_min_inr=500, fare_max_inr=500, source="distance_estimate",
    check_live_url="https://example.com", last_mile=LastMile(km=40, fare_per_person_inr=200, hours=1),
)


def test_long_journey_without_slot_is_assumed_overnight():
    assert departure_hour(LONG_ESTIMATED_TRAIN) == 21
    assert journey_end(LONG_ESTIMATED_TRAIN) == (1, 9.5 * 60)  # 21:00 + 12.5 h = 09:30 next day, not 20:30
    assert departure_hour(FLIGHT) == 8  # short journeys keep the 08:00 assumption
    assert for_model(LONG_ESTIMATED_TRAIN)["departs"] == "overnight (assumed 21:00)"  # the Planner is told the same


def test_long_journey_without_slot_allows_a_late_morning_day_one():
    request = TripRequest(days=3, group_size=4)
    days = [DayPlan(day=1, title="Day 1", activities=[act("11:00", "13:00")]), *easy_days(3)[1:]]
    plan = itinerary(days=days, outbound="train-est", back="train-est", request=request,
                     options=[LONG_ESTIMATED_TRAIN])
    assert check_arrival_day(plan, request) == []  # 08:00 + 12.5 h would have said "still travelling"


@pytest.mark.parametrize("start, expected", [
    ("06:00", [("fail", "arrival_day")]),  # still on the road
    ("09:00", [("warn", "arrival_day")]),  # arrived, but before mid-morning after a night journey
    ("10:30", []),
])
def test_day_one_after_overnight_train(start, expected):
    days = easy_days(3)
    days[0] = DayPlan(day=1, title="Arrive", activities=[act(start, "12:00")])
    assert checks(check_arrival_day(itinerary(days=days), TripRequest(days=3))) == expected


@pytest.mark.parametrize("start, expected", [
    ("09:30", [("warn", "arrival_day")]),  # lands around 10:00, but from an assumed 08:00 departure (no slot)
    ("10:30", [("warn", "arrival_day")]),  # less than an hour to settle in
    ("11:00", []),
])
def test_day_one_after_flight(start, expected):
    days = easy_days(3)
    days[0] = DayPlan(day=1, title="Arrive", activities=[act(start, "12:00")])
    plan = itinerary(days=days, outbound="flight", back="flight")
    assert checks(check_arrival_day(plan, TripRequest(days=3))) == expected


def test_day_one_after_overnight_should_be_lighter():
    days = easy_days(3)
    days[0] = DayPlan(day=1, title="Full", activities=[
        act("10:30", "11:30"), act("12:00", "13:00"), act("14:00", "15:00"), act("15:30", "16:30"),
    ])  # 4 = the moderate limit; after a night train, 3 is the lighter target
    assert checks(check_arrival_day(itinerary(days=days), TripRequest(days=3))) == [("warn", "arrival_day")]


# ---- group needs: every member served each day; limited mobility gets easy activities ----

FAMILY = TripRequest(days=2, members=[Member(label="Dad", mobility="limited"), Member(label="Aarav", age_group="child")])


def day(n: int, *activities: Activity) -> DayPlan:
    return DayPlan(day=n, title=f"Day {n}", activities=list(activities))


def task(title: str, effort: str = "easy", suits: list[str] | None = None) -> Activity:
    return Activity(start="11:00", end="13:00", title=title, effort=effort, suits=suits or [])


def test_member_with_nothing_on_a_day_fails_and_lists_labels():
    days = [day(1, task("Mall Road")), day(2, task("Zoo", suits=["Aarav"]))]
    problems = check_coverage(itinerary(days=days, request=FAMILY), FAMILY)
    assert checks(problems) == [("fail", "coverage")]
    assert "Day 2 has nothing for Dad" in problems[0].message and "Dad, Aarav" in problems[0].message


def test_empty_suits_covers_everyone_and_labels_ignore_case():
    days = [day(1, task("Mall Road")), day(2, task("Garden", suits=["dad "]), task("Zoo", suits=["AARAV"]))]
    assert check_coverage(itinerary(days=days, request=FAMILY), FAMILY) == []


def test_empty_arrival_day_passes_coverage():
    days = [day(1), day(2, task("Mall Road"))]  # late arrival: nothing planned on day 1
    assert check_coverage(itinerary(days=days, request=FAMILY), FAMILY) == []


def test_no_members_means_no_group_checks():
    request = TripRequest(days=1, group_size=4)
    plan = itinerary(days=[day(1, task("Trek", effort="hard", suits=["someone"]))], request=request)
    assert check_coverage(plan, request) == [] and check_mobility(plan, request) == []


@pytest.mark.parametrize("effort, suits, expected", [
    ("hard", ["Dad"], [("fail", "mobility")]),
    ("hard", [], [("fail", "mobility")]),  # empty suits = everyone, Dad included
    ("hard", ["Aarav"], []),  # Dad is left out of it
    ("moderate", ["Dad"], [("warn", "mobility")]),  # effort is the LLM's own label: only warn
    ("easy", [], []),
])
def test_mobility(effort, suits, expected):
    plan = itinerary(days=[day(1, task("Trek", effort=effort, suits=suits))], request=FAMILY)
    assert checks(check_mobility(plan, FAMILY)) == expected


# ---- the Planner is told the same day-1 limits the Critic checks ----

@pytest.mark.parametrize("leg, starts_from, overnight", [
    (TRAIN, "10:00", True),  # arrives 06:30 after an overnight journey: mid-morning
    (FLIGHT, "11:00", False),  # lands 10:00 + 1 h to settle in
    (LONG_ESTIMATED_TRAIN, "10:30", True),  # arrives 09:30 (assumed 21:00 departure) + 1 h
])
def test_planner_is_told_the_day_one_start_the_critic_checks(leg, starts_from, overnight):
    shown = for_model(leg)
    assert shown["day1_starts_from"] == starts_from
    assert shown.get("overnight", False) == overnight
    request = TripRequest(days=3, group_size=4)
    on_time = [DayPlan(day=1, title="Day 1", activities=[act(starts_from, "13:00")]), *easy_days(3)[1:]]
    plan = itinerary(days=on_time, outbound=leg.id, back=leg.id, request=request, options=[leg])
    assert check_arrival_day(plan, request) == []  # starting exactly then passes


def test_a_late_arrival_tells_the_planner_to_leave_day_one_empty():
    """Eval run 20261203-2e5efb, tight-goa: Mandovi Express arriving ~21:45 gave day 1 a 23:00 start, and the
    model squeezed in a 23:30-00:30 walk that failed validation and lost the whole plan."""
    late = TRAIN.model_copy(update={"slot": "morning", "hours": 14.6, "last_mile": None})  # 07:00 + 14.6 h = 21:36
    shown = for_model(late)
    assert shown["late_arrival"] is True and "day1_starts_from" not in shown
    assert "late_arrival" not in for_model(TRAIN)
    request = TripRequest(days=3, group_size=4)
    empty_day_one = [DayPlan(day=1, title="Arrival", activities=[]), *easy_days(3)[1:]]
    plan = itinerary(days=empty_day_one, outbound=late.id, back=late.id, request=request, options=[late])
    assert check_arrival_day(plan, request) == []


# ---- repeats: the same place or activity on several days ----

def plan_of(*days: list[tuple[str, str]]):
    """Days given as [(title, effort), ...]; times don't matter to check_repeats."""
    return itinerary(days=[
        DayPlan(day=n, title=f"Day {n}", activities=[
            Activity(start=f"{10 + i}:00", end=f"{10 + i}:30", title=title, effort=effort, suits=[])
            for i, (title, effort) in enumerate(acts)
        ]) for n, acts in enumerate(days, start=1)
    ], request=TripRequest(days=len(days), group_size=4))


def repeats(plan, origin: str | None = "Delhi"):
    return check_repeats(plan, TripRequest(origin=origin, days=len(plan.days), group_size=4))


@pytest.mark.parametrize("title, names", [
    ("Walk on Mall Road", {"mall road"}), ("Lakkar Bazaar shopping", {"lakkar bazaar"}),
    ("Day trip to Kufri", {"kufri"}), ("Jakhoo Temple visit", {"jakhoo temple"}),
    ("Visit Christ Church", {"christ church"}), ("Sunset at The Ridge", {"ridge"}),
    ("Lunch at the hotel", set()), ("Toy train ride", set()),
])
def test_place_names(title, names):
    assert place_names(title) == names


def test_mall_road_on_day_1_4_and_5_is_flagged():
    """The case from review: easy strolls on the arrival and departure days, plus a middle day."""
    stroll = [("Evening stroll on Mall Road", "easy")]
    plan = plan_of(stroll, [("Kufri day trip", "moderate")], [("Jakhoo Temple visit", "moderate")],
                   [("Mall Road shopping", "easy")], stroll)
    problems = repeats(plan)
    assert checks(problems) == [("fail", "repeat")] and problems[0].fixable
    assert "'Mall Road' is on days 1, 4 and 5" in problems[0].message


def test_easy_strolls_on_arrival_and_departure_days_alone_are_fine():
    stroll = [("Evening stroll on Mall Road", "easy")]
    assert repeats(plan_of(stroll, [("Jakhoo Temple visit", "moderate")], stroll)) == []


def test_same_place_on_two_middle_days_is_flagged():
    plan = plan_of([("Arrive and rest", "easy")], [("Lakkar Bazaar shopping", "easy")],
                   [("Walk through Lakkar Bazaar", "easy")], [("Departure", "easy")])
    assert "'Lakkar Bazaar' is on days 2 and 3" in repeats(plan)[0].message


def test_a_non_easy_arrival_day_visit_counts():
    plan = plan_of([("Mall Road shopping", "moderate")], [("Walk on Mall Road", "easy")], [("Departure", "easy")])
    assert checks(repeats(plan)) == [("fail", "repeat")]


def test_place_first_titles_match_once_another_title_names_the_place():
    plan = plan_of([("Arrive", "easy")], [("Day trip to Kufri", "moderate")], [("Kufri horse ride", "moderate")],
                   [("Departure", "easy")])
    assert "'Kufri' is on days 2 and 3" in repeats(plan)[0].message


def test_the_exact_same_activity_on_two_days_is_flagged_once():
    plan = plan_of([("Arrive", "easy")], [("Toy train ride", "easy")], [("Toy train ride!", "easy")],
                   [("Departure", "easy")])
    assert checks(repeats(plan)) == [("fail", "repeat")]


def test_different_places_are_fine():
    plan = plan_of([("Arrive", "easy")], [("Jakhoo Temple visit", "moderate")], [("Day trip to Kufri", "moderate")],
                   [("Walk on Mall Road", "easy")])
    assert repeats(plan) == []


# ---- accessibility claims the destination notes don't back up ----

def test_access_claim_not_in_our_notes_warns():
    plan = plan_of([("Arrive", "easy")], [("Wheelchair-friendly walk on the flat Ridge", "easy")], [("Departure", "easy")])
    problems = check_access_claims(plan, HILLPUR)
    assert checks(problems) == [("warn", "access_claim"), ("warn", "access_claim")]  # wheelchair, flat
    assert "'wheelchair'" in problems[0].message and "Day 2" in problems[0].message


def test_access_claim_backed_by_our_notes_is_fine():
    hillpur = HILLPUR.model_copy(update={"family_notes": "The Ridge is flat and paved."})
    plan = plan_of([("Arrive", "easy")], [("Walk on the flat Ridge", "easy")], [("Departure", "easy")])
    assert check_access_claims(plan, hillpur) == []


def test_access_claim_in_notes_warns_and_ordinary_words_dont():
    plan = plan_of([("Arrive", "easy")], [("Flatbread cooking class", "easy")], [("Departure", "easy")])
    assert check_access_claims(plan, HILLPUR) == []  # "flatbread" is not "flat"
    with_notes = plan.model_copy(update={"notes": "Most viewpoints have no stairs."})
    assert "'no stairs'" in check_access_claims(with_notes, HILLPUR)[0].message


# ---- the trip's own route is not a repeated visit ----

SHIMLA = HILLPUR.model_copy(update={
    "name": "Shimla",
    "nearest_station": "Kalka (mainline railhead, about 80 km by road); toy train on to Shimla",
})
KALKA_MAIL = TRAIN.model_copy(update={"id": "kalka", "name": "Kalka Mail (12311)", "to_hub": "Kalka"})


def shimla_plan(*days):
    draft = PlannerDraft(outbound_option_id="kalka", return_option_id="kalka", notes=None, days=[
        DayPlan(day=n, title=f"Day {n}", activities=[
            Activity(start=f"{10 + i}:00", end=f"{10 + i}:30", title=title, effort=effort, suits=[])
            for i, (title, effort) in enumerate(acts)
        ]) for n, acts in enumerate(days, start=1)
    ])
    return build_itinerary(draft, [KALKA_MAIL], SHIMLA, TripRequest(origin="Delhi", days=len(days), group_size=4))


def test_kalka_transfers_and_toy_train_are_not_a_repeat():
    """The three titles from a real run (days 1, 4, 5): Kalka is the railhead, not a visited place."""
    plan = shimla_plan(
        [("Scenic taxi drive from Kalka up to Shimla hotel", "easy")],
        [("Jakhoo Temple visit", "moderate")],
        [("Day trip to Kufri", "moderate")],
        [("Kalka-Shimla Toy Train ride experience from Shimla to Taradevi", "easy")],
        [("Scenic transfer drive back to Kalka station", "easy")],
    )
    assert repeats(plan) == []


def test_route_words_come_from_origin_destination_hub_and_train_name():
    plan = shimla_plan([("Arrive", "easy")], [("Departure", "easy")])
    assert {"delhi", "shimla", "kalka", "mail"} <= route_words(plan, TripRequest(origin="Delhi"))
    estimated = plan.model_copy(update={"outbound": KALKA_MAIL.model_copy(update={"to_hub": SHIMLA.nearest_station})})
    assert "kalka" in route_words(estimated, TripRequest())  # the long dataset text, cut at "("


def test_a_real_place_still_repeats_on_the_kalka_route():
    plan = shimla_plan([("Arrive", "easy")], [("Walk on Mall Road", "easy")], [("Mall Road shopping", "easy")],
                       [("Evening on Mall Road", "easy")], [("Departure", "easy")])
    assert "'Mall Road' is on days 2, 3 and 4" in repeats(plan)[0].message


def test_an_identical_route_only_title_on_middle_days_still_repeats():
    plan = shimla_plan([("Arrive", "easy")], [("Kalka station", "easy")], [("Kalka station", "easy")],
                       [("Departure", "easy")])
    assert checks(repeats(plan)) == [("fail", "repeat")]


def test_station_hotel_airport_and_railhead_are_generic():
    assert place_names("Drop at Kalka Station") == {"kalka"}
    assert place_names("Back to the Shimla Hotel") == {"shimla"}
    assert place_names("Transfer to Chandigarh Airport") == {"chandigarh"}
