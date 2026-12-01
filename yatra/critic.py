"""Critic code checks: plain functions, no LLM. Principle (DESIGN): fail on facts and our own
rules, warn on assumptions. A fail is retried by the fix call unless it is unfixable."""

from typing import Literal

from pydantic import BaseModel

from yatra.itinerary import (
    DEFAULT_PACE, LAST_DAY_ENDS_BY, MAX_ACTIVITIES_PER_DAY, Activity, Itinerary, leg_cost, trip_cost,
)
from yatra.models import Destination, TripRequest
from yatra.tools.destinations import DEFAULT_DAYS
from yatra.tools.transport import TransportOption

# Departure times are assumptions (only curated trains have a slot), so checks built on them warn.
SLOT_DEPARTURE_HOUR = {"morning": 7, "evening": 18, "overnight": 22}
NO_SLOT_DEPARTURE_HOUR = 8  # flights and estimated trains
SETTLE_IN_HOURS = 1
MID_MORNING = "10:00"  # earliest day-1 start after an overnight journey


class Problem(BaseModel):
    severity: Literal["fail", "warn"]
    check: str  # short name, e.g. "pace"
    message: str  # written so the fix call can act on it, and the user can read it
    fixable: bool = True  # False: no change to the plan can fix it (skip retries, explain instead)


def fail(check: str, message: str, fixable: bool = True) -> Problem:
    return Problem(severity="fail", check=check, message=message, fixable=fixable)


def warn(check: str, message: str) -> Problem:
    return Problem(severity="warn", check=check, message=message)


def minutes(clock: str) -> int:
    hours, mins = clock.split(":")
    return int(hours) * 60 + int(mins)


def clock(total_minutes: float) -> str:
    total = round(total_minutes)
    return f"{total // 60:02d}:{total % 60:02d}"


# ---- the checks ----

def check_transport(itinerary: Itinerary, options: list[TransportOption]) -> list[Problem]:
    problems = []
    for label, leg in (("Outbound", itinerary.outbound), ("Return", itinerary.return_trip)):
        if leg is not None:
            continue
        if options:  # options existed, so the model wrote an invalid id (or none): fixable
            ids = ", ".join(option.id for option in options)
            problems.append(fail("transport", f"{label} transport has no valid option. Choose one of these ids: {ids}."))
        else:  # nothing to choose from (no origin, no data, no railway): a fix can't help
            problems.append(warn("transport", f"{label} transport could not be priced (no data)."))
    return problems


def check_budget(
    itinerary: Itinerary, request: TripRequest, destination: Destination, options: list[TransportOption]
) -> list[Problem]:
    total_budget = request.total_budget()
    per_person_budget = request.budget_per_person_inr if total_budget is None else None
    if total_budget is None and per_person_budget is None:
        return []  # no budget given

    people, _ = request.people()
    days = request.days or DEFAULT_DAYS
    # The cheapest trip possible: the cheapest saved option both ways plus ground cost.
    cheapest = min(options, key=lambda o: leg_cost(o)[0], default=None)  # default: no options -> None
    minimum = trip_cost(destination, people, days, cheapest, cheapest)

    if per_person_budget is not None:  # per-person budget and unknown group: compare per person
        budget, low, high, cheapest_total, unit = (
            per_person_budget, itinerary.cost.per_person_min_inr, itinerary.cost.per_person_max_inr,
            minimum.per_person_min_inr, "per person",
        )
    else:
        budget, low, high, cheapest_total, unit = (
            total_budget, itinerary.cost.total_min_inr, itinerary.cost.total_max_inr,
            minimum.total_min_inr, "for the group",
        )

    if cheapest_total > budget:
        return [fail("budget", (
            f"Even the cheapest version of this trip costs about ₹{cheapest_total:,} {unit} "
            f"(cheapest transport both ways plus ₹{destination.cost_per_person_per_day_inr:,} per person per day "
            f"for stay, food and local travel), over the budget of ₹{budget:,}."
        ), fixable=False)]
    if itinerary.cost.excludes:
        return []  # the total leaves out a leg, so it can't be compared; check_transport reports it
    if low > budget:
        return [fail("budget", f"The plan costs about ₹{low:,} {unit}, over the budget of ₹{budget:,}. "
                               f"Choose cheaper transport options.")]
    if high > budget:
        return [warn("budget", f"The plan costs ₹{low:,}–{high:,} {unit}; at the higher fares it goes over "
                               f"the budget of ₹{budget:,}.")]
    return []


def check_days(itinerary: Itinerary, request: TripRequest) -> list[Problem]:
    expected = request.days or DEFAULT_DAYS
    numbers = [day.day for day in itinerary.days]
    if len(numbers) != expected:
        return [fail("days", f"The plan has {len(numbers)} days; the trip is {expected} days.")]
    if numbers != list(range(1, expected + 1)):
        return [fail("days", f"Days must be numbered 1 to {expected} in order; got {numbers}.")]
    return []


def check_overlaps(itinerary: Itinerary) -> list[Problem]:
    problems = []
    for day in itinerary.days:
        ordered = sorted(day.activities, key=lambda a: a.start)
        for before, after in zip(ordered, ordered[1:]):  # each activity with the next one
            if after.start < before.end:
                problems.append(fail("overlaps", (
                    f"Day {day.day}: '{after.title}' ({after.start}–{after.end}) overlaps "
                    f"'{before.title}' ({before.start}–{before.end})."
                )))
    return problems


def check_pace(itinerary: Itinerary, request: TripRequest) -> list[Problem]:
    pace = request.pace or DEFAULT_PACE
    limit = MAX_ACTIVITIES_PER_DAY[pace]
    return [
        fail("pace", f"Day {day.day} has {len(day.activities)} activities; the {pace} pace allows at most {limit}.")
        for day in itinerary.days if len(day.activities) > limit
    ]


def check_last_day(itinerary: Itinerary) -> list[Problem]:
    if not itinerary.days:
        return []
    last = itinerary.days[-1]
    return [
        fail("last_day", f"Day {last.day}: '{a.title}' ends at {a.end}; the last day must end by {LAST_DAY_ENDS_BY}.")
        for a in last.activities if a.end > LAST_DAY_ENDS_BY
    ]


def includes(activity: Activity, label: str) -> bool:
    """Empty suits = everyone (the Activity contract); labels match case-insensitively."""
    return not activity.suits or label.lower() in {s.strip().lower() for s in activity.suits}


def check_coverage(itinerary: Itinerary, request: TripRequest) -> list[Problem]:
    labels = [m.label for m in request.members]
    problems = []
    for day in itinerary.days:
        if not day.activities:
            continue  # a legitimately empty day (late arrival); the arrival/last-day checks own those
        for label in labels:
            if not any(includes(a, label) for a in day.activities):
                problems.append(fail("coverage", (
                    f"Day {day.day} has nothing for {label}. Put their label in an activity's suits; "
                    f"use these labels exactly: {', '.join(labels)}."
                )))
    return problems


def check_mobility(itinerary: Itinerary, request: TripRequest) -> list[Problem]:
    # Effort is the LLM's own label: "hard" breaks our rule (fail), "moderate" is a judgement call (warn).
    limited = [m.label for m in request.members if m.mobility == "limited"]
    problems = []
    for day in itinerary.days:
        for a in day.activities:
            if a.effort == "easy":
                continue
            for label in limited:
                if includes(a, label):
                    severity = fail if a.effort == "hard" else warn
                    problems.append(severity("mobility", (
                        f"Day {day.day}: '{a.title}' is {a.effort} effort and includes {label}, who has limited "
                        f"mobility. Make it easy, or leave {label} out of its suits and give them an easy activity."
                    )))
    return problems


def journey_end(leg: TransportOption) -> tuple[int, float]:
    """(days after departure, arrival time in minutes after midnight). Uses an assumed departure hour."""
    depart_hour = SLOT_DEPARTURE_HOUR.get(leg.slot, NO_SLOT_DEPARTURE_HOUR)
    road_hours = leg.last_mile.hours if leg.last_mile else 0
    days_later, arrival_hours = divmod(depart_hour + leg.hours + road_hours, 24)  # divmod: (quotient, remainder)
    return int(days_later), arrival_hours * 60


def check_arrival_day(itinerary: Itinerary, request: TripRequest) -> list[Problem]:
    if itinerary.outbound is None or not itinerary.days:
        return []  # no journey to time
    day_one = itinerary.days[0]
    days_later, arrival = journey_end(itinerary.outbound)
    overnight = days_later > 0
    settled = arrival + SETTLE_IN_HOURS * 60
    if overnight:
        settled = max(settled, minutes(MID_MORNING))

    problems = []
    # With a known departure slot the journey's end is close to a fact; without one (flights,
    # estimated trains) it rests on the assumed 08:00 departure, so it only warns.
    still_travelling = fail if itinerary.outbound.slot is not None else warn
    for a in day_one.activities:
        if minutes(a.start) < arrival:
            problems.append(still_travelling("arrival_day", (
                f"Day 1: '{a.title}' starts at {a.start}, but the journey only ends around {clock(arrival)}."
            )))
        elif minutes(a.start) < settled:
            problems.append(warn("arrival_day", (
                f"Day 1: '{a.title}' starts at {a.start}, soon after an assumed arrival around {clock(arrival)}."
            )))
    pace = request.pace or DEFAULT_PACE
    light_limit = MAX_ACTIVITIES_PER_DAY[pace] - 1
    if overnight and len(day_one.activities) > light_limit:
        problems.append(warn("arrival_day", (
            f"Day 1 follows an overnight journey but has {len(day_one.activities)} activities; "
            f"at most {light_limit} would be lighter."
        )))
    return problems


def check_itinerary(
    itinerary: Itinerary, request: TripRequest, destination: Destination, options: list[TransportOption]
) -> list[Problem]:
    """All code checks. options: every option the Planner's tools returned (saved in state)."""
    return [
        *check_transport(itinerary, options),
        *check_budget(itinerary, request, destination, options),
        *check_days(itinerary, request),
        *check_overlaps(itinerary),
        *check_pace(itinerary, request),
        *check_last_day(itinerary),
        *check_arrival_day(itinerary, request),
        *check_coverage(itinerary, request),
        *check_mobility(itinerary, request),
    ]
