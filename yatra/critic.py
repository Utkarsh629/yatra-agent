"""Critic code checks: plain functions, no LLM. Principle (DESIGN): fail on facts and our own
rules, warn on assumptions. A fail is retried by the fix call unless it is unfixable."""

import re
from typing import Literal

from pydantic import BaseModel

from yatra.itinerary import (
    DEFAULT_PACE, MAX_ACTIVITIES_PER_DAY, Activity, Itinerary, leg_cost, light_day_limit,
    trip_cost,
)
from yatra.language import Language, off_language
from yatra.models import Destination, TripRequest
from yatra.tools.destinations import DEFAULT_DAYS
from yatra.tools.transport import TransportOption, clock, day_one_start, last_day_end, last_day_note


class Problem(BaseModel):
    severity: Literal["fail", "warn"]
    check: str  # short name, e.g. "pace"
    message: str  # written so the fix call can act on it, and the user can read it
    fixable: bool = True  # False: no change to the plan can fix it (skip retries, explain instead)


# The push-back for an unfixable plan, shared by finalize's reply and the itinerary event (the UI banner).
UNFIXABLE_HEADLINE = "This trip can't fit your budget."
UNFIXABLE_SUGGESTION = "You could raise the budget, shorten the trip, take fewer people, or pick a cheaper destination."


def fail(check: str, message: str, fixable: bool = True) -> Problem:
    return Problem(severity="fail", check=check, message=message, fixable=fixable)


def warn(check: str, message: str) -> Problem:
    return Problem(severity="warn", check=check, message=message)


def minutes(clock: str) -> int:
    hours, mins = clock.split(":")
    return int(hours) * 60 + int(mins)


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
        # Fixable when one saved option, both ways, stays under the budget even at its highest fare.
        safest = min(options, key=lambda o: leg_cost(o)[1])
        safe_cost = trip_cost(destination, people, days, safest, safest)
        safe_high = safe_cost.per_person_max_inr if per_person_budget is not None else safe_cost.total_max_inr
        over = f"The plan costs ₹{low:,}–{high:,} {unit}; at the higher fares it goes over the budget of ₹{budget:,}."
        if safe_high <= budget:
            label = f"{safest.name} {safest.travel_class or ''}".strip()
            return [fail("budget", f"{over} Choose cheaper transport: {label} both ways keeps it at most ₹{safe_high:,}.")]
        return [warn("budget", over)]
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
    """The last day ends in time for the road to the hub and the return departure (same time the Planner is told)."""
    if not itinerary.days:
        return []
    last = itinerary.days[-1]
    cutoff = clock(last_day_end(itinerary.return_trip))
    return [
        fail("last_day", (f"Day {last.day}: '{a.title}' ends at {a.end}. {last_day_note(itinerary.return_trip)} "
                          "End it earlier or move it to another day."))
        for a in last.activities if a.end > cutoff
    ]


# A transfer to or from the hub listed as an activity: it is already in the plan's transport (with its road time).
MOVE_WORDS = re.compile(r"\b(travel|transfer|drive|depart|departure|leave|head|check[- ]?out|board|arrive|arrival|reach)\b", re.I)
HUB_WORDS = {"station", "airport", "railhead", "railway"}


def check_transfers(itinerary: Itinerary) -> list[Problem]:
    """Day 1 and the last day: an activity that moves the group to or from the hub (station, airport or the hub's
    name, e.g. "Check-out and travel to Kalka station") repeats the transport legs and eats the time they need."""
    if not itinerary.days:
        return []
    problems = []
    edges = [(itinerary.days[0], itinerary.outbound, "arrival")]
    if len(itinerary.days) > 1:  # a one-day trip's only day is checked once, as the arrival day
        edges.append((itinerary.days[-1], itinerary.return_trip, "departure"))
    for day, leg, which in edges:
        hub_words = HUB_WORDS | ({w.lower() for w in tokens(re.split(r"[(;,]", leg.to_hub)[0])} if leg else set())
        for a in day.activities:
            if MOVE_WORDS.search(a.title) and hub_words & {w.lower() for w in tokens(a.title)}:
                road = f" (about {leg.last_mile.hours:g} h by road)" if leg and leg.last_mile else ""
                end = f" and end the day's activities by {clock(last_day_end(leg))}" if which == "departure" else ""
                problems.append(fail("transfer", (
                    f"Day {day.day}: '{a.title}' is the {which} transfer; it is already in the plan's transport{road}. "
                    f"Remove it{end}."
                )))
    return problems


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


def check_arrival_day(itinerary: Itinerary, request: TripRequest) -> list[Problem]:
    if itinerary.outbound is None or not itinerary.days:
        return []  # no journey to time
    day_one = itinerary.days[0]
    overnight, arrival, settled = day_one_start(itinerary.outbound)

    problems = []
    # With a known departure slot the journey's end is close to a fact; without one (flights,
    # estimated trains) it rests on an assumed departure hour (departure_hour), so it only warns.
    known = itinerary.outbound.slot is not None or itinerary.outbound.departs_at is not None
    still_travelling = fail if known else warn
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
    light_limit = light_day_limit(pace)
    if overnight and len(day_one.activities) > light_limit:
        problems.append(warn("arrival_day", (
            f"Day 1 follows an overnight journey but has {len(day_one.activities)} activities; "
            f"at most {light_limit} would be lighter."
        )))
    return problems


# Capitalised words that start many titles but name no place; alone they never count as a place.
GENERIC_WORDS = {
    "breakfast", "lunch", "dinner", "morning", "afternoon", "evening", "night", "sunrise", "sunset",
    "day", "trip", "visit", "walk", "stroll", "tour", "local", "market", "shopping", "rest", "free",
    "time", "explore", "drive", "return", "arrival", "departure", "check", "the",
    "station", "hotel", "airport", "railhead",  # "Kalka station", "Shimla hotel": the route, not a visit
    # Describing words that start capitalised runs but name no place ("panoramic Himalayan vista").
    # Not "old": "Old Goa" is a place.
    "himalayan", "scenic", "colonial", "historic", "panoramic", "famous", "beautiful", "ancient", "traditional",
    "british",
}
# One tokenizer for place names and titles, so a name always matches its own title. Hyphens split
# words ("Kalka-Shimla" -> "kalka shimla"); apostrophes stay ("Lover's Point").
TOKEN = re.compile(r"[A-Za-z0-9][\w']*")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text)


def place_names(title: str) -> set[str]:
    """Named places in an activity title: runs of capitalised words, without generic words at their
    ends ("Visit Christ Church" -> {"christ church"}, "Sunset at The Ridge" -> {"ridge"}). A capital
    that only starts the sentence ("Walk on...") is not a place unless the next word is capitalised
    too ("Jakhoo Temple visit"); check_repeats still finds a name there once another title has it.
    shortcut: a heuristic; "the Mall" and "Mall Road" are different names to it. The LLM review is
    the second line; upgrade to a place list per destination if repeats slip through."""
    words = tokens(title)
    names, run = set(), []
    for i, word in enumerate(words + [""]):  # "" ends the last run
        sentence_start = i == 0 and not (len(words) > 1 and words[1][:1].isupper())
        if word[:1].isupper() and not sentence_start:
            run.append(word.lower())
            continue
        while run and run[0] in GENERIC_WORDS:  # "visit christ church" -> "christ church"
            run.pop(0)
        while run and run[-1] in GENERIC_WORDS:
            run.pop()
        if run:
            names.add(" ".join(run))
        run = []
    return names


def route_words(itinerary: Itinerary, request: TripRequest) -> set[str]:
    """Words naming the trip's own route: the origin, the destination, and each leg's from-city, hub
    and train/flight name ("Kalka", "Kalka Mail"). Long dataset text is cut at the first ( ; or ,
    ("Kalka (mainline railhead, about 80 km by road); ..." -> "Kalka")."""
    texts = [request.origin or "", itinerary.destination]
    for leg in (itinerary.outbound, itinerary.return_trip):
        if leg is not None:
            texts += [leg.from_city, leg.to_hub, leg.name]
    return {word.lower() for text in texts for word in tokens(re.split(r"[(;,]", text)[0])}


def check_repeats(itinerary: Itinerary, request: TripRequest) -> list[Problem]:
    """A place or activity on several days. Flagged when it is on more than 2 days in total, or on
    2+ days not counting easy arrival/departure-day visits (an evening stroll there is fine).
    Names made only of route words ("Kalka", "Kalka Shimla") are the journey, not a visit: ignored."""
    if not itinerary.days:
        return []
    edge_days = {itinerary.days[0].day, itinerary.days[-1].day}
    activities = [(day.day, a) for day in itinerary.days for a in day.activities]
    ignore = route_words(itinerary, request) | GENERIC_WORDS
    # Pass 1: every place named anywhere in the plan. Pass 2 finds each one in every title, so
    # "Kufri day trip" matches once another title says "Day trip to Kufri".
    named = set().union(*(place_names(a.title) for _, a in activities))
    known = {name for name in named if not set(name.split()) <= ignore}  # <= on sets: "is a subset of"
    seen: dict[str, list[tuple[int, str, bool]]] = {}  # name -> (day, title, counts) for each visit
    for day, a in activities:
        title_key = " ".join(tokens(a.title.lower()))  # the same title, ignoring case and punctuation
        counts = not (day in edge_days and a.effort == "easy")
        names = {name for name in known if re.search(rf"\b{re.escape(name)}\b", title_key)}
        for name in names | {title_key}:
            seen.setdefault(name, []).append((day, a.title, counts))

    problems, reported = [], set()
    for name, visits in seen.items():
        all_days = sorted({day for day, _, _ in visits})
        counted_days = {day for day, _, counts in visits if counts}
        titles = tuple(dict.fromkeys(title for _, title, _ in visits))  # unique, in plan order
        if (len(all_days) > 2 or len(counted_days) >= 2) and titles not in reported:
            reported.add(titles)  # a repeated title would otherwise be reported once per name in it
            days_text = ", ".join(str(d) for d in all_days[:-1]) + f" and {all_days[-1]}"
            shown = ", ".join(f"'{t}'" for t in titles)
            label = titles[0] if len(titles) == 1 else name.title()
            problems.append(fail("repeat", (
                f"'{label}' is on days {days_text} ({shown}). Keep it on one day and use the other "
                "slots for different places."
            )))
    return problems


# Accessibility claims the plan may only make when our destination notes back them up.
ACCESS_WORDS = {
    "wheelchair": re.compile(r"\bwheel-?chairs?\b", re.I),
    "step-free": re.compile(r"\bstep[- ]free\b", re.I),
    "no stairs": re.compile(r"\bno (stairs|steps)\b", re.I),
    "flat": re.compile(r"\bflat\b", re.I),
    "lift": re.compile(r"\blifts?\b", re.I),
}


def check_access_claims(itinerary: Itinerary, destination: Destination) -> list[Problem]:
    """Warn when the plan claims an accessibility fact our data doesn't state (the LLM may invent it)."""
    known = f"{destination.family_notes} {destination.description}"
    texts = [f"Day {day.day}: '{a.title}'" for day in itinerary.days for a in day.activities]
    if itinerary.notes:
        texts.append(f"Notes: '{itinerary.notes}'")
    problems = []
    for word, pattern in ACCESS_WORDS.items():
        if pattern.search(known):
            continue  # our notes mention it, so the plan may too
        where = [text for text in texts if pattern.search(text)]
        if where:
            problems.append(warn("access_claim", (
                f"The plan says '{word}' ({'; '.join(where)}), but our notes on {destination.name} don't confirm it. "
                "Check accessibility before you go."
            )))
    return problems


def check_language(itinerary: Itinerary, language: Language) -> list[Problem]:
    """The code check on the Planner's text: an English user got Hinglish day or activity titles or notes.
    Fixable: the fix call rewrites the text (the reply language is in its prompt too)."""
    texts = [day.title for day in itinerary.days] + [a.title for day in itinerary.days for a in day.activities]
    off = [text for text in [*texts, itinerary.notes or ""] if off_language(text, language)]
    if not off:
        return []
    return [fail("language", f"Some plan text is not in English: {'; '.join(off[:3])}.")]


def check_itinerary(
    itinerary: Itinerary, request: TripRequest, destination: Destination, options: list[TransportOption],
    language: Language = "english",
) -> list[Problem]:
    """All code checks. options: every option the Planner's tools returned (saved in state).
    language: the reply language decided from the user's messages (yatra/language.py)."""
    return [
        *check_language(itinerary, language),
        *check_transport(itinerary, options),
        *check_budget(itinerary, request, destination, options),
        *check_days(itinerary, request),
        *check_overlaps(itinerary),
        *check_pace(itinerary, request),
        *check_last_day(itinerary),
        *check_transfers(itinerary),
        *check_arrival_day(itinerary, request),
        *check_coverage(itinerary, request),
        *check_mobility(itinerary, request),
        *check_repeats(itinerary, request),
        *check_access_claims(itinerary, destination),
    ]
