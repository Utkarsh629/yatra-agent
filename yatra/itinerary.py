"""Itinerary shapes and trip cost. The LLM writes a PlannerDraft, which has no money in it;
plain code attaches the real transport options and does all the arithmetic (decision 16)."""

import logging
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from yatra.models import Destination, Pace, TripRequest
from yatra.tools.transport import (
    CLASS_NAMES, LATEST_LAST_DAY_END_MINUTES, Mode, TransportOption, clock, departure_text, flights_url,
    departure_hour, last_day_note, mode_label, return_departure, return_departure_text, runs_text, station_arrival,
)

logger = logging.getLogger(__name__)


# One source of truth: the Planner prompt states these limits and the Critic checks them.
MAX_ACTIVITIES_PER_DAY: dict[Pace, int] = {"relaxed": 3, "moderate": 4, "packed": 6}
def light_day_limit(pace: Pace) -> int:
    """Max activities on day 1 after an overnight journey: one fewer than the pace allows."""
    return MAX_ACTIVITIES_PER_DAY[pace] - 1


DEFAULT_PACE: Pace = "moderate"  # used when the user never gave a pace (labeled)
LAST_DAY_ENDS_BY = clock(LATEST_LAST_DAY_END_MINUTES)  # the latest the last day may end; earlier when the road to the hub is long


# ---- What the LLM writes ----
# Groq strict json_schema needs every field required: no defaults here ("X | None" for optional),
# and no pattern/min constraints in the schema. Checks run in validators instead.

class Activity(BaseModel):
    start: str = Field(description='24-hour time, "HH:MM"')
    end: str = Field(description='24-hour time, "HH:MM", after start')
    title: str = Field(description="What the group does, e.g. 'Boat ride on Naini Lake'")
    effort: Literal["easy", "moderate", "hard"] = Field(
        description="easy = little walking; hard = long walks, steps or treks"
    )
    suits: list[str] = Field(description="Member labels this activity suits; empty list = everyone")

    @field_validator("start", "end")
    @classmethod  # Pydantic validators are class methods: they run before the object exists
    def check_time(cls, value: str) -> str:
        try:
            parsed = datetime.strptime(value.strip(), "%H:%M")
        except ValueError:
            raise ValueError(f"time must be HH:MM (24-hour), got {value!r}") from None
        return parsed.strftime("%H:%M")  # normalise "9:00" -> "09:00" so string comparison works

    @model_validator(mode="after")
    def check_order(self) -> "Activity":
        if self.end <= self.start:  # safe on zero-padded HH:MM strings
            raise ValueError(f"{self.title}: ends at {self.end}, not after its start {self.start}")
        return self


class DayPlan(BaseModel):
    day: int = Field(description="Day number, starting at 1")
    title: str = Field(description="Short theme for the day")
    activities: list[Activity]


class PlannerDraft(BaseModel):
    outbound_option_id: str | None = Field(
        description="id of the chosen option from search_trains/search_flights results; null if none fits"
    )
    return_option_id: str | None = Field(
        description="id of the option for the way back (any mode from the results); null if none fits"
    )
    days: list[DayPlan]
    notes: str | None = Field(description="Anything the group should know; null if nothing")


# ---- What code builds ----

class TripCost(BaseModel):
    people: int
    days: int
    transport_per_person_min_inr: int  # both legs, including last-mile road legs
    transport_per_person_max_inr: int
    ground_per_person_inr: int  # cost_per_person_per_day_inr × days
    per_person_min_inr: int
    per_person_max_inr: int
    total_min_inr: int
    total_max_inr: int
    excludes: list[str]  # legs not priced, e.g. "outbound transport: no data"

    def per_person_text(self) -> str:
        if self.per_person_min_inr == self.per_person_max_inr:
            return f"about ₹{self.per_person_min_inr:,} per person"
        return f"about ₹{self.per_person_min_inr:,}–{self.per_person_max_inr:,} per person"

    def budget_text(self, budget: int) -> str:
        """"for 4 · ₹12,000 under your budget": the highest total against the group's budget (the same total
        the Critic's budget check and the eval's `passed` use)."""
        gap = budget - self.total_max_inr
        verdict = "right on your budget" if gap == 0 else \
            f"₹{abs(gap):,} {'under' if gap > 0 else 'over'} your budget"
        return f"for {self.people} · {verdict}"

    def total_text(self) -> str:
        """The group total as shown to the user; always says what it leaves out."""
        if self.total_min_inr == self.total_max_inr:
            text = f"about ₹{self.total_min_inr:,} for the group"
        else:
            text = f"about ₹{self.total_min_inr:,}–{self.total_max_inr:,} for the group"
        if self.excludes:
            text += f" (excludes {'; '.join(self.excludes)})"
        return text


class Itinerary(BaseModel):
    destination: str
    days: list[DayPlan]
    outbound: TransportOption | None
    return_trip: TransportOption | None
    cost: TripCost
    notes: str | None
    assumptions: list[str]


# ---- Text for the user: built here, so money and leg wording live in Python only (the terminal
# chat and the web UI show the same sentences) ----

SOURCE_TEXT = {"curated": "Fare from our route list", "distance_estimate": "Estimated fare"}


def fare_text(option: TransportOption) -> str:
    if option.fare_min_inr == option.fare_max_inr:
        return f"₹{option.fare_min_inr:,}"
    return f"₹{option.fare_min_inr:,}–{option.fare_max_inr:,}"


class LegLine(BaseModel):
    kind: Literal["main", "road"]  # the train/flight itself, or the road leg to/from the hub (UI icon)
    text: str


class LegView(BaseModel):
    """One transport leg as the user sees it. lines[0] continues "title: ..." in the terminal, so it
    may start lowercase ("first about 30 km by road..."); the web UI capitalises it with CSS."""
    title: str  # "Getting there by train"
    mode: Mode | None  # None when the leg isn't priced
    lines: list[LegLine]
    source_text: str | None  # where the price comes from; None when the leg isn't priced
    check_url: str | None  # live-price search; built by our code, never by the model
    # Big clock times on the boarding pass ("06:00", "~22:00"; arrives "~11:00 (+1)"). Default None: added later,
    # so trips saved before them still load (the UI hides the times).
    departs: str | None = None
    arrives: str | None = None
    # The boarding pass's one line for the train or flight: "Brindavan Express (12639) · CC (AC chair car) · ₹550 per
    # person", plus how often it runs. No times (the big times show them) and no "estimated" (source_text says where
    # the fare comes from). None on trips saved before it: the UI shows `lines`.
    summary: str | None = None


def leg_times(option: TransportOption, back: bool = False) -> tuple[str, str]:
    """(departs, arrives) of the train or flight itself, station to station: road legs and airport time excluded
    (both stay in the door-to-door checks). Departure from the hours the leg text, the Critic and the Planner use
    (departure_hour going, return_departure coming back). Arrival: station_arrival (the checked timetable time when
    the route has one, else departure + hours). "~" = not an exact timetable time."""
    hour, exact, arrives_at = ((return_departure(option)[0], option.return_departs_at is not None,
                                option.return_arrives_at) if back
                               else (departure_hour(option), option.departs_at is not None, option.arrives_at))
    days_later, arrival = station_arrival(option, hour, arrives_at)
    later = f" (+{days_later})" if days_later else ""
    return f"{'' if exact else '~'}{clock(hour * 60)}", f"{arrives_at or f'~{clock(arrival * 60)}'}{later}"


def leg_view(label: str, option: TransportOption | None, back: bool = False) -> LegView:
    """Options are always searched origin -> destination; back=True reads one in reverse (the
    road leg first, then the train or flight from the hub home)."""
    if option is None:
        return LegView(title=label, mode=None, lines=[LegLine(kind="main", text="not priced (no data).")],
                       source_text=None, check_url=None)
    class_name = CLASS_NAMES.get(option.travel_class, option.travel_class) if option.travel_class else None
    travel_class = f", {class_name}" if class_name else ""
    # The way back departs when last_day_end assumes it does, never at the outbound's time.
    departs = f", departs {return_departure_text(option) if back else departure_text(option)}"
    if runs := runs_text(option):
        departs += f", {runs}"
    route = f"from {option.to_hub} to {option.from_city}" if back else f"to {option.to_hub}"
    main = (f"{option.name}{travel_class}{departs}, about {option.hours:g} h {route}, "
            f"{fare_text(option)} per person (estimated).")
    road = option.last_mile
    main_line = LegLine(kind="main", text=main)
    if road is None:
        lines = [main_line]
    else:
        road_text = f"about {road.km} km by road (~{road.hours:g} h, ₹{road.fare_per_person_inr:,} per person, estimated)"
        if back:
            lines = [LegLine(kind="road", text=f"first {road_text} to {option.to_hub}."),
                     main_line.model_copy(update={"text": f"Then {main}"})]
        else:
            lines = [main_line, LegLine(kind="road", text=f"Then {road_text}.")]
    # The flights link searches origin -> destination; the IRCTC link has no direction.
    url = flights_url(option.to_hub, option.from_city) if back and option.mode == "flight" else option.check_live_url
    departs, arrives = leg_times(option, back)
    return LegView(title=f"{label} by {mode_label(option.mode, road.km if road else None)}", mode=option.mode, lines=lines,
                   source_text=SOURCE_TEXT[option.source], check_url=url, departs=departs, arrives=arrives,
                   summary=" · ".join(filter(None, [option.name, class_name, f"{fare_text(option)} per person", runs_text(option)])))


def leg_text(label: str, option: TransportOption | None, back: bool = False) -> list[str]:
    """The terminal form of leg_view: "Title: first line", then indented lines and the live-price link."""
    view = leg_view(label, option, back)
    lines = [f"{view.title}: {view.lines[0].text}"] + [f"  {line.text}" for line in view.lines[1:]]
    if view.check_url:
        lines.append(f"  Check live prices: {view.check_url}")
    return lines


def leg_cost(option: TransportOption) -> tuple[int, int]:
    """(min, max) per person for one leg: fare plus the road leg to the town, if any."""
    road = option.last_mile.fare_per_person_inr if option.last_mile else 0
    return option.fare_min_inr + road, option.fare_max_inr + road


def trip_cost(
    destination: Destination, people: int, days: int,
    outbound: TransportOption | None, return_trip: TransportOption | None,
) -> TripCost:
    transport_min = transport_max = 0
    excludes = []
    for label, option in (("outbound transport", outbound), ("return transport", return_trip)):
        if option is None:
            excludes.append(f"{label}: no data")  # counted as ₹0, so the total must say so
            continue
        low, high = leg_cost(option)
        transport_min += low
        transport_max += high

    ground = destination.cost_per_person_per_day_inr * days
    per_person_min, per_person_max = transport_min + ground, transport_max + ground
    return TripCost(
        people=people, days=days,
        transport_per_person_min_inr=transport_min, transport_per_person_max_inr=transport_max,
        ground_per_person_inr=ground,
        per_person_min_inr=per_person_min, per_person_max_inr=per_person_max,
        total_min_inr=per_person_min * people, total_max_inr=per_person_max * people,
        excludes=excludes,
    )


def attach_options(
    draft: PlannerDraft, options: list[TransportOption]
) -> tuple[TransportOption | None, TransportOption | None]:
    """Swap the draft's option ids for the real options the tools returned. An id the tools
    never returned (a model slip) is dropped, so a made-up fare can never reach the plan."""
    # Case and spaces ignored: the model sees class "3A" and sometimes writes it into the id ("...-3A" for "...-3a").
    by_id = {option.id.lower(): option for option in options}

    def find(option_id: str | None) -> TransportOption | None:
        if option_id is None:
            return None
        key = option_id.strip().lower()
        if key not in by_id:
            logger.warning("Dropped transport option %r: not in the search results", option_id)
        return by_id.get(key)  # dict.get returns None for a missing key

    back = find(draft.return_option_id)
    if back is not None and back.return_name:
        back = back.model_copy(update={"name": back.return_name})  # the same option, named for the way back
    return find(draft.outbound_option_id), back


def build_itinerary(
    draft: PlannerDraft, options: list[TransportOption], destination: Destination, request: TripRequest,
    earlier_assumptions: list[str] | None = None,  # None, not []: a mutable default is shared between calls
) -> Itinerary:
    """earlier_assumptions: made before the draft (by the Planner node and the tools), shown first."""
    outbound, return_trip = attach_options(draft, options)
    people, people_note = request.people()
    days = len(draft.days)  # cost what was planned; the Critic checks it against request.days

    assumptions = list(earlier_assumptions or [])
    if people_note:
        assumptions.append(people_note)
    assumptions.append(
        f"Stay, food, local travel and entry fees estimated at ₹{destination.cost_per_person_per_day_inr:,} "
        f"per person per day × {days} days (nights on an overnight train are not deducted)."
    )
    if return_trip is not None:
        assumptions.append("Return fare and journey time assumed the same as the outbound direction.")
    assumptions.append(last_day_note(return_trip))
    assumptions.append("All prices are estimates; check live prices before booking.")

    return Itinerary(
        destination=destination.name, days=draft.days, outbound=outbound, return_trip=return_trip,
        cost=trip_cost(destination, people, days, outbound, return_trip),
        # dict.fromkeys drops repeats (two searches can give the same note) and keeps the order
        notes=draft.notes, assumptions=list(dict.fromkeys(assumptions)),
    )
