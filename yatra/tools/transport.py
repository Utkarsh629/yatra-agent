"""Train and flight options: curated routes first, a distance-based estimate as the fallback.
No live data in v1: every fare is an estimate and is labeled as one."""

import json
import logging
import math
import re
from functools import cache
from pathlib import Path
from typing import Annotated, Literal, Protocol
from urllib.parse import quote

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from yatra.llm import log_failure
from yatra.models import Destination, destinations_by_name

logger = logging.getLogger(__name__)

DATA = Path(__file__).parent.parent.parent / "data"
IRCTC_URL = "https://www.irctc.co.in/nget/train-search"  # IRCTC has no stable deep links; the search page
GOOGLE_FLIGHTS_URL = "https://www.google.com/travel/flights?q={query}"

Mode = Literal["train", "flight"]
Slot = Literal["morning", "evening", "overnight"]
# Sleeper berths (SL, 3A, 2A) and day-train seats (2S, CC, EC). The distance estimate prices berths only.
TrainClass = Literal["SL", "3A", "2A", "2S", "CC", "EC"]
SEAT_CLASSES = {"2S", "CC", "EC"}
# Every common Indian Railways class, shown as "code (name)". A test checks each class in train_routes.json has one.
CLASS_NAMES = {
    "1A": "1A (AC first class)", "2A": "2A (AC 2 tier)", "3A": "3A (AC 3 tier)", "3E": "3E (AC 3 economy)",
    "SL": "SL (sleeper)", "EC": "EC (executive chair car)", "CC": "CC (AC chair car)", "2S": "2S (second sitting)",
}
Clock = Annotated[str, Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")]  # "06:00"


# ---- Data file shapes (validated on load, like read_destinations) ----

class City(BaseModel):
    name: str
    aliases: list[str]
    lat: float
    lon: float


class TrainRoute(BaseModel):
    origin: str
    destination: str
    station: str
    # Road km from this station to the town, when the route uses a different station from the
    # destination's nearest_station (e.g. Coimbatore instead of Mettupalayam for Ooty).
    station_km: int | None = Field(default=None, ge=0)
    train: str
    number: str
    slot: Slot
    return_slot: Slot | None = None  # the return train's rough departure from the station; None = not known yet
    return_number: str | None = None  # the return train's number (usually number +/- 1); None = not known yet
    # Exact departures, when checked: they replace slot / return_slot everywhere a time is worked out.
    departs_at: Clock | None = None
    return_departs_at: Clock | None = None
    # Exact timetable arrivals at the far station, when checked; otherwise arrival = departure + hours.
    arrives_at: Clock | None = None
    return_arrives_at: Clock | None = None
    runs_days: str | None = None  # set only for non-daily trains, e.g. "6 days a week"
    hours: float = Field(gt=0)
    fares_inr: dict[TrainClass, int]
    # Set (with the reason) when the rail path is far from the straight line to the town, so the
    # distance estimate can't be expected to match; the calibration test skips the route and says why.
    calibration_excluded: str | None = None
    unsure: list[str] = []
    source: str | None = None  # where the fields not in unsure were checked


class FlightRoute(BaseModel):
    origin: str
    destination: str
    airport: str
    hours: float = Field(gt=0)
    fare_min_inr: int = Field(gt=0)
    fare_max_inr: int = Field(gt=0)
    unsure: list[str] = []


class ClassRate(BaseModel):
    base_inr: float
    per_km_inr: float


class FlightRates(BaseModel):
    base_inr: float
    per_km_inr: float
    range_spread: float = Field(gt=0, lt=1)  # fare range = midpoint × (1 ± spread)
    min_km: float  # below this, flying makes no sense: no flight estimate
    speed_kmph: float
    overhead_hours: float


class LastMileRates(BaseModel):
    min_km: int  # hubs closer than this are "in town": no separate leg
    per_km_per_person_inr: float
    hill_speed_kmph: float  # hill destinations and slow_road_destinations (estimate)
    plains_speed_kmph: float  # everything else (estimate)
    slow_road_destinations: list[str] = []  # mountain or ghat roads though the type isn't "hill"


class Rates(BaseModel):
    road_factor: float  # real rail/road km ≈ straight-line km × this
    railhead_share: float  # share of station_km assumed to lie on the way (see DistanceEstimate)
    min_rail_km: float
    train_speed_kmph: float
    train: dict[TrainClass, ClassRate]
    flight: FlightRates
    last_mile: LastMileRates


def read_json(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


@cache
def load_rates() -> Rates:
    return Rates.model_validate(read_json("transport_rates.json"))


@cache
def load_cities() -> tuple[list[City], list[City]]:
    data = read_json("origin_cities.json")
    return [City.model_validate(c) for c in data["supported"]], [City.model_validate(c) for c in data["nearby"]]


@cache
def load_train_routes() -> list[TrainRoute]:
    return [TrainRoute.model_validate(r) for r in read_json("train_routes.json")["routes"]]


@cache
def load_flight_routes() -> list[FlightRoute]:
    return [FlightRoute.model_validate(r) for r in read_json("flight_routes.json")["routes"]]


# ---- What the tools return ----

LONG_ROAD_KM = 100  # a longer road leg is a real part of the journey, so the mode label names it


def mode_label(mode: str, road_km: int | None) -> str:
    """"train", or "train + 300 km road" when the road leg from the hub is long."""
    if road_km is not None and road_km > LONG_ROAD_KM:
        return f"{mode} + {road_km} km road"
    return mode


class LastMile(BaseModel):
    """Road leg from the station/airport to the destination town."""
    km: int
    fare_per_person_inr: int
    hours: float


# Departure hours, shared by the Critic (day-1 timing) and the Planner (what it is told): only curated
# trains have a slot, so every other departure is an assumption, and is labeled as one.
SLOT_DEPARTURE_HOUR = {"morning": 7, "evening": 18, "overnight": 22}
NO_SLOT_DEPARTURE_HOUR = 8  # flights and short estimated trains
LONG_JOURNEY_HOURS = 8  # a no-slot journey (incl. road) longer than this is assumed overnight
OVERNIGHT_DEPARTURE_HOUR = 21
SETTLE_IN_HOURS = 1
MID_MORNING_MINUTES = 10 * 60  # earliest day-1 start after an overnight journey (10:00)
LATE_ARRIVAL_MINUTES = 20 * 60  # earliest day-1 start this late or later: day 1 has no activities


class TransportOption(BaseModel):
    id: str  # the Planner picks options by id; code then attaches the real fare
    mode: Mode
    name: str  # "Kalka Mail (12311)", or "Train (estimated)"
    travel_class: str | None = None  # SL / 3A / 2A for trains
    from_city: str
    to_hub: str  # station or airport
    slot: Slot | None = None  # rough departure time; known only for curated trains
    fare_min_inr: int  # one way, per person; equal to fare_max_inr for trains
    fare_max_inr: int
    source: Literal["curated", "distance_estimate"]  # every price is shown as "estimated" either way
    check_live_url: str
    last_mile: LastMile | None = None
    return_slot: Slot | None = None  # curated trains only, when known: the return train's departure from the hub
    # Curated trains: the name shown for the way back (the outbound number is wrong for it); None = same as name.
    return_name: str | None = None
    departs_at: str | None = None  # curated trains only, when checked: exact "HH:MM" (beats slot)
    return_departs_at: str | None = None  # the same for the return train (beats return_slot)
    arrives_at: str | None = None  # curated trains only, when checked: exact arrival at to_hub
    return_arrives_at: str | None = None  # the same for the return train, at from_city's station
    runs_days: str | None = None  # non-daily trains: "6 days a week"
    hours: float  # the train or flight itself, station to station
    # Flights (curated and estimated): time at the airports, on top of hours. Door-to-door checks (day 1) add it;
    # the flight's own times and the leg text leave it out.
    airport_hours: float = 0


class TransportResult(BaseModel):
    options: list[TransportOption]
    assumptions: list[str]  # shown to the user so every estimate is labeled


# ---- Helpers ----

def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Straight-line distance over the Earth's surface (haversine formula)."""
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(a))


def slug(*parts: str) -> str:
    """Readable, stable option id, e.g. slug("train", "Delhi", "Shimla", "3A") -> "train-delhi-shimla-3a"."""
    return re.sub(r"[^a-z0-9]+", "-", "-".join(parts).lower()).strip("-")


def half_hours(hours: float) -> float:
    return round(hours * 2) / 2


def road_speed(destination: Destination, rates: LastMileRates) -> float:
    """km/h on the road leg: hill roads are slow (estimates, see data/transport_rates.json).
    When unsure whether a destination's roads are slow, add it to slow_road_destinations: slower is safer."""
    slow = destination.type == "hill" or destination.name in rates.slow_road_destinations
    return rates.hill_speed_kmph if slow else rates.plains_speed_kmph


def last_mile(km: int | None, rates: LastMileRates, destination: Destination) -> LastMile | None:
    if km is None or km < rates.min_km:
        return None
    return LastMile(
        km=km, fare_per_person_inr=round(km * rates.per_km_per_person_inr),
        hours=half_hours(km / road_speed(destination, rates)),
    )


def flights_url(origin: str, to: str) -> str:
    return GOOGLE_FLIGHTS_URL.format(query=quote(f"Flights from {origin} to {to}"))


def resolve_origin(city: str) -> tuple[City | None, str | None]:
    """Map the user's city to a supported origin. Returns (city or None, assumption to show or None)."""
    supported, nearby = load_cities()
    wanted = city.strip().lower()

    def matches(c: City) -> bool:
        return wanted in [c.name.lower(), *(a.lower() for a in c.aliases)]

    for c in supported:
        if matches(c):
            return c, None
    for c in nearby:
        if matches(c):
            # min with key=: the supported city with the smallest distance to c
            nearest = min(supported, key=lambda s: distance_km(c.lat, c.lon, s.lat, s.lon))
            return nearest, f"Prices estimated from {nearest.name}, the nearest city with data to {c.name}."
    return None, f"No transport data for travel from {city}; transport is not priced."


# ---- Providers ----

class TransportProvider(Protocol):
    """Any class with this method is a provider (structural typing: no 'implements' needed).
    A live provider would add a date parameter when one exists."""
    def search(self, mode: Mode, origin: City, destination: Destination) -> list[TransportOption]: ...


class StaticRoutes:
    """Curated routes from data/train_routes.json and data/flight_routes.json."""

    def __init__(self, trains: list[TrainRoute], flights: list[FlightRoute], rates: Rates):
        self.trains, self.flights, self.rates = trains, flights, rates

    def search(self, mode: Mode, origin: City, destination: Destination) -> list[TransportOption]:
        if mode == "train":
            return [
                TransportOption(
                    id=slug("train", r.origin, r.destination, r.number, travel_class),
                    mode="train", name=f"{r.train} ({r.number})", travel_class=travel_class,
                    from_city=r.origin, to_hub=r.station, slot=r.slot, hours=r.hours,
                    fare_min_inr=fare, fare_max_inr=fare, source="curated", check_live_url=IRCTC_URL,
                    last_mile=last_mile(
                        r.station_km if r.station_km is not None else destination.station_km, self.rates.last_mile,
                        destination,
                    ),
                    return_slot=r.return_slot, departs_at=r.departs_at, return_departs_at=r.return_departs_at,
                    arrives_at=r.arrives_at, return_arrives_at=r.return_arrives_at, runs_days=r.runs_days,
                    return_name=f"{r.train} ({r.return_number})" if r.return_number else r.train,
                )
                for r in self.trains if r.origin == origin.name and r.destination == destination.name
                for travel_class, fare in r.fares_inr.items()  # one option per class
            ]
        return [
            TransportOption(
                id=slug("flight", r.origin, r.destination), mode="flight", name="Flight",
                from_city=r.origin, to_hub=r.airport, hours=r.hours, airport_hours=self.rates.flight.overhead_hours,
                fare_min_inr=r.fare_min_inr, fare_max_inr=r.fare_max_inr, source="curated",
                check_live_url=flights_url(r.origin, r.airport),
                last_mile=last_mile(destination.airport_km, self.rates.last_mile, destination),
            )
            for r in self.flights if r.origin == origin.name and r.destination == destination.name
        ]


class DistanceEstimate:
    """Fallback for any pair: fares from straight-line distance and data/transport_rates.json."""

    def __init__(self, rates: Rates):
        self.rates = rates

    def search(self, mode: Mode, origin: City, destination: Destination) -> list[TransportOption]:
        straight_km = distance_km(origin.lat, origin.lon, destination.lat, destination.lon)
        if mode == "train":
            return self.trains(origin, destination, straight_km)
        return self.flights(origin, destination, straight_km)

    def trains(self, origin: City, destination: Destination, straight_km: float) -> list[TransportOption]:
        if destination.station_km is None:  # no railway (e.g. Andaman)
            return []
        rates = self.rates
        # The railhead is part-way to the town; only part of station_km lies on the origin's side
        # (Kalka is on the way to Shimla, Aluva is off to the side of Munnar). The last-mile leg
        # prices the rest, so this avoids counting those km twice.
        rail_km = max(straight_km * rates.road_factor - rates.railhead_share * destination.station_km, rates.min_rail_km)
        return [
            TransportOption(
                id=slug("train", "est", origin.name, destination.name, travel_class),
                mode="train", name="Train (estimated)", travel_class=travel_class,
                from_city=origin.name, to_hub=destination.nearest_station or destination.name,
                hours=half_hours(rail_km / rates.train_speed_kmph),
                fare_min_inr=round(rate.base_inr + rate.per_km_inr * rail_km),
                fare_max_inr=round(rate.base_inr + rate.per_km_inr * rail_km),
                source="distance_estimate", check_live_url=IRCTC_URL,
                last_mile=last_mile(destination.station_km, rates.last_mile, destination),
            )
            for travel_class, rate in rates.train.items()
        ]

    def flights(self, origin: City, destination: Destination, straight_km: float) -> list[TransportOption]:
        flight = self.rates.flight
        if destination.airport_km is None or straight_km < flight.min_km:
            return []
        midpoint = flight.base_inr + flight.per_km_inr * straight_km
        return [TransportOption(
            id=slug("flight", "est", origin.name, destination.name), mode="flight", name="Flight (estimated)",
            from_city=origin.name, to_hub=destination.nearest_airport or destination.name,
            # The door-to-door total is rounded as before; hours is that minus the airport time (both on the 0.5 h grid).
            hours=half_hours(straight_km / flight.speed_kmph + flight.overhead_hours) - flight.overhead_hours,
            airport_hours=flight.overhead_hours,
            fare_min_inr=round(midpoint * (1 - flight.range_spread)),
            fare_max_inr=round(midpoint * (1 + flight.range_spread)),
            source="distance_estimate", check_live_url=flights_url(origin.name, destination.name),
            last_mile=last_mile(destination.airport_km, self.rates.last_mile, destination),
        )]


@cache
def default_providers() -> tuple[TransportProvider, ...]:
    rates = load_rates()
    return StaticRoutes(load_train_routes(), load_flight_routes(), rates), DistanceEstimate(rates)


def search_transport(
    mode: Mode, origin: str, destination: Destination, providers: tuple[TransportProvider, ...] | None = None
) -> TransportResult:
    """Try each provider in order; the first that returns options wins (curated beats estimate).
    A provider that fails is logged and skipped: a broken data source never crashes a plan."""
    city, origin_note = resolve_origin(origin)
    assumptions = [origin_note] if origin_note else []
    if city is None:
        return TransportResult(options=[], assumptions=assumptions)

    for provider in providers or default_providers():
        try:
            options = provider.search(mode, city, destination)
        except Exception as error:
            log_failure(logger, f"Transport provider {type(provider).__name__} failed", error)
            continue
        if options:
            if options[0].source == "distance_estimate":
                assumptions.append(
                    f"No {mode} route data for {city.name} to {destination.name}; fares estimated from distance."
                )
            return TransportResult(options=options, assumptions=assumptions)

    assumptions.append(f"No {mode} options found from {city.name} to {destination.name}.")
    return TransportResult(options=[], assumptions=assumptions)


# ---- Agent-facing tools ----

class TransportSearch(BaseModel):
    """Tool inputs. Validated here because the Planner agent (an LLM) fills them in."""
    origin: str = Field(min_length=1, description="City the group starts from")
    # A Groq run passed the railhead ("Kalka") instead of the destination; the description says so.
    destination: str = Field(
        min_length=1, description="The trip's destination name exactly as in the trip facts (e.g. 'Shimla'), "
                                  "never a station or airport name",
    )


def run_search(mode: Mode, origin: str, destination: str) -> tuple[str, TransportResult]:
    found = destinations_by_name().get(destination.strip().lower())
    if found is None:  # run_tool_call turns this into an error message the agent can read
        raise ValueError(f"Unknown destination {destination!r}; use the exact name from the trip facts.")
    result = search_transport(mode, origin, found)
    content = {"options": [for_model(option) for option in result.options], "notes": result.assumptions}
    # separators without spaces: compact JSON, fewer tokens (Groq's free tier allows ~8K tokens/minute)
    return json.dumps(content, ensure_ascii=False, separators=(",", ":")), result


def journey_hours(option: TransportOption) -> float:
    """Door to door: the train or flight, the time at the airports, and the road leg to the destination town."""
    return option.hours + option.airport_hours + (option.last_mile.hours if option.last_mile else 0)


def clock_hours(text: str) -> float:
    """"15:15" -> 15.25"""
    hours, minutes = text.split(":")
    return int(hours) + int(minutes) / 60


def departure_hour(option: TransportOption) -> float:
    if option.departs_at is not None:
        return clock_hours(option.departs_at)
    if option.slot is not None:
        return SLOT_DEPARTURE_HOUR[option.slot]
    if journey_hours(option) > LONG_JOURNEY_HOURS:
        return OVERNIGHT_DEPARTURE_HOUR  # a 12 h daytime departure would arrive at night
    return NO_SLOT_DEPARTURE_HOUR


def assumed_departure(option: TransportOption) -> str | None:
    """Label for a departure time we assumed; None when the option has a real slot."""
    if option.slot is not None or option.departs_at is not None:
        return None
    hour = departure_hour(option)
    when = "overnight" if hour == OVERNIGHT_DEPARTURE_HOUR else "in the morning"
    return f"{when} (assumed {hour:02d}:00)"


def departure_text(option: TransportOption) -> str:
    """The outbound departure as the user and the Planner see it: exact time, slot, or a labeled assumption."""
    return option.departs_at or option.slot or assumed_departure(option)


def runs_text(option: TransportOption) -> str | None:
    return f"runs {option.runs_days}, check your date" if option.runs_days else None


def clock(total_minutes: float) -> str:
    total = round(total_minutes)
    return f"{total // 60:02d}:{total % 60:02d}"


def station_arrival(option: TransportOption, depart_hour: float, arrives_at: str | None) -> tuple[int, float]:
    """(days after departure, hour) the train or flight itself reaches its far station: the checked timetable arrival
    when there is one, else departure + hours. Shared by the leg times shown and the day-1 check."""
    end = depart_hour + option.hours
    if arrives_at is None:
        days_later, hour = divmod(end, 24)  # divmod: (quotient, remainder)
        return int(days_later), hour
    hour = clock_hours(arrives_at)
    return round((end - hour) / 24), hour  # the day count that matches the journey's length


def journey_end(leg: TransportOption) -> tuple[int, float]:
    """(days after departure, arrival in town in minutes after midnight): the station arrival, then the airport
    time and the road leg."""
    days, hour = station_arrival(leg, departure_hour(leg), leg.arrives_at)
    rest = leg.airport_hours + (leg.last_mile.hours if leg.last_mile else 0)
    days_later, arrival_hours = divmod(days * 24 + hour + rest, 24)
    return int(days_later), arrival_hours * 60


def day_one_start(leg: TransportOption) -> tuple[bool, float, float]:
    """(overnight?, arrival, earliest day-1 start), times in minutes after midnight. The Critic checks
    day 1 against these and the Planner is told the same earliest start, so the two always agree."""
    days_later, arrival = journey_end(leg)
    overnight = days_later > 0
    earliest = arrival + SETTLE_IN_HOURS * 60
    if overnight:
        earliest = max(earliest, MID_MORNING_MINUTES)
    return overnight, arrival, earliest


# The last day: leave town in time for the road to the hub plus a buffer before the return departure.
LATEST_LAST_DAY_END_MINUTES = 16 * 60  # never later than this (the earlier fixed cutoff, kept as a cap)
ASSUMED_RETURN_DEPARTURE_HOUR = 19  # when the return departure isn't known (labeled)
HUB_BUFFER_HOURS = {"train": 1, "flight": 2}  # at the station / airport before departure


def return_departure(option: TransportOption) -> tuple[float, bool]:
    """(hour the return train or flight leaves the hub, assumed?)."""
    if option.return_departs_at is not None:
        return clock_hours(option.return_departs_at), False
    if option.return_slot is not None:
        return SLOT_DEPARTURE_HOUR[option.return_slot], False
    return ASSUMED_RETURN_DEPARTURE_HOUR, True


def last_day_end(option: TransportOption | None) -> float:
    """Latest end of the last day's activities, in minutes after midnight. The Critic checks the last day
    against this and the Planner is told the same time (for_model), so the two always agree."""
    if option is None:
        return LATEST_LAST_DAY_END_MINUTES
    hour, _ = return_departure(option)
    road = option.last_mile.hours if option.last_mile else 0
    leave_by = (hour - road - HUB_BUFFER_HOURS[option.mode]) * 60
    return max(0, min(LATEST_LAST_DAY_END_MINUTES, leave_by))


def return_departure_text(option: TransportOption) -> str:
    """The return leg's departure as shown on the "Coming back" line: the same hour last_day_end uses."""
    hour, assumed = return_departure(option)
    if assumed:
        return f"around {clock(hour * 60)} (assumed)"
    return option.return_departs_at or f"{option.return_slot} (around {clock(hour * 60)})"


def last_day_note(option: TransportOption | None) -> str:
    """The last-day rule as one sentence with its numbers (the assumptions list and the Critic's message), e.g.
    "Last day ends by 15:30: about 80 km (~2.5 h) to Kalka, then 1 h at the station before the return train
    (assumed to leave around 19:00)." """
    ends = f"Last day ends by {clock(last_day_end(option))}"
    if option is None:
        return f"{ends} (the return journey is unknown)."
    hour, assumed = return_departure(option)
    at = f"around {clock(hour * 60)}" if assumed or option.return_departs_at is None else f"at {clock(hour * 60)}"
    departs = f"{'assumed to leave' if assumed else 'leaves'} {at}"
    hub_kind = "airport" if option.mode == "flight" else "station"
    if option.last_mile is None:
        verb = f"is {departs}" if assumed else departs
        return f"{ends}, leaving time to check out and reach the {hub_kind}; the return {option.mode} {verb}."
    hub = re.split(r"[(;,]", option.to_hub)[0].strip()
    return (f"{ends}: about {option.last_mile.km} km (~{option.last_mile.hours:g} h) to {hub}, then "
            f"{HUB_BUFFER_HOURS[option.mode]} h at the {hub_kind} before the return {option.mode} ({departs}).")


def for_model(option: TransportOption) -> dict:
    """Only what the Planner needs to choose an option and time day 1. The link, the source and the
    exact last-mile fare are for code and the user; the model sees the fare only to prefer cheaper ones."""
    fare = str(option.fare_min_inr) if option.fare_min_inr == option.fare_max_inr else f"{option.fare_min_inr}-{option.fare_max_inr}"
    compact = {"id": option.id, "name": option.name, "class": option.travel_class, "to": option.to_hub,
               "departs": departure_text(option), "runs": option.runs_days, "hours": option.hours, "fare_inr": fare}
    if option.last_mile:
        compact["then_road_hours"] = option.last_mile.hours
    overnight, _, earliest = day_one_start(option)
    if earliest >= LATE_ARRIVAL_MINUTES:
        compact["late_arrival"] = True  # an evening start invites a past-midnight activity, which fails validation
    else:
        compact["day1_starts_from"] = clock(earliest)
    compact["last_day_ends_by"] = clock(last_day_end(option))  # if chosen for the way back
    if overnight:
        compact["overnight"] = True
    return {key: value for key, value in compact.items() if value is not None}  # drop unknowns


# content_and_artifact: the model reads the JSON text; our code reads the TransportResult object.
@tool("search_trains", args_schema=TransportSearch, response_format="content_and_artifact")
def search_trains_tool(origin: str, destination: str) -> tuple[str, TransportResult]:
    """Train options with estimated fares per person per class, one way. SL/3A/2A are sleeper berths;
    2S/CC/EC are day-train seats (2S cheapest, EC premium). "runs" is set only for trains that don't run daily."""
    return run_search("train", origin, destination)


@tool("search_flights", args_schema=TransportSearch, response_format="content_and_artifact")
def search_flights_tool(origin: str, destination: str) -> tuple[str, TransportResult]:
    """Flight options with an estimated fare range per person, one way."""
    return run_search("flight", origin, destination)
