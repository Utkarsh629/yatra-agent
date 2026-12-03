"""Pydantic models: the typed shapes data must have (like Java records with validation)."""

import json
from datetime import date
from functools import cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

DESTINATIONS_FILE = Path(__file__).parent.parent / "data" / "destinations.json"

# Annotated attaches validation rules to a type, so every Month is checked to be 1..12.
Month = Annotated[int, Field(ge=1, le=12)]
DestinationType = Literal["hill", "beach", "heritage", "spiritual", "wildlife", "city"]
Pace = Literal["relaxed", "moderate", "packed"]
DEFAULT_GROUP_SIZE = 2  # used only if the user never answered Clarify's group-size question


class Destination(BaseModel):
    name: str = Field(min_length=1)
    state: str = Field(min_length=1)
    type: DestinationType
    best_months: list[Month] = Field(min_length=1)
    avoid_months: list[Month]
    # stay + food + local travel + entry fees, per person per day; excludes long-distance transport
    cost_per_person_per_day_inr: int = Field(gt=0)
    nearest_airport: str | None = None
    nearest_station: str | None = None
    # India's rough bounding box (incl. Andaman and the northeast): catches a swapped lat/lon pair.
    lat: float = Field(ge=6, le=37)
    lon: float = Field(ge=68, le=98)
    # Road km from the nearest airport / long-distance railhead to the destination (the last-mile leg).
    # No default, so every entry must state it; None = no such access (e.g. no railway to Andaman).
    airport_km: int | None = Field(ge=0)
    station_km: int | None = Field(ge=0)
    family_notes: str = ""
    description: str = Field(min_length=20)  # this text gets embedded for search
    unsure: list[str] = []  # fields not yet spot-checked by a human

    @model_validator(mode="after")  # runs after the field checks above pass
    def check_consistency(self) -> "Destination":
        overlap = set(self.best_months) & set(self.avoid_months)
        if overlap:
            raise ValueError(f"{self.name}: months {sorted(overlap)} are both best and avoid")
        # A distance without a named place (or the reverse) is a data-entry slip.
        if (self.nearest_airport is None) != (self.airport_km is None):
            raise ValueError(f"{self.name}: nearest_airport and airport_km must both be set or both be null")
        if (self.nearest_station is None) != (self.station_km is None):
            raise ValueError(f"{self.name}: nearest_station and station_km must both be set or both be null")
        unknown = set(self.unsure) - set(Destination.model_fields)
        if unknown:
            raise ValueError(f"{self.name}: 'unsure' names unknown fields {sorted(unknown)}")
        return self


def read_destinations(path: Path = DESTINATIONS_FILE) -> list[Destination]:
    """Load and validate every entry in the dataset; raises on the first bad entry."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Destination.model_validate(entry) for entry in data["destinations"]]


# Other names people use for places in the dataset: old city names and common short forms. "Bangalore"
# once got "I don't have data on Bangalore" although Bengaluru is in the data. Only true alternate names:
# origin_cities.json's aliases also map suburbs to a city (Gurgaon -> Delhi), which is wrong for a destination.
DESTINATION_ALIASES = {
    "Bengaluru": ["Bangalore"], "Mumbai": ["Bombay"], "Chennai": ["Madras"], "Kolkata": ["Calcutta"],
    "Mysuru": ["Mysore"], "Puducherry": ["Pondicherry", "Pondy"], "Kochi": ["Cochin"], "Prayagraj": ["Allahabad"],
    "Varanasi": ["Banaras", "Benares", "Kashi"], "Ooty": ["Udhagamandalam", "Ootacamund"],
    "Coorg": ["Kodagu", "Madikeri"], "Alleppey": ["Alappuzha"], "Mahabalipuram": ["Mamallapuram"],
    "Thanjavur": ["Tanjore"], "Visakhapatnam": ["Vizag"], "Delhi": ["New Delhi"], "Jim Corbett": ["Corbett"],
    "Chikmagalur": ["Chikkamagaluru"], "Cherrapunji": ["Sohra"], "Andaman Islands": ["Andaman", "Andamans"],
    "Leh": ["Ladakh", "Leh Ladakh"], "Rann of Kutch": ["Kutch"], "Gir National Park": ["Gir", "Sasan Gir"],
}


@cache  # read and validate the file once per process
def destinations_by_name() -> dict[str, Destination]:
    """Lower-cased name or alias -> Destination, for case-insensitive lookups by tools and the Planner."""
    by_name = {d.name.lower(): d for d in read_destinations()}
    aliases = {alias.lower(): by_name[name.lower()] for name, names in DESTINATION_ALIASES.items() for alias in names}
    return {**aliases, **by_name}  # a real name always wins over an alias


class Member(BaseModel):
    """One person in the group and the needs the plan must respect."""
    label: str = Field(description='Who this is, in the user\'s words, e.g. "Dad", "kid", "friend 1"')
    age_group: Literal["child", "adult", "senior"] = "adult"
    diet: Literal["veg", "non-veg", "jain", "any"] = "any"
    mobility: Literal["normal", "limited"] = Field(
        default="normal", description='"limited" if they can\'t walk much or climb stairs'
    )


class TripRequest(BaseModel):
    """What Intake extracts from the chat. Every field is optional: the user may not have said it yet."""
    origin: str | None = Field(default=None, description="City the group starts from")
    destination: str | None = Field(default=None, description="Place they want to go; null if undecided")
    month: Month | None = Field(default=None, description="Travel month, 1-12")
    start_date: date | None = None
    days: int | None = Field(default=None, ge=1, le=30)
    group_size: int | None = Field(default=None, ge=1, le=20)
    members: list[Member] = Field(default=[], description="Only people the user described")
    # The LLM copies whichever budget the user stated; total_budget() does the maths in code.
    budget_total_inr: int | None = Field(default=None, gt=0, description="Budget for the whole group")
    budget_per_person_inr: int | None = Field(default=None, gt=0, description='Budget "per head" / "per person"')
    trip_type: DestinationType | None = None
    vibe: str | None = Field(
        default=None, description='What kind of trip they want, in their words, e.g. "peaceful, snow, not crowded"'
    )
    pace: Pace | None = None
    transport: Literal["train", "flight", "any"] | None = None

    def people(self) -> tuple[int, str | None]:
        """Group size for costing and search, plus the assumption to show if it had to be guessed."""
        known = self.group_size or len(self.members)  # 0 members = unknown
        if known:
            return known, None
        return DEFAULT_GROUP_SIZE, f"Group size not given; assumed {DEFAULT_GROUP_SIZE} people."

    def total_budget(self) -> int | None:
        """Group total in INR, or None if no budget (or no way to know the group size)."""
        if self.budget_total_inr is not None:
            return self.budget_total_inr
        # `or` returns its first truthy operand: group_size if set, else the member count (0 = unknown)
        people = self.group_size or len(self.members)
        if self.budget_per_person_inr is None or people == 0:
            return None
        return self.budget_per_person_inr * people
