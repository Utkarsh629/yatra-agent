"""Pydantic models: the typed shapes data must have (like Java records with validation)."""

import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

DESTINATIONS_FILE = Path(__file__).parent.parent / "data" / "destinations.json"

# Annotated attaches validation rules to a type, so every Month is checked to be 1..12.
Month = Annotated[int, Field(ge=1, le=12)]
DestinationType = Literal["hill", "beach", "heritage", "spiritual", "wildlife"]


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
    family_notes: str = ""
    description: str = Field(min_length=20)  # this text gets embedded for search
    unsure: list[str] = []  # fields not yet spot-checked by a human

    @model_validator(mode="after")  # runs after the field checks above pass
    def check_consistency(self) -> "Destination":
        overlap = set(self.best_months) & set(self.avoid_months)
        if overlap:
            raise ValueError(f"{self.name}: months {sorted(overlap)} are both best and avoid")
        unknown = set(self.unsure) - set(Destination.model_fields)
        if unknown:
            raise ValueError(f"{self.name}: 'unsure' names unknown fields {sorted(unknown)}")
        return self


def read_destinations(path: Path = DESTINATIONS_FILE) -> list[Destination]:
    """Load and validate every entry in the dataset; raises on the first bad entry."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Destination.model_validate(entry) for entry in data["destinations"]]
