import pytest
from pydantic import ValidationError

from yatra.models import Destination, read_destinations

VALID = {
    "name": "Testpur",
    "state": "Test State",
    "type": "hill",
    "best_months": [12, 1],
    "avoid_months": [7],
    "cost_per_person_per_day_inr": 2000,
    "nearest_airport": "Testpur airport",
    "nearest_station": None,
    "lat": 31.1,
    "lon": 77.2,
    "airport_km": 40,
    "station_km": None,
    "description": "A quiet test hill station with views.",
}


def test_dataset_is_valid():
    destinations = read_destinations()  # raises ValidationError on any bad entry
    assert len(destinations) == 127  # 30 original + 97 added in Dec 2026: update when entries are added or removed
    names = [d.name.lower() for d in destinations]  # lower: lookups (destinations_by_name) ignore case
    assert len(names) == len(set(names)), "duplicate destination names"


def test_valid_destination_passes():
    assert Destination.model_validate(VALID).name == "Testpur"


@pytest.mark.parametrize("change", [
    {"best_months": [13]},                      # not a month
    {"avoid_months": [0]},                      # not a month
    {"best_months": [12], "avoid_months": [12]},  # both best and avoid
    {"type": "desert"},                         # not one of the 5 types
    {"cost_per_person_per_day_inr": 0},         # cost must be > 0
    {"unsure": ["price"]},                      # not a real field name
    {"lat": 77.2, "lon": 31.1},                 # lat and lon swapped
    {"airport_km": -5},                         # distance can't be negative
    {"airport_km": None},                       # airport named but no distance
    {"station_km": 20},                         # distance but no station named
])
def test_invalid_destination_rejected(change):
    with pytest.raises(ValidationError):
        Destination.model_validate(VALID | change)  # dict | dict = merged copy
