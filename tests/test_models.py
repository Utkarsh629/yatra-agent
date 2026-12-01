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
    "description": "A quiet test hill station with views.",
}


def test_dataset_is_valid():
    destinations = read_destinations()  # raises ValidationError on any bad entry
    assert len(destinations) >= 15
    names = [d.name for d in destinations]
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
])
def test_invalid_destination_rejected(change):
    with pytest.raises(ValidationError):
        Destination.model_validate(VALID | change)  # dict | dict = merged copy
