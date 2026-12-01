"""Checks Neon matches data/destinations.json. Run scripts.load_destinations first."""

import pytest

from yatra.db import connect
from yatra.llm import EMBED_DIM
from yatra.models import read_destinations

pytestmark = pytest.mark.integration


def test_db_matches_dataset():
    file_names = {d.name for d in read_destinations()}
    with connect() as conn:
        rows = conn.execute(
            "SELECT name, vector_dims(embedding) FROM destinations"
        ).fetchall()

    assert {name for name, _ in rows} == file_names  # no missing, extra or duplicate rows
    assert all(dims == EMBED_DIM for _, dims in rows)  # every row embedded at the right size
