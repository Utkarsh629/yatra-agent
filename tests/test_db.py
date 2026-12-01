import pytest

from yatra.db import connect

pytestmark = pytest.mark.integration  # every test in this file needs Neon


def test_schema_exists():
    with connect() as conn:
        tables = {row[0] for row in conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
        )}
        has_vector = conn.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'").fetchone()

    assert {"destinations", "trips", "usage", "eval_runs"} <= tables
    assert has_vector is not None
