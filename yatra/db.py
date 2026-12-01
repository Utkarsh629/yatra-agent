import psycopg

from yatra.config import require


def connect() -> psycopg.Connection:
    """Open a Neon connection. Use as `with connect() as conn:` so it commits and closes."""
    return psycopg.connect(require("DATABASE_URL"))
