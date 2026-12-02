"""Embed every destination description and upsert into Neon. Run: uv run python scripts/load_destinations.py"""

from pgvector import Vector
from pgvector.psycopg import register_vector

from yatra.db import connect
from yatra.llm import document_text, embed_in_chunks, get_embeddings
from yatra.models import read_destinations

# ON CONFLICT (name) makes re-runs update rows instead of duplicating them.
UPSERT = """
INSERT INTO destinations (name, state, type, best_months, avoid_months,
    cost_per_person_per_day_inr, nearest_airport, nearest_station,
    lat, lon, airport_km, station_km, family_notes, description, embedding)
VALUES (%(name)s, %(state)s, %(type)s, %(best_months)s, %(avoid_months)s,
    %(cost_per_person_per_day_inr)s, %(nearest_airport)s, %(nearest_station)s,
    %(lat)s, %(lon)s, %(airport_km)s, %(station_km)s,
    %(family_notes)s, %(description)s, %(embedding)s)
ON CONFLICT (name) DO UPDATE SET
    state = EXCLUDED.state, type = EXCLUDED.type,
    best_months = EXCLUDED.best_months, avoid_months = EXCLUDED.avoid_months,
    cost_per_person_per_day_inr = EXCLUDED.cost_per_person_per_day_inr,
    nearest_airport = EXCLUDED.nearest_airport, nearest_station = EXCLUDED.nearest_station,
    lat = EXCLUDED.lat, lon = EXCLUDED.lon,
    airport_km = EXCLUDED.airport_km, station_km = EXCLUDED.station_km,
    family_notes = EXCLUDED.family_notes, description = EXCLUDED.description,
    embedding = EXCLUDED.embedding
"""

# Gemini's free tier allows 100 embed requests per minute (gemini-embedding-2); each text is one request.
CHUNK_SIZE = 50
PAUSE_S = 61  # a full minute plus a second, so two chunks never share a rate-limit window


def main() -> None:
    destinations = read_destinations()  # validates before spending any API quota
    texts = [document_text(d.name, d.description) for d in destinations]
    # Every embedding first: if a chunk fails, the script stops here and the table is untouched.
    vectors = embed_in_chunks(get_embeddings(), texts, CHUNK_SIZE, PAUSE_S, report=print)

    with connect() as conn:  # one transaction: all rows load, or none do
        register_vector(conn)
        for dest, vector in zip(destinations, vectors, strict=True):
            row = dest.model_dump(exclude={"unsure"}) | {"embedding": Vector(vector)}
            conn.execute(UPSERT, row)
        count = conn.execute("SELECT count(*) FROM destinations").fetchone()[0]

    print(f"Upserted {len(destinations)} destinations; table now has {count} rows.")


if __name__ == "__main__":
    main()
