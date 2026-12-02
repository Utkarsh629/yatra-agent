-- Safe to run more than once. Paste into the Neon SQL Editor or: psql "$DATABASE_URL" -f sql/schema.sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS destinations (
  id SERIAL PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,            -- the loader upserts by name
  state TEXT NOT NULL,
  type TEXT NOT NULL,                   -- hill / beach / heritage / spiritual / wildlife / city
  best_months INT[] NOT NULL,           -- 1 = Jan ... 12 = Dec
  avoid_months INT[] NOT NULL,
  -- stay + food + local travel + entry fees per person per day; excludes long-distance transport
  cost_per_person_per_day_inr INT NOT NULL,
  nearest_airport TEXT, nearest_station TEXT,
  family_notes TEXT, description TEXT NOT NULL,
  embedding vector(768)
);
-- Added on Day 2. ADD COLUMN IF NOT EXISTS keeps the file re-runnable on an existing table.
-- Nullable at the SQL level because old rows exist; the loader always fills lat/lon.
ALTER TABLE destinations ADD COLUMN IF NOT EXISTS lat DOUBLE PRECISION;
ALTER TABLE destinations ADD COLUMN IF NOT EXISTS lon DOUBLE PRECISION;
ALTER TABLE destinations ADD COLUMN IF NOT EXISTS airport_km INT;  -- road km, airport -> destination
ALTER TABLE destinations ADD COLUMN IF NOT EXISTS station_km INT;  -- road km, railhead -> destination; NULL = no railway

-- Sign-in with Google, invite-only (Day 3). Emails are stored lowercase.
CREATE TABLE IF NOT EXISTS users (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,  -- the stable user id: thread prefix, trips, usage
  google_sub TEXT NOT NULL UNIQUE,                     -- Google's account id; email can change, sub can't
  email TEXT NOT NULL,
  display_name TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),  -- refreshed from ADMIN_EMAILS at sign-in
  created_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS allowed_emails (  -- the invite list; scripts/access.py allow / revoke
  email TEXT PRIMARY KEY,
  added_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS access_requests (  -- "Request access" from the invite-only screen, once per email
  email TEXT PRIMARY KEY,
  name TEXT,
  requested_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS trips (
  id UUID PRIMARY KEY,
  user_id BIGINT REFERENCES users(id), thread_id TEXT,
  request JSONB, itinerary JSONB,
  created_at TIMESTAMPTZ DEFAULT now()   -- when the chat's trip was first saved; a re-plan keeps it
);
-- Added on Day 3 (saved trips): one trip per chat, upserted on thread_id; problems = the Critic's open items.
ALTER TABLE trips ADD COLUMN IF NOT EXISTS problems JSONB;
CREATE UNIQUE INDEX IF NOT EXISTS trips_thread_id ON trips (thread_id);

CREATE TABLE IF NOT EXISTS usage (
  user_id BIGINT REFERENCES users(id),
  day DATE,                  -- the IST date
  plans INT DEFAULT 0        -- agent runs (Discovery + Planner), not finished plans; checked against DAILY_AGENT_RUNS
);

-- One-time switch from name keys to user ids (Google sign-in). Both tables were empty when this ran
-- (checked 2 Dec 2026), so dropping user_name lost nothing; on a fresh or already-switched database
-- these lines do nothing. Dropping usage.user_name also drops the old (user_name, day) primary key.
ALTER TABLE trips DROP COLUMN IF EXISTS user_name;
ALTER TABLE trips ADD COLUMN IF NOT EXISTS user_id BIGINT REFERENCES users(id);
ALTER TABLE usage DROP COLUMN IF EXISTS user_name;
ALTER TABLE usage ADD COLUMN IF NOT EXISTS user_id BIGINT REFERENCES users(id);
CREATE UNIQUE INDEX IF NOT EXISTS usage_user_day ON usage (user_id, day);  -- the add_run upsert's conflict target

CREATE TABLE IF NOT EXISTS eval_runs (
  id SERIAL PRIMARY KEY, run_at TIMESTAMPTZ DEFAULT now(),
  version TEXT, mode TEXT,          -- 'agent' or 'baseline'
  pass_rate REAL, avg_retries REAL,
  avg_llm_calls REAL, avg_latency_ms INT
);
-- LangGraph checkpoint tables are created by PostgresSaver.setup(), run by postgres_checkpointer() (yatra/graph/build.py)
