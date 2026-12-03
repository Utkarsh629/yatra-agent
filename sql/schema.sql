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

-- One row per (run, case, system), written by scripts/run_evals.py; metrics = yatra/evals.py score().
CREATE TABLE IF NOT EXISTS eval_runs (
  id SERIAL PRIMARY KEY,
  run_id TEXT, git_sha TEXT,        -- git_sha ends in -dirty when the tree had uncommitted changes
  provider TEXT, model TEXT,        -- LLM_PROVIDER, and the model name(s) the calls reported
  case_id TEXT, system TEXT,        -- system: 'yatra' or 'baseline'
  metrics JSONB,
  created_at TIMESTAMPTZ DEFAULT now()
);
-- Day 4: the Day 1 per-run summary columns were never written; switch an existing table to per-case rows.
ALTER TABLE eval_runs DROP COLUMN IF EXISTS run_at, DROP COLUMN IF EXISTS version, DROP COLUMN IF EXISTS mode,
  DROP COLUMN IF EXISTS pass_rate, DROP COLUMN IF EXISTS avg_retries, DROP COLUMN IF EXISTS avg_llm_calls,
  DROP COLUMN IF EXISTS avg_latency_ms;
ALTER TABLE eval_runs ADD COLUMN IF NOT EXISTS run_id TEXT, ADD COLUMN IF NOT EXISTS git_sha TEXT,
  ADD COLUMN IF NOT EXISTS provider TEXT, ADD COLUMN IF NOT EXISTS model TEXT,
  ADD COLUMN IF NOT EXISTS case_id TEXT, ADD COLUMN IF NOT EXISTS system TEXT,
  ADD COLUMN IF NOT EXISTS metrics JSONB, ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT now();
CREATE INDEX IF NOT EXISTS eval_runs_run_id ON eval_runs (run_id);
-- LangGraph checkpoint tables are created by PostgresSaver.setup(), run by postgres_checkpointer() (yatra/graph/build.py)
