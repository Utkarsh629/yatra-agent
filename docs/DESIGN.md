# Yatra Agent — Design Document

Dec 1, 2026 · Utkarsh Raj

## Overview

Yatra Agent is a multi-agent travel planner for Indian families and groups: it helps them pick a destination that fits their budget and season, then builds a day-by-day itinerary that respects everyone's needs. It is a resume project for AI Engineer and FDE roles, built solo in 4 days on free tiers, used by the author and 4–5 friends.

**Persona:** a family or friend group (2–8 people) travelling together, with mixed needs: seniors who can't walk much, kids, veg-only eaters, a shared budget.

**What v1 does**

- **Discovery:** "We want a hill station in December, ₹60k for 4 people" → 3–4 matching destinations with reasons.
- **Planning:** a day-by-day itinerary with transport (trains + flights), timings, per-head costs and which member each activity suits.
- **Self-correction:** a critic checks every plan against the constraints and sends it back for fixes.
- **Clarification:** asks one question when key details (days, budget, group) are missing.

**What v1 does not do:** booking, payments, live seat availability, hotels inventory, maps.

**Success criteria (Day 4)**

- Deployed and usable via a public link, with a no-login sample trip.
- Eval suite of 15 trips with a measured pass rate, compared against a single-prompt baseline.
- README with architecture diagram, demo video and honest resume bullets.

## Requirements

**Functional**

| ID | Requirement | Priority |
| --- | --- | --- |
| F1 | Extract trip details from free text, including Hinglish ("Goa jaana hai 4 din, budget 30k") | Must |
| F2 | Ask one clarifying question per turn when a detail the next step needs is missing. Discovery needs group size, budget, and trip type or vibe (month optional; days default to 4, labeled). Planning also needs days and origin. Each detail is asked at most once; if still unanswered, continue with a labeled assumption | Must |
| F3 | Discovery: suggest 3–4 destinations matching type, month, budget and origin, with reasons | Must |
| F4 | Hand off from a chosen destination straight into planning in the same chat | Must |
| F5 | Capture group members and their needs (age group, diet, mobility) | Must |
| F6 | Show train and flight options with approximate prices, each labeled live / cached / estimated, plus a "check live price" link | Must |
| F7 | Generate a day-by-day plan: activities, times, local travel, per-head cost, which member each activity suits | Must |
| F8 | Validate every plan (budget, days, pacing, overlaps, every member served) and auto-fix up to 2 times | Must |
| F9 | Refine by chat ("make day 3 more relaxed") | Should. Until then, any change to the request re-plans from scratch; an unchanged request gets a fixed reply |
| F10 | Save trips per user and list them | Should |
| F11 | Stream agent progress steps live to the UI | Should |
| F12 | No-login sample trip for recruiters | Must |

**Non-functional**

| Area | Requirement |
| --- | --- |
| Cost | Runs entirely on free tiers; about 6–9 LLM calls per planned trip |
| Resilience | Gemini rate-limit errors fall back to Groq automatically; a failed data provider never crashes a plan |
| Latency | First streamed step under 3 s; full plan under 45 s (backend already awake) |
| Access | Sign in with Google, invite-only (`allowed_emails`, plus `ADMIN_EMAILS`); `DAILY_AGENT_RUNS` (default 20; 6 in production) Discovery/Planner runs per user per IST day; the sample trip needs no sign-in |
| Honesty | Every price shows its source; no fake "live" data |
| Config | Model names, keys, `SESSION_SECRET`, `GOOGLE_CLIENT_ID` and `ADMIN_EMAILS` in `.env`, never in code or GitHub |
| Debuggability | Every run traced in LangSmith |
| Privacy | Users told not to enter personal details (free-tier prompts may be used by the provider) |

## Architecture

A LangGraph graph controls the flow in code; only the Discovery and Planner nodes are autonomous, tool-using agents, and a critic loop sends weak plans back for fixes.

```mermaid
flowchart TD
    U[User message] --> I[Intake<br/>Flash-Lite extracts trip details]
    I --> R{Router<br/>plain code}
    R -- missing details --> C[Clarify<br/>asks all at once]
    R -- no destination --> D[[Discovery agent<br/>pgvector search, ranking]]
    R -- ready to plan --> P[[Planner agent<br/>train, flight tools]]
    R -- plan unchanged --> N[Fixed reply<br/>no LLM call]
    D -- user picks --> P
    P -- draft --> K[Critic<br/>code checks + 1 Flash-Lite review]
    K -- fixable fails, max 2 --> X[Fix call<br/>1 structured call, saved options]
    X --> K
    K -- clean, warnings only, only unfixable fails left, or retries used --> F[Finalize<br/>best attempt + open problems]
```

| Node | Type | Model | Job |
| --- | --- | --- | --- |
| Intake | Single LLM call | Flash-Lite | Turn the message into a `TripRequest` (structured output). Code backstop for `days` (`days_from_chat`): if the model leaves it null and it was never set, take the latest "N days"/"N din" ("a week"/"one week"/"ek hafta" = 7, "N weeks" = 7×N capped at 30, "weekend" = 2; "in a week" is ignored) the user wrote, or a bare number answering a message that asked only for the days (a live chat lost a bare "4") |
| Router | Plain code | — | Required details depend on the route (see F2). A named destination not in our data (aliases such as Bangalore → Bengaluru count) → a code reply at once, before any question: "I don't have data on X yet" + a close name, else our places nearest it, else the trip types; the place is dropped from the request. Missing and not yet asked → Clarify; no destination → Discovery; else → Planner. One isolated function, swappable for an LLM supervisor later. No-change guard: if an itinerary exists and the newly extracted request equals the one it was built for (`planned_request`), reply with a fixed message and skip re-planning (no LLM call) |
| Clarify | Plain code | — | One message asking every missing detail, one short line each (a live chat took 5 turns asking one at a time). Fixed English or Hinglish lines, in the reply language. Reply language is decided in code (`yatra/language.py`): Devanagari or clear Hinglish (two common Hindi words) → Hinglish allowed, else English; a bare answer ("4", "Bangalore") keeps the earlier choice. Discovery and Planner get it in their prompts; code checks replace an off-language pick reason with the dataset sentence, drop an off-language note, and the Critic fails (fixable) an English user's plan with Hinglish text |
| Discovery | Agent (tool loop, max 3 tool calls) | Flash | Tool: search destinations (SQL filters incl. season + pgvector; no separate season tool, the SQL already excludes avoid-months and ranks best-months first). Returns 3–4 ranked options with reasons. The tool is built per request (`make_search_tool`): origin and transport preference are fixed in code, not passed by the LLM. Group rule built in code like the Planner's (`group_rule`): only member types the request has are named; with no members described, `family_notes` are hidden from the model (they were echoed as if they described this group). Code then drops any pick not returned by the tool, off-season or over budget (`fits_budget`, the same rule the tool uses), and removes every sentence with money (₹, Rs, INR) from the reasons (decision 16); a reason left empty falls back to the first sentence of the destination's own description. The days assumption comes from code (`trip_facts`), since the LLM may pass days=4 to the tool and hide it there |
| Planner | Agent (tool loop, max 4 tool calls) | Flash | Tools by transport preference: train → search trains, flight → search flights, any → both, no origin → none (both legs unpriced, labeled). Prompt rules (shared with the fix call) also say: don't list the journey as activities (arriving, departing, transfers between the hub, named from the destination's station/airport fields, e.g. "Kalka or Chandigarh", and the destination; a sightseeing ride such as a heritage train is fine on a middle day); visit each place once (an easy arrival/departure-evening stroll is fine); never state accessibility facts the destination notes don't (describe effort instead: "short walk", "mostly by car"); a day trip's start–end includes the drive both ways at no more than `last_mile.hill_speed_kmph` from `data/transport_rates.json` (30 km/h for hill roads; changed from 35, which also lengthens road-leg hours and can make a long journey count as overnight). Day 1 = arrival day, last day = departure day, both counted in `days`; day 1 starts after arrival (overnight → mid-morning, lighter day; an earliest start of 20:00 or later is shown as `late_arrival` and day 1 has no activities, since an evening start invited a past-midnight activity that failed validation); last day ends by the chosen return option's `last_day_ends_by` (each option the Planner sees carries it, from `last_day_end()`, the same code the Critic uses): the return departure (curated train `return_departs_at`, else `return_slot`, else assumed 19:00, labeled) minus the road leg to the hub minus 1 h at a station / 2 h at an airport, never later than 16:00. Road-leg time = km ÷ 30 km/h for hill destinations and `slow_road_destinations` (mountain/ghat roads: Badrinath, Kedarnath, Thekkady, Kohima), 50 km/h elsewhere (estimates); a hub under 30 km is in town (no road leg). Missing days → 4, missing pace → moderate, both labeled. Prompt rules: travel to and from the destination is not an activity (getting to a day-trip spot is part of that activity); at most `MAX_ACTIVITIES_PER_DAY[pace]` activities a day (relaxed 3, moderate 4, packed 6; the Critic checks the same constant); meals, hotel check-in and rest are not listed as activities; use only option ids that appear in the tool results. Unknown destination → close matches, no LLM call. One round of tool calls, then the structured answer; a search the model skipped or got wrong runs in code with the trip's names and goes into the final prompt as a plain message (not a made-up tool call: Gemini 3 needs its thought signature on function calls). Returns a `PlannerDraft` (no money); code attaches the real options (ids matched ignoring case and spaces) and computes the cost into an `Itinerary`; the return leg shows the curated train's `return_number` when known, else the train name only, and departs at the same hour `last_day_end()` assumes (`return_departure()`), never the outbound's time. Curated trains may carry exact `departs_at` / `return_departs_at` (HH:MM), which replace the rough slots in the day-1 start, the last-day cutoff, the leg lines and the Planner's data; `runs_days` marks non-daily trains ("runs 6 days a week, check your date" on the leg line; the Planner prefers daily trains only as a tie-breaker). Day trains have seat classes 2S/CC/EC (shown as e.g. "CC (AC chair car)"); the distance estimate prices only SL/3A/2A, so seat-class routes skip the fare-calibration test |
| Critic | Code + 1 LLM call | Flash-Lite | Code checks (`yatra/critic.py`), each returning problems marked **fail** or **warn**. Principle: fail on facts and our own rules, warn on assumptions. Fails: transport leg missing while saved options exist (invalid or no id; the message lists the valid ids); budget over at the lowest fares (fixable: cheaper option), or over at the highest fares when one saved option both ways stays under the budget at its highest fare (fixable, names that option), or **unfixable** when even the cheapest saved option both ways plus ground cost exceeds it; day count / numbering; overlapping activities; more than `MAX_ACTIVITIES_PER_DAY[pace]` activities (everything listed counts); last-day activity after `last_day_end()` (the message gives the road km and hours, the buffer and the departure time); a transfer to or from the hub listed as an activity on day 1 or the last day (a movement word plus station/airport/railhead or the hub's name: it is already in the transport); a day-1 activity starting before the journey ends, when the outbound leg has a known departure slot (curated trains); a listed member with nothing on a day that has activities (empty `suits` = everyone; labels match case-insensitively; an empty day, e.g. after a late arrival, is skipped: the arrival and last-day checks own it); a `hard` activity that includes a limited-mobility member; a **repeat**: the same activity or named place on more than 2 days in total, or on 2+ days not counting easy (`effort` easy) visits on the arrival or departure day (day 1 + last day alone is fine; day 1 + 4 + 5 is flagged). Named places are runs of capitalised words in titles, generic words trimmed, then matched as whole words in every title; names made only of the trip's own route words (origin, destination, each leg's from-city, hub and train/flight name, dataset prose cut at the first `(`/`;`/`,`, e.g. "Kalka", "Kalka Mail") or generic words (incl. station, hotel, airport, railhead) are the journey, not a visit, and are ignored; an identical title on several days still counts (a heuristic: "the Mall" vs "Mall Road" slips through; the LLM review is the second line). Warns: leg unpriced with no options (no data); budget inside the fare range when no cheaper option fits (shows the range); a day-1 activity starting before the journey ends when the leg has no slot (flights, estimated trains: the end time rests on the assumed 08:00 departure); day 1 too soon after an assumed arrival (departure hour assumed: morning 07:00, evening 18:00, overnight 22:00, no slot 08:00, or overnight 21:00 when a no-slot journey including the road leg is over 8 h; the same hours, from `departure_hour()` in `yatra/tools/transport.py`, are given to the Planner and shown in the reply, labeled as assumed; the Planner is also told the resulting numbers, computed by the same code the Critic uses (`day_one_start()`, `light_day_limit()`): each option it sees carries `day1_starts_from` and `overnight`, and the rules state the light day-1 limit; +1 h to settle in; after an overnight journey no earlier than 10:00) or not lighter (max − 1 activities) after an overnight journey; an **accessibility claim** (wheelchair, step-free, no stairs, flat, lift, as whole words) in a title or the notes that the destination's notes and description don't mention; a `moderate` activity that includes a limited-mobility member (effort is the LLM's own label). Diet has no code check (`Activity` has no meals): the Planner prompt asks for veg/Jain food notes and no food activity a member can't join, and the LLM review flags one. LLM review (Flash-Lite, `get_structured` per-call fallback) runs only when the code checks have no fails, and reports only concrete mistakes (it is told not to guess): wrong for the season, unsuitable for a listed member, a place not in or near the destination, travel that can't work, an accessibility claim the destination notes don't state. A finding that names a real day and activity is a fixable fail, unless it is hedged (may, might, likely, usually, can be, possibly, probably; lowercase "may" only, as "May" is the month): then a warning that keeps its day and activity, shown under "Please check"; a vague one (no day, or an activity not in the plan) is a warning. A failed review call becomes a warning; the plan still finishes. Max 2 fix calls for fixable fails, which run even when an unfixable fail is present (only the fixable fails go to planner_fix): the plan shown under "If you can stretch the budget" should still be sound (eval 20261204-9f30bb, impossible-leh: the unfixable budget skipped the loop, and a repeat and a departure transfer stayed in the plan). The best attempt is kept, since a fix can make things worse: fewest code-check fails, then fewest review fails; a tie keeps the later attempt |
| Fix call (`planner_fix`) | Single LLM call (structured) | Flash | Gets the current draft, the fail messages and every transport option saved from the Planner's search; returns a corrected `PlannerDraft`. No tool loop; options are attached by id from the same saved list. Per-call fallback (the prompt is our own text). Shares the Planner's rules text. If the call fails, the current plan is finalized with its problems listed |
| Finalize | Plain code | — | Writes the one reply per plan from the best attempt. An unfixable budget comes first ("This trip can't fit your budget", the minimum cost, what to change), then the plan under "If you can stretch the budget:". Open fails and warnings are listed under "Please check:" |

Every node reads and writes one shared `TripState`, saved after each step by the Postgres checkpointer so a chat can resume later. `postgres_checkpointer()` builds `PostgresSaver(conn, serde=CHECKPOINT_SERDE)` by hand, because `from_conn_string()` takes no serializer and the allowlist must apply to every load; the connection uses the settings LangGraph's pool sets (autocommit, `prepare_threshold=0` for Neon's pooler, dict rows). `setup()` runs on each start (safe to re-run) and works on Neon's pooled URL. One connection for the terminal chat; the API's lifespan opens one `psycopg_pool.ConnectionPool` from `api_pool()` (0–5 connections, same settings) with `check=ConnectionPool.check_connection`, because Neon (free tier) suspends after 5 min idle and drops every connection. `min_size=0` with `max_idle=60` closes an unused connection after about a minute (`max_idle` only closes connections above `min_size`, so with the old `min_size=1` the last one never retired), and `connect_timeout=10` (in `CONNECTION_KWARGS`) stops a connect to a waking compute from waiting with no limit. Live bug, 2026-12-04: the first `POST /api/chat` after an idle spell was a raw 500: the sign-in check's `pool.connection()` raised `PoolTimeout` after the check discarded the dropped connection ("closing returned connection") and no replacement arrived within 30 s. Any `psycopg.OperationalError` (`PoolTimeout` included) before a response starts now returns 503 `{"detail": "Server is waking up, please try again in a few seconds."}` with `Retry-After: 5`, which the UI shows as the error text; after a chat stream starts, `turn_events` already turns errors into an error event. The lifespan owns the pool (closes it at shutdown) and passes it to `pooled_checkpointer(pool)`, users, trips and the usage counter.

## Tech stack and decision log

| # | Decision | Choice | Rejected | Why |
| --- | --- | --- | --- | --- |
| 1 | Architecture | Graph backbone + 2 tool-using agents + code critic | Single agent; fully autonomous multi-agent | Predictable flow and capped retries, ~6–9 LLM calls per trip, still real agent behaviour |
| 2 | Routing | Code router (if/else on trip state) | LLM supervisor | Routing is deterministic once intake extracts fields; supervisor = extra call + failure point. Future scope |
| 3 | Framework | LangGraph | CrewAI, Google ADK, no framework | Maps 1:1 to the graph; loops, state, Postgres checkpointer built in |
| 4 | LLMs | Gemini Flash (agents), Flash-Lite (intake), Groq `openai/gpt-oss-120b` fallback | One model only | Best free tool-calling; per-task model choice stretches quota; fallback survives 429s. Fallback triggers: rate limit (429), server error (5xx, `ModelAPIError`; e.g. Gemini's 503 UNAVAILABLE "high demand", which failed a production turn before it was added), connection error, timeout (LangChain's standard `Model*Error` types, plus the groq SDK's own `RateLimitError` / `InternalServerError` / `APIConnectionError`, which langchain-groq 1.2.1 passes through unmapped: without them a Groq 429 in `groq-first` never reached Gemini); other 4xx errors (bad request, auth) surface. Gemini's location check (400 `FAILED_PRECONDITION`, "User location is not supported") can't be fixed by a fallback: Discovery's embeddings also use Gemini and Groq has no embeddings. The fix was moving the API to a US region (Render Oregon). Gemini gets 2 attempts first. Intake falls back per call (`with_fallbacks`); Discovery restarts the whole run on Groq, so Groq never sees Gemini's content blocks or thought signatures. Groq model: production, strict structured outputs, tool calling (no parallel calls; the loop doesn't need them). Structured output is built per provider (`get_structured`): Gemini uses its default method, Groq uses strict `json_schema` (its default forced tool call failed with `tool_use_failed`). Groq `tool_use_failed` / `json_validate_failed` count as a bad generation and get one retry, like an unparseable reply; the retry (`invoke_with_feedback`) adds the error to the prompt, so the model learns what was wrong and the LLM cache can't replay the same bad answer. Groq structured calls send `max_tokens` 8192 and `reasoning_effort` low (gpt-oss's reasoning tokens count against the output limit; with Groq's unset default and medium reasoning a PlannerDraft was cut off in eval 20261203-23a680: 400 `json_validate_failed`, "max completion tokens reached before generating a valid document"). A cut-off answer is retried once at 16384 and not again with feedback; it is a bad generation, never a provider fallback. Groq charges its per-minute budget for tokens used, not for the requested limit (checked live). Prompt order, for Groq's prompt cache (exact prefix match over the system prompt and tool definitions; 2 h lifetime; cached input billed at half price): every call's system prompt is static text only, the same for any trip, user or language, and everything per-request goes in a message after it. Intake: system, the chat, then today's date and the known details; the Planner, planner_fix and Discovery: system, the user's message, then a context message (this trip's numbers, member rules, language rule, facts JSON); the sense review: system, then one message with the trip and plan. tests/test_prompt_caching.py builds each prompt for two different requests and fails if the system prompts differ. Checked live: a second call with the Planner's system prompt and a different question had 512 of 756 input tokens cached. `LLM_PROVIDER=groq` skips Gemini to save quota; `groq-first` puts Groq first and Gemini second (production, see Deployment); for the agents (Flash calls) Flash-Lite comes last, since Lite answered while Flash was 503 "high demand". A turn whose agent ran on Lite adds the assumption "Made with a lighter model because our main AI is busy." (the same line on picks and plans); the Critic's code checks apply as usual. If every provider fails, the user sees "Our AI providers are busy right now. Please try again in a few minutes." and the run is not counted. Every attempt is bounded so the chain moves on fast: 45 s per request and one SDK retry on both clients (before: Gemini had no timeout at all, and Groq retried twice, honouring retry-after up to 60 s). A Groq daily-quota 429 (TPD) is not retried, and Groq's other retry-after waits are capped at 10 s (an httpx response hook sets the SDK's `x-should-retry` / `retry-after` headers). In the web app, a turn with no new step for 45 s shows "Our AI is busy — still trying…" under the current step until the next event; Gemini's raw httpx timeouts count as fallback errors. Each failed call logs a WARNING with the provider, error type and seconds spent. A turn has a 150 s deadline, checked before every LLM call; past it the turn ends with the same "busy" message (a call already running is not cut off: it ends or times out). Provider per call is in LangSmith metadata (`ls_provider`); eval results will record it too. Groq reasoning effort comes from `.env` (`GROQ_REASONING_EFFORT`, `low` for gpt-oss): reasoning tokens count as output and against Groq's free ~8K tokens/minute; one Planner run measured 10.4K tokens at Groq's default (medium) and 5.5–7.4K at low |
| 5 | Embeddings | Gemini embeddings | Local sentence-transformers | ~130 docs embedded once; local model too heavy for free server RAM |
| 6 | Travel data | Static routes and fares + price estimates, labeled by source | Live APIs | No reliable free Indian rail API; Amadeus self-service closed July 2026; no booking needed |
| 7 | Database | PostgreSQL + pgvector on Neon | MongoDB Atlas, SQLite | One store for trips, checkpoints and vectors; Neon wakes automatically |
| 8 | Backend | FastAPI + SSE streaming | Flask, Spring Boot | Same Python codebase as agents; async streaming of agent steps |
| 9 | Frontend | React (Vite, JavaScript) + Tailwind v4 (`@tailwindcss/vite`, colours as `@theme` tokens); Fraunces display font self-hosted via `@fontsource-variable/fraunces` (no Google CDN); `lucide-react` icons | Streamlit, Next.js, TypeScript, component libraries | Already known; looks like a product, not a prototype |
| 10 | Auth | Google sign-in (Google Identity Services button → ID token verified once with `google-auth`), then our own 7-day HMAC session token; invite-only allowlist checked on every request; daily limit; public sample trip | Shared access code + name (v1 until Day 3); Clerk/Auth0; Google OAuth code flow | Real identities and revocable access for an invite-only demo with no extra service or library (google-auth was already installed). The access code replaced: names were self-chosen and couldn't be revoked |
| 11 | Tracing | LangSmith | Langfuse | Zero-code with LangGraph (env vars only) |
| 12 | Deployment | Vercel + Render + Neon | HF Spaces, Cloud Run | Free, deploys from GitHub; cold start handled in UI |
| 13 | Budget extraction | Intake copies the stated budget into `budget_total_inr` or `budget_per_person_inr`; `TripRequest.total_budget()` computes the group total in code (per-person × `group_size`, else × number of members) | LLM converts every budget to a total | LLMs are unreliable at arithmetic; plain code is testable |
| 14 | Agent loop | Hand-written `run_tool_agent(llm, tools, messages, max_tool_calls)` in `yatra/agents.py`, shared by Discovery and Planner; final answer via structured output | `langchain.agents.create_agent` (LangGraph's `create_react_agent` is deprecated) | No new dependency; ~30 lines I can explain line by line; hard cap on tool calls. Shared helpers in the same file: `run_agent_to_schema` (tool loop + structured final answer, one retry on a bad generation) and `run_with_fallback` (whole-run provider fallback); Discovery and Planner both use them. The loop takes an optional `enough(messages)` check from the node and stops as soon as the tool results suffice (Planner: after the first round, with skipped searches run in code; Discovery: a search found at least one place), so the model never spends a call on a plain-text "done" before the structured answer |
| 15 | Transport fallback | Curated routes → distance estimate (straight-line × 1.3, rates calibrated to the curated fares), labeled; nearby origins mapped to the nearest supported city | Curated routes only, "check live" link when missing | ~20 routes can't cover 6 origins × 30 destinations; every pair gets a labeled price, and the chain does real work |
| 16 | Trip money | Code does all money: the LLM picks transport options by id, code attaches the tool's fare and computes per-person and group cost (`yatra/itinerary.py`); no cost calculator tool | LLM writes prices, or calls a calculator tool | LLMs copy and add numbers unreliably; an id the tools never returned is dropped, so no made-up fare reaches the plan. A unit test checks `PlannerDraft` has no money fields. Discovery reasons are free text, so code removes any sentence with ₹, Rs or INR (`strip_money`) |
| 17 | Eval provider | Groq (`gpt-oss-120b`) | Cerebras | Considered Cerebras for faster evals; dropped because the trial needs card details. Evals run on Groq across two days. |

## Data design

Travel data is split by how often it changes: stable data is stored, volatile data (seat availability, exact fares) is estimated and linked out.

| Data | Source in v1 | Label shown |
| --- | --- | --- |
| Train routes | `data/train_routes.json`: ~12 curated routes, one train each (name, number, departure slot morning / evening / overnight, journey hours) | — |
| Train fares | Fare per class (SL / 3A / 2A) in the same file; distance estimate for every other pair | estimated |
| Train seat availability | Not shown; "Check on IRCTC" link | — |
| Flight routes | `data/flight_routes.json`: ~8 curated routes | — |
| Flight prices | Typical fare range per route; distance estimate for every other pair | estimated |
| Origin cities | `data/origin_cities.json`: 8 supported (Bengaluru, Delhi, Mumbai, Chennai, Kolkata, Hyderabad, Pune, Ahmedabad; Pune and Ahmedabad promoted from nearby so their prices are estimated from their own coordinates, with no curated routes) + ~30 nearby cities mapped to the nearest supported one, labeled | — |
| Estimate constants | `data/transport_rates.json`: per-km rates, speeds, last-mile rate | estimated |
| Destinations | `data/destinations.json`: 15 entries on Day 1, ~30 by Day 2, 127 after the Dec 2026 expansion (97 added in regional batches, every drafted fact in `unsure`), loaded into Postgres | — |

Each data source sits behind one interface (`TransportProvider.search(mode, origin, destination)`, a Python `Protocol`) with a fallback chain, so a live provider can be added later without touching agent code. A live provider would add a date parameter; v1 only knows the month.

- **Chain:** `StaticRoutes` (curated) → `DistanceEstimate`. The first provider that returns options wins; a provider that raises is logged and skipped. No options → an empty result with a labeled reason.
- **Origin:** a supported city or alias passes through; a nearby city maps to the nearest supported city ("Prices estimated from Mumbai, the nearest city with data to Nashik."); an unknown city gets no transport price, labeled.
- **Train estimate:** rail km = max(1.3 × straight-line km − 0.5 × `station_km`, 50); fare = base + per-km rate per class. Half of `station_km` is subtracted because the railhead is sometimes on the way (Kalka → Shimla) and sometimes off to the side (Aluva → Munnar); the last-mile leg prices the rest.
- **Flight estimate:** midpoint = base + per-km × straight-line km, range = midpoint × (1 ± 0.4); none under 300 km or without an airport.
- **Last mile:** road leg from station/airport to town when it is ≥ 30 km, priced per person per km. Over 100 km it is named with the mode in Discovery lines and Planner replies ("train + 300 km road", `mode_label()`).
- **Calibration:** a unit test runs the estimate on every curated route and requires it within ±30% of the curated fare (train per class, flight range midpoint). It is only as good as the curated fares, which are drafted and **pending spot-check**: tuned rates inherit any error in them.
- **Calibration exclusions:** a curated train route whose rail path is far from the straight line to the town (e.g. Bengaluru → Coorg: train to Mysuru, then 120 km by road) sets `calibration_excluded` with a reason. The test skips it and pytest prints the reason on every run (`-rs`), so exclusions stay visible. Its curated fare is still what users see.
- **Detour routes:** where the rail path detours (Bengaluru → Ooty via Coimbatore, Bengaluru → Munnar via Aluva), a curated route replaces the estimate. A route may set its own `station_km` when it uses a different station from the destination's `nearest_station`.

**Destination record:** name, state, type (hill / beach / heritage / spiritual / wildlife / city; pilgrimages are `spiritual`; `city` is a city break such as Delhi or Hyderabad, while Jaipur, Udaipur and Mysuru stay `heritage`; the same list is Intake's `trip_type`), best_months, avoid_months, cost_per_person_per_day_inr, nearest_airport, nearest_station, lat, lon, airport_km, station_km, family_notes, description (embedded).

- `lat`/`lon` (the town) feed the distance-based fare estimate. `airport_km` / `station_km` are road km from the nearest airport / long-distance railhead to the town, used for the last-mile leg (e.g. Kalka → Shimla, 80 km); `null` = no such access (Andaman has no railway). A place name and its distance must both be set or both be null (checked in the model).

- Each entry has an `unsure` list naming fields drafted by Claude and not yet spot-checked by the author; a field leaves the list once checked. All costs are labeled estimates.
- Embeddings: `gemini-embedding-2` at 768 dims. That model takes the task as a text prefix, not `task_type`: stored docs are embedded as `title: {name} | text: {description}`, search queries as `task: search result | query: {text}`.
- Months are integers 1–12 everywhere (JSON, SQL, Pydantic), so "Dec" / "December" can't mismatch.
- Wildlife parks: any month with a full **or partial** closure (e.g. a park shut from mid-June to mid-October) goes in `avoid_months`, since a family can't plan around "partly closed". Months that are only wet but not closed are a judgement call, kept in `unsure`.
- `cost_per_person_per_day_inr` = stay + food + local travel + entry fees, per person per day. It **excludes** long-distance transport (trains/flights to and from the destination), which the Planner prices separately.

**Database tables (Neon Postgres)**

```sql
-- Full, runnable version: sql/schema.sql (uses IF NOT EXISTS)
CREATE EXTENSION vector;

CREATE TABLE destinations (
  id SERIAL PRIMARY KEY,
  name TEXT NOT NULL UNIQUE, state TEXT, type TEXT,
  best_months INT[], avoid_months INT[],   -- 1..12
  cost_per_person_per_day_inr INT,         -- excludes long-distance transport
  nearest_airport TEXT, nearest_station TEXT,
  lat DOUBLE PRECISION, lon DOUBLE PRECISION,
  airport_km INT, station_km INT,          -- last-mile road km; NULL = no access
  family_notes TEXT, description TEXT,
  embedding vector(768)
);

CREATE TABLE users (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,  -- stable user id: thread prefix, trips, usage
  google_sub TEXT NOT NULL UNIQUE,                     -- Google's account id (email can change)
  email TEXT NOT NULL, display_name TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),  -- refreshed from ADMIN_EMAILS at sign-in
  created_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE allowed_emails (email TEXT PRIMARY KEY, added_at TIMESTAMPTZ DEFAULT now());  -- the invite list
CREATE TABLE access_requests (email TEXT PRIMARY KEY, name TEXT, requested_at TIMESTAMPTZ DEFAULT now());

CREATE TABLE trips (
  id UUID PRIMARY KEY,
  user_id BIGINT REFERENCES users(id), thread_id TEXT,
  request JSONB, itinerary JSONB,
  problems JSONB,                          -- the Critic's open items, as streamed
  created_at TIMESTAMPTZ DEFAULT now()     -- first saved; a re-plan keeps it
);
CREATE UNIQUE INDEX trips_thread_id ON trips (thread_id);  -- one trip per chat

CREATE TABLE usage (
  user_id BIGINT REFERENCES users(id), day DATE,  -- day = the IST date
  plans INT DEFAULT 0       -- agent runs (Discovery + Planner), not finished plans
);
CREATE UNIQUE INDEX usage_user_day ON usage (user_id, day);

CREATE TABLE eval_runs (           -- one row per (run, case, system)
  id SERIAL PRIMARY KEY, run_id TEXT, git_sha TEXT,
  provider TEXT, model TEXT, case_id TEXT, system TEXT,  -- system: 'yatra' or 'baseline'
  metrics JSONB, created_at TIMESTAMPTZ DEFAULT now()
);
-- LangGraph checkpoint tables are created by PostgresSaver.setup(), run by postgres_checkpointer() (yatra/graph/build.py)
```

Discovery query: hard filters in SQL (type, budget, month) + `ORDER BY embedding <=> query_embedding LIMIT 8`, then the Discovery agent ranks the shortlist. Any filter left empty is skipped.

- **Budget filter, origin known:** travel is priced per place in code (`add_transport`): the cheapest option for the preferred mode(s) at its lowest listed fare plus any road leg, both ways (return assumed equal), for the group; ground + travel ≤ budget. The lowest fare keeps places that might fit; the Planner and Critic price the chosen one exactly. SQL keeps only a loose ground ≤ budget filter and no LIMIT (the Python filter runs after; up to ~130 rows of plain arithmetic), then the shortlist is cut to 8. The user's own origin city is dropped here (`is_origin`): the name they typed, or the supported city it names exactly through an alias ("Bangalore" → Bengaluru); a nearby origin's mapped city stays (from Nashik, Mumbai is kept). Each line shows stay + travel = total.
- **Budget filter, no origin (or no travel data for a place):** `cost_per_person_per_day_inr × group size × days ≤ 0.7 × budget_total_inr` (about 30% kept for long-distance transport). If days are unknown, 4 are assumed.
- **Month filter:** excludes destinations whose `avoid_months` contain the travel month, and ranks those whose `best_months` contain it first (in SQL, deterministic), then by embedding similarity.
- **Group size:** if the user never answers Clarify's group-size question, Discovery assumes 2 people.
- Every assumption (days, group size, the 30% transport share or the travel-pricing rule, no month given) is returned with the results and shown to the user.

**Graph state (`TripState`)**

| Field | Holds |
| --- | --- |
| messages | Chat history |
| request | `TripRequest`: origin, destination, dates or month, days, group members + needs, budget (total or per person, see decision 13), trip type, vibe (what they want in their own words), pace, transport preference. Intake returns the full updated request each turn, so the user can change or clear a field |
| route | Next step: clarify / discover / plan |
| asked | Details Clarify has already asked about; each is asked at most once so an unanswerable question can't loop |
| candidates | Discovery's checked picks, best first (the user picks one by number or name; Intake sets `destination`) |
| itinerary | `Itinerary`: transport to and back (real `TransportOption`s), days → activities (HH:MM times, effort, which members each suits), `TripCost`, notes, assumptions. Ground cost = cost/day × planned days, labeled (overnight-train nights not deducted). Any unpriced leg counts ₹0 and the displayed total names it ("excludes outbound transport: no data") |
| critique | `Problem`s on the current itinerary: severity fail / warn, check name, message, fixable |
| best_itinerary, best_critique | The best attempt (fewest code fails, then review fails; later wins a tie) and its problems: what finalize shows |
| attempts | Fix calls so far for this plan (max 2); reset by each new Planner run |

## API, frontend, auth and deployment

**API (FastAPI)**

| Method | Path | Purpose |
| --- | --- | --- |
| GET | /api/config | `{google_client_id, dev_login}` for the sign-in page (the client id is public) |
| POST | /api/session/google | `{credential}` (Google ID token) → `{token, user: {name, email, role}}`; unverifiable → 401; Google keys unreachable → 503; not invited → 403 `{code: "not_invited", requested}` |
| POST | /api/access-request | `{credential}` (the same Google ID token) → saves (email, name) once per email |
| POST | /api/session/dev | `{email}` → like Google sign-in, invite check included; 404 unless `FAKE_GRAPH=true` |
| POST | /api/chat | `{message, thread_id?}` with `Authorization: Bearer <token>`; streams steps + final reply via SSE. No/bad/expired token → 401; another name's thread → 403; daily limit reached → 429 |
| GET | /api/trips | The user's saved trips, newest first, max 50: `[{id, destination, days, created_at}]` |
| GET | /api/trips/{id} | `{id, thread_id, created_at, plan}`; `plan` has the `itinerary` event's shape, `thread_id` continues the chat. Missing or another name's → 404; not a UUID → 422 |
| GET | /api/health | Used by the UI to detect and wake a sleeping backend |

Built on FastAPI's own SSE support (`fastapi.sse.EventSourceResponse`, FastAPI ≥ 0.135; no sse-starlette). `/api/chat` is a sync `def` generator: the graph is synchronous and FastAPI runs a sync generator in a worker thread, so no async rewrite. The first event is `thread` (the chat's id; a new chat gets one). SSE event types (built by `yatra/events.py`, shared with the terminal chat): `step` ("Searching trains Bengaluru → Mysuru…"), `route` (the router's decision), `reply` (the AI message text; every turn ends with one, a clarifying question included), `candidates` (Discovery's checked picks as `{picks, note, footnote, assumptions}`: each pick is the `Candidate` plus `cost_text` (built in Python by `cost_text()` in `yatra/tools/destinations.py`) and `reason` (the checked, money-free reason, saved on the candidate); `note`/`footnote`/`assumptions` come from `PickInfo`, the same pieces `format_reply` turns into the chat text, so the UI can show cards without losing any label), `itinerary` (the plan finalize showed: itinerary, open problems, unfixable flag plus `unfixable_text` {headline, suggestion} (the same words as finalize's reply, shared constants in `yatra/critic.py`), and display text built in Python: `cost_text` (group total), `per_person_text`, and `legs`, one `LegView` {title, mode, lines: [{kind: main|road, text}], source_text, check_url} per direction (`kind` and `mode` let the UI pick an icon without parsing text) from `leg_view()` in `yatra/itinerary.py`, which the terminal's `leg_text()` also uses, so both show the same sentences), `error`. Events come from this turn's node updates (`stream_mode=["updates", "custom"]`), never the saved state, which still holds the last turn's picks and plan. Steps are sent while the work happens, through LangGraph's stream writer (`yatra/progress.py`, a no-op outside a graph run): each slow node (Discovery, Planner, Critic, planner_fix) reports one as it starts ("Planning your trip to Shimla…", "Fixing: day 2 is too packed…"), and `run_tool_call` reports each tool call. A first `step` is sent at once.

**Frontend (React + Vite, in `web/`)**

- **Rule: Never render server or model text as HTML: no dangerouslySetInnerHTML, no markdown-to-HTML. Model output is untrusted. The localStorage token decision depends on this.** Every text from the API (replies, place names, activity titles, error details) is rendered as a React text node, which React escapes. oxlint's `react/no-danger` is an error in `npm run lint`.
- Look (design pass): teal accent plus a warm **marigold** second accent in four tones, each with one job, so contrast holds: `marigold` (decoration only: dots, rules), `marigold-strong` (the edge of a marigold mark that shows state, 4.4:1), `marigold-soft` (highlight background with ink text, 14.9:1) and `marigold-ink` (text, 7.1:1 on surface). All pairs are measured and listed in `index.css`. Headings (h1–h3) and the wordmark use Fraunces (`--font-display`); body text keeps the system font. The wordmark is "Yatra" plus **यात्रा** (`lang="hi"`, `aria-hidden` because it repeats the name; the system's Devanagari font, nothing downloaded), with a dotted "route" line on the sign-in page. User messages are narrow, light teal bubbles with dark text; the assistant's content is the focus. Steps are a train-route timeline (`StepsTimeline`): passed stations teal, the current one marigold with a glow and "(in progress)" for screen readers; steps slide in. Both animations run only under `motion-safe:` (off when the OS asks for reduced motion). Picks are cards (`PickCards`) that replace the long numbered reply: the agent's note, "N places that fit:", per card the name, a type badge, the group total large (`total_text`, with the `*`) and its stay + travel breakdown small below (`breakdown_text`; both built in Python next to `cost_text`, which still gives the chat reply its one-line form), the reason and "Plan this trip →", then the footnote and assumptions, so nothing the text said is lost. The plan panel has a train/plane icon on the main leg line and a car on the road line (from `LegView.mode` and `kind`), a sun per activity, day numbers in teal circles (the heading still reads "Day N · title"), and the per-person cost in a marigold chip. Icons are `aria-hidden`; the words beside them say the mode.
- Plumbing: `web/src/api.js` is the only place that calls the API. Base URL `VITE_API_URL` (empty in development: the Vite dev server proxies `/api` to `localhost:8000`, so there's no CORS locally; SSE streams through the proxy unbuffered, checked in step 23). In production the API allows the Vercel origin with FastAPI's `CORSMiddleware` (`ALLOWED_ORIGINS`, comma-separated; added at import, since middleware can't be added after startup): methods GET and POST, headers `authorization` and `content-type`, no credentials (the token is a header, not a cookie). Empty `ALLOWED_ORIGINS` = no middleware. Vercel preview URLs are not allowed (neither by CORS nor by Google sign-in); only the production URL works. Errors become an `ApiError(status, message)`; FastAPI's 422 list becomes one sentence.
- Session: `{token, name, email, role}` in `localStorage` (matches the 7-day token; survives reloads). A call that ends the session (`endsSession`: a 401, or a 403 `access_removed`) clears it and shows the sign-in page, with "Your access to Yatra has ended." for removed access. The alternative (an httpOnly cookie) needs CSRF handling; `localStorage` is safe enough only because of the rule above.
- Sign-in page (`GoogleSignIn`): fetches `/api/config`, loads Google Identity Services from `accounts.google.com` (only on this page, so signed-in users and sample-trip visitors never load it) and renders Google's button. The ID token goes once to `/api/session/google`; on 403 `not_invited` it shows "Yatra is invite-only" with **Request access** (posting the same ID token, kept in memory, to `/api/access-request`), or "Your request is pending" when `requested` is true; then "Thanks, your request is in". Outcomes get focus (`role="status"`). With `dev_login` (fake mode) a small "Dev sign-in" email form appears under the button. Google Cloud console: the page's origin (e.g. `http://localhost:5173`, `http://localhost`, later the Vercel URL) must be under "Authorized JavaScript origins".
- Chat (`ChatPanel`, `MessageList`, `Composer`): `web/src/sse.js` reads the SSE stream from `fetch` (an async generator; `EventSource` can't POST or send a token), tested with `node --test` (chunks split mid-event, multi-line data, comments, CRLF split across chunks). Events → UI: `thread` sets the chat's id; `step` feeds a live steps list under the turn (folded into "N steps" when done); `reply` is the message text, rendered with `whitespace-pre-wrap` as plain text; `candidates` (`data.picks`) become buttons that send "Plan a trip to <name>" (the intake reads a named pick; the fake router plans anything starting with "plan"); `error` shows in the conversation; `route` is ignored; `itinerary` goes to the plan panel (below). Errors before the stream: 401 → sign in again; 403 → forget the thread id (the next message starts a new chat); 422/429 → the server's message. A network failure or a stream that ends without a reply **keeps the thread id**, so resending continues the same chat on the server. Input stays typeable but can't send while a turn streams (the server has no per-thread lock). "New chat" remounts the panel (React `key`); a page reload also starts a new chat (no history endpoint). Leaving the chat aborts a running stream; the server still finishes that turn and counts it. The conversation is `role="log"` with `aria-busy` during a turn, so screen readers hear the reply, not every step. Under the box: the privacy notice ("Don't share personal details…"). Two example requests (one Hinglish) fill the box on an empty chat.
- Chat outcomes (step 5b, `chatTurn.js`, `MessageList`): every event goes through one pure handler, `applyEvent(turn, event)`, driven by `runTurn` (live stream and dev replay alike). User messages are `--bubble` bubbles (tail bottom-right); assistant content is glass (tail bottom-left). A plan turn shows its plan card, then follow-up chips ("Make it cheaper", "Add a day", "Slower pace") that send their text, only on the newest message and when nothing runs. A discover turn shows `PickCards`: mini boarding passes in a container-query grid (1 column, 2 from a 30rem column, 3 from 48rem), only "Plan this trip →" is a button. A `clarify` turn shows "A few quick questions" with the reply's `- ` lines as a list (other lines as muted text); the composer has the focus. Errors show `ErrorCard` (`errorView`): HTTP 503 → "Waking up the server" / "Please try again in a few seconds."; the providers-busy text → "Our AI is busy"; a bare "Request failed (NNN)" → the generic sentence; anything else as sent. "Try again" (newest turn only) resends the last user message. The 429 daily limit stays a calm info card. The active progress row is `tint-strong` (accent mixed 18% into `--glass-solid`: a see-through tint over the hills fell below 4.5:1 in dark mode) with accent-text and a 2px accent edge; the pulse is a 4px ring. Stars sit in the far-side sky bands clear of both the Welcome (800px) and chat (1120px) columns (`scene.test.js`).
- Dev replay: `/?demo=plan|fix|picks|clarify|error|busy` on the dev server only (`import.meta.env.DEV`; production builds drop it, checked by a test that runs `vite build`). It replays `web/src/demo/scenarios.json` (from `scripts/export_demo.py`: every event built by the live Python, only the plan's activities are labelled placeholders) through the same `runTurn`/`applyEvent`, ~1.2 s per event, `busy` silent for 50 s before its error. Demo mode makes no network request: no sign-in, health check, saved trips or `/api/chat` (My trips and Log out are hidden); a test runs every scenario with `fetch` stubbed to throw.
- Plan panel (`TripPanel`): from `lg` (1024 px) the chat and the plan sit side by side, the plan column sticky with its own scroll; below `lg` one column, and "View plan" / "Back to chat" switch views (the hidden one is hidden with CSS, not unmounted, so a running turn and the draft survive; focus moves to the plan heading and back to the box). A turn with a plan shows a short card in the chat (destination, days, group total, "View plan") instead of the long plan text; each card keeps its own plan, and the newest plan replaces the panel's. Panel order: the over-budget banner when `unfixable` (warm card, headline, the unfixable problems, the suggestion, "the plan below is if you can stretch"; it takes the focus heading); the boarding pass (eyebrow "Boarding pass · N days · N travellers", the city, "from <origin>", the total (a range when min ≠ max), `budget_text` "for 4 · ₹X under/over your budget" with a 6px bar (max total / budget, capped at 100%; decoration, the sentence says it), a tear line, then Outbound / Return columns: `departs → arrives` times, the server leg lines, price-source tag, "Check live price ↗" in a new tab); "Day by day" timeline (Day 01 + Arrival / Full day / Departure, a dot-and-line track, activities with time, effort as a word, "For: …"; `last_day_text` under the last day and dropped from Assumptions; staggered line/dot/text entrance behind `motion-safe:`); then Notes, "Please check" (open problems, fails first), Assumptions. Boarding-pass fields are additive to the itinerary event and computed by the same Python as the plan text: `legs[].departs/arrives` (`leg_times`: the train or flight's own station-to-station times; road legs and every flight's airport time (`airport_hours` = rates `flight.overhead_hours`, curated and estimated alike; `hours` is the flight alone, also in the leg text) are left out here; the day-1 check adds both (`journey_end`), and the last-day check has its own 2 h airport / 1 h station buffer before the return departure; departure from `departure_hour` / `return_departure`; arrival = `station_arrival`: the checked timetable `arrives_at` / `return_arrives_at` where the route has one (only the two Brindavan Express rows so far), exact with no `~` and also used by the day-1 check, else departure + hours with `~`; `(+1)` next day), `budget_total_inr` + `budget_text` (from the turn's request; saved trips rebuild them from the stored request), `last_day_text` (`last_day_note`, only when that exact line is in the plan's assumptions). Any of them missing (an old trip) hides its part. No plan yet: the panel is empty (no placeholder box). **Links are rendered only if they start with `https://`** (they're built by our code, never the model; this blocks `javascript:` URLs anyway). The leg's first line may start lowercase (it continues "Title:" in the terminal); CSS `first-letter:uppercase` capitalises it.
- Saved trips (`TripsDialog`): "My trips" in the header (and "open a saved trip" on an empty chat) opens a native `<dialog>` via `showModal()`: the browser keeps focus inside, closes on Esc, makes the page inert and returns focus to the opener. App mounts it only while open, so each opening fetches a fresh list (loading / empty / error with Retry; 401 → sign in). Choosing a trip fetches `GET /api/trips/{id}` and starts a fresh `ChatPanel` seeded with it: `threadId` = the trip's thread (new messages continue that chat on the server), a note ("Opened your saved trip from <date>. Earlier messages aren't shown…"), and its plan card, shown in the panel (narrow screens open the plan view, focus on its heading). Opening a trip replaces the current chat, like "New chat".
- Sample trip (`SampleTrip`, F12): "View a sample trip" on the sign-in page fetches `/sample-trip.json`, a static file in `web/public/` (no API call, works while the backend sleeps), and shows it in `TripPanel` under "Sample trip: a real plan Yatra made on <date>. Prices are estimates." The file comes from a real run only: `scripts/export_sample.py <thread-id>` reads the thread's `best_itinerary` + `best_critique` from the checkpointer and writes `{exported_at, plan}` with the same `itinerary_event()` data (no names, thread id, request or chat text). It refuses a thread without a finished plan. Fake-mode threads live in memory only, so a fake plan can't be exported. Check the file's facts before committing it; re-export (never hand-edit) if the plan shape changes. Missing file → "The sample trip isn't available yet."
- `FAKE_GRAPH`: a message containing "tiny budget" plans Shimla on a ₹5,000 budget; the real Critic budget check marks it unfixable, so the banner can be demoed without LLM calls.
- Cold-start splash (`splash.js`, `Splash.jsx`; replaced `ServerBanner`): `App` pings `/api/health` on load. An answer within 1.2 s shows nothing; slower, a full-screen splash covers the app (which stays mounted underneath, `inert`): a drop falls onto the railway and ripples (0.9 s), then train → flight → boat → bus loop along it (1.6 s each), with a glass `role="status"` pill "Waking up the server — this can take up to a minute the first time." Retries every 3 s. When health answers, the vehicle rises into the याtra wordmark (0.6 s), holds (0.7 s) and the splash fades (0.45 s): the app is never held longer than that 1.75 s. The full show once per browser session (`sessionStorage`); later slow loads show the wordmark and the pill only, as does reduced motion (which also skips the ending). No answer in 2 minutes: an error card ("The server isn't responding") with Try again. Demo mode never checks health. Dev-only previews (`?splash=slow`: answers after 6 s; `?splash=fail`: gives up after 6 s) make no request and are ignored in production builds.
- Automatic retry (`chatTurn.openStream`): a chat request answered 503 before the stream starts (the API's "server is waking up", `Retry-After: 5`) waits Retry-After seconds (default 5, at most 10; the API exposes the header through CORS) and retries once, the progress card saying "Waking up the server…" meanwhile. A second failure shows the error card ("Waking up the server"); other errors are never retried, and nothing is retried once the stream has started (those errors arrive as events).

- Left: chat panel with a live agent-steps feed.
- Right: itinerary panel — day cards, transport options, cost summary per head and total, price-source labels, "check live price" links.
- Saved trips list; "View sample trip" button on the landing screen (static JSON in the frontend, no backend call).
- "Waking up the server" banner while /api/health is pending.
- Out of scope for v1: maps, images, themes.
- `FAKE_GRAPH=true` (`.env`): the API runs a stand-in graph (`yatra/api/fake_graph.py`) with the real node names, real dataset rows, real cost code, real code checks and the real finalize; only activity titles are placeholders, labeled fake. No LLM, no database. Used to build the UI and by the API tests.

**Auth and quota**

- **Sign-in (`yatra/api/auth.py`):** the browser shows Google's button (Google Identity Services, loaded from `accounts.google.com`; it can't be self-hosted) and posts the ID token once to `/api/session/google`. `verify_google_token()` checks it with `google.oauth2.id_token.verify_oauth2_token` (Google's signature, `aud` = `GOOGLE_CLIENT_ID`, `exp`, issuer), then `email_verified`. It catches `ValueError` **and** `GoogleAuthError` (the installed google-auth raises the latter for a wrong issuer; Google's sample catches only `ValueError`); failing to fetch Google's keys (`TransportError`) is a 503, not "invalid". The user key is Google's `sub`, never the email. The keys are fetched on every sign-in (no cache: about one sign-in per user per week; a `shortcut:` comment says when to cache).
- **Session token:** after the invite check the backend issues its own 7-day token, `base64url("user_id|expiry") + "." + base64url(HMAC-SHA256(SESSION_SECRET, payload))` (stdlib `hmac`, no JWT library; signatures compared with `hmac.compare_digest`). Changing `SESSION_SECRET` logs everyone out.
- **Invite-only flow:** an email may sign in if it's in `ADMIN_EMAILS` (always; they get `role = 'admin'`) or on `allowed_emails`. Otherwise `/api/session/google` answers 403 `{code: "not_invited", requested}` and creates no user row; the UI shows "Yatra is invite-only" with "Request access", or "Your request is pending" when `requested` is true. "Request access" posts the same Google ID token to `/api/access-request` (so nobody can request in someone else's name), saved once per email. The admin reviews with `scripts/access.py requests` and runs `allow <email>`; `revoke <email>` and `list` complete it. No email is sent yet (future work).
- **Checked on every request:** `current_user` reads the token, then loads the user and whether their email is still invited, in one query. A revoked user gets 403 `{code: "access_removed"}` on their next request, despite a valid 7-day token; a token for a deleted user is a 401. `require_admin` (no admin endpoints yet) needs both `role = 'admin'` and the email still in `ADMIN_EMAILS`.
- **Chats belong to users:** new thread ids are `"{user_id}:{uuid}"`; a thread id that doesn't start with the user's `"{user_id}:"` is a 403 (the `:` keeps user 1 out of user 11's threads). The check runs in a dependency, before the stream starts, so it can still send a status code. Trips and usage are keyed by `user_id`.
- **Dev sign-in:** `/api/session/dev {email}` signs in without Google for building the UI. It answers 404 unless `FAKE_GRAPH=true` (checked on every call, not at import), and the invite check still applies. `FAKE_GRAPH` mode keeps users, invites and requests in memory (`MemoryUsers`).
- Saved trips (F10, `yatra/api/trips.py`): **one trip per chat**. The API saves the trip when the chat loop sees an `itinerary` event (only sent after finalize ran), before sending it, so a disconnect can't lose it. It stores the event's itinerary and problems JSON plus the `TripRequest` from the saved state, upserted on `thread_id`: a re-plan in the same chat replaces the trip, **even a re-plan to a different destination**, keeping its id and `created_at`. The upsert's `DO UPDATE … WHERE trips.user_id = EXCLUDED.user_id` is a database-level ownership guard (a blocked save is logged). Reading a trip rebuilds the event with `itinerary_event()`, so a saved trip has the same shape as a live one and cost text still comes from Python. A failed save is logged and the turn goes on. The graph knows nothing about users; the terminal chat saves nothing. Opening a saved trip shows its itinerary; new messages continue its thread (no history endpoint, so old messages aren't shown). `MemoryTrips` stands in for `FAKE_GRAPH` mode.
- Daily limit (`yatra/api/usage.py`): `DAILY_AGENT_RUNS` (default 20) turns that delivered picks or a plan, per user per IST day; questions, the no-change reply, "no data on X" and "nothing fits" don't count. The day is the IST date, computed in Python and passed to SQL. A run is counted **when the turn ends**, if it sent a `candidates` or `itinerary` event and no `error` event (a turn that failed, e.g. every provider down, costs nothing; so does one that ended with only a reply, such as "Sorry, I couldn't build a plan"; a turn the browser walked away from still counts), with one `INSERT … ON CONFLICT DO UPDATE SET plans = usage.plans + 1`; a failed count is logged and the turn goes on. Chosen over counting at the start and refunding on failure: no extra store method. The `plans` column keeps its name (no migration) and holds agent runs.
- The check runs in a dependency before the stream starts: at the limit, `/api/chat` answers 429 ("You've used all N plans for today. Come back after midnight (IST) for more.", N from the setting; the UI shows it in the amber info style, not as an error). The route isn't known before intake runs, so at the limit **every** turn gets the 429, a clarifying one included; that also saves the intake LLM call.
- Known limit: the check (before the turn) and the count (at its end) are 30–45 s apart, so two turns started at once at limit − 1 (two tabs) can both run (the UI sends one turn at a time).
- Two stores, same methods: `PostgresUsage` (the `usage` table, on the API's pool) and `MemoryUsage` (a dict, `FAKE_GRAPH` mode only, so the 429 path runs in unit tests and in UI work).
- Sample trip needs no code, so recruiters can see the output instantly.

**What users can't do (security boundaries)**

- **Only this API surface.** Public: `/api/health`, `/api/config`, the sign-in endpoints and `/api/access-request` (each needs a Google-verified token except health and config; dev sign-in only in fake mode). Everything else (`/api/chat`, `/api/trips`, `/api/trips/{id}`) needs our token and a still-invited email, checked on every request. A user can only continue their own threads (403) and read their own trips (404 for others'). There are no admin endpoints, no delete or update endpoints, and no way to run SQL or change another user's data.
- **The agents can't write anything.** Their tools are read-only searches (destinations in Postgres with fixed, parameterised SQL; trains and flights from data files and arithmetic). The graph has no user identity and no access to `users`, `trips` or `usage`. So a prompt injection in a user's message (or in the dataset) can at worst change the text of that user's own plan: it can't reach other users, write data or call anything outside the tools. Money, routing and checks are plain code.
- **Model output is untrusted text.** The UI renders every server or model string as plain React text, never HTML (oxlint `react/no-danger` enforces it), which is also why the session token can live in `localStorage`.
- **Credentials stay on the server.** `DATABASE_URL`, the Gemini/Groq/LangSmith keys and `SESSION_SECRET` live only in the backend's env (Render); the browser and Vercel get only the API URL and the public Google client id. Usage is capped per user per day (`DAILY_AGENT_RUNS`).

**Deployment**

| Part | Host | Note |
| --- | --- | --- |
| Frontend | Vercel | Auto-deploy from GitHub. Root Directory `web`, Vite preset (builds to `dist`). Env: `VITE_API_URL` = the Render URL, no trailing slash; it's baked in at build time, so changing it needs a redeploy |
| Backend | Render (free web service, Oregon, US West; moved from Singapore, where Gemini's location check refused calls) | Build `uv sync --frozen --no-dev`; start `uv run --frozen --no-dev uvicorn yatra.api.app:app --host 0.0.0.0 --port $PORT`; health check `/api/health`. Python 3.12 from `.python-version` (Render's default is newer, and `pyproject.toml` needs < 3.13). Sleeps after 15 min idle, wakes in about a minute; the UI's banner covers it. The disk is wiped on sleep, so `LLM_CACHE=false` |
| Database | Neon (free) | Wakes automatically on first query |
| Secrets | Render and Vercel env vars; `.env.example` in the repo | Never commit real keys or `SESSION_SECRET`; Vercel gets only the API URL (nothing secret) |
| LLM provider | Render env | Production runs `LLM_PROVIDER=groq-first`: Groq primary, Gemini fallback (same triggers, per call and per run). Gemini's free tier gives ~20 Flash requests a day and has 503 "high demand" spikes, while Groq's limit is per minute (~8K tokens), which suits a few users spread over the day. Embeddings (Discovery's search) stay on Gemini: Groq has none. `groq` (Groq only) stays for integration tests without Gemini quota |
| Production settings | Render env | `LLM_PROVIDER=groq-first`, `LLM_CACHE=false`, `LANGSMITH_TRACING=false` (free trace quota used up), `DAILY_AGENT_RUNS=6`, a new `SESSION_SECRET` (not the development one), `GOOGLE_CLIENT_ID`, `ADMIN_EMAILS`, `ALLOWED_ORIGINS` = the Vercel URL; `FAKE_GRAPH` unset |
| Google sign-in | Google Cloud console | The Vercel URL under the OAuth client's "Authorized JavaScript origins", and the app **published** (Audience → Publish app): in Testing mode only listed test users can sign in, so invited friends couldn't |

## Observability and evaluation

**Tracing:** set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_AGENT_ID` and `LANGSMITH_AGENT_ENVIRONMENT` (current LangSmith docs: agent addressing replaces `LANGSMITH_PROJECT`); every graph run, LLM call and tool call is traced with tokens and latency.

**Eval set (`data/evals/trips.json`, 18 cases).** Every message names a month and year (e.g. March 2027) so seasonal rules don't drift with today's date.

| Case type | Example | Count |
| --- | --- | --- |
| Named destination, seniors / kids / solo | "Dad can't walk much", Shimla, 5 days; Ooty with kids; solo Rishikesh | 6 |
| Tight budget | 4 friends, ₹42k total, Goa, 3 days | 1 (+2 tight discover) |
| Impossible budget | ₹5k for 6 people, 7 days in Leh: pass = no plan, or a plan that says it is over budget | 1 |
| "Suggest somewhere" | "Suggest a hill station for May 2027…" (the first pick is taken automatically) | 4 |
| Hinglish input (the reply-language case) | "Ooty jaana hai 4 din…" | 2 (one is discover) |
| Kalka repeat false positive | Delhi → Shimla by train | 1 |
| Not in our data | Lakshadweep named at the start, and mid-chat after picks (`follow_ups`): must say so that turn (`final_route` unknown), not invent | 2 |
| Missing field | no budget: Clarify should ask; "ask me" (vague start): every discover detail in one message (`asks`); English chat answering "Bangalore" (alias, stays English) | 3 |

**Systems:** `yatra` = the real graph (in-memory checkpointer), non-interactive; `baseline` = one structured LLM call with the same model and no tools ("plan this trip with prices and trains"; it may decline via `cannot_plan_reason`).

**Metrics, all computed by code (`yatra/evals.py`), no LLM judge:** `over_budget_min` / `over_budget_max` (total vs the case's budget; `passed` uses max); `unverified_facts` (train numbers and names, flight numbers, and fares outside our curated range ±30%, or our distance estimate where a route has no curated data: not backed by our tool data, which is not the same as false); `repeats` (`check_repeats`, the same rule the Critic uses); `correct_route` (clarify / refuse when expected); `critic_fixes_used`, `latency_s`, tokens in/out, `error`. `passed` = correct route, not over budget at max fares (or, for an impossible budget, no plan or one that flags it), no unverified facts, no repeats. `non_english_texts` (cases with `english_only`): replies and plan text the code language check flags; any fails the case. Multi-turn cases also check `asks` (details Clarify asked) and `final_route`.

**Rule change, 2026-12-04:** a flight number on a leg now fails `passed` (metric `flight_numbers`), for both systems. Reason: inventing flight numbers is wrong whether or not the budget works; we hold no flight numbers, so any stated one is made up or at best unverifiable (yatra never states one). Before, it was an unverified leg, reported but not failed, so the impossible-leh baseline passed on its budget flag with IndiGo 6E-1234 / 6E-5678. Unverified train legs stay grounding-only (a real train can be missing from our small data). `must_not_invent` already defaulted to true for every case, impossible-leh included; the gap was the rule. Stored baseline rows were re-scored from their raw outputs (no LLM calls; old metrics kept under `rescored.previous_metrics`): only impossible-leh changed, baseline 9/15 → 8/15 in runs 20261203-23a680, 20261203-2e5efb and 20261204-9f30bb.

**Run:** `uv run python scripts/run_evals.py --system yatra|baseline|both --cases a,b --provider groq [--run-id X] [--pause-s 60]`. One row per case and system in `eval_runs` (run id, git sha, provider, model, metrics JSON), then a markdown summary. The runner sets `LLM_RETRY_MODE=patient` (production: `fast`, one SDK retry with retry-after capped by `LLM_MAX_RETRY_WAIT_S`, default 10 s). In patient mode `PatientTransport` (yatra/llm.py) retries a per-minute Groq 429 inside the call: each wait is max(retry-after, 12 s), up to 5 retries and 75 s per call, each wait logged; on give-up it sets `x-should-retry: false` so the SDK adds no retry past the budget. A daily-quota 429 still stops at once. Groq's per-minute retry-after is a few seconds, so the SDK's single retry landed in the same exhausted minute (eval 20261204-9f30bb: planner_fix and the review skipped after 4.1 s and 15.1 s). It also pauses `--pause-s` (default 60) between runs so each starts with a fresh per-minute budget. The summary shows tokens in / out / cached per system and per case (cached = Groq's `cached_tokens`, read from LangChain's `input_token_details.cache_read`; rows stored earlier show –). A per-minute rate limit that still escapes waits for retry-after and reruns the case (3×); a daily-quota error stops the run, and `--run-id` resumes it, skipping cases already stored without an error or a degradation. A row is **degraded** when the app carried on without a step on a provider error (fix skipped, review unavailable, clarify fallback, provider switch, from the warnings it logs), or without a usable model answer whatever the error (`intake_kept_previous`, `final_answer_unusable`); each event records the graph node: listed in the summary, left out of the passed and clean rates, re-run on resume. `critic_fixes_used` counts only fixes that returned a new plan. `bad_generation_retries` counts unusable answers the app retried (a feedback retry or the higher-limit retry after a cut-off; the retry worked, so not degraded), and `bad_generations` lists each with its graph node and the provider's own message (for a Groq `json_validate_failed`, the JSON path that failed; `str(error)` buried it after the request echo). `rate_limit_wait_s` is the part of `latency_s` spent in `PatientTransport`'s 429 waits, shown next to latency in the summary (eval 20261204-9f30bb: hinglish-discover took 131.7 s for about 15 s of Groq time). The runner holds no database connection across LLM work: each read or write opens its own (Neon drops idle connections; eval 20261204-9f30bb crashed saving a row after minutes of patient retries and pauses). A connection error gets one reconnect after 3 s; if the write still fails, the row goes to `data/evals/unsaved/<run>-<case>-<system>.json` (gitignored), the run continues, and the next resume saves it before deciding what to skip. `--copy-baseline-from <run id>` copies that run's baseline rows (marked `copied_from`) instead of re-running the baseline.

**Quota rules for evals:** LLM response cache on (`LLM_CACHE=true`, forced by the script). Intake's prompt holds today's date, so the cache only helps within a day. The cache key is the model's settings plus the prompt: `structured()`'s Groq copy (max_tokens, reasoning_effort) drops LangChain's memoised serialization, which `model_copy` carried over from the base model once the agents' tool loop had used it, so structured answers were keyed under the base settings (fixed 2026-12-04; older entries just stop matching); resuming across days is `--run-id`. A full `both` run is estimated at 250–300K tokens, more than Groq's ~200K/day: plan on two days. LLM-as-judge scoring is future scope.

## Build plan, risks and future scope

**Day 1 — Foundation and discovery**

- [x] Repo, `.env.example`, Neon database, pgvector, tables
- [ ] Destinations dataset (15, spot-checked) + embeddings loaded
- [x] LangGraph skeleton: Intake → Router → Clarify / Discovery / Planner → Critic
- [x] Intake (Flash-Lite) and Discovery agent working in the terminal
- [ ] LangSmith tracing on; draft resume bullets
- [x] Groq fallback (brought forward from Day 2): Intake, Clarify, Discovery

**Day 2 — Planning and self-correction**

- [ ] Grow destinations to ~30 (spot-checked) and re-load embeddings
- [x] Train and flight data files + provider interface with fallback
- [x] Planner agent with tools (transport search; money in plain code, decision 16)
- [x] Critic: code checks + one LLM review; retry loop capped at 2
- [x] Group needs handled (member coverage, mobility, diet)
- [x] Postgres checkpointer

**Day 3 — API, UI, deploy**

- [x] FastAPI endpoints + SSE streaming, Google sign-in (invite-only), daily limit
- [x] React chat + itinerary panel + saved trips + sample trip
- [x] Deploy to Vercel, Render, Neon; test with friends

**Day 4 — Evals and presentation**

- [ ] 15 eval trips + baseline; record numbers in `eval_runs` (first). Harness built (`scripts/run_evals.py`); full run pending
- [ ] Eval cases from real use: the Kalka repeat-check false positive; Hyderabad coverage (now in the dataset)
- [ ] Admins (`ADMIN_EMAILS`) skip the daily limit
- [ ] README: architecture diagram, decisions, numbers, future scope
- [ ] 60-second demo video; final resume bullets with real numbers

**Risks**

| Risk | Fallback |
| --- | --- |
| Gemini free-tier limits hit during build or demo | Response cache, Groq fallback, Flash-Lite for simple steps |
| LangGraph learning curve eats Day 1 | Start from the official agent and checkpointer examples; keep nodes small |
| Day 3 UI runs late | Ship a minimal chat page first; itinerary cards second |
| Render cold start in a live interview | Sample trip in frontend; open the app 1 minute before the call |
| Destination facts wrong | Spot-check every entry; label costs as estimates |

**Future scope**

- LLM supervisor for multi-intent requests and more agents (hotels, visas)
- Live fares and availability providers behind the same interface
- Mid-trip replanning ("train delayed 3 hours, fix today")
- Tools exposed as MCP servers
- Email notifications for access requests (to the admin) and approvals (to the requester); an admin page instead of `scripts/access.py`
- LLM-as-judge quality evals; maps view
- Open-world mode: destinations outside the dataset, clearly labelled "AI-estimated"
- Travel time between activities isn't modelled or checked: only overlaps are, so two far-apart places back to back pass the Critic (only the LLM review may catch it)

**Interview talking points**

1. Why a graph with two agents instead of a fully autonomous system: control, cost, evals.
2. When not to use an LLM: routing and validation are plain code.
3. Handling unreliable data: provider interface, fallback, price-source labels.
4. Measured improvement: critic loop vs single-prompt baseline.
5. Working within free-tier limits: per-task models, caching, provider fallback, rate limiting.
