import pytest
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import AIMessage, HumanMessage

from yatra.graph.nodes import planner as planner_module
from yatra.graph.nodes.planner import UNCHANGED_REPLY, format_itinerary, plan_setup, plan_unchanged, rules_text, \
    planner, tools_for, unknown_destination_reply
from yatra.graph.router import decide_route
from yatra.itinerary import MAX_ACTIVITIES_PER_DAY, Activity, DayPlan, PlannerDraft, leg_text
from yatra.models import Member, TripRequest, destinations_by_name
from yatra.tools.transport import LastMile, TransportOption, flights_url, load_rates

SHIMLA_TRIP = TripRequest(
    origin="Delhi", destination="Shimla", days=2, group_size=4, budget_total_inr=60_000, month=12,
    members=[Member(label="Dad", age_group="senior", mobility="limited")],
)
KALKA_MAIL_3A = "train-delhi-shimla-12311-3a"  # an id search_trains really returns (data/train_routes.json)


def search_call(tool: str, origin: str, destination: str) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": tool, "args": {"origin": origin, "destination": destination},
                                      "id": "1", "type": "tool_call"}])


def two_day_draft(outbound: str | None, back: str | None) -> PlannerDraft:
    days = [DayPlan(day=n, title=f"Day {n}", activities=[
        Activity(start="11:00", end="13:00", title="Mall Road walk", effort="easy", suits=["Dad"]),
    ]) for n in (1, 2)]
    return PlannerDraft(outbound_option_id=outbound, return_option_id=back, days=days, notes=None)


def never_called(prompt):
    raise AssertionError("the LLM should not be called here")


def run_planner(request: TripRequest, text: str = "plan it") -> dict:
    return planner({"messages": [HumanMessage(text)], "request": request})


# ---- unit tests (fake LLM, real transport data, no network) ----

def test_unknown_destination_suggests_close_match_without_llm(fake_llm):
    fake_llm(planner_module, reply=never_called, structured=never_called)
    result = run_planner(TripRequest(destination="Shimlaa", origin="Delhi"))
    assert result["messages"][0].content == "I don't have data on Shimlaa yet. Did you mean Shimla?"
    assert result["itinerary"] is None  # an earlier plan is cleared, so the Critic can't re-show it


@pytest.mark.parametrize("name, reply", [
    ("Bangalor", "I don't have data on Bangalor yet. Did you mean Bengaluru?"),  # aliases are matched too
    ("Coimbatore", "I don't have data on Coimbatore yet. Places I know near it: Ooty, Bandipur, Munnar. Or tell me "
                   "the kind of trip you want (hills, beach, heritage, spiritual, wildlife or a city) and I'll suggest places."),
    ("Lakshadweep", "I don't have data on Lakshadweep yet. Tell me the kind of trip you want (hills, beach, heritage, "
                    "spiritual, wildlife or a city) and I'll suggest places I know."),
])
def test_unknown_destination_reply_suggests_a_name_then_nearby_places_then_types(name, reply):
    assert unknown_destination_reply(name) == reply


@pytest.mark.parametrize("alias, name", [("Bangalore", "Bengaluru"), ("bombay", "Mumbai"), ("Mysore", "Mysuru")])
def test_old_and_short_names_find_the_destination(alias, name):
    assert destinations_by_name()[alias.lower()].name == name


@pytest.mark.parametrize("request_, expected", [
    (TripRequest(origin="Delhi", transport="train"), ["search_trains"]),
    (TripRequest(origin="Delhi", transport="flight"), ["search_flights"]),
    (TripRequest(origin="Delhi"), ["search_trains", "search_flights"]),
    (TripRequest(), []),  # no origin: nothing to search from
])
def test_tools_follow_transport_preference(request_, expected):
    assert [tool.name for tool in tools_for(request_)] == expected


def test_planner_attaches_real_fare_and_names_unpriced_leg(fake_llm):
    replies = iter([search_call("search_trains", "Delhi", "Shimla"), AIMessage("Kalka Mail 3A fits.")])
    fake_llm(planner_module, reply=lambda prompt: next(replies),
             structured=lambda prompt: two_day_draft(KALKA_MAIL_3A, "made-up-id"))
    result = run_planner(SHIMLA_TRIP)

    itinerary = result["itinerary"]
    assert itinerary.outbound.fare_min_inr == 620  # the tool's fare, not anything the model wrote
    assert itinerary.return_trip is None  # the invented id was dropped
    assert itinerary.cost.excludes == ["return transport: no data"]
    assert len([o for o in result["transport_options"] if o.mode == "train"]) == 3  # SL, 3A, 2A, kept for the fix step
    assert result["planned_request"] == SHIMLA_TRIP
    assert "messages" not in result  # the Planner stores the plan; finalize writes the reply
    assert result["attempts"] == 0 and result["best_itinerary"] is None  # a fresh critique history
    reply = format_itinerary(itinerary)
    assert "(excludes return transport: no data)" in reply
    assert "Kalka Mail (12311), 3A (AC 3 tier), departs overnight" in reply
    assert "11:00–13:00 Mall Road walk (easy, suits Dad)" in reply
    assert "Last day ends by 16:00" in reply


def test_one_round_of_searches_then_code_runs_the_skipped_mode(fake_llm):
    """Eval run 20261203-2e5efb: offered both tools, the model searched trains only, then spent a ~2K-token
    plain-text plan before the structured answer. Now: one round, and code searches flights itself."""
    replies = iter([search_call("search_trains", "Mumbai", "Goa")])  # a 2nd model turn would raise StopIteration
    finals = []

    def final(prompt):
        finals.append(prompt)
        return two_day_draft("train-mumbai-goa-10103-sl", "train-mumbai-goa-10103-sl")

    fake_llm(planner_module, reply=lambda prompt: next(replies), structured=final)
    result = run_planner(TripRequest(origin="Mumbai", destination="Goa", days=2, group_size=2))
    added = [m.content for m in finals[0] if isinstance(m, HumanMessage) and "search_flights" in m.content]
    assert len(added) == 1 and '"options"' in added[0]  # the flight results reach the model
    assert {o.mode for o in result["transport_options"]} == {"train", "flight"}  # and the saved options


def test_no_code_search_for_a_mode_the_model_already_searched(fake_llm):
    replies = iter([AIMessage("", tool_calls=[
        {"name": "search_trains", "args": {"origin": "Delhi", "destination": "Shimla"}, "id": "1", "type": "tool_call"},
        {"name": "search_flights", "args": {"origin": "Delhi", "destination": "Shimla"}, "id": "2", "type": "tool_call"},
    ])])
    finals = []
    fake_llm(planner_module, reply=lambda prompt: next(replies),
             structured=lambda prompt: finals.append(prompt) or two_day_draft(KALKA_MAIL_3A, KALKA_MAIL_3A))
    result = run_planner(SHIMLA_TRIP)
    assert not any(isinstance(m, HumanMessage) and "searched for you" in m.content for m in finals[0])
    assert len({o.id for o in result["transport_options"]}) == len(result["transport_options"])  # no repeats


def test_nearby_origin_label_reaches_the_plan(fake_llm):
    replies = iter([search_call("search_trains", "Nashik", "Goa"), AIMessage("done")])
    fake_llm(planner_module, reply=lambda prompt: next(replies),
             structured=lambda prompt: two_day_draft("train-mumbai-goa-10103-sl", "train-mumbai-goa-10103-sl"))
    result = run_planner(TripRequest(origin="Nashik", destination="Goa", days=2, group_size=2))
    assert "Prices estimated from Mumbai, the nearest city with data to Nashik." in result["itinerary"].assumptions


def test_no_origin_skips_tools_and_labels_both_legs(fake_llm):
    fake_llm(planner_module, reply=never_called, structured=lambda prompt: two_day_draft(None, None))
    result = run_planner(TripRequest(destination="Shimla", days=2, group_size=2))
    itinerary = result["itinerary"]
    assert itinerary.cost.excludes == ["outbound transport: no data", "return transport: no data"]
    assert "Starting city not given; transport not priced." in itinerary.assumptions


def test_unusable_draft_clears_the_plan(fake_llm):
    fake_llm(planner_module, reply=lambda prompt: AIMessage("hmm"),
             structured=lambda prompt: PlannerDraft(outbound_option_id=None, return_option_id=None, days=[], notes=None))
    result = run_planner(SHIMLA_TRIP)
    assert result["itinerary"] is None and result["planned_request"] is None
    assert "couldn't build a plan" in result["messages"][0].content


def test_missing_days_and_pace_are_labeled(fake_llm):
    replies = iter([AIMessage("no search")])
    fake_llm(planner_module, reply=lambda prompt: next(replies), structured=lambda prompt: two_day_draft(None, None))
    result = run_planner(SHIMLA_TRIP.model_copy(update={"days": None}))  # model_copy(update=...) = a changed copy
    assumptions = result["itinerary"].assumptions
    assert "Trip length not given; planned 4 days." in assumptions
    assert "Pace not given; planned at a moderate pace." in assumptions


def test_prompt_states_rules_and_the_critics_pace_limit(fake_llm):
    prompts = []

    def reply(prompt):
        prompts.append(prompt)
        return AIMessage("no search")

    fake_llm(planner_module, reply=reply, structured=lambda prompt: two_day_draft(None, None))
    run_planner(SHIMLA_TRIP.model_copy(update={"pace": "relaxed"}))
    system = prompts[0][0].content
    context = next(m.content for m in prompts[0] if m.content.startswith("This trip:"))
    assert f"at most {MAX_ACTIVITIES_PER_DAY['relaxed']} activities a day" in context  # same number the Critic uses
    assert "Don't list the journey as activities" in system
    assert "Use only option ids that appear in the tool results" in system


# ---- the router's no-change guard ----

def test_unchanged_request_skips_replanning():
    assert decide_route(SHIMLA_TRIP, asked=[], planned=SHIMLA_TRIP) == "unchanged"
    changed = SHIMLA_TRIP.model_copy(update={"days": 3})
    assert decide_route(changed, asked=[], planned=SHIMLA_TRIP) == "plan"
    assert decide_route(SHIMLA_TRIP, asked=[], planned=None) == "plan"  # no plan yet


def test_plan_unchanged_replies_without_llm():
    assert plan_unchanged({})["messages"][0].content == UNCHANGED_REPLY


# ---- integration test: real model (run on Groq to save Gemini quota) ----

TOKEN_WARNING = 6_000  # Groq's free tier allows ~8K tokens per minute


@pytest.mark.integration
def test_real_plan_delhi_to_shimla(monkeypatch):
    """Run: LLM_PROVIDER=groq uv run pytest -m integration tests/test_planner.py -s"""
    monkeypatch.setenv("LLM_CACHE", "false")  # a cached reply reports no tokens: measure a real run
    request = SHIMLA_TRIP.model_copy(update={"days": 3})
    with get_usage_metadata_callback() as usage:  # adds up tokens of every model call in the block
        result = run_planner(request, "Delhi se Shimla, 3 din, 4 log, Dad can't walk much, budget 60k")

    print(format_itinerary(result["itinerary"]) if result.get("itinerary") else result["messages"][0].content)
    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for model, counts in usage.usage_metadata.items():
        print(f"{model}: {counts['input_tokens']} in, {counts['output_tokens']} out")
        for key in totals:
            totals[key] += counts[key]
    print(f"Total for one plan: {totals['input_tokens']} in + {totals['output_tokens']} out "
          f"= {totals['total_tokens']} tokens (warning level {TOKEN_WARNING})")

    itinerary = result["itinerary"]
    assert itinerary is not None, "no usable PlannerDraft (does the provider accept the schema?)"
    assert len(itinerary.days) == 3
    assert itinerary.outbound is not None and itinerary.outbound.source == "curated"  # Kalka Mail
    assert itinerary.cost.total_min_inr > 0
    assert all(a.end <= "16:00" for a in itinerary.days[-1].activities), "last day must end by 16:00"


# ---- prompt rules: member rules only for needs the user stated ----

def rules_only(request: TripRequest) -> str:
    context, _ = plan_setup(request, destinations_by_name()["goa"])
    return (rules_text() + context).split("Trip facts")[0].lower()  # the facts hold destination notes, which may say "veg"


def test_no_members_means_no_mobility_or_diet_rules():
    rules = rules_only(TripRequest(origin="Bengaluru", destination="Goa", days=4, group_size=5))
    assert "mobility" not in rules and "veg" not in rules and "jain" not in rules
    assert "leave \"suits\" empty" in rules


def test_member_rules_follow_the_stated_needs():
    dad = Member(label="Dad", mobility="limited")
    rules = rules_only(TripRequest(destination="Goa", members=[dad]))
    assert "limited mobility" in rules and "veg" not in rules
    rules = rules_only(TripRequest(destination="Goa", members=[Member(label="Mom", diet="jain")]))
    assert "veg or jain" in rules and "mobility" not in rules


# ---- the return leg reads from the destination back home ----

def test_return_leg_reads_from_destination_to_origin():
    option = TransportOption(
        id="t", mode="train", name="Test Express", from_city="Bengaluru", to_hub="Goa", hours=12,
        fare_min_inr=700, fare_max_inr=700, source="distance_estimate", check_live_url="https://example.com",
        last_mile=LastMile(km=30, fare_per_person_inr=300, hours=1),
    )
    back = leg_text("Coming back", option, back=True)
    assert back[0] == "Coming back by train: first about 30 km by road (~1 h, ₹300 per person, estimated) to Goa."
    assert "about 12 h from Goa to Bengaluru" in back[1]
    going = leg_text("Getting there", option)
    assert "about 12 h to Goa" in going[0] and going[1].startswith("  Then about 30 km by road")


def test_long_road_leg_is_named_with_the_mode():
    option = TransportOption(
        id="t", mode="train", name="Test Express", from_city="Delhi", to_hub="Pathankot", hours=10,
        fare_min_inr=700, fare_max_inr=700, source="distance_estimate", check_live_url="https://example.com",
        last_mile=LastMile(km=300, fare_per_person_inr=1_500, hours=8),
    )
    assert leg_text("Getting there", option)[0].startswith("Getting there by train + 300 km road: Test Express")


def test_group_size_only_prompt_assumes_no_ages_or_needs():
    rules = rules_only(TripRequest(origin="Bengaluru", destination="Goa", days=4, group_size=5))
    assert "never assume ages or needs" in rules
    assert "mobility" not in rules and "veg" not in rules and "jain" not in rules


def test_return_flight_link_searches_destination_to_origin():
    flight = TransportOption(
        id="f", mode="flight", name="Flight", from_city="Bengaluru", to_hub="Goa", hours=1.5,
        fare_min_inr=3_000, fare_max_inr=6_000, source="distance_estimate",
        check_live_url=flights_url("Bengaluru", "Goa"),
    )
    assert leg_text("Getting there", flight)[-1] == f"  Check live prices: {flights_url('Bengaluru', 'Goa')}"
    assert leg_text("Coming back", flight, back=True)[-1] == f"  Check live prices: {flights_url('Goa', 'Bengaluru')}"


@pytest.mark.parametrize("pace, light_max", [("moderate", 3), ("relaxed", 2), ("packed", 5)])
def test_prompt_states_the_day_one_limits_as_numbers(pace, light_max):
    rules = rules_only(TripRequest(destination="Goa", days=4, group_size=4, pace=pace))
    assert '"day1_starts_from"' in rules  # each option carries its own start time (see test_critic)
    assert '"late_arrival": true, day 1 has no activities' in rules
    assert f"a light day 1 (overnight arrival) has at most {light_max} activities" in rules


def test_rules_cover_repeats_access_claims_and_hill_road_time():
    rules = rules_only(TripRequest(origin="Bengaluru", destination="Goa", days=4, group_size=5))
    assert "visit each place once" in rules and "arrival or departure evening is fine" in rules
    assert "never state accessibility facts" in rules and "short walk" in rules
    assert f"at most {round(load_rates().last_mile.hill_speed_kmph)} km/h" in rules  # one number: our road-leg rate


def test_rules_say_the_journey_is_not_an_activity_and_name_the_hub():
    context, _ = plan_setup(TripRequest(origin="Delhi", destination="Shimla", days=4, group_size=4),
                            destinations_by_name()["shimla"])
    assert "don't list the journey as activities" in rules_text().lower()
    assert "transfers are between Kalka or Chandigarh and Shimla" in context  # the hub names, not a placeholder
