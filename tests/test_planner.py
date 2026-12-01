import pytest
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import AIMessage, HumanMessage

from yatra.graph.nodes import planner as planner_module
from yatra.graph.nodes.planner import UNCHANGED_REPLY, format_itinerary, plan_unchanged, planner, tools_for
from yatra.graph.router import decide_route
from yatra.itinerary import MAX_ACTIVITIES_PER_DAY, Activity, DayPlan, PlannerDraft
from yatra.models import Member, TripRequest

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
    assert len(result["transport_options"]) == 3  # SL, 3A, 2A, kept for the fix step
    assert result["planned_request"] == SHIMLA_TRIP
    assert "messages" not in result  # the Planner stores the plan; finalize writes the reply
    assert result["attempts"] == 0 and result["best_itinerary"] is None  # a fresh critique history
    reply = format_itinerary(itinerary)
    assert "(excludes return transport: no data)" in reply
    assert "Kalka Mail (12311), 3A, departs overnight" in reply
    assert "11:00–13:00 Mall Road walk (easy, suits Dad)" in reply
    assert "last day ends by 16:00" in reply


def test_nearby_origin_label_reaches_the_plan(fake_llm):
    replies = iter([search_call("search_trains", "Pune", "Goa"), AIMessage("done")])
    fake_llm(planner_module, reply=lambda prompt: next(replies),
             structured=lambda prompt: two_day_draft("train-mumbai-goa-10103-sl", "train-mumbai-goa-10103-sl"))
    result = run_planner(TripRequest(origin="Pune", destination="Goa", days=2, group_size=2))
    assert "Prices estimated from Mumbai, the nearest city with data to Pune." in result["itinerary"].assumptions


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
    assert f"at most {MAX_ACTIVITIES_PER_DAY['relaxed']} activities a day" in system  # same number the Critic uses
    assert "Travel to and from the destination is not an activity" in system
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
