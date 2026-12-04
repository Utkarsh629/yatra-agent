"""The Critic node, planner_fix, finalize and the whole critic loop, with fake LLMs (no network)."""

import pytest
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from langchain_google_genai.chat_models import GoogleAPIError

from tests.conftest import GROQ_DOWN_ERRORS, FakeLLM
from yatra.critic import fail, warn

GEMINI_503 = GoogleAPIError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}})
from yatra.graph import build as build_module
from yatra.graph.build import CHECKPOINT_SERDE, build_graph
from yatra.graph.nodes import critic as critic_module
from yatra.graph.nodes import intake as intake_module
from yatra.graph.nodes import planner as planner_module
from yatra.graph.nodes.critic import Review, ReviewFinding, after_critic, critic, finalize, to_problem
from yatra.graph.nodes.planner import FRESH_CRITIQUE, MAX_FIX_ATTEMPTS, format_itinerary, planner_fix
from yatra.itinerary import Activity, DayPlan, PlannerDraft, build_itinerary
from yatra.models import Member, TripRequest, destinations_by_name
from yatra.tools.transport import search_transport

SHIMLA = destinations_by_name()["shimla"]
TRIP = TripRequest(origin="Delhi", destination="Shimla", days=2, group_size=4, budget_total_inr=60_000,
                   members=[Member(label="Dad", age_group="senior", mobility="limited")])
OPTIONS = search_transport("train", "Delhi", SHIMLA).options  # the real saved options (SL, 3A, 2A)
SL, THREE_A = (next(o for o in OPTIONS if o.travel_class == c) for c in ("SL", "3A"))


def draft(outbound: str | None = THREE_A.id, back: str | None = THREE_A.id, days: int = 2) -> PlannerDraft:
    plan = [DayPlan(day=n, title=f"Day {n}", activities=[
        Activity(start="11:00", end="13:00", title="Mall Road walk", effort="easy", suits=["Dad"]),
    ]) for n in range(1, days + 1)]
    return PlannerDraft(outbound_option_id=outbound, return_option_id=back, days=plan, notes=None)


def state_for(plan: PlannerDraft, request: TripRequest = TRIP, **extra) -> dict:
    itinerary = build_itinerary(plan, OPTIONS, SHIMLA, request)
    return {"request": request, "itinerary": itinerary, "transport_options": OPTIONS, **extra}


def never_called(prompt):
    raise AssertionError("this LLM call should not happen")


# ---- after_critic: plain routing ----

@pytest.mark.parametrize("critique, attempts, route", [
    ([], 0, "final"),
    ([warn("budget", "w")], 0, "final"),  # warnings never retry
    ([fail("pace", "f")], 0, "fix"),
    ([fail("pace", "f")], MAX_FIX_ATTEMPTS, "final"),  # retries used up
    ([fail("pace", "f"), fail("budget", "too poor", fixable=False)], 0, "fix"),  # still fix what a change can fix
    ([fail("budget", "too poor", fixable=False)], 0, "final"),  # nothing a fix can change
])
def test_after_critic(critique, attempts, route):
    assert after_critic({"critique": critique, "attempts": attempts}) == route


# ---- critic node: review only on code-clean plans; specific findings fail, vague ones warn ----

def test_review_skipped_when_code_checks_fail(fake_llm):
    fake_llm(critic_module, structured=never_called)
    result = critic(state_for(draft(outbound="made-up")))
    assert [p.check for p in result["critique"]] == ["transport"]


def test_specific_review_finding_is_a_fixable_fail(fake_llm):
    finding = ReviewFinding(day=1, activity="Mall Road walk", problem="Dad can't manage the slope.")
    fake_llm(critic_module, structured=lambda prompt: Review(findings=[finding]))
    [problem] = critic(state_for(draft()))["critique"]
    assert (problem.severity, problem.check, problem.fixable) == ("fail", "review", True)
    assert problem.message == "Day 1: 'Mall Road walk': Dad can't manage the slope."


@pytest.mark.parametrize("day, activity", [(None, "Mall Road walk"), (1, None), (1, "Rafting"), (9, "Mall Road walk")])
def test_vague_review_finding_is_a_warning(day, activity):
    itinerary = state_for(draft())["itinerary"]
    finding = ReviewFinding(day=day, activity=activity, problem="Seems off.")
    assert to_problem(finding, itinerary).severity == "warn"


# Findings from eval run 20261203-2e5efb (seniors-haridwar, shimla-kalka, seniors-udaipur).
@pytest.mark.parametrize("problem, severity", [
    ("Ropeway stations usually involve stairs or a steep approach, unsuitable for Dad.", "warn"),
    ("Ropeway access likely requires stairs, making it unsuitable for Dad.", "warn"),
    ("The walk may include stairs and uneven terrain.", "warn"),
    ("Crowded market aisles can be difficult for Dad.", "warn"),
    ("Snow-play area is not available in May; unsuitable for the travel month.", "fail"),  # May the month
    ("The temple is on a hill with many steps and no wheelchair access.", "fail"),
    ("It is unlikely to be open: it closes from July to September.", "fail"),  # "unlikely" isn't "likely"
])
def test_a_hedged_review_finding_is_a_warning_with_its_place(problem, severity):
    finding = ReviewFinding(day=1, activity="Mall Road walk", problem=problem)
    result = to_problem(finding, state_for(draft())["itinerary"])
    assert result.severity == severity
    assert result.message == f"Day 1: 'Mall Road walk': {problem}"  # the user sees where, under "Please check"


def test_review_asks_for_concrete_facts():
    from yatra.graph.nodes.critic import REVIEW_INSTRUCTIONS
    assert "Don't guess" in REVIEW_INSTRUCTIONS


def test_failed_review_call_becomes_a_warning(fake_llm):
    def rate_limited(prompt):
        raise RuntimeError("429 tokens per minute")

    fake_llm(critic_module, structured=rate_limited)
    [problem] = critic(state_for(draft()))["critique"]
    assert (problem.severity, problem.message) == ("warn", "The sense check was unavailable this time.")


def test_best_attempt_is_kept_when_a_fix_gets_worse(fake_llm):
    fake_llm(critic_module, structured=never_called)
    earlier = state_for(draft(outbound="made-up"))  # 1 fail
    worse = state_for(draft(outbound="made-up", back="made-up"),  # 2 fails
                      best_itinerary=earlier["itinerary"], best_critique=[fail("transport", "one")])
    result = critic(worse)
    assert result["best_itinerary"] is earlier["itinerary"]


def test_a_code_fail_ranks_worse_than_a_review_fail(fake_llm):
    """Eval run 20261203-2e5efb, seniors-shimla: fix 1 removed a repeat (code fail) but got a review finding;
    with fails counted alike the tie kept the earlier plan, so the user saw the repeat."""
    finding = ReviewFinding(day=1, activity="Mall Road walk", problem="Viceregal Lodge has stairs.")
    fake_llm(critic_module, structured=lambda prompt: Review(findings=[finding]))
    earlier = state_for(draft())["itinerary"]
    fixed = state_for(draft(), best_itinerary=earlier, best_critique=[fail("repeat", "Mall Road on days 1, 2 and 5")])
    result = critic(fixed)
    assert result["best_itinerary"] is fixed["itinerary"]
    assert [p.check for p in result["best_critique"]] == ["review"]


def test_a_tie_keeps_the_later_attempt(fake_llm):
    finding = ReviewFinding(day=1, activity="Mall Road walk", problem="Too steep.")
    fake_llm(critic_module, structured=lambda prompt: Review(findings=[finding]))
    earlier = state_for(draft())["itinerary"]
    later = state_for(draft(), best_itinerary=earlier, best_critique=[fail("review", "Day 1: snow in May")])
    assert critic(later)["best_itinerary"] is later["itinerary"]  # it answered more feedback


# ---- planner_fix: one call, the saved options, the real fare ----

def test_fix_sees_problems_and_every_saved_option_and_gets_the_real_fare(fake_llm):
    prompts = []

    def switch_to_sleeper(prompt):
        prompts.append(prompt)
        return draft(outbound=SL.id, back=SL.id)

    fake_llm(planner_module, structured=switch_to_sleeper)
    state = state_for(draft(), critique=[fail("budget", "Over budget: choose cheaper transport.")], attempts=0)
    result = planner_fix(state)

    sent = prompts[0][-1].content  # the HumanMessage with the work to fix (after the trip context)
    assert "Over budget: choose cheaper transport." in sent
    assert all(option.id in sent for option in OPTIONS)
    assert result["itinerary"].outbound.fare_min_inr == SL.fare_min_inr  # the tool's fare, from the saved list
    assert result["attempts"] == 1


def test_option_ids_match_whatever_the_case():
    """Eval run 20261203-2e5efb, seniors-haridwar: the model wrote '...-3A' for '...-3a' (it sees class "3A")."""
    itinerary = build_itinerary(draft(outbound=THREE_A.id.upper(), back=f" {THREE_A.id.replace('3a', '3A')} "),
                                OPTIONS, SHIMLA, TRIP)
    assert itinerary.outbound is THREE_A and itinerary.return_trip.id == THREE_A.id


def test_the_return_leg_shows_the_return_train():
    """One curated option covers both ways; the outbound train's number is wrong for the way back."""
    with_number = THREE_A.model_copy(update={"name": "Mandovi Express (10103)", "return_name": "Mandovi Express (10104)"})
    unknown = THREE_A.model_copy(update={"name": "Kalka Mail (12311)", "return_name": "Kalka Mail"})
    for option, back in ((with_number, "Mandovi Express (10104)"), (unknown, "Kalka Mail")):
        itinerary = build_itinerary(draft(outbound=option.id, back=option.id), [option], SHIMLA, TRIP)
        assert (itinerary.outbound.name, itinerary.return_trip.name) == (option.name, back)
        assert itinerary.return_trip.fare_min_inr == option.fare_min_inr  # the same option otherwise


def test_fix_with_an_invented_id_is_dropped_again(fake_llm):
    fake_llm(planner_module, structured=lambda prompt: draft(outbound="still-made-up"))
    result = planner_fix(state_for(draft(), critique=[fail("transport", "pick one")], attempts=0))
    assert result["itinerary"].outbound is None  # the Critic will flag it again


def test_failed_fix_call_keeps_the_plan_and_finalizes(fake_llm):
    def down(prompt):
        raise RuntimeError("every provider rate-limited")

    fake_llm(planner_module, structured=down)
    result = planner_fix(state_for(draft(), critique=[fail("pace", "too many")], attempts=0))
    assert result == {"attempts": MAX_FIX_ATTEMPTS}  # no new itinerary; after_critic will finalize


# ---- finalize ----

def test_finalize_explains_an_unfixable_budget_first():
    best = state_for(draft())["itinerary"]
    problems = [fail("budget", "Even the cheapest version costs about ₹30,000.", fixable=False),
                warn("arrival_day", "Day 1 starts early.")]
    text = finalize({"best_itinerary": best, "best_critique": problems})["messages"][0].content
    assert text.startswith("This trip can't fit your budget.\nEven the cheapest version costs about ₹30,000.")
    assert text.index("If you can stretch the budget:") < text.index("Shimla: 2-day plan")
    assert text.endswith("Please check:\n- Day 1 starts early.")


# ---- the whole graph ----

def run_graph(fake_llm, request: TripRequest, planner_drafts: list, review: Review | None = None):
    """One chat turn through the real graph with fake models. Returns (state, planner structured calls)."""
    fake_llm(intake_module, structured=lambda prompt: request)
    drafts = iter(planner_drafts)
    calls = []

    def next_draft(prompt):
        calls.append(prompt)
        return next(drafts)

    # The Planner's tool loop: one train search, after which the early stop ends the loop.
    search = AIMessage("", tool_calls=[{"name": "search_trains", "args": {"origin": "Delhi", "destination": "Shimla"},
                                        "id": "1", "type": "tool_call"}])
    fake_llm(planner_module, reply=lambda prompt: search, structured=next_draft)
    fake_llm(critic_module, structured=(lambda prompt: review) if review else never_called)
    graph = build_graph(InMemorySaver(serde=CHECKPOINT_SERDE))
    state = graph.invoke({"messages": [HumanMessage("plan it")]}, {"configurable": {"thread_id": "t"}})
    return state, calls


def test_graph_fixes_an_invalid_id_from_the_saved_options(fake_llm):
    state, calls = run_graph(fake_llm, TRIP, [draft(outbound="made-up"), draft()], review=Review(findings=[]))
    assert len(calls) == 2  # the Planner's draft, then one fix
    assert state["attempts"] == 1
    replies = [m for m in state["messages"] if isinstance(m, AIMessage)]
    assert len(replies) == 1  # one reply per turn, from finalize
    assert f"₹{THREE_A.fare_min_inr:,} per person (estimated)" in replies[0].content
    assert "Please check" not in replies[0].content


def test_graph_fixes_a_repeat_under_an_impossible_budget(fake_llm):
    """impossible-leh (eval run 20261204-9f30bb): the unfixable budget used to skip the fix loop, so a repeat
    stayed in the plan shown under "If you can stretch the budget"."""
    poor = TRIP.model_copy(update={"budget_total_inr": 5_000, "days": 3})
    varied = draft(days=3)
    for day, title in zip(varied.days, ("Mall Road walk", "Jakhoo temple visit", "Christ Church visit")):
        day.activities[0].title = title
    state, calls = run_graph(fake_llm, poor, [draft(days=3), varied])
    assert len(calls) == 2  # the draft, then one fix
    assert "too poor" not in calls[1][-1].content and "over the budget" not in calls[1][-1].content  # budget isn't sent
    assert "Mall Road" in calls[1][-1].content  # the repeat is
    reply = state["messages"][-1].content
    assert reply.startswith("This trip can't fit your budget.")  # push-back still first
    assert "over the budget of ₹5,000" in reply
    assert not [p for p in state["best_critique"] if p.check == "repeat"]


@pytest.mark.parametrize("answering, noted", [("gemini", False), ("gemini-lite", True)])
def test_agents_on_flash_lite_keep_the_critic_checks_and_say_so(fake_llm, monkeypatch, answering, noted):
    """groq-first with Groq out of quota, and (for gemini-lite) Flash busy too: the last provider plans."""
    def down(error):
        def raise_it(prompt):
            raise error
        return FakeLLM(reply=raise_it, structured=raise_it)

    drafts, calls = iter([draft(outbound="made-up"), draft()]), []
    search = AIMessage("", tool_calls=[{"name": "search_trains", "args": {"origin": "Delhi", "destination": "Shimla"},
                                        "id": "1", "type": "tool_call"}])
    answers = FakeLLM(reply=lambda prompt: search, structured=lambda prompt: calls.append(prompt) or next(drafts))
    models = {"groq": down(GROQ_DOWN_ERRORS[0]), "gemini": answers}
    if answering == "gemini-lite":
        models.update({"gemini": down(GEMINI_503), "gemini-lite": answers})
    monkeypatch.setattr(planner_module, "get_models", lambda kind: models)
    fake_llm(intake_module, structured=lambda prompt: TRIP)
    fake_llm(critic_module, structured=lambda prompt: Review(findings=[]))

    state = build_graph(InMemorySaver(serde=CHECKPOINT_SERDE)).invoke(
        {"messages": [HumanMessage("plan it")]}, {"configurable": {"thread_id": "t"}})

    assert len(calls) == 2  # the Critic's code check caught the made-up train id, and the fix ran on the same chain
    assert state["itinerary"].outbound.id == THREE_A.id
    lite_note = "Made with a lighter model because our main AI is busy."  # the same line as on picks (test_gemini_path)
    assert state["itinerary"].assumptions.count(lite_note) == (1 if noted else 0)  # once, though both calls used Lite


def test_unknown_destination_after_a_plan_skips_the_critic(fake_llm):
    old = state_for(draft())
    fake_llm(intake_module, structured=lambda prompt: TRIP.model_copy(update={"destination": "Lakshadweep"}))
    fake_llm(planner_module, reply=never_called, structured=never_called)
    fake_llm(critic_module, structured=never_called)
    graph = build_graph(InMemorySaver(serde=CHECKPOINT_SERDE))
    config = {"configurable": {"thread_id": "t"}}
    graph.update_state(config, {**old, "planned_request": TRIP, "messages": [AIMessage("the Shimla plan")]})
    state = graph.invoke({"messages": [HumanMessage("Lakshadweep instead")]}, config)
    assert state["itinerary"] is None
    assert state["messages"][-1].content.startswith("I don't have data on Lakshadweep yet.")


# ---- integration test: real model, a tight budget that should need a fix ----

@pytest.mark.integration
def test_tight_budget_gets_fixed_to_a_cheaper_class(monkeypatch):
    """Run: LLM_PROVIDER=groq uv run pytest -m integration tests/test_critic_loop.py -s
    Budget sits between the sleeper and 3A totals (computed from data/, so spot-check edits can't
    break it): a 3A pick fails as fixable, and the fix should switch to SL."""
    monkeypatch.setenv("LLM_CACHE", "false")  # a cached reply reports no tokens
    request = TripRequest(origin="Delhi", destination="Shimla", days=3, group_size=4, transport="train",
                          members=[Member(label="Dad", age_group="senior", mobility="limited")])
    sleeper_total = build_itinerary(draft(SL.id, SL.id, 3), OPTIONS, SHIMLA, request).cost.total_min_inr
    three_a_total = build_itinerary(draft(THREE_A.id, THREE_A.id, 3), OPTIONS, SHIMLA, request).cost.total_min_inr
    budget = (sleeper_total + three_a_total) // 2
    message = f"Delhi se Shimla, 3 din, 4 log, Dad can't walk much, train se, total budget {budget} rupees"

    graph = build_graph(InMemorySaver(serde=CHECKPOINT_SERDE))
    with get_usage_metadata_callback() as usage:  # adds up every model call in the turn
        state = graph.invoke({"messages": [HumanMessage(message)]}, {"configurable": {"thread_id": "tight-budget"}})
    print(f"Budget {budget}: SL plan {sleeper_total}, 3A plan {three_a_total}")
    print(state["messages"][-1].content)
    print(f"attempts: {state.get('attempts')}, open problems: {[p.message for p in state.get('best_critique', [])]}")
    for model, counts in usage.usage_metadata.items():
        print(f"{model}: {counts['input_tokens']} in, {counts['output_tokens']} out")
    print(f"Total for the turn: {sum(c['total_tokens'] for c in usage.usage_metadata.values())} tokens")

    assert state["request"].budget_total_inr == budget, "Intake should extract the budget"
    best = state["best_itinerary"]
    assert best is not None
    assert best.cost.total_min_inr <= budget, "the final plan should fit the budget"


@pytest.mark.integration
def test_real_fix_loop_switches_an_over_budget_3a_draft_to_sl(monkeypatch):
    """Run: LLM_PROVIDER=groq uv run pytest -m integration tests/test_critic_loop.py -s -k real_fix_loop
    Intake and the Planner are faked (the Planner's first draft picks 3A, over budget); the critic,
    planner_fix, the second critic pass (with the Flash-Lite review) and finalize are real."""
    monkeypatch.setenv("LLM_CACHE", "false")  # a cached reply reports no tokens
    request = TripRequest(origin="Delhi", destination="Shimla", days=3, group_size=4, transport="train",
                          members=[Member(label="Dad", age_group="senior", mobility="limited")])
    sleeper_total = build_itinerary(draft(SL.id, SL.id, 3), OPTIONS, SHIMLA, request).cost.total_min_inr
    three_a_total = build_itinerary(draft(THREE_A.id, THREE_A.id, 3), OPTIONS, SHIMLA, request).cost.total_min_inr
    request = request.model_copy(update={"budget_total_inr": (sleeper_total + three_a_total) // 2})
    first = build_itinerary(draft(THREE_A.id, THREE_A.id, 3), OPTIONS, SHIMLA, request)

    def fake_planner(state):
        return {"itinerary": first, "transport_options": OPTIONS, "planned_request": request, **FRESH_CRITIQUE}

    # build_graph looks these names up in its own module when it runs, so patch them there.
    monkeypatch.setattr(build_module, "intake", lambda state: {"request": request})
    monkeypatch.setattr(build_module, "planner", fake_planner)

    graph = build_graph(InMemorySaver(serde=CHECKPOINT_SERDE))
    with get_usage_metadata_callback() as usage:  # adds up every model call in the turn
        state = graph.invoke({"messages": [HumanMessage("plan it")]}, {"configurable": {"thread_id": "fix-loop"}})

    print(f"Budget {request.budget_total_inr}: SL plan {sleeper_total}, 3A plan {three_a_total}")
    print("---- first draft (faked Planner) ----\n" + format_itinerary(first))
    print("---- fixed draft (real planner_fix) ----\n" + format_itinerary(state["itinerary"]))
    print(f"attempts: {state['attempts']}; second Critic pass: {[(p.severity, p.message) for p in state['critique']]}")
    for model, counts in usage.usage_metadata.items():
        print(f"{model}: {counts['input_tokens']} in, {counts['output_tokens']} out")
    print(f"Total for the loop: {sum(c['total_tokens'] for c in usage.usage_metadata.values())} tokens")

    assert state["attempts"] == 1
    fixed = state["itinerary"]
    assert fixed.outbound is not None and fixed.outbound.travel_class == "SL"
    assert fixed.return_trip is not None and fixed.return_trip.travel_class == "SL"
    assert [p for p in state["critique"] if p.severity == "fail"] == []  # the second pass, incl. the review


@pytest.mark.integration
def test_family_needs_end_to_end(monkeypatch):
    """Run: LLM_PROVIDER=groq uv run pytest -m integration tests/test_critic_loop.py -s -k family_needs
    Real Intake, Planner, Critic (code checks + review) and fix loop. The budget is generous so only
    group needs are under test: the kept plan has no coverage or mobility fail, and notes cover veg food."""
    monkeypatch.setenv("LLM_CACHE", "false")
    message = ("Delhi se Shimla, 5 din, train se, total budget 1,50,000. Me, my wife, our 8 year old son "
               "and Dad who can't walk much. All veg.")
    graph = build_graph(InMemorySaver(serde=CHECKPOINT_SERDE))
    state = graph.invoke({"messages": [HumanMessage(message)]}, {"configurable": {"thread_id": "family-needs"}})
    print(state["messages"][-1].content)
    print(f"attempts: {state.get('attempts')}, open problems: {[p.message for p in state.get('best_critique', [])]}")

    assert any(m.mobility == "limited" for m in state["request"].members), "Intake should mark Dad"
    best = state["best_itinerary"]
    assert best is not None
    group_fails = [p for p in state["best_critique"] if p.severity == "fail" and p.check in ("coverage", "mobility")]
    assert group_fails == []
    assert "veg" in (best.notes or "").lower(), "notes should say where the veg members can eat"


def test_a_repeated_place_goes_back_to_the_fix_call():
    """repeat is a fixable fail (DESIGN: fail on our own rules), so it reaches planner_fix."""
    assert critic_module.after_critic({"critique": [fail("repeat", "'Mall Road' is on days 2 and 3."), warn("x", "y")],
                                       "attempts": 0}) == "fix"
