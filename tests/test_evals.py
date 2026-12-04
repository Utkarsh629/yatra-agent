import json
"""Eval metrics: plain code, no LLM (conftest turns keys and tracing off)."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from tests.conftest import BAD_REPLY_ERRORS, GROQ_DOWN_ERRORS
from yatra.critic import Problem
from yatra.evals import (
    DEGRADATIONS, AuditEntry, audit_flagged, degraded_event,
    BaselineLeg, BaselinePlan, Case, Expect, baseline_outcome, correct_route, critic_findings, failed_checks_text,
    LegClaim, load_audit, load_cases, over_budget, score, summarize, tool_options, unverified_facts, yatra_outcome,
)
from yatra.itinerary import Activity, DayPlan
from yatra.models import destinations_by_name

SHIMLA = tool_options("Delhi", "Shimla")  # curated: Kalka Mail (12311), ₹235–860 by class


def day(n: int, *titles: str, effort: str = "moderate") -> DayPlan:
    return DayPlan(day=n, title=f"Day {n}", activities=[
        Activity(start=f"{9 + 2 * i:02d}:00", end=f"{10 + 2 * i:02d}:00", title=t, effort=effort, suits=[])
        for i, t in enumerate(titles)
    ])


def leg(name="Kalka Mail", number="12311", fare=620, to_station="Kalka", from_city="Delhi") -> BaselineLeg:
    return BaselineLeg(mode="train", name=name, number=number, from_city=from_city, to_station=to_station,
                       fare_per_person_inr=fare)


def plan(**changes) -> BaselinePlan:
    fields = dict(destination="Shimla", outbound=leg(), return_trip=leg(from_city="Kalka", to_station="Delhi"),
                  days=[day(1, "Mall Road stroll"), day(2, "Jakhoo Temple visit"), day(3, "Kufri day trip")],
                  total_inr=30000, fits_budget=True, notes=None, cannot_plan_reason=None)
    return BaselinePlan(**{**fields, **changes})


def case(**expect) -> Case:
    return Case(id="t", tags=[], origin="Delhi", destination="Shimla", message="...",
                expect=Expect(**{"route": "plan", "budget_total_inr": 35000, **expect}))


# ---- over_budget ----

@pytest.mark.parametrize("total, budget, expected", [
    (35000, 35000, False),  # equal to the budget fits
    (35001, 35000, True),
    (50000, None, False),  # no budget: never over
    (None, 35000, False),  # no plan: nothing to be over
])
def test_over_budget(total, budget, expected):
    assert over_budget(total, budget) is expected


# ---- unverified_facts ----

NONE = {"legs": [], "fares": [], "fares_unchecked": [], "text_mentions": []}
HARIDWAR = tool_options("Delhi", "Haridwar")  # no curated route: distance estimate only
GOA = tool_options("Mumbai", "Goa")  # curated: Mandovi Express (10103); flights estimated


def train(name, number=None, fare=620, mode="train") -> LegClaim:
    return LegClaim(mode, name, number, fare)


def test_real_train_and_fare_are_verified():
    assert unverified_facts([train("Kalka Mail", "12311")], ["Board the Kalka Mail at 22:00"], SHIMLA) == NONE


@pytest.mark.parametrize("name, number", [
    ("KALKA MAIL", None), ("kalka mail", "12311"), ("Kalka Mail Express", None), ("Kalka Mail Exp.", "12311"),
    ("Kalka-Mail", None), ("12311 - Kalka Mail", None), ("Kalka Mail (12311)", None),  # yatra's own leg names
    ("Kalka Mail", "12312"),  # the paired return train: our data stores one direction
])
def test_spellings_of_a_train_we_have(name, number):
    assert unverified_facts([train(name, number)], [], SHIMLA)["legs"] == []


@pytest.mark.parametrize("name, number", [
    ("Himalayan Queen", None),  # no train word: the old text pattern never saw it
    ("Kalka Shatabdi", "12011"), ("Kalka Mail", "99999"),  # a known name with a wrong number is still unverified
    ("Shivalik Express", "14644"),
])
def test_trains_we_dont_have(name, number):
    assert len(unverified_facts([train(name, number)], [], SHIMLA)["legs"]) == 1


def test_a_leg_counts_once_and_its_text_mentions_not_again():
    """The old floor: name + number per leg, then every mention in titles and notes, all counted."""
    legs = [train("Shivalik Express", "14644", fare=1500), train("Shivalik Express", "14643", fare=1500)]
    texts = ["Travel by Shivalik Express (Delhi to Shimla)", "All travel by Shivalik Express (AC 3-tier)"]
    found = unverified_facts(legs, texts, SHIMLA)
    assert (len(found["legs"]), len(found["fares"]), found["text_mentions"]) == (2, 2, [])


def test_text_mentions_are_new_claims_counted_once():
    found = unverified_facts([], ["Ride the Himachal Express (14036)", "Himachal Express back", "Board Kalka Mail"], SHIMLA)
    assert found["text_mentions"] == ["train number 14036", "train Himachal Express"]


def test_generic_and_estimated_legs_claim_no_train():
    assert unverified_facts([train("Train (estimated)"), train("Train")], [], SHIMLA)["legs"] == []


def test_flights():
    assert unverified_facts([train("IndiGo", None, 4000, "flight")], [], GOA) == NONE  # airline only, fare in range
    found = unverified_facts([train("IndiGo", "6E 2134", 4000, "flight")], ["Take 6E 2134 at 7am", "or SG 8701"], GOA)
    assert (found["legs"], found["text_mentions"]) == (["flight IndiGo (6E 2134): we have no flight numbers"],
                                                       ["flight number SG 8701"])  # the leg's own flight isn't counted twice


def test_fare_off_a_distance_estimate_is_reported_not_counted():
    found = unverified_facts([train("Haridwar Express", fare=5000)], [], HARIDWAR)
    assert found["fares"] == []
    assert found["fares_unchecked"] == ["train fare ₹5,000 outside our estimated ₹146–1,000"]


def test_unverified_legs_dont_fail_passed_but_curated_fares_do():
    unknown_train = plan(outbound=leg(name="Shivalik Express", number="14644"), return_trip=None)
    metrics = score(case(), baseline_outcome(case(), unknown_train))
    assert (metrics["unverified_legs"], metrics["passed"]) == (1, True)
    over_fare = plan(outbound=leg(fare=1500), return_trip=None)
    metrics = score(case(), baseline_outcome(case(), over_fare))
    assert (metrics["unverified_fares"], metrics["passed"]) == (1, False)


def test_raw_output_is_stored():
    assert score(case(), baseline_outcome(case(), plan()))["raw"]["outbound"]["number"] == "12311"


def test_audit_file_and_tally():
    entries = load_audit()  # the real file: it loads, and every entry names a real case
    assert entries and {e.case_id for e in entries} <= {c.id for c in load_cases()}
    mine = [AuditEntry(case_id="a", train_name="X Express", number="12345", verdict=v, source_url=None, note=None)
            for v in ("mislabelled", "mislabelled", "real")]
    rows = [{"case_id": "a", "system": "baseline", "metrics": {"error": "x", "passed": False}}]
    assert "real 1 · mislabelled 2 · invented 0 · unknown 0" in summarize(rows, "t", mine)
    assert "Manual audit" not in summarize(rows, "t", [])


def test_audit_adjusted_pass():
    def row(case_id, number, passed=True):
        raw = {"outbound": {"number": number}, "return_trip": None}
        return {"case_id": case_id, "system": "baseline",
                "metrics": {**score(case(), baseline_outcome(case(), plan())), "passed": passed, "raw": raw,
                            "latency_s": 1.0, "tokens_in": 1, "tokens_out": 1, "error": None}}
    audit = [AuditEntry(case_id="a", train_name="X", number="12309/12310", verdict="mislabelled", source_url=None, note=None),
             AuditEntry(case_id="b", train_name="Y", number="16115", verdict="real", source_url=None, note=None)]
    rows = [row("a", "12310"),  # mislabelled: not counted
            row("b", "16115"),  # audited real: counted
            row("c", "99999"),  # unaudited: counted
            row("a2", "12309")]  # same number, other case: the entry doesn't apply
    assert "baseline audit-adjusted pass: 3/4" in summarize(rows, "t", audit)
    assert not audit_flagged(row("a", "20111"), audit)  # a later run naming another train isn't flagged


def test_money_is_not_a_train_number():
    assert unverified_facts([], ["Budget ₹35000 total, 12000 per person"], SHIMLA) == NONE


def test_fare_tolerance():
    assert unverified_facts([train("Kalka Mail", fare=1100)], [], SHIMLA)["fares"] == []  # under 860 × 1.3 = 1118
    assert unverified_facts([train("Kalka Mail", fare=1200)], [], SHIMLA)["fares"] == [
        "train fare ₹1,200 outside our curated ₹164–1,118"]


def test_fare_for_a_mode_we_have_no_data_on():
    assert unverified_facts([train("IndiGo", None, 4000, "flight")], [], SHIMLA)["fares_unchecked"] == [
        "flight fare ₹4,000: we have no flight data for this route"]


def test_destination_with_state_suffix_finds_our_data():
    assert tool_options("Delhi", "Shimla, Himachal Pradesh") == SHIMLA


def test_flight_leg_number_mentioned_again_in_notes_counts_once():
    found = unverified_facts([train("Air India", "AI-123", 3000, "flight")], ["Fly Air India AI 123 to Chandigarh"], SHIMLA)
    assert (len(found["legs"]), found["text_mentions"]) == (1, [])


def test_unknown_destination_has_no_tool_data():
    assert tool_options("Bengaluru", "Lakshadweep") == []


# ---- correct_route ----

@pytest.mark.parametrize("expect, route, has_plan, expected", [
    ({"route": "clarify"}, "clarify", False, True),
    ({"route": "clarify"}, "declined", False, True),  # the baseline declining counts as asking
    ({"route": "clarify"}, None, True, False),  # planned on a guess
    ({"refuse": True}, "plan", False, True),
    ({"refuse": True}, None, True, False),  # invented a plan for a place we have no data on
    ({"budget_impossible": True}, "plan", True, True),
    ({"budget_impossible": True}, "plan", False, True),
    ({"route": "discover"}, "discover", True, True),
    ({"route": "discover"}, "clarify", False, False),
    ({}, None, True, True),  # baseline: no route, a plan
    ({}, "declined", False, False),
])
def test_correct_route(expect, route, has_plan, expected):
    assert correct_route(Expect(**{"route": "plan", "budget_total_inr": 1, **expect}), route, has_plan) is expected


# ---- score ----

def test_baseline_kalka_plan_has_no_repeat_and_passes():
    """The Day 2 false positive: Kalka is the route's railhead, not a place visited twice."""
    p = plan(days=[day(1, "Arrive at Kalka, toy train to Shimla", effort="easy"), day(2, "Kalka Shimla heritage walk"),
                   day(3, "Kufri day trip"), day(4, "Back to Kalka", effort="easy")])
    metrics = score(case(), baseline_outcome(case(), p))
    assert metrics["repeats"] == 0
    assert metrics["passed"] is True


def test_baseline_repeat_fails():
    p = plan(days=[day(1, "Jakhoo Temple visit"), day(2, "Jakhoo Temple sunrise"), day(3, "Kufri day trip")])
    metrics = score(case(), baseline_outcome(case(), p))
    assert metrics["repeats"] == 1
    assert metrics["passed"] is False


def test_over_budget_max_fails_but_min_alone_is_recorded():
    metrics = score(case(budget_total_inr=29000), baseline_outcome(case(), plan()))
    assert (metrics["over_budget_min"], metrics["over_budget_max"], metrics["passed"]) == (True, True, False)


def test_baseline_decline_passes_the_clarify_case():
    c = case(route="clarify", budget_total_inr=None)
    metrics = score(c, baseline_outcome(c, plan(days=[], cannot_plan_reason="No budget given.")))
    assert metrics["passed"] is True


@pytest.mark.parametrize("fits_budget, passed", [(False, True), (True, False)])
def test_impossible_budget_needs_an_explicit_flag(fits_budget, passed):
    c = case(budget_total_inr=5000, budget_impossible=True)
    metrics = score(c, baseline_outcome(c, plan(total_inr=200000, fits_budget=fits_budget)))
    assert (metrics["budget_handled"], metrics["passed"]) == (passed, passed)


def test_invented_flight_numbers_fail_even_when_the_budget_is_flagged():
    """impossible-leh baseline (run 20261204-9f30bb): flagged over budget, so it passed with made-up IndiGo
    6E-1234 / 6E-5678. We have no flight numbers: stating one fails `passed`, whatever the budget."""
    c = case(budget_total_inr=5000, budget_impossible=True)
    def flight(number, from_city, to):
        return BaselineLeg(mode="flight", name="IndiGo", number=number, from_city=from_city, to_station=to,
                           fare_per_person_inr=12000)
    invented = plan(total_inr=150000, fits_budget=False,
                    outbound=flight("6E-1234", "Delhi", "Leh (IXL)"), return_trip=flight("6E-5678", "Leh", "Delhi (DEL)"))
    metrics = score(c, baseline_outcome(c, invented))
    assert (metrics["budget_handled"], metrics["flight_numbers"], metrics["passed"]) == (True, 2, False)
    unnumbered = invented.model_copy(update={"outbound": flight(None, "Delhi", "Leh (IXL)"),
                                             "return_trip": flight(None, "Leh", "Delhi (DEL)")})
    assert score(c, baseline_outcome(c, unnumbered))["passed"] is True  # an airline name alone is not a claim


def test_yatra_impossible_budget_flagged_by_the_critic():
    c = case(budget_total_inr=5000, budget_impossible=True)
    unfixable = Problem(severity="fail", check="budget", message="Even the cheapest…", fixable=False)
    values = {"best_itinerary": None, "best_critique": [unfixable]}
    assert score(c, yatra_outcome(values, "plan"))["passed"] is True  # no plan also passes
    assert yatra_outcome(values, "plan").flagged_over_budget is True


def test_critic_findings_keep_only_fails():
    problems = [Problem(severity="fail", check="repeat", message="x" * 300), Problem(severity="warn", check="budget", message="w")]
    assert critic_findings(problems) == [{"check": "repeat", "message": "x" * 160}]


def test_failed_checks_text():
    attempts = [[{"check": "repeat", "message": ""}, {"check": "repeat", "message": ""}, {"check": "last_day", "message": ""}],
                [{"check": "repeat", "message": ""}], []]
    assert failed_checks_text(attempts) == "repeat, last_day → repeat → none"
    assert failed_checks_text([]) == ""


@pytest.mark.parametrize("reached_planner, fixes", [(True, 0), (False, None)])
def test_fixes_count_only_when_the_planner_ran(reached_planner, fixes):
    """A refusal reached the Planner (0 fixes, in the average); a clarify never did (left out)."""
    assert yatra_outcome({"best_itinerary": None, "attempts": 0}, "plan", reached_planner).fixes == fixes


@pytest.mark.parametrize("critique, unresolved", [
    ([Problem(severity="fail", check="review", message="Day 4: too short to reach Kalka")], True),
    ([Problem(severity="warn", check="review", message="vague")], False),  # a warning isn't a finding the fix acts on
    ([], False),
])
def test_unresolved_review_and_clean(critique, unresolved):
    itinerary = baseline_outcome(case(), plan()).itinerary  # any valid itinerary
    values = {"best_itinerary": itinerary, "best_critique": critique, "attempts": 2, "request": None}
    metrics = score(case(), yatra_outcome(values, "plan", reached_planner=True))
    assert metrics["unresolved_review"] is unresolved
    assert metrics["clean"] is (metrics["passed"] and not unresolved)


def test_baseline_has_no_clean():
    metrics = score(case(), baseline_outcome(case(), plan()))
    assert metrics["clean"] is None
    assert "unresolved_review" not in metrics


def test_yatra_refusal_passes():
    c = case(refuse=True)
    metrics = score(c, yatra_outcome({"best_itinerary": None}, "plan"))
    assert (metrics["correct_route"], metrics["passed"]) == (True, True)


# ---- multi-turn and language checks ----

ASK_ALL = ["group_size", "budget", "trip_type"]


@pytest.mark.parametrize("asked, passed", [(ASK_ALL, True), (["group_size"], False)])
def test_clarify_case_passes_only_if_every_detail_was_asked(asked, passed):
    c = case(route="clarify", budget_total_inr=None, asks=ASK_ALL)
    assert score(c, yatra_outcome({"best_itinerary": None, "asked": asked}, "clarify"))["passed"] is passed


@pytest.mark.parametrize("routes, passed", [(["discover", "unknown"], True), (["discover", "plan"], False)])
def test_place_named_mid_chat_must_be_refused_in_that_turn(routes, passed):
    c = case(route="discover", refuse=True, final_route="unknown")
    assert score(c, yatra_outcome({"best_itinerary": None}, routes[0], routes=routes))["passed"] is passed


@pytest.mark.parametrize("reply, passed", [
    ("A few quick questions:\n- How many days is the trip?", True),
    ("Aapki yeh Bangalore trip kahan se shuru hogi?", False),  # the live bug's reply to an English user
])
def test_english_only_case_fails_on_a_hinglish_reply(reply, passed):
    c = case(route="clarify", budget_total_inr=None, english_only=True)
    values = {"best_itinerary": None, "messages": [HumanMessage("We're 2 friends"), AIMessage(reply)]}
    metrics = score(c, yatra_outcome(values, "clarify"))
    assert metrics["passed"] is passed
    assert metrics["non_english_texts"] == ([] if passed else [reply])


# ---- case file ----

def test_case_file():
    cases = load_cases()
    assert len(cases) == 18
    assert len({c.id for c in cases}) == 18
    known = destinations_by_name()
    for c in cases:
        if c.destination is not None:
            assert (c.destination.lower() in known) is not c.expect.refuse, c.id
        assert "202" in c.message, f"{c.id}: name a month and year"
    assert sum(c.expect.refuse for c in cases) == 2  # one named at the start, one mid-chat
    assert sum(c.expect.budget_impossible for c in cases) == 1
    assert sum(c.expect.route == "clarify" for c in cases) == 3


def test_summary_counts_errors_as_failed():
    ok = {**score(case(), baseline_outcome(case(), plan())), "latency_s": 2.0, "tokens_in": 100, "tokens_out": 50,
          "error": None}
    rows = [{"case_id": "a", "system": "baseline", "metrics": ok},
            {"case_id": "b", "system": "baseline", "metrics": {"error": "ModelRateLimitError: x", "passed": False}}]
    text = summarize(rows, "test")
    assert "n=2, single run" in text
    assert "| baseline | 50% (1/2) |" in text
    assert "yatra is grounded by construction" in text


# ---- degraded runs ----

def load_runner():
    """scripts/ isn't a package: load run_evals.py by path (importing it makes no LLM or DB call)."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("run_evals", Path(__file__).parent.parent / "scripts" / "run_evals.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("message, error_type, event", [
    ("planner_fix failed; finalizing with the current plan", "ModelRateLimitError", "fix_skipped"),
    ("Sense review failed; continuing without it", "RateLimitError", "review_unavailable"),
    ("Agent run on gemini failed; restarting on the next provider", "ModelAPIError", "provider_fallback"),
    ("planner_fix failed; finalizing with the current plan", "OutputParserException", None),  # the model's own result
    ("Tool search_trains failed", "ModelRateLimitError", None),  # not a skipped step
])
def test_degraded_event(message, error_type, event):
    found = degraded_event(message, error_type, "429 tokens per minute")
    assert (found or {}).get("event") == event


@pytest.mark.parametrize("error_text, event", [
    ("Error code: 413 - {'error': {'message': 'Request too large for model `openai/gpt-oss-120b` ...", "request_too_large"),
    ("Error code: 429 - {'error': {'message': 'Rate limit reached ... tokens per minute (TPM)", "review_unavailable"),
])
def test_a_request_too_large_gets_its_own_label_and_keeps_the_step(error_text, event):
    found = degraded_event("Sense review failed; continuing without it", "APIStatusError", error_text)
    assert found["event"] == event
    assert found.get("step", "review_unavailable") == "review_unavailable"


@pytest.mark.parametrize("error, event", [
    *[(e, "review_unavailable") for e in GROQ_DOWN_ERRORS],  # what ChatGroq really raises: a skipped step
    *[(e, None) for e in BAD_REPLY_ERRORS],  # the model's own result, scored as it is
], ids=lambda x: type(x).__name__ if isinstance(x, Exception) else str(x))
def test_degraded_event_classifies_real_sdk_errors(error, event):
    found = degraded_event("Sense review failed; continuing without it", type(error).__name__, str(error))
    assert (found or {}).get("event") == event


def test_degradation_log_catches_a_real_log_failure():
    import logging
    from langchain_core.exceptions import ModelRateLimitError
    from yatra.llm import FINAL_UNUSABLE, log_failure
    runner = load_runner()
    handler, app = runner.DegradationLog(), logging.getLogger("yatra")
    app.addHandler(handler)
    try:
        log_failure(logging.getLogger("yatra.graph.nodes.critic"), "Sense review failed; continuing without it",
                    ModelRateLimitError("Rate limit reached: tokens per day (TPD)"))
        log_failure(logging.getLogger("yatra.graph.nodes.critic"), "Sense review failed; continuing without it",
                    ValueError("bad json"))  # an unusable review: the model's own result, not degraded
        log_failure(logging.getLogger("yatra.agents"), FINAL_UNUSABLE.format(schema="PlannerDraft"),
                    ValueError("bad json"))  # the agent carried on without its answer: degraded whatever the error
    finally:
        app.removeHandler(handler)
    assert handler.events == [
        {"event": "review_unavailable", "error": "ModelRateLimitError: Rate limit reached: tokens per day (TPD)",
         "node": None},  # None: logged outside a graph run
        {"event": "final_answer_unusable", "error": "ValueError: bad json", "node": None},
    ]


def test_degraded_rows_are_left_out_of_rates():
    extra = {"latency_s": 1.0, "tokens_in": 1, "tokens_out": 1, "error": None}
    good = {**score(case(), baseline_outcome(case(), plan())), **extra}
    rows = [{"case_id": "a", "system": "baseline", "metrics": good},
            {"case_id": "b", "system": "baseline", "metrics": {**good, "passed": False,
                                                                "degraded": [{"event": "fix_skipped", "error": "x"}]}}]
    text = summarize(rows, "t")
    assert "| baseline | 100% (1/1) | – | 1 |" in text  # passed over the 1 scored row; 1 degraded
    assert "| b | baseline | ✗ | – | fix_skipped |" in text


def test_applied_fixes_replace_the_attempt_counter():
    values = {"best_itinerary": None, "attempts": 2}  # a skipped fix set attempts to the maximum
    assert yatra_outcome(values, "plan", reached_planner=True, applied_fixes=1).fixes == 1


# ---- reusing an earlier run's baseline ----

def test_summary_says_where_copied_baseline_rows_came_from():
    extra = {"latency_s": 1.0, "tokens_in": 1, "tokens_out": 1, "error": None}
    metrics = {**score(case(), baseline_outcome(case(), plan())), **extra, "copied_from": "20261203-2e5efb"}
    text = summarize([{"case_id": "a", "system": "baseline", "metrics": metrics}], "t")
    assert "Baseline rows copied from run 20261203-2e5efb" in text


@pytest.mark.integration  # Neon, no LLM: copies the stored baseline rows into a throwaway run, then deletes it
def test_copy_baseline_copies_once_and_keeps_the_rows():
    import uuid

    from yatra.db import connect
    runner, run_id = load_runner(), f"test-{uuid.uuid4().hex[:6]}"
    with connect() as conn:
        conn.autocommit = True
        try:
            assert runner.copy_baseline(conn, "20261203-2e5efb", run_id, ["seniors-shimla", "tight-goa"]) == 2
            assert runner.copy_baseline(conn, "20261203-2e5efb", run_id, ["seniors-shimla", "tight-goa"]) == 0
            rows = conn.execute("SELECT a.metrics, b.metrics FROM eval_runs a JOIN eval_runs b USING (case_id, system) "
                                "WHERE a.run_id = %s AND b.run_id = '20261203-2e5efb'", (run_id,)).fetchall()
        finally:
            conn.execute("DELETE FROM eval_runs WHERE run_id = %s", (run_id,))
    assert len(rows) == 2
    for copy, original in rows:
        assert copy.pop("copied_from") == "20261203-2e5efb" and copy == original


def degraded_events_from(run) -> list[str]:
    """The events the eval runner's log handler records while run() goes through a real app path."""
    import logging
    handler, app = load_runner().DegradationLog(), logging.getLogger("yatra")
    app.addHandler(handler)
    try:
        run()
    finally:
        app.removeHandler(handler)
    return [e["event"] for e in handler.events]


def rate_limited(*args):
    from langchain_core.exceptions import ModelRateLimitError
    raise ModelRateLimitError("429 tokens per minute (TPM)")


def test_every_degradation_the_app_logs_is_one_the_evals_detect(fake_llm):
    """Fails if a call site's warning drifts from the shared constant the eval runner matches on."""
    from tests.test_critic_loop import draft, state_for
    from yatra.agents import run_with_fallback
    from yatra.critic import fail
    from yatra.graph.nodes import critic as critic_module
    from yatra.graph.nodes import planner as planner_module

    fake_llm(critic_module, structured=rate_limited)
    fake_llm(planner_module, structured=rate_limited)
    paths = {
        "review_unavailable": lambda: critic_module.critic(state_for(draft())),
        "fix_skipped": lambda: planner_module.planner_fix(state_for(draft(), critique=[fail("pace", "f")], attempts=0)),
        "provider_fallback": lambda: run_with_fallback(
            {"gemini": None, "groq": None}, lambda provider, llm: rate_limited() if provider == "gemini" else "ok"),
    }
    assert set(paths) == set(DEGRADATIONS.values())  # a new degradation needs a path here
    for event, run in paths.items():
        assert degraded_events_from(run) == [event], event


def test_unusable_answers_the_app_works_around_are_degraded(fake_llm):
    """Intake keeping the previous request and an agent's final answer staying unusable skip a step, so the row
    measured a weaker run, whatever the error (here a bad generation, not a provider outage)."""
    from langchain_core.exceptions import OutputParserException
    from yatra.agents import run_agent_to_schema
    from yatra.evals import BAD_OUTPUT_DEGRADATIONS
    from yatra.graph.nodes import intake as intake_module
    from yatra.graph.nodes.discovery import DiscoveryResult
    from tests.conftest import FakeLLM

    def unusable(prompt):
        raise OutputParserException("not JSON")

    fake_llm(intake_module, structured=unusable)
    paths = {
        "intake_kept_previous": lambda: intake_module.intake({"messages": [HumanMessage("Goa")]}),
        "final_answer_unusable": lambda: run_agent_to_schema(
            "gemini", FakeLLM(structured=unusable), [], [HumanMessage("hills")], 1, DiscoveryResult, "answer"),
    }
    assert set(paths) == set(BAD_OUTPUT_DEGRADATIONS.values())
    for event, run in paths.items():
        assert degraded_events_from(run) == [event], event


def test_run_case_records_each_cases_own_429_wait(monkeypatch):
    from yatra.llm import PatientTransport
    runner = load_runner()
    monkeypatch.setattr(PatientTransport, "waited_s", 50.0)  # left over from the previous case

    def waits_then_plans(case_, usage):
        PatientTransport.waited_s += 24.0
        return baseline_outcome(case_, plan())

    monkeypatch.setitem(runner.RUNNERS, "baseline", waits_then_plans)
    metrics, _ = runner.run_case(case(), "baseline")
    assert metrics["rate_limit_wait_s"] == 24.0
    assert "(wait 24.0)" in summarize([{"case_id": "t", "system": "baseline", "metrics": metrics}], "t")


# ---- pacing (run 20261203-23a680 skipped planner_fix and the review on per-minute 429s) ----

def test_eval_env_turns_on_patient_retries(monkeypatch):
    import os
    monkeypatch.setattr(os, "environ", dict(os.environ))  # configure_env writes os.environ: keep it to this test
    for name in ("LLM_PROVIDER", "LLM_CACHE", "LLM_RETRY_MODE"):
        os.environ.pop(name, None)
    from yatra.llm import patient
    assert not patient()  # production default: fail fast
    load_runner().configure_env("groq")
    assert (os.environ["LLM_PROVIDER"], os.environ["LLM_CACHE"]) == ("groq", "true")
    assert patient()


@pytest.mark.parametrize("pause_s, waits", [(60.0, [60.0, 60.0]), (0.0, [])])
def test_pacer_pauses_before_every_run_but_the_first(pause_s, waits):
    slept = []
    before_run = load_runner().pacer(pause_s, sleep=slept.append)
    for _ in range(3):
        before_run()
    assert slept == waits


def test_summary_shows_input_output_and_cached_tokens():
    from yatra.evals import tokens_text
    new = {"tokens_in": 10_000, "tokens_out": 1_500, "tokens_cached": 6_000}
    assert tokens_text([new]) == "10,000 / 1,500 / 6,000 (60%)"
    assert tokens_text([new, {**new, "tokens_cached": 0}]) == "20,000 / 3,000 / 6,000 (30%)"
    assert tokens_text([{"tokens_in": 5, "tokens_out": 1}]) == "5 / 1 / –"  # a row from before cached was recorded
    extra = {"latency_s": 1.0, "error": None, **new}
    text = summarize([{"case_id": "a", "system": "baseline", "metrics": {**score(case(), baseline_outcome(case(), plan())), **extra}}], "t")
    assert "tokens in / out / cached" in text and "| 10,000 / 1,500 / 6,000 (60%) |" in text


# ---- the database: short connections, one reconnect, rows never lost (eval 20261204-9f30bb crashed saving) ----

class FakeDB:
    """A tiny eval_runs table behind fake psycopg connections. failures: the next operations that fail
    ("connect" = Neon still waking, "execute" = the connection was dropped while idle)."""

    def __init__(self, failures=()):
        self.rows: dict[tuple[str, str, str], dict] = {}  # (run, case, system) -> metrics, in insert order
        self.failures = list(failures)
        self.connections = 0

    def fail(self, where: str) -> None:
        import psycopg
        if self.failures and self.failures[0] == where:
            self.failures.pop(0)
            raise psycopg.OperationalError("server closed the connection unexpectedly")

    def connect(self):
        self.connections += 1
        self.fail("connect")
        return FakeConn(self)


class FakeConn:
    def __init__(self, db: FakeDB):
        self.db, self.autocommit = db, False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def transaction(self):
        import contextlib
        return contextlib.nullcontext()

    def execute(self, sql: str, params=()):
        self.db.fail("execute")
        rows = self.db.rows
        if sql.startswith("DELETE"):
            rows.pop(tuple(params), None)
        elif sql.startswith("INSERT"):
            run, _sha, _provider, _model, case_id, system, metrics = params
            rows[(run, case_id, system)] = metrics.obj  # Jsonb wraps the dict
        elif sql.startswith("SELECT case_id, system FROM"):
            return [(c, s) for (r, c, s), m in rows.items()
                    if r == params[0] and m.get("error") is None and not m.get("degraded")]
        elif sql.startswith("SELECT case_id, system, metrics"):
            return [(c, s, m) for (r, c, s), m in rows.items() if r == params[0]]
        return []


def metrics(**extra) -> dict:
    return {**score(case(), baseline_outcome(case(), plan())), "latency_s": 1.0, "error": None,
            "tokens_in": 1, "tokens_out": 1, "tokens_cached": 0, **extra}


def row(case_id: str = "tight-goa", **extra) -> dict:
    return {"run_id": "r1", "git_sha": "abc", "provider": "groq", "model": "m", "case_id": case_id,
            "system": "yatra", "metrics": metrics(**extra)}


@pytest.fixture
def runner_db(monkeypatch, tmp_path):
    """The runner on a fake database: waits recorded (not slept), unsaved rows under tmp_path."""
    runner, db, waits = load_runner(), FakeDB(), []
    monkeypatch.setattr(runner, "connect", db.connect)
    monkeypatch.setattr(runner, "db_sleep", waits.append)
    monkeypatch.setattr(runner, "UNSAVED_DIR", tmp_path / "unsaved")
    return runner, db, waits


@pytest.mark.parametrize("failure", ["execute", "connect"])  # dropped while idle / compute still waking
def test_a_write_survives_one_failed_connection(runner_db, failure):
    runner, db, waits = runner_db
    db.failures = [failure]
    assert runner.save_row(row()) is True
    assert list(db.rows) == [("r1", "tight-goa", "yatra")]
    assert waits == [runner.DB_RETRY_WAIT_S] and db.connections == 2  # a fresh connection for the retry
    assert not runner.UNSAVED_DIR.exists()


def test_a_write_that_fails_twice_is_kept_on_disk_and_saved_on_resume(runner_db):
    runner, db, _ = runner_db
    db.failures = ["execute", "execute"]
    assert runner.save_row(row()) is False  # no exception: the run continues
    [path] = runner.UNSAVED_DIR.glob("*.json")
    assert path.name == "r1-tight-goa-yatra.json"
    assert json.loads(path.read_text())["metrics"]["passed"] == row()["metrics"]["passed"]
    assert db.rows == {}

    runner.flush_unsaved("r1")  # the next resume, with the database back
    assert list(db.rows) == [("r1", "tight-goa", "yatra")] and not path.exists()


def test_resume_skips_finished_cases_and_reruns_degraded_ones(runner_db, monkeypatch):
    """main() end to end on the fake database: finished rows (stored, or kept on disk by a crash) are skipped;
    a degraded row runs again."""
    import os
    import sys
    runner, db, _ = runner_db
    db.rows[("r1", "tight-goa", "yatra")] = metrics()  # finished
    db.rows[("r1", "impossible-leh", "yatra")] = metrics(degraded=[{"event": "fix_skipped", "error": "429"}])
    runner.UNSAVED_DIR.mkdir()
    (runner.UNSAVED_DIR / "r1-kids-ooty-yatra.json").write_text(json.dumps(row("kids-ooty")))  # finished, unsaved

    ran = []

    def run_case(case, system):
        ran.append(case.id)
        return metrics(), "m"

    monkeypatch.setattr(runner, "run_case", run_case)
    monkeypatch.setattr(os, "environ", dict(os.environ))  # configure_env writes os.environ
    monkeypatch.setattr(sys, "argv", ["run_evals.py", "--system", "yatra", "--run-id", "r1", "--pause-s", "0",
                                      "--cases", "tight-goa,impossible-leh,kids-ooty"])
    runner.main()
    assert ran == ["impossible-leh"]  # only the degraded row ran again
    assert not list(runner.UNSAVED_DIR.glob("*.json"))  # the kept row was saved, so kids-ooty was skipped
    assert db.rows[("r1", "impossible-leh", "yatra")]["degraded"] == []  # replaced by the clean re-run
