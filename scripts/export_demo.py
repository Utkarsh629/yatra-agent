"""Write the dev-only replay scenarios for the web app (web/src/demo/scenarios.json; ?demo=<name>, dev server only).
Run: uv run python scripts/export_demo.py

No LLM and no network: every event is built by the same Python the live stream uses (itinerary_event, the Critic,
fix_step, Discovery's pick text, Clarify's questions), so shapes and wording match a real turn. Only the plan's day
activities are hand-written placeholders, and the plan's notes say so.
"""

import json
from pathlib import Path

from yatra.critic import check_itinerary
from yatra.events import PROVIDERS_BUSY, candidates_payload, event, itinerary_event, tool_step
from yatra.graph.nodes.clarify import questions_text
from yatra.graph.nodes.critic import finalize
from yatra.graph.nodes.discovery import Pick, clean_reason, format_reply, pick_info, with_reasons
from yatra.graph.nodes.planner import fix_step
from yatra.itinerary import Activity, DayPlan, PlannerDraft, build_itinerary
from yatra.models import TripRequest, destinations_by_name
from yatra.tools.destinations import DEFAULT_DAYS, Candidate, add_transport
from yatra.tools.transport import search_transport

OUT = Path(__file__).resolve().parent.parent / "web" / "src" / "demo" / "scenarios.json"
DEMO_NOTE = "Demo data: placeholder activities for testing the screen, not a real plan."
GENERIC_ERROR = "Something went wrong on our side. Please try again."  # yatra/events.py's last-resort error


def act(start: str, end: str, title: str) -> Activity:
    return Activity(start=start, end=end, title=f"Demo: {title}", effort="easy", suits=[])


def bengaluru_plan(day_one_start: str) -> tuple:
    request = TripRequest(origin="Chennai", destination="Bengaluru", days=3, group_size=4, budget_total_inr=50_000)
    bengaluru = destinations_by_name()["bengaluru"]
    options = search_transport("train", "Chennai", bengaluru).options
    brindavan = next(o for o in options if "12639" in o.name and o.travel_class == "CC")
    draft = PlannerDraft(
        outbound_option_id=brindavan.id, return_option_id=brindavan.id, notes=DEMO_NOTE,
        days=[
            DayPlan(day=1, title="Arrival", activities=[act(day_one_start, "17:00", "an easy first walk")]),
            DayPlan(day=2, title="Full day", activities=[act("09:30", "12:00", "a morning sight"),
                                                         act("14:30", "17:00", "an afternoon sight")]),
            DayPlan(day=3, title="Departure", activities=[act("09:00", "11:00", "a short last outing")]),
        ],
    )
    itinerary = build_itinerary(draft, options, bengaluru, request)
    problems = check_itinerary(itinerary, request, bengaluru, options)
    return request, itinerary, problems


def plan_turn(message: str, fix: bool) -> dict:
    request, itinerary, problems = bengaluru_plan("15:00")
    assert not problems, problems  # the shown plan passes every check
    steps = ["Reading your message…", "Planning your trip to Bengaluru…",
             tool_step("search_trains", {"origin": "Chennai", "destination": "Bengaluru"}), "Checking the plan…"]
    if fix:  # a real Critic fail: day 1 starting before the 14:00 train gets in
        _, early, early_problems = bengaluru_plan("10:00")
        fails = [p.message for p in early_problems if p.severity == "fail"]
        assert fails, "the early draft should fail day-1 timing"
        steps += [fix_step(fails), "Checking the fixed plan…"]
    reply = finalize({"best_itinerary": itinerary, "best_critique": problems, "request": request})["messages"][0].text
    return {"message": message, "events": [
        event("thread", "demo"), event("route", "plan"), *[event("step", s) for s in steps],
        event("reply", reply), itinerary_event(itinerary, problems, request)]}


def picks_turn() -> dict:
    people, days = 4, DEFAULT_DAYS
    places = [destinations_by_name()[name] for name in ("shimla", "mussoorie", "nainital")]
    candidates = [Candidate(**p.model_dump(), estimated_ground_cost_inr=p.cost_per_person_per_day_inr * people * days)
                  for p in places]
    candidates, notes = add_transport(candidates, "Delhi", None, people, 60_000)
    kept = [(Pick(name=c.name, reason=""), c) for c in candidates]
    kept = [(pick.model_copy(update={"reason": clean_reason(pick, c)}), c) for pick, c in kept]
    return {"message": "Suggest a hill station from Delhi for 4 of us, ₹60,000 total, in May 2027.", "events": [
        event("thread", "demo"), event("route", "discover"), event("step", "Reading your message…"),
        event("step", "Finding destinations that fit…"), event("step", tool_step("search_destinations", {})),
        event("reply", format_reply(kept, notes, None)),
        event("candidates", candidates_payload(with_reasons(kept), pick_info(kept, notes, None)))]}


def main() -> None:
    scenarios = {
        "plan": plan_turn("Chennai to Bengaluru, 3 days, 4 of us, ₹50,000 total, in March 2027.", fix=False),
        "fix": plan_turn("Chennai to Bengaluru, 3 days, 4 of us, ₹50,000 total, in March 2027.", fix=True),
        "picks": picks_turn(),
        "clarify": {"message": "Plan a trip for us", "events": [
            event("thread", "demo"), event("route", "clarify"), event("step", "Reading your message…"),
            event("reply", questions_text(["group_size", "budget", "days", "origin"], "english"))]},
        "error": {"message": "Chennai to Bengaluru, 3 days, 4 of us, ₹50,000 total.", "events": [
            event("thread", "demo"), event("route", "plan"), event("step", "Reading your message…"),
            event("step", "Planning your trip to Bengaluru…"), event("error", GENERIC_ERROR)]},
        # The replay waits pause_s before this turn's last event: the stall note shows at 45 s, then the error.
        "busy": {"message": "Chennai to Bengaluru, 3 days, 4 of us, ₹50,000 total.", "pause_s": 50, "events": [
            event("thread", "demo"), event("route", "plan"), event("step", "Reading your message…"),
            event("step", "Planning your trip to Bengaluru…"), event("error", PROVIDERS_BUSY)]},
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(scenarios, ensure_ascii=False, indent=1) + "\n")
    print(f"Wrote {OUT} ({', '.join(scenarios)})")


if __name__ == "__main__":
    main()
