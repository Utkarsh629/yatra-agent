"""Intake node: one LLM call turns the chat so far into an updated TripRequest."""

import logging
from datetime import date

from langchain_core.messages import AnyMessage, SystemMessage

from yatra.graph.state import TripState
from yatra.language import reply_language
from yatra.llm import get_structured, invoke_with_feedback, is_bad_generation
from yatra.models import TripRequest

logger = logging.getLogger(__name__)

INTAKE_MODEL = "lite"  # DESIGN: Flash-Lite; switch to "flash" only if extraction quality fails
MAX_ATTEMPTS = 2  # first try + one retry on unparseable output

INSTRUCTIONS = """You extract trip details for an Indian travel planner.
Messages may be in English, Hindi or Hinglish ("Goa jaana hai 4 din" = wants to go to Goa for 4 days).
Today is {today}.

The details known so far are below as JSON. Return the FULL updated request:
- keep earlier values unless the user changes or removes them;
- set a field to null if the user takes it back (e.g. "no budget limit");
- never guess: leave a field null if the user hasn't said it.
- take values only from the USER's messages. Assumptions in the assistant's replies (e.g. "assumed
  4 days") are not facts the user gave. A pick from the assistant's numbered list ("pehla wala",
  "option 2") does set destination to that place.
- if the assistant said it has no data on a place, keep destination null unless the user names a
  place again in their latest message.

Rules:
- Amounts are rupees: "30k" = 30000, "1.5 lakh" = 150000.
- A budget said "per head", "per person" or "each" goes in budget_per_person_inr; any other budget
  goes in budget_total_inr. Never multiply or divide budgets yourself.
- trip_type is one of the listed types only if the user names or clearly implies it ("hill station" = hill, "city break" = city);
  vibe holds what they want in their own words ("kuch shanti wali jagah" = somewhere peaceful).
- Month is a number 1-12. Resolve "next month" or a date using today's date.
- Add a member only for a person the user describes (e.g. "Dad can't walk much" = senior with
  limited mobility). Set group_size only if the number of people is clear.

Known so far:
{previous}"""


def build_prompt(previous: TripRequest, messages: list[AnyMessage], today: date) -> list[AnyMessage]:
    system = INSTRUCTIONS.format(today=today.isoformat(), previous=previous.model_dump_json())
    return [SystemMessage(system), *messages]  # *messages unpacks the list into this one


def intake(state: TripState) -> dict:
    """LangGraph node: returns only the keys it changes (request, and the reply language, decided in code)."""
    previous = state.get("request") or TripRequest()
    language = reply_language(state["messages"])
    try:
        request = invoke_with_feedback(get_structured(INTAKE_MODEL, TripRequest),
                                       build_prompt(previous, state["messages"], date.today()), MAX_ATTEMPTS)
    except Exception as error:
        if not is_bad_generation(error):
            raise  # a real failure (bad key, every provider down) should surface
        # Keep what we knew rather than crash the chat; the Router will ask for anything missing.
        logger.warning("Intake output unusable after %d attempts; keeping previous request", MAX_ATTEMPTS)
        return {"request": previous, "language": language}
    return {"request": request or previous, "language": language}
