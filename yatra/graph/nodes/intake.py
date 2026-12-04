"""Intake node: one LLM call turns the chat so far into an updated TripRequest."""

import logging
import re
from datetime import date

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage

from yatra.graph.state import TripState
from yatra.language import reply_language
from yatra.llm import get_structured, invoke_with_feedback, is_bad_generation
from yatra.models import TripRequest

logger = logging.getLogger(__name__)

INTAKE_MODEL = "lite"  # DESIGN: Flash-Lite; switch to "flash" only if extraction quality fails
MAX_ATTEMPTS = 2  # first try + one retry on unparseable output

INSTRUCTIONS = """You extract trip details for an Indian travel planner.
Messages may be in English, Hindi or Hinglish ("Goa jaana hai 4 din" = wants to go to Goa for 4 days).
The last message is not from the user: it gives today's date and the details known so far as JSON.
Return the FULL updated request:
- keep earlier values unless the user changes or removes them;
- set a field to null if the user takes it back (e.g. "no budget limit");
- never guess: leave a field null if the user hasn't said it.
- take values only from the USER's messages. Assumptions in the assistant's replies (e.g. "assumed
  4 days") are not facts the user gave. A pick from the assistant's numbered list ("pehla wala",
  "option 2") does set destination to that place.
- a short reply answers the assistant's question just before it ("4" after "How many days is the
  trip?" = days 4; "chennai" after "Which city will you be starting from?" = origin Chennai).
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
  limited mobility). Set group_size only if the number of people is clear."""


def build_prompt(previous: TripRequest, messages: list[AnyMessage], today: date) -> list[AnyMessage]:
    """Static instructions first, then the chat, then this turn's context: the system prompt and the earlier
    turns stay an exact prefix across a chat's turns, which Groq's prompt cache needs."""
    context = HumanMessage(f"Today is {today.isoformat()}.\nKnown so far:\n{previous.model_dump_json()}")
    return [SystemMessage(INSTRUCTIONS), *messages, context]  # *messages unpacks the list into this one


DAYS_PHRASE = re.compile(r"\b(\d{1,2})\s*-?\s*(?:days?|din|दिन)(?!\w)", re.IGNORECASE)
BARE_NUMBER = re.compile(r"\s*(\d{1,2})\s*\.?\s*")
# "in a week" is when they leave, not how long they stay.
WEEKS = re.compile(r"(?<!\bin )\b(a|one|ek|\d{1,2})\s+(?:weeks?|hafta|hafte)\b", re.IGNORECASE)
MAX_DAYS = 30  # TripRequest's own bound
WEEKEND = re.compile(r"\bweekend\b", re.IGNORECASE)


def asks_only_days(message: AnyMessage) -> bool:
    text = str(message.content).lower()
    return text.count("?") == 1 and ("how many days" in text or "kitne din" in text)


def stated_days(text: str, asked: AnyMessage | None) -> int | None:
    """The trip length one user message states; asked is the nearest earlier assistant message."""
    if found := DAYS_PHRASE.search(text):
        return int(found[1])
    if weeks := WEEKS.search(text):
        count = int(weeks[1]) if weeks[1].isdigit() else 1
        return min(7 * count, MAX_DAYS)
    if WEEKEND.search(text):
        return 2
    if (bare := BARE_NUMBER.fullmatch(text)) and asked is not None and asks_only_days(asked):
        return int(bare[1])
    return None


def days_from_chat(messages: list[AnyMessage]) -> int | None:
    """The latest trip length the user stated: "4 days" / "4 din", "a week" / "ek hafta" (7), "2 weeks" (14, at most 30),
    "weekend" (2),
    or a bare "4" whose nearest earlier assistant message asked only for the days. Backstop for Intake: in a
    live chat Flash-Lite dropped a bare "4" answering "How many days...?", so the plan said "Trip length not given"."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].type != "human":
            continue
        asked = next((m for m in reversed(messages[:i]) if m.type == "ai"), None)
        days = stated_days(str(messages[i].content), asked)
        if days is not None and 1 <= days <= MAX_DAYS:
            return days
    return None


def with_days_backstop(request: TripRequest, previous: TripRequest, messages: list[AnyMessage]) -> TripRequest:
    if request.days is not None or previous.days is not None:  # a dropped earlier value = user took it back
        return request
    days = days_from_chat(messages)
    return request if days is None else request.model_copy(update={"days": days})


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
        request = None
    return {"request": with_days_backstop(request or previous, previous, state["messages"]), "language": language}
