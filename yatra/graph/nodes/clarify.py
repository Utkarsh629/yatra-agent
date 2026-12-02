"""Clarify node: asks ONE question about the most important missing detail."""

import logging

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage

from yatra.graph.router import Detail, missing_details
from yatra.graph.state import TripState
from yatra.llm import get_llm, log_failure
from yatra.models import TripRequest

logger = logging.getLogger(__name__)

CLARIFY_MODEL = "lite"  # DESIGN: Flash-Lite

# What to ask per detail. Also the fallback question when the LLM call fails.
QUESTIONS: dict[Detail, str] = {
    "group_size": "How many people are travelling?",
    "budget": "What's your budget for the trip, in total or per person?",
    "trip_type": "What kind of place are you in the mood for: hills, beach, heritage, spiritual, wildlife or a city?",
    "days": "How many days is the trip?",
    "origin": "Which city will you be starting from?",
}

INSTRUCTIONS = """You are a friendly Indian travel planner. Ask the user exactly ONE short question
that finds out this: "{question}"
Reply in the user's own style (English, Hindi or Hinglish). Output only the question.

Known so far: {request}"""


def build_prompt(detail: Detail, request: TripRequest, messages: list[AnyMessage]) -> list[AnyMessage]:
    system = INSTRUCTIONS.format(question=QUESTIONS[detail], request=request.model_dump_json(exclude_defaults=True))
    return [SystemMessage(system), *messages]


def clarify(state: TripState) -> dict:
    request = state.get("request") or TripRequest()
    asked = state.get("asked", [])
    detail = missing_details(request, asked)[0]  # the router only sends us here if something is missing

    try:
        reply = get_llm(CLARIFY_MODEL).invoke(build_prompt(detail, request, state["messages"]))
        question = reply.text.strip()  # .text joins Gemini 3's content blocks into plain text
    except Exception as error:
        # Any failure (rate limit, network, bad key) still leaves the user with a good question.
        log_failure(logger, "Clarify LLM call failed; using the fixed question", error)
        question = ""
    if not question:
        question = QUESTIONS[detail]

    # asked has no reducer, so return the whole new list (the old one is replaced).
    return {"messages": [AIMessage(question)], "asked": [*asked, detail]}
