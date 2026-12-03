"""Clarify node: asks for every missing detail in ONE message, one short line each. Plain code, no LLM:
the questions are fixed, so the reply is instant, costs no quota and is always in the decided language."""

from langchain_core.messages import AIMessage

from yatra.graph.router import Detail, missing_details
from yatra.graph.state import TripState
from yatra.language import Language
from yatra.models import TripRequest

QUESTIONS: dict[Language, dict[Detail, str]] = {
    "english": {
        "group_size": "How many people are travelling?",
        "budget": "What's your budget for the trip, in total or per person?",
        "trip_type": "What kind of place are you in the mood for: hills, beach, heritage, spiritual, wildlife or a city?",
        "days": "How many days is the trip?",
        "origin": "Which city will you be starting from?",
    },
    "hinglish": {
        "group_size": "Kitne log ja rahe hain?",
        "budget": "Trip ka budget kitna hai, total ya per person?",
        "trip_type": "Kaisi jagah chahiye: pahaad, beach, heritage, spiritual, wildlife ya city?",
        "days": "Trip kitne din ka hai?",
        "origin": "Aap kis shehar se shuru karenge?",
    },
}
# Each detail is asked once (see router.missing_details): unanswered ones become labeled assumptions.
INTRO: dict[Language, str] = {
    "english": "A few quick questions so I can plan this well (answer what you know; I'll assume the rest):",
    "hinglish": "Kuch sawaal, taaki main achha plan bana sakoon (jo pata hai woh batao, baaki main maan lunga):",
}


def questions_text(details: list[Detail], language: Language) -> str:
    lines = [QUESTIONS[language][d] for d in details]
    if len(lines) == 1:
        return lines[0]
    return "\n".join([INTRO[language], *(f"- {line}" for line in lines)])


def clarify(state: TripState) -> dict:
    request = state.get("request") or TripRequest()
    asked = state.get("asked", [])
    details = missing_details(request, asked)  # the router only sends us here if something is missing
    language = state.get("language", "english")
    # asked has no reducer, so return the whole new list (the old one is replaced).
    return {"messages": [AIMessage(questions_text(details, language))], "asked": [*asked, *details]}
