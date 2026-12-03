"""TripState: the one shared dict every graph node reads and writes. Fields are added as nodes land."""

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from yatra.critic import Problem
from yatra.itinerary import Itinerary
from yatra.models import TripRequest
from yatra.tools.destinations import Candidate, PickInfo
from yatra.tools.transport import TransportOption


# TypedDict = a dict with declared keys and value types (LangGraph's usual state shape).
class TripState(TypedDict, total=False):  # total=False: keys may be absent, read with .get()
    # add_messages is a reducer: a node returns only new messages and LangGraph appends them.
    messages: Annotated[list[AnyMessage], add_messages]
    request: TripRequest  # no reducer: a node's value replaces the old one
    route: str  # "clarify" | "discover" | "plan" | "unchanged", set by the router
    asked: list[str]  # details Clarify already asked about; each is asked at most once
    language: str  # "english" | "hinglish": the reply language, decided in code by Intake (yatra/language.py)
    candidates: list[Candidate]  # Discovery's checked picks, best first
    pick_info: PickInfo  # what Discovery said around those picks (note, footnote, assumptions)
    itinerary: Itinerary | None  # the Planner's plan; None after a failed planning run
    transport_options: list[TransportOption]  # every option the tools returned (the fix step reuses them)
    planned_request: TripRequest | None  # the request the itinerary was built for (the router's no-change guard)
    critique: list[Problem]  # the Critic's findings on the current itinerary
    attempts: int  # planner_fix calls so far for this plan (max 2)
    best_itinerary: Itinerary | None  # the attempt with the fewest fails: what finalize shows
    best_critique: list[Problem]  # the findings on best_itinerary
