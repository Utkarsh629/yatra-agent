"""TripState: the one shared dict every graph node reads and writes. Fields are added as nodes land."""

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from yatra.models import TripRequest
from yatra.tools.destinations import Candidate


# TypedDict = a dict with declared keys and value types (LangGraph's usual state shape).
class TripState(TypedDict, total=False):  # total=False: keys may be absent, read with .get()
    # add_messages is a reducer: a node returns only new messages and LangGraph appends them.
    messages: Annotated[list[AnyMessage], add_messages]
    request: TripRequest  # no reducer: a node's value replaces the old one
    route: str  # "clarify" | "discover" | "plan", set by the router
    asked: list[str]  # details Clarify already asked about; each is asked at most once
    candidates: list[Candidate]  # Discovery's checked picks, best first
