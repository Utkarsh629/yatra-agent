"""Wires the nodes into a LangGraph graph."""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from yatra.graph.nodes.clarify import clarify
from yatra.graph.nodes.discovery import discovery
from yatra.graph.nodes.intake import intake
from yatra.graph.nodes.planner import plan_unchanged, planner
from yatra.graph.router import router
from yatra.graph.state import TripState
from yatra.itinerary import Activity, DayPlan, Itinerary, TripCost
from yatra.models import Member, TripRequest
from yatra.tools.destinations import Candidate
from yatra.tools.transport import LastMile, TransportOption

# Checkpointers must only rebuild types they trust (loading arbitrary classes can run code).
# LangGraph's own types (messages etc.) are always allowed; this adds ours. Pass to every checkpointer.
CHECKPOINT_SERDE = JsonPlusSerializer(allowed_msgpack_modules=[
    TripRequest, Member, Candidate,
    Itinerary, DayPlan, Activity, TripCost, TransportOption, LastMile,
])


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """The checkpointer saves state per thread_id, so each chat turn builds on the last."""
    builder = StateGraph(TripState)
    builder.add_node("intake", intake)
    builder.add_node("router", router)
    builder.add_node("clarify", clarify)
    builder.add_node("discovery", discovery)
    builder.add_node("planner", planner)
    builder.add_node("plan_unchanged", plan_unchanged)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "router")
    # The path map keys are the router's routes; values are the node to run next.
    builder.add_conditional_edges("router", lambda state: state["route"], {
        "clarify": "clarify", "discover": "discovery", "plan": "planner", "unchanged": "plan_unchanged",
    })
    # Every reply ends the turn: the user answers the question, picks a destination, or reads the plan.
    # shortcut: planner ends the turn until the Critic node exists (step 15).
    builder.add_edge("clarify", END)
    builder.add_edge("discovery", END)
    builder.add_edge("planner", END)
    builder.add_edge("plan_unchanged", END)
    return builder.compile(checkpointer=checkpointer)
