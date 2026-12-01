"""Wires the nodes into a LangGraph graph."""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from yatra.graph.nodes.clarify import clarify
from yatra.graph.nodes.intake import intake
from yatra.graph.router import router
from yatra.graph.state import TripState
from yatra.models import Member, TripRequest

# Checkpointers must only rebuild types they trust (loading arbitrary classes can run code).
# LangGraph's own types (messages etc.) are always allowed; this adds ours. Pass to every checkpointer.
CHECKPOINT_SERDE = JsonPlusSerializer(allowed_msgpack_modules=[TripRequest, Member])


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """The checkpointer saves state per thread_id, so each chat turn builds on the last."""
    builder = StateGraph(TripState)
    builder.add_node("intake", intake)
    builder.add_node("router", router)
    builder.add_node("clarify", clarify)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "router")
    # The path map keys are the router's routes; values are the node to run next.
    # shortcut: discover and plan end the turn until the Discovery and Planner nodes exist.
    builder.add_conditional_edges(
        "router", lambda state: state["route"], {"clarify": "clarify", "discover": END, "plan": END}
    )
    builder.add_edge("clarify", END)  # the question is this turn's reply; the user's answer starts the next turn
    return builder.compile(checkpointer=checkpointer)
