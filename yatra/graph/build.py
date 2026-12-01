"""Wires the nodes into a LangGraph graph."""

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from yatra.config import require
from yatra.critic import Problem
from yatra.graph.nodes.clarify import clarify
from yatra.graph.nodes.critic import after_critic, critic, finalize
from yatra.graph.nodes.discovery import discovery
from yatra.graph.nodes.intake import intake
from yatra.graph.nodes.planner import plan_unchanged, planner, planner_fix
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
    Itinerary, DayPlan, Activity, TripCost, TransportOption, LastMile, Problem,
])


# The settings PostgresSaver needs (the same ones LangGraph's own pool sets): autocommit (setup()
# creates indexes outside a transaction), prepare_threshold=0 (Neon's pooler can't keep prepared
# statements), dict rows (the saver reads columns by name).
CONNECTION_KWARGS = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}


@contextmanager  # turns this generator into a `with` block: code after `yield` runs on exit
def postgres_checkpointer() -> Iterator[PostgresSaver]:
    """A Neon-backed checkpointer on one connection (terminal chat). PostgresSaver.from_conn_string()
    takes no serde, so the connection is opened here and CHECKPOINT_SERDE passed in."""
    with psycopg.connect(require("DATABASE_URL"), **CONNECTION_KWARGS) as conn:
        saver = PostgresSaver(conn, serde=CHECKPOINT_SERDE)
        saver.setup()  # creates or migrates the checkpoint tables; safe to re-run
        yield saver


@contextmanager
def pooled_checkpointer() -> Iterator[PostgresSaver]:
    """The same checkpointer on a connection pool, for the API: each request borrows a connection.
    check= tests a connection before lending it: Neon closes idle connections when it suspends,
    and without the check the first request after a quiet spell would fail."""
    with ConnectionPool(
        require("DATABASE_URL"), kwargs=CONNECTION_KWARGS, min_size=1, max_size=5,
        check=ConnectionPool.check_connection,
    ) as pool:
        saver = PostgresSaver(pool, serde=CHECKPOINT_SERDE)
        saver.setup()
        yield saver


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """The checkpointer saves state per thread_id, so each chat turn builds on the last."""
    builder = StateGraph(TripState)
    builder.add_node("intake", intake)
    builder.add_node("router", router)
    builder.add_node("clarify", clarify)
    builder.add_node("discovery", discovery)
    builder.add_node("planner", planner)
    builder.add_node("plan_unchanged", plan_unchanged)
    builder.add_node("critic", critic)
    builder.add_node("planner_fix", planner_fix)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "router")
    # The path map keys are the router's routes; values are the node to run next.
    builder.add_conditional_edges("router", lambda state: state["route"], {
        "clarify": "clarify", "discover": "discovery", "plan": "planner", "unchanged": "plan_unchanged",
    })
    # No itinerary means the Planner already replied (unknown destination, unusable draft).
    builder.add_conditional_edges(
        "planner", lambda state: "check" if state.get("itinerary") else "done", {"check": "critic", "done": END}
    )
    # The critic loop: fix at most MAX_FIX_ATTEMPTS times, then finalize writes the one reply.
    builder.add_conditional_edges("critic", after_critic, {"fix": "planner_fix", "final": "finalize"})
    builder.add_edge("planner_fix", "critic")
    # Every other reply ends the turn: the user answers, picks a destination, or reads the plan.
    builder.add_edge("clarify", END)
    builder.add_edge("discovery", END)
    builder.add_edge("plan_unchanged", END)
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer)
