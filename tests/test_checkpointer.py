"""Round trip through the Neon checkpointer. No LLM: Intake and the Planner are faked."""

import uuid

import pytest
from langchain_core.messages import HumanMessage

from yatra.graph import build as build_module
from yatra.graph.build import build_graph, postgres_checkpointer
from yatra.graph.nodes.planner import FRESH_CRITIQUE
from yatra.itinerary import Itinerary
from yatra.models import TripRequest
from tests.test_critic_loop import OPTIONS, SL, TRIP, draft, state_for


@pytest.mark.integration
def test_state_survives_a_new_connection(monkeypatch):
    """Run: uv run pytest -m integration tests/test_checkpointer.py
    A new connection and saver must load our own types back (the CHECKPOINT_SERDE allowlist),
    not plain dicts. The review is faked too, so no quota is used."""
    def fake_planner(state):
        return {**state_for(draft(SL.id, SL.id)), "planned_request": TRIP, **FRESH_CRITIQUE}

    monkeypatch.setattr(build_module, "intake", lambda state: {"request": TRIP})
    monkeypatch.setattr(build_module, "planner", fake_planner)
    monkeypatch.setattr("yatra.graph.nodes.critic.review", lambda itinerary, request, destination: [])
    config = {"configurable": {"thread_id": f"test-{uuid.uuid4()}"}}  # unique: never touches a real chat

    with postgres_checkpointer() as saver:
        build_graph(saver).invoke({"messages": [HumanMessage("plan it")]}, config)
    try:
        with postgres_checkpointer() as saver:
            saved = build_graph(saver).get_state(config).values
        assert isinstance(saved["request"], TripRequest) and saved["request"] == TRIP
        assert isinstance(saved["best_itinerary"], Itinerary)
        assert saved["best_itinerary"].outbound.id == SL.id
        assert saved["transport_options"] == OPTIONS
    finally:
        with postgres_checkpointer() as saver:
            saver.delete_thread(config["configurable"]["thread_id"])
