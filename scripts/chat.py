"""Chat with the graph in the terminal. Run: uv run python scripts/chat.py  (Ctrl-D to quit)"""

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from yatra.graph.build import CHECKPOINT_SERDE, build_graph


def main() -> None:
    # InMemorySaver keeps state only while this script runs; the Postgres checkpointer comes on Day 2.
    graph = build_graph(InMemorySaver(serde=CHECKPOINT_SERDE))
    config = {"configurable": {"thread_id": "terminal"}}  # one thread = one conversation
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        # We pass only the new message; the checkpointer restores the rest of the state.
        state = graph.invoke({"messages": [HumanMessage(text)]}, config)
        last = state["messages"][-1]
        if isinstance(last, AIMessage):  # Clarify or Discovery replied
            print(f"yatra> {last.text}\n")
        else:  # plan: no Planner node yet, so show what it would get
            request = state["request"]
            print(f"[route: {state['route']}]  total budget: {request.total_budget()}")
            print(request.model_dump_json(indent=2, exclude_defaults=True), "\n")


if __name__ == "__main__":
    main()
