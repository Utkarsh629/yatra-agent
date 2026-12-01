"""Chat with the graph in the terminal. Run: uv run python scripts/chat.py  (Ctrl-D to quit)"""

from langchain_core.messages import HumanMessage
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
        print(f"yatra> {state['messages'][-1].text}\n")  # every route now ends with a reply

if __name__ == "__main__":
    main()
