"""Chat with the graph in the terminal; state is saved in Neon, so a chat can be resumed.
Run: uv run python scripts/chat.py [thread-id]  (Ctrl-D to quit; pass the printed id to resume)"""

import logging
import sys
import uuid

from langchain_core.messages import HumanMessage

from yatra.config import log_level
from yatra.graph.build import build_graph, postgres_checkpointer


def main() -> None:
    # Root at WARNING keeps libraries quiet (httpx, google_genai...); LOG_LEVEL applies to our own
    # "yatra.*" loggers only. Their records still reach the root's handler, which has no level filter.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("yatra").setLevel(log_level())
    thread_id = sys.argv[1] if len(sys.argv) > 1 else f"terminal-{uuid.uuid4().hex[:8]}"
    print(f"thread: {thread_id}  (resume with: uv run python scripts/chat.py {thread_id})\n")
    config = {"configurable": {"thread_id": thread_id}}  # one thread = one conversation
    with postgres_checkpointer() as saver:
        graph = build_graph(saver)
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
