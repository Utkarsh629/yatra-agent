"""Chat with the graph in the terminal; state is saved in Neon, so a chat can be resumed.
Run: uv run python scripts/chat.py [thread-id]  (Ctrl-D to quit; pass the printed id to resume)"""

import logging
import sys
import uuid

from yatra.config import log_level
from yatra.events import turn_events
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
            for item in turn_events(graph, config, text):
                if item["event"] == "step":
                    print(f"  · {item['data']}")
                elif item["event"] in ("reply", "error"):  # the reply text already covers picks and plans
                    print(f"yatra> {item['data']}\n")


if __name__ == "__main__":
    main()
