"""Run Intake by hand. Each argument is one user turn:
uv run python scripts/try_intake.py "Goa jaana hai 4 din, budget 30k" "actually make it 5 days"
"""

import sys

from langchain_core.messages import HumanMessage

from yatra.graph.nodes.intake import intake
from yatra.graph.state import TripState


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    state: TripState = {"messages": []}
    for turn in sys.argv[1:]:
        # Plain list append here; inside the graph, the add_messages reducer does this.
        state["messages"].append(HumanMessage(turn))
        state.update(intake(state))  # merge the node's returned keys into the state
        request = state["request"]
        print(f"> {turn}")
        print(request.model_dump_json(indent=2, exclude_defaults=True))
        print(f"total budget: {request.total_budget()}\n")


if __name__ == "__main__":
    main()
