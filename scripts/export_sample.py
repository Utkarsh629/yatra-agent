"""Export a real, finished plan as the no-login sample trip (web/public/sample-trip.json).
Run: uv run python scripts/export_sample.py <thread-id>   (the id scripts/chat.py prints)

The file holds only the plan (itinerary, problems, display text): no names, thread id or chat text.
Check its facts before committing it; the sample must be a real run, never edited by hand."""

import json
import sys
from datetime import date
from pathlib import Path

from yatra.events import plan_from_state
from yatra.graph.build import build_graph, postgres_checkpointer

OUT = Path(__file__).resolve().parent.parent / "web" / "public" / "sample-trip.json"


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: uv run python scripts/export_sample.py <thread-id>")
    with postgres_checkpointer() as saver:
        state = build_graph(saver).get_state({"configurable": {"thread_id": sys.argv[1]}})
    try:
        plan = plan_from_state(state.values)
    except ValueError as error:
        sys.exit(f"Not exported: {error}")
    sample = {"exported_at": date.today().isoformat(), "plan": plan}
    # ensure_ascii=False keeps "₹" and "–" readable in the file
    OUT.write_text(json.dumps(sample, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({plan['itinerary']['destination']}, {len(plan['itinerary']['days'])} days)")


if __name__ == "__main__":
    main()
