"""Disk cache for chat-model responses, so repeated dev/eval runs don't spend free-tier quota.

Built on stdlib sqlite3 instead of langchain-community's SQLiteCache to avoid two extra
dependencies (langchain-community + SQLAlchemy).
"""

import json
import sqlite3
from collections.abc import Sequence

from langchain_core.caches import BaseCache
from langchain_core.load import dumps, loads
from langchain_core.outputs import ChatGeneration, Generation


# Per-call fields of a reply (token counts, timings, model name): they say how a reply was made, not what the
# model reads. LangChain also adds usage_metadata.total_cost=0 to a reply replayed from cache; an agent loop then
# puts that reply into its next prompt, so keeping these fields in the key made every later call in the loop miss.
PER_CALL_FIELDS = ("usage_metadata", "response_metadata")


def cache_key(prompt: str) -> str:
    """The prompt (LangChain's JSON dump of the messages) without per-call fields."""
    try:
        messages = json.loads(prompt)
    except ValueError:
        return prompt  # not a message dump (a plain-text prompt): use it as is
    if not isinstance(messages, list):
        return prompt
    for message in messages:
        kwargs = message.get("kwargs") if isinstance(message, dict) else None
        if isinstance(kwargs, dict):
            for name in PER_CALL_FIELDS:
                kwargs.pop(name, None)
    return json.dumps(messages, ensure_ascii=False)


class SQLiteChatCache(BaseCache):
    def __init__(self, path: str) -> None:
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS llm_cache (prompt TEXT, llm TEXT, messages TEXT, "
            "PRIMARY KEY (prompt, llm))"
        )

    # llm_string identifies the model + its settings, so a model change never hits old entries.
    def lookup(self, prompt: str, llm_string: str) -> list[ChatGeneration] | None:
        row = self.conn.execute(
            "SELECT messages FROM llm_cache WHERE prompt = ? AND llm = ?", (cache_key(prompt), llm_string)
        ).fetchone()
        if row is None:
            return None
        # 'messages' allowlist: only rebuild message objects, never arbitrary classes.
        return [ChatGeneration(message=m) for m in loads(row[0], allowed_objects="messages")]

    def update(self, prompt: str, llm_string: str, return_val: Sequence[Generation]) -> None:
        messages = [g.message for g in return_val if isinstance(g, ChatGeneration)]
        with self.conn:  # commits the insert
            self.conn.execute(
                "INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?)",
                (cache_key(prompt), llm_string, dumps(messages)),
            )

    def clear(self, **kwargs) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM llm_cache")
