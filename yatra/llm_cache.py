"""Disk cache for chat-model responses, so repeated dev/eval runs don't spend free-tier quota.

Built on stdlib sqlite3 instead of langchain-community's SQLiteCache to avoid two extra
dependencies (langchain-community + SQLAlchemy).
"""

import sqlite3
from collections.abc import Sequence

from langchain_core.caches import BaseCache
from langchain_core.load import dumps, loads
from langchain_core.outputs import ChatGeneration, Generation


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
            "SELECT messages FROM llm_cache WHERE prompt = ? AND llm = ?", (prompt, llm_string)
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
                (prompt, llm_string, dumps(messages)),
            )

    def clear(self, **kwargs) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM llm_cache")
