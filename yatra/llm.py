"""Model factories. Model names always come from .env, never from code."""

import os
from functools import cache
from typing import Literal

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from yatra.config import require
from yatra.llm_cache import SQLiteChatCache

EMBED_DIM = 768  # must match vector(768) in sql/schema.sql
CACHE_PATH = ".llm_cache.db"  # gitignored

MODEL_SETTINGS = {"flash": "GEMINI_FLASH_MODEL", "lite": "GEMINI_LITE_MODEL"}


@cache  # one shared cache object per process (functools.cache = memoize this function)
def _response_cache() -> SQLiteChatCache:
    return SQLiteChatCache(CACHE_PATH)


def get_llm(kind: Literal["flash", "lite"]) -> ChatGoogleGenerativeAI:
    """Flash for the agents, Flash-Lite for simple single calls (intake, clarify)."""
    use_cache = os.getenv("LLM_CACHE", "false").lower() == "true"  # dev/evals only
    return ChatGoogleGenerativeAI(
        model=require(MODEL_SETTINGS[kind]),
        cache=_response_cache() if use_cache else None,
    )


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    # Reads GOOGLE_API_KEY from the environment. Cosine distance (<=>) ignores vector length,
    # so search works whether or not the model normalizes truncated vectors.
    return GoogleGenerativeAIEmbeddings(
        model=require("GEMINI_EMBED_MODEL"),
        output_dimensionality=EMBED_DIM,
        # gemini-embedding-2 doesn't use task_type (task goes in the text, see below), but
        # LangChain falls back to RETRIEVAL_DOCUMENT/QUERY when this is empty. UNSPECIFIED
        # is the API's "no task type" value.
        task_type="TASK_TYPE_UNSPECIFIED",
    )


# gemini-embedding-2 expects the task as a text prefix; stored docs and queries must
# use these two formats consistently (Gemini embeddings docs, "Task types with Embeddings 2").
def document_text(title: str, text: str) -> str:
    return f"title: {title} | text: {text}"


def query_text(query: str) -> str:
    return f"task: search result | query: {query}"
