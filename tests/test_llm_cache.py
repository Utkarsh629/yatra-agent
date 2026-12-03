import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.load import dumps
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration

from yatra.llm import get_llm
from yatra.llm_cache import SQLiteChatCache


def test_cache_round_trip_and_miss(tmp_path):  # tmp_path: pytest gives each test a fresh temp dir
    cache = SQLiteChatCache(str(tmp_path / "c.db"))
    cache.update("hi", "model-a", [ChatGeneration(message=AIMessage(content="hello"))])

    hit = cache.lookup("hi", "model-a")
    assert hit is not None
    assert hit[0].message.content == "hello"
    assert cache.lookup("hi", "model-b") is None  # different model/settings = miss
    assert cache.lookup("bye", "model-a") is None  # different prompt = miss

    cache.clear()
    assert cache.lookup("hi", "model-a") is None


def replies() -> list[AIMessage]:
    """Replies shaped like a provider's: per-call token counts and timings in the metadata."""
    return [AIMessage(content=text, usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
                      response_metadata={"model_name": "fake", "token_usage": {"queue_time": 0.37}})
            for text in ("first", "second")]


def test_cached_reply_fed_back_into_the_next_prompt_still_hits(tmp_path):
    """An agent loop puts each reply into its next prompt. On a cache hit LangChain adds usage_metadata.total_cost=0
    to the replayed reply; if that reached the key, every call after the first in a loop would miss."""
    cache = SQLiteChatCache(str(tmp_path / "c.db"))

    def run() -> list[str]:  # a new model each run (same settings), like a new process; it answers in list order
        model = FakeMessagesListChatModel(responses=replies(), cache=cache)
        first = model.invoke([HumanMessage("plan a trip")])
        second = model.invoke([HumanMessage("plan a trip"), first, HumanMessage("now fix day 4")])
        return [first.text, second.text]

    assert run() == ["first", "second"]
    # A miss on the second call would make the fresh model answer "first" (its first scripted reply).
    assert run() == ["first", "second"]


def test_key_ignores_per_call_metadata_only(tmp_path):
    cache = SQLiteChatCache(str(tmp_path / "c.db"))
    with_usage = dumps([AIMessage("hi", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})])
    replayed = dumps([AIMessage("hi", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2,
                                                      "total_cost": 0})])
    cache.update(with_usage, "m", [ChatGeneration(message=AIMessage(content="ok"))])
    assert cache.lookup(replayed, "m") is not None
    assert cache.lookup(dumps([AIMessage("bye")]), "m") is None  # the content still decides


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["flash", "lite"])
def test_llm_answers_and_second_call_is_cached(kind, monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_CACHE", "true")
    monkeypatch.setattr("yatra.llm.CACHE_PATH", str(tmp_path / "c.db"))
    from yatra.llm import _response_cache
    _response_cache.cache_clear()  # make get_llm open the temp cache file

    llm = get_llm(kind)
    first = llm.invoke("Name one hill station in India. Reply with just the name.")
    second = llm.invoke("Name one hill station in India. Reply with just the name.")

    assert first.text.strip()
    assert second.text == first.text  # replayed from cache, not a fresh (random) answer
    _response_cache.cache_clear()
