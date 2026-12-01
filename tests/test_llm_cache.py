import pytest
from langchain_core.messages import AIMessage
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
