import pytest

from yatra.config import log_level, require


def test_require_returns_value(monkeypatch):
    monkeypatch.setenv("YATRA_TEST_SETTING", "abc")
    assert require("YATRA_TEST_SETTING") == "abc"


@pytest.mark.parametrize("value", [None, ""])
def test_require_missing_names_the_key(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("YATRA_TEST_SETTING", raising=False)
    else:
        monkeypatch.setenv("YATRA_TEST_SETTING", value)
    with pytest.raises(RuntimeError, match="YATRA_TEST_SETTING"):
        require("YATRA_TEST_SETTING")


def test_log_level_defaults_to_info_and_is_upper_cased(monkeypatch):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    assert log_level() == "INFO"
    monkeypatch.setenv("LOG_LEVEL", "debug")
    assert log_level() == "DEBUG"


def test_unit_tests_never_send_traces():
    """conftest's autouse fixture turns LangSmith tracing off for every unit test."""
    from langchain_core.tracers.context import _tracing_v2_is_enabled  # what LangChain checks before each run
    from langsmith.utils import tracing_is_enabled

    assert tracing_is_enabled() is False
    assert _tracing_v2_is_enabled() is False
