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
