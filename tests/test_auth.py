"""Name rules and session tokens: pure functions, no app, no network."""

import pytest

from yatra.api.auth import TOKEN_TTL_S, make_token, normalize_name, read_token

SECRET = "test-secret"
NOW = 1_800_000_000.0


@pytest.mark.parametrize("raw, name", [("  Ravi  Kumar ", "ravi kumar"), ("PRIYA", "priya"), ("a.b_c-1", "a.b_c-1")])
def test_normalize_name(raw, name):
    assert normalize_name(raw) == name


@pytest.mark.parametrize("raw", ["", "   ", "x" * 31, "ravi:x", "ravi/../x", "<b>", "अनु"])
def test_bad_names_are_rejected(raw):
    with pytest.raises(ValueError, match="a–z"):
        normalize_name(raw)


def test_token_round_trip():
    assert read_token(make_token("ravi kumar", SECRET, NOW), SECRET, NOW) == "ravi kumar"


def test_token_expires_after_7_days():
    token = make_token("ravi", SECRET, NOW)
    assert read_token(token, SECRET, NOW + TOKEN_TTL_S - 1) == "ravi"
    assert read_token(token, SECRET, NOW + TOKEN_TTL_S + 1) is None


def test_tampered_tokens_are_rejected():
    payload, signature = make_token("ravi", SECRET, NOW).split(".")
    other_payload = make_token("priya", SECRET, NOW).split(".")[0]
    assert read_token(f"{other_payload}.{signature}", SECRET, NOW) is None  # name swapped, old signature
    assert read_token(f"{payload}.{signature[:-2]}AA", SECRET, NOW) is None  # signature changed
    assert read_token(f"{payload}.{signature}", "other-secret", NOW) is None  # signed with another secret


@pytest.mark.parametrize("token", ["", ".", "garbage", "a.b.c", "!!!.???"])
def test_garbage_tokens_are_rejected(token):
    assert read_token(token, SECRET, NOW) is None
