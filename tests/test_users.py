"""The invite list and users on real Neon (integration: needs sql/schema.sql applied). No LLM."""

import pytest

pytestmark = pytest.mark.integration


def test_invite_sign_in_request_and_revoke_on_neon(neon_user):
    store, make_user = neon_user
    user = make_user("ravi")
    assert store.get(user.id).invited is False  # signed in as a test user, but not on the list
    store.allow(user.email)
    store.allow(user.email)  # twice: still one row
    assert store.get(user.id).invited is True and store.is_invited(user.email)
    again = store.sign_in(f"test-sub-{user.email}", user.email, "Ravi K", "user")  # a different Google sub
    assert again.id != user.id  # sub is the key, not the email

    stranger = f"stranger-{user.id}@yatra-test.invalid"
    store.request_access(stranger, "First")
    store.request_access(stranger, "Second")  # once per email: the first name is kept
    pending = [r for r in store.pending_requests() if r["email"] == stranger]
    assert [r["name"] for r in pending] == ["First"] and store.has_requested(stranger)

    assert store.revoke(user.email) is True and store.revoke(user.email) is False
    assert store.get(user.id).invited is False
