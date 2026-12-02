"""Users, the invite list and access requests. Invite-only: a Google account may sign in only if its
email is on allowed_emails or in ADMIN_EMAILS (.env). Emails are always stored lowercase.

Two stores with the same methods, like usage.py and trips.py: Postgres for the real app and
scripts/access.py, a dict-based one for FAKE_GRAPH mode and the unit tests.
"""

import os
from datetime import datetime, timezone
from typing import Literal

from psycopg_pool import ConnectionPool
from pydantic import BaseModel

Role = Literal["user", "admin"]


def admin_emails() -> set[str]:
    """ADMIN_EMAILS from .env (comma-separated), lowercase. Admins are always invited."""
    return {email.strip().lower() for email in os.getenv("ADMIN_EMAILS", "").split(",") if email.strip()}


class User(BaseModel):
    id: int  # users.id: the stable key for threads, trips and usage (email can change; Google's sub can't)
    email: str
    display_name: str
    role: Role
    invited: bool  # on allowed_emails right now (admins pass without it); checked on every request


class PostgresUsers:
    def __init__(self, pool: ConnectionPool) -> None:
        self.pool = pool

    def get(self, user_id: int) -> User | None:
        """One query per authenticated request: the user, and whether their email is still invited."""
        with self.pool.connection() as conn:
            row = conn.execute(
                """SELECT u.id, u.email, u.display_name, u.role,
                          EXISTS (SELECT 1 FROM allowed_emails a WHERE a.email = u.email) AS invited
                   FROM users u WHERE u.id = %s""",
                (user_id,),
            ).fetchone()
        return User(**row) if row else None

    def sign_in(self, google_sub: str, email: str, display_name: str, role: Role) -> User:
        """Create the user on first sign-in; later sign-ins refresh email, name and role. Keyed by sub."""
        with self.pool.connection() as conn:
            row = conn.execute(
                """INSERT INTO users (google_sub, email, display_name, role) VALUES (%s, %s, %s, %s)
                   ON CONFLICT (google_sub) DO UPDATE
                   SET email = EXCLUDED.email, display_name = EXCLUDED.display_name, role = EXCLUDED.role
                   RETURNING id, email, display_name, role,
                             EXISTS (SELECT 1 FROM allowed_emails a WHERE a.email = users.email) AS invited""",
                (google_sub, email, display_name, role),
            ).fetchone()
        return User(**row)

    def is_invited(self, email: str) -> bool:
        with self.pool.connection() as conn:
            return conn.execute("SELECT 1 FROM allowed_emails WHERE email = %s", (email,)).fetchone() is not None

    def has_requested(self, email: str) -> bool:
        with self.pool.connection() as conn:
            return conn.execute("SELECT 1 FROM access_requests WHERE email = %s", (email,)).fetchone() is not None

    def request_access(self, email: str, name: str) -> None:
        """Once per email: a second request keeps the first one's name and time."""
        with self.pool.connection() as conn:
            conn.execute("INSERT INTO access_requests (email, name) VALUES (%s, %s) ON CONFLICT (email) DO NOTHING",
                         (email, name))

    # ---- for scripts/access.py ----

    def allow(self, email: str) -> None:
        with self.pool.connection() as conn:
            conn.execute("INSERT INTO allowed_emails (email) VALUES (%s) ON CONFLICT (email) DO NOTHING", (email,))

    def revoke(self, email: str) -> bool:
        """False if the email wasn't on the list."""
        with self.pool.connection() as conn:
            return conn.execute("DELETE FROM allowed_emails WHERE email = %s", (email,)).rowcount > 0

    def invited(self) -> list[str]:
        with self.pool.connection() as conn:
            return [row["email"] for row in conn.execute("SELECT email FROM allowed_emails ORDER BY email")]

    def pending_requests(self) -> list[dict]:
        """Requests whose email isn't invited yet, oldest first."""
        with self.pool.connection() as conn:
            return conn.execute(
                """SELECT r.email, r.name, r.requested_at FROM access_requests r
                   WHERE NOT EXISTS (SELECT 1 FROM allowed_emails a WHERE a.email = r.email)
                   ORDER BY r.requested_at""",
            ).fetchall()


class MemoryUsers:
    """FAKE_GRAPH mode and unit tests: forgotten when the server restarts."""

    def __init__(self) -> None:
        self.users: dict[str, dict] = {}  # google_sub -> row
        self.allowed: set[str] = set()
        self.requests: dict[str, dict] = {}  # email -> {email, name, requested_at}

    def _user(self, row: dict) -> User:
        return User(**row, invited=row["email"] in self.allowed)

    def get(self, user_id: int) -> User | None:
        row = next((r for r in self.users.values() if r["id"] == user_id), None)
        return self._user(row) if row else None

    def sign_in(self, google_sub: str, email: str, display_name: str, role: Role) -> User:
        user_id = self.users[google_sub]["id"] if google_sub in self.users else len(self.users) + 1
        self.users[google_sub] = {"id": user_id, "email": email, "display_name": display_name, "role": role}
        return self._user(self.users[google_sub])

    def is_invited(self, email: str) -> bool:
        return email in self.allowed

    def has_requested(self, email: str) -> bool:
        return email in self.requests

    def request_access(self, email: str, name: str) -> None:
        # setdefault only adds when missing: once per email, like ON CONFLICT DO NOTHING.
        self.requests.setdefault(email, {"email": email, "name": name, "requested_at": datetime.now(timezone.utc)})

    def allow(self, email: str) -> None:
        self.allowed.add(email)

    def revoke(self, email: str) -> bool:
        found = email in self.allowed
        self.allowed.discard(email)
        return found

    def invited(self) -> list[str]:
        return sorted(self.allowed)

    def pending_requests(self) -> list[dict]:
        return sorted((r for r in self.requests.values() if r["email"] not in self.allowed),
                      key=lambda r: r["requested_at"])


ACCESS_USAGE = "Usage: uv run python scripts/access.py allow <email> | revoke <email> | list | requests"


def access_command(args: list[str], users: PostgresUsers | MemoryUsers, admin_emails: set[str]) -> str:
    """scripts/access.py's commands, here so tests can run them on MemoryUsers. Returns what to print."""
    match args:  # structural pattern matching (Python 3.10+): like a switch over the list's shape
        case ["allow", email]:
            users.allow(email.strip().lower())
            return f"Allowed {email.strip().lower()}."
        case ["revoke", email]:
            email = email.strip().lower()
            note = " (still allowed: it is in ADMIN_EMAILS)" if email in admin_emails else ""
            return (f"Revoked {email}{note}." if users.revoke(email) else f"{email} was not on the list{note}.")
        case ["list"]:
            lines = users.invited()
            lines += [f"{email} (admin, from ADMIN_EMAILS)" for email in sorted(admin_emails)]
            return "\n".join(lines) or "Nobody is invited yet."
        case ["requests"]:
            pending = users.pending_requests()
            lines = [f"{r['requested_at']:%Y-%m-%d %H:%M}  {r['email']}  {r['name'] or ''}" for r in pending]
            return "\n".join(lines) or "No pending requests."
        case _:
            return ACCESS_USAGE
