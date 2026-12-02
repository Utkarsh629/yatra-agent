"""Manage who may sign in (invite-only). Uses Neon; no LLM.
Run: uv run python scripts/access.py allow <email> | revoke <email> | list | requests
Revoking works at once: the API checks the invite list on every request."""

import sys

from psycopg_pool import ConnectionPool

from yatra.api.users import ACCESS_USAGE, PostgresUsers, access_command, admin_emails
from yatra.config import require
from yatra.graph.build import CONNECTION_KWARGS


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(ACCESS_USAGE)
    with ConnectionPool(require("DATABASE_URL"), kwargs=CONNECTION_KWARGS, min_size=1, max_size=1) as pool:
        print(access_command(sys.argv[1:], PostgresUsers(pool), admin_emails()))


if __name__ == "__main__":
    main()
