"""Settings come from environment variables, loaded from .env on import."""

import os

from dotenv import load_dotenv

load_dotenv()  # fills os.environ from .env; real env vars (e.g. on Render) take precedence


def require(name: str) -> str:
    """Return a required setting, or fail with a message that says how to fix it."""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing setting {name}. Add it to .env (see .env.example).")
    return value


def log_level() -> str:
    """LOG_LEVEL from .env (default INFO); DEBUG shows the full tracebacks of handled failures."""
    return os.getenv("LOG_LEVEL", "INFO").upper()
