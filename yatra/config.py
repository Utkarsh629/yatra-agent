"""Settings come from environment variables, loaded from .env on import."""

import logging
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


def flag(name: str) -> bool:
    """A true/false setting: only "true" (any case) switches it on."""
    return os.getenv(name, "false").lower() == "true"


def setup_logging() -> None:
    """Root at WARNING keeps libraries quiet (httpx, google_genai...); LOG_LEVEL applies to our own
    "yatra.*" loggers only. Their records still reach the root's handler, which has no level filter."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("yatra").setLevel(log_level())
