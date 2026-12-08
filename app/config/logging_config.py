"""Application logging with automatic secret redaction."""
from __future__ import annotations

import logging
import sys
from typing import Iterable

_REDACTED = "***REDACTED***"
_HANDLER_NAME = "research_assistant_console"


class SecretRedactingFilter(logging.Filter):
    """Replace any known secret value found in a log message."""

    def __init__(self, secrets: Iterable[str]) -> None:
        super().__init__()
        # Ignore very short values to avoid mangling ordinary text.
        self._secrets = [s for s in secrets if s and len(s) >= 4]

    def filter(self, record: logging.LogRecord) -> bool:
        if self._secrets:
            message = record.getMessage()
            redacted = message
            for secret in self._secrets:
                redacted = redacted.replace(secret, _REDACTED)
            if redacted != message:
                record.msg, record.args = redacted, ()
        return True


def configure_logging(level: str = "INFO", secrets: Iterable[str] = ()) -> None:
    """Configure root logging (idempotent: safe to call repeatedly)."""
    root = logging.getLogger()
    root.setLevel(level.upper())
    for handler in list(root.handlers):
        if handler.get_name() == _HANDLER_NAME:
            root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    )
    handler.addFilter(SecretRedactingFilter(secrets))
    root.addHandler(handler)
