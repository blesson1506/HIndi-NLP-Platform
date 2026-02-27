"""
Structured logging with Rich — colorized, timestamped output.
"""
from __future__ import annotations

import logging
import sys
from typing import Optional

from rich.console import Console
from rich.logging import RichHandler

_console = Console(stderr=True)


def get_logger(name: str, level: Optional[int] = None) -> logging.Logger:
    """Get a Rich-formatted logger.

    Args:
        name: Logger name (typically __name__)
        level: Logging level (default: INFO)
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = RichHandler(
            console=_console,
            show_path=True,
            show_time=True,
            rich_tracebacks=True,
            tracebacks_show_locals=False,
            markup=True,
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)

    logger.setLevel(level or logging.INFO)
    return logger


def setup_root_logger(level: int = logging.INFO) -> None:
    """Configure root logger with Rich handler."""
    root = logging.getLogger()
    root.handlers.clear()
    handler = RichHandler(
        console=_console,
        show_path=False,
        show_time=True,
        rich_tracebacks=True,
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(handler)
    root.setLevel(level)

    # Suppress noisy libraries
    for name in ["urllib3", "httpx", "httpcore", "openai", "google"]:
        logging.getLogger(name).setLevel(logging.WARNING)
