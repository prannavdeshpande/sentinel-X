"""Structured logging (structlog). JSON in production, pretty console locally."""

from __future__ import annotations

import logging
import os
import sys
from typing import Any

import structlog

_CONFIGURED = False


def configure_logging(level: str | None = None, json_logs: bool | None = None) -> None:
    global _CONFIGURED
    level = (level or os.getenv("SENTINELX_LOG_LEVEL", "INFO")).upper()
    if json_logs is None:
        json_logs = os.getenv("SENTINELX_JSON_LOGS", "0") == "1"
    logging.basicConfig(stream=sys.stderr, level=level, format="%(message)s")
    renderer: Any = (
        structlog.processors.JSONRenderer() if json_logs else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level)),
        cache_logger_on_first_use=True,
    )
    _CONFIGURED = True


def get_logger(name: str = "sentinelx", **bind: Any) -> Any:
    if not _CONFIGURED:
        configure_logging()
    return structlog.get_logger(name).bind(**bind)
