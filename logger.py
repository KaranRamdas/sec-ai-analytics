"""
Structured logging for SEC AI Analytics.

The original code relied on bare `print()` calls, which meant:
    - silent tier fallthroughs were invisible
    - token spend was never tracked
    - no way to measure latency or retry rate

This module centralizes structured logging. Every log record is JSON, which
makes it trivially forwardable to Datadog / CloudWatch / Splunk in production.
Locally, JSON logs are also human-readable enough to grep.

Usage:
    from logger import get_logger, log_event

    log = get_logger(__name__)
    log.info("tier_selected", extra={"tier": "multi_metric", "question": q})

    # or the one-liner helper:
    log_event("tier_selected", tier="multi_metric", question=q)
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator


_LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()


class JsonFormatter(logging.Formatter):
    """Minimal JSON formatter. Deliberately dependency-free."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        # Merge any structured `extra=` fields.
        reserved = {
            "name", "msg", "args", "levelname", "levelno", "pathname",
            "filename", "module", "exc_info", "exc_text", "stack_info",
            "lineno", "funcName", "created", "msecs", "relativeCreated",
            "thread", "threadName", "processName", "process", "message",
        }
        for key, value in record.__dict__.items():
            if key in reserved or key.startswith("_"):
                continue
            try:
                json.dumps(value)  # make sure it's serializable
                payload[key] = value
            except (TypeError, ValueError):
                payload[key] = str(value)

        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def _configure_root_logger() -> None:
    root = logging.getLogger()
    if getattr(root, "_secai_configured", False):
        return

    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(JsonFormatter())

    root.handlers = [handler]
    root.setLevel(_LOG_LEVEL)
    root._secai_configured = True  # type: ignore[attr-defined]


def get_logger(name: str) -> logging.Logger:
    _configure_root_logger()
    return logging.getLogger(name)


def log_event(event: str, level: str = "INFO", **fields: Any) -> None:
    """Shorthand for a structured info log with no message body."""
    log = get_logger("secai")
    log.log(getattr(logging, level.upper(), logging.INFO), event, extra=fields)


@contextmanager
def timed(event: str, **fields: Any) -> Iterator[Dict[str, Any]]:
    """
    Context manager that logs a `<event>.start` + `<event>.end` pair with
    elapsed milliseconds. Yields a mutable dict the caller can add fields to
    before the end-event is emitted.

    Example:
        with timed("tier.single_metric", question=q) as span:
            metric, sql, df = get_metric_df(q, engine)
            span["metric"] = metric
            span["row_count"] = len(df)
    """
    span: Dict[str, Any] = dict(fields)
    start = time.perf_counter()
    log_event(f"{event}.start", **span)
    try:
        yield span
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        log_event(f"{event}.end", status="ok", elapsed_ms=elapsed_ms, **span)
    except Exception as exc:  # noqa: BLE001 - we log-and-reraise
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        log_event(
            f"{event}.end",
            level="ERROR",
            status="error",
            elapsed_ms=elapsed_ms,
            error_type=type(exc).__name__,
            error=str(exc),
            **span,
        )
        raise
