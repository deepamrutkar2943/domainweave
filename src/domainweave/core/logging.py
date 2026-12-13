"""Centralized structured logging, correlation context, and secret redaction."""

from __future__ import annotations

import json
import logging
import re
import sys
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from typing import Any

_LOGGER_NAME = "domainweave"
_configured = False

_CORRELATION_CTX: ContextVar[dict[str, str] | None] = ContextVar(
    "domainweave_correlation", default=None
)

# Patterns scrubbed before any log message or format argument is emitted
_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-._~+/]+=*"), r"\1[REDACTED]"),
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
        "[REDACTED_JWT]",
    ),
    (re.compile(r"\b(?:nvapi-|sk-)[A-Za-z0-9\-_]{10,}\b"), "[REDACTED_KEY]"),
    (
        re.compile(
            r"(?i)\b(password|passwd|secret|api_key|apikey|token|authorization)"
            r"(\s*[=:]\s*)([^\s,;\"']+)"
        ),
        r"\1\2[REDACTED]",
    ),
)


def redact_sensitive_text(text: str) -> str:
    """Scrub known credential, bearer token, and JWT patterns from log text."""
    scrubbed = text
    for pattern, replacement in _REDACT_PATTERNS:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


def set_correlation_context(**fields: str | None) -> Token[dict[str, str] | None]:
    """Bind non-empty correlation fields to the current async execution context."""
    current = dict(_CORRELATION_CTX.get() or {})
    for key, val in fields.items():
        if val is not None and str(val).strip():
            current[key] = str(val).strip()
    return _CORRELATION_CTX.set(current)


def reset_correlation_context(token: Token[dict[str, str] | None]) -> None:
    """Restore previous correlation context using its ContextVar token."""
    _CORRELATION_CTX.reset(token)


def get_correlation_context() -> dict[str, str]:
    """Return a copy of active correlation fields."""
    return dict(_CORRELATION_CTX.get() or {})


class CorrelationAndRedactionFilter(logging.Filter):
    """Inject active correlation IDs and redact secret patterns from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        ctx = _CORRELATION_CTX.get() or {}
        record.request_id = ctx.get("request_id", "-")
        record.thread_id = ctx.get("thread_id", "-")
        record.tenant_id = ctx.get("tenant_id", "-")
        record.domain_id = ctx.get("domain_id", "-")

        # Format first if args are present, then redact and clear args so nothing leaks
        rendered = record.getMessage()
        scrubbed = redact_sensitive_text(rendered)
        if scrubbed != rendered:
            record.msg = scrubbed
            record.args = ()
        return True


class JsonLogFormatter(logging.Formatter):
    """Emit structured single-line JSON log entries safe for log aggregators."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_sensitive_text(record.getMessage()),
            "request_id": getattr(record, "request_id", "-"),
            "thread_id": getattr(record, "thread_id", "-"),
            "tenant_id": getattr(record, "tenant_id", "-"),
            "domain_id": getattr(record, "domain_id", "-"),
        }
        if record.exc_info and record.exc_info[0] is not None:
            payload["error_type"] = record.exc_info[0].__name__
        return json.dumps(payload, separators=(",", ":"))


def configure_logging(level: str = "INFO", *, log_format: str = "text") -> None:
    """Configure application-wide logging idempotently.

    Args:
        level:      Python log-level name ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL').
        log_format: 'text' (human-readable) or 'json' (structured single-line JSON).
    """
    global _configured
    if _configured:
        return

    numeric_level = logging.getLevelName(level.upper())
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    if log_format.strip().lower() == "json":
        formatter: logging.Formatter = JsonLogFormatter()
    else:
        formatter = logging.Formatter(
            fmt=(
                "%(asctime)s | %(levelname)-8s | %(name)s | "
                "req=%(request_id)s tenant=%(tenant_id)s | %(message)s"
            ),
            datefmt="%Y-%m-%dT%H:%M:%S",
        )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.setLevel(numeric_level)
    handler.addFilter(CorrelationAndRedactionFilter())

    app_logger = logging.getLogger(_LOGGER_NAME)
    if not app_logger.handlers:
        app_logger.addHandler(handler)

    app_logger.setLevel(numeric_level)
    app_logger.propagate = False
    _configured = True


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger scoped under the 'domainweave' namespace."""
    if name:
        return logging.getLogger(f"{_LOGGER_NAME}.{name}")
    return logging.getLogger(_LOGGER_NAME)
