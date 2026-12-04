"""Audit events for tool execution and policy decisions.

Provides structured audit logging without requiring a database.
Events are written to the application's existing logging infrastructure
and can optionally be collected via an in-memory sink for testing.

Design rules:
- Never log credentials, personal information, full prompts, or
  sensitive tool arguments.
- Every audit event carries a request_id for correlation.
- Events are append-only; they cannot be modified after creation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

logger = logging.getLogger("domainweave.tools.audit")


class AuditEventType(str, Enum):
    """Types of auditable events."""

    POLICY_DECISION = "policy_decision"
    TOOL_EXECUTION = "tool_execution"
    TOOL_VALIDATION_ERROR = "tool_validation_error"


@dataclass(frozen=True)
class AuditEvent:
    """Structured audit record for a tool-related operation.

    Attributes:
        event_type:       Category of the event.
        request_id:       Unique identifier for the request.
        domain_id:        Active domain at the time of the event.
        tool_name:        Tool involved in the operation.
        principal_id:     Identifier of the execution principal.
        decision:         Policy decision (for policy events).
        execution_status: Execution outcome (for execution events).
        timestamp:        UTC timestamp of the event.
        requires_approval: Whether the tool requires approval.
        metadata:         Additional safe metadata (no secrets).
    """

    event_type: AuditEventType
    request_id: str
    domain_id: str
    tool_name: str
    principal_id: str = "anonymous"
    decision: str | None = None
    execution_status: str | None = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    requires_approval: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class AuditSink:
    """Collects and emits audit events.

    In production, events are logged via the standard logging infrastructure.
    In tests, the in-memory event list can be inspected directly.

    Usage::

        sink = AuditSink()
        sink.record(event)
        assert len(sink.events) == 1
    """

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []

    def record(self, event: AuditEvent) -> None:
        """Record an audit event.

        The event is appended to the in-memory list and also emitted
        through the standard logger at INFO level.
        """
        self._events.append(event)
        logger.info(
            "AUDIT [%s] request=%s domain=%s tool=%s principal=%s decision=%s status=%s",
            event.event_type.value,
            event.request_id,
            event.domain_id,
            event.tool_name,
            event.principal_id,
            event.decision or "-",
            event.execution_status or "-",
        )

    @property
    def events(self) -> list[AuditEvent]:
        """Return the list of recorded events (read-only copy)."""
        return list(self._events)

    def clear(self) -> None:
        """Clear all recorded events.  Primarily for testing."""
        self._events.clear()

    @staticmethod
    def generate_request_id() -> str:
        """Generate a unique request ID for audit correlation."""
        return str(uuid4())

