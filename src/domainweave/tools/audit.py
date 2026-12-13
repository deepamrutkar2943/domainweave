"""Audit events for tool execution, policy decisions, and agent delegations.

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

from domainweave.core.metrics import MetricsCollector

logger = logging.getLogger("domainweave.tools.audit")


class AuditEventType(str, Enum):
    """Types of auditable events."""

    POLICY_DECISION = "policy_decision"
    TOOL_EXECUTION = "tool_execution"
    TOOL_VALIDATION_ERROR = "tool_validation_error"
    AGENT_DELEGATION = "agent_delegation"
    AGENT_RESULT = "agent_result"
    AGENT_VALIDATION_ERROR = "agent_validation_error"


@dataclass(frozen=True)
class AuditEvent:
    """Structured audit record for tool or specialist agent operations.

    Attributes:
        event_type:        Category of the event.
        request_id:        Parent execution / request correlation ID.
        domain_id:         Active domain at the time of the event.
        tenant_id:         Tenant owning the request/resource.
        tool_name:         Tool involved (or 'agent:<agent_id>' for agent events).
        principal_id:      Identifier of the execution principal.
        decision:          Policy or delegation decision.
        execution_status:  Execution outcome status.
        timestamp:         UTC timestamp of the event.
        requires_approval: Whether approval is required.
        agent_id:          Specialist agent identifier, when applicable.
        task_id:           AgentTask identifier, when applicable.
        duration_ms:       Execution duration in milliseconds, when measured.
        metadata:          Additional safe metadata (no secrets or full prompts).
    """

    event_type: AuditEventType
    request_id: str
    domain_id: str
    tenant_id: str = "default"
    tool_name: str = ""
    principal_id: str = "anonymous"
    decision: str | None = None
    execution_status: str | None = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    requires_approval: bool = False
    agent_id: str | None = None
    task_id: str | None = None
    duration_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class AuditSink:
    """Collects and emits audit events.

    In production, events are logged via the standard logging infrastructure.
    In tests, the in-memory event list can be inspected directly.
    """

    def __init__(self, *, metrics: MetricsCollector | None = None) -> None:
        self._events: list[AuditEvent] = []
        self._metrics = metrics

    def record(self, event: AuditEvent) -> None:
        """Record an audit event in memory and emit a safe structured log line."""
        self._events.append(event)
        if self._metrics is not None:
            if event.event_type in (
                AuditEventType.TOOL_EXECUTION,
                AuditEventType.TOOL_VALIDATION_ERROR,
            ):
                self._metrics.record_tool_execution(
                    status=event.execution_status or "unknown",
                )
            elif event.event_type == AuditEventType.POLICY_DECISION and event.decision in (
                "deny",
                "require_approval",
            ):
                self._metrics.record_tool_execution(status=event.decision)
            elif event.event_type == AuditEventType.AGENT_RESULT:
                self._metrics.record_agent_invocation(
                    status=event.execution_status or "unknown",
                    duration_ms=event.duration_ms or 0.0,
                )
        logger.info(
            "AUDIT [%s] request=%s domain=%s tenant=%s tool=%s agent=%s task=%s "
            "principal=%s decision=%s status=%s duration_ms=%s",
            event.event_type.value,
            event.request_id,
            event.domain_id,
            event.tenant_id,
            event.tool_name or "-",
            event.agent_id or "-",
            event.task_id or "-",
            event.principal_id,
            event.decision or "-",
            event.execution_status or "-",
            f"{event.duration_ms:.2f}" if event.duration_ms is not None else "-",
        )

    @property
    def events(self) -> list[AuditEvent]:
        """Return the list of recorded events (read-only copy)."""
        return list(self._events)

    def clear(self) -> None:
        """Clear all recorded events. Primarily for testing."""
        self._events.clear()

    @staticmethod
    def generate_request_id() -> str:
        """Generate a unique request ID for audit correlation."""
        return str(uuid4())
