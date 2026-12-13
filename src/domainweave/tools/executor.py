"""Tool Executor — application-owned tool invocation with full authorization.

The executor is the only code path that invokes tool implementations.
It enforces the following sequence:
1. Resolve the tool from the registry.
2. Validate arguments against the tool's input schema.
3. Re-check policy immediately before execution.
4. Invoke the trusted implementation only when authorized.
5. Validate the result against the tool's output schema.
6. Normalize errors into stable application errors.

The model never receives direct access to tool implementation objects,
secrets, or raw Python exceptions.
"""

from __future__ import annotations

import logging
from typing import Any

import jsonschema

from domainweave.core.exceptions import ToolExecutionError, ToolRegistryError
from domainweave.tools.audit import AuditEvent, AuditEventType, AuditSink
from domainweave.tools.policy import ExecutionPrincipal, PolicyDecision, PolicyEngine
from domainweave.tools.registry import ToolRegistry
from domainweave.tools.schemas import ToolExecutionResult, ToolExecutionStatus

logger = logging.getLogger("domainweave.tools.executor")


class ToolExecutor:
    """Securely executes registered tools with full policy enforcement.

    Usage::

        executor = ToolExecutor(registry, policy_engine, audit_sink)
        result = executor.execute(
            tool_name="lookup_payment_status",
            arguments={"payment_id": "PAY-001"},
            domain_id="payments",
            domain_allowed_tools=["lookup_payment_status"],
            principal=ExecutionPrincipal.unauthenticated(),
            request_id="req-123",
        )
    """

    def __init__(
        self,
        registry: ToolRegistry,
        policy_engine: PolicyEngine,
        audit_sink: AuditSink,
    ) -> None:
        self._registry = registry
        self._policy_engine = policy_engine
        self._audit_sink = audit_sink

    def execute(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        domain_id: str,
        domain_allowed_tools: list[str],
        principal: ExecutionPrincipal,
        request_id: str,
    ) -> ToolExecutionResult:
        """Execute a tool invocation with full authorization and validation.

        Args:
            tool_name:           Name of the tool to invoke.
            arguments:           Arguments proposed by the model (untrusted).
            domain_id:           Active domain identifier.
            domain_allowed_tools: Tools the domain permits.
            principal:           Server-side execution principal.
            request_id:          Unique request identifier for audit correlation.

        Returns:
            A ToolExecutionResult with the outcome.
        """
        # 1. Resolve tool from registry
        try:
            definition, implementation = self._registry.get(tool_name)
        except ToolRegistryError:
            self._audit_sink.record(
                AuditEvent(
                    event_type=AuditEventType.POLICY_DECISION,
                    request_id=request_id,
                    domain_id=domain_id,
                    tenant_id=principal.tenant_id,
                    tool_name=tool_name,
                    principal_id=principal.principal_id,
                    decision=PolicyDecision.DENY.value,
                    metadata={"reason": "Tool not registered."},
                )
            )
            return ToolExecutionResult(
                tool_name=tool_name,
                status=ToolExecutionStatus.DENIED,
                error_message=f"Tool '{tool_name}' is not registered.",
            )

        # 2. Validate arguments against input schema
        try:
            self._validate_schema(arguments, definition.input_schema, "input")
        except ToolExecutionError as exc:
            self._audit_sink.record(
                AuditEvent(
                    event_type=AuditEventType.TOOL_VALIDATION_ERROR,
                    request_id=request_id,
                    domain_id=domain_id,
                    tenant_id=principal.tenant_id,
                    tool_name=tool_name,
                    principal_id=principal.principal_id,
                    execution_status=ToolExecutionStatus.VALIDATION_ERROR.value,
                    metadata={"reason": str(exc)},
                )
            )
            return ToolExecutionResult(
                tool_name=tool_name,
                status=ToolExecutionStatus.VALIDATION_ERROR,
                error_message=str(exc),
            )

        # 3. Re-check policy immediately before execution
        policy_result = self._policy_engine.evaluate(
            tool_definition=definition,
            domain_allowed_tools=domain_allowed_tools,
            principal=principal,
        )

        self._audit_sink.record(
            AuditEvent(
                event_type=AuditEventType.POLICY_DECISION,
                request_id=request_id,
                domain_id=domain_id,
                tenant_id=principal.tenant_id,
                tool_name=tool_name,
                principal_id=principal.principal_id,
                decision=policy_result.decision.value,
                requires_approval=definition.requires_approval,
                metadata={"reason": policy_result.reason},
            )
        )

        # 4. Handle DENY
        if policy_result.decision == PolicyDecision.DENY:
            return ToolExecutionResult(
                tool_name=tool_name,
                status=ToolExecutionStatus.DENIED,
                error_message=policy_result.reason,
            )

        # 5. Handle REQUIRE_APPROVAL
        if policy_result.decision == PolicyDecision.REQUIRE_APPROVAL:
            return ToolExecutionResult(
                tool_name=tool_name,
                status=ToolExecutionStatus.PENDING_APPROVAL,
                requires_approval=True,
                error_message=policy_result.reason,
            )

        # 6. Execute the trusted implementation (ALLOW)
        try:
            raw_result = implementation(arguments)
        except Exception as exc:
            logger.error(
                "Tool '%s' implementation failed: %s",
                tool_name,
                type(exc).__name__,
            )
            self._audit_sink.record(
                AuditEvent(
                    event_type=AuditEventType.TOOL_EXECUTION,
                    request_id=request_id,
                    domain_id=domain_id,
                    tenant_id=principal.tenant_id,
                    tool_name=tool_name,
                    principal_id=principal.principal_id,
                    decision=PolicyDecision.ALLOW.value,
                    execution_status=ToolExecutionStatus.EXECUTION_ERROR.value,
                )
            )
            return ToolExecutionResult(
                tool_name=tool_name,
                status=ToolExecutionStatus.EXECUTION_ERROR,
                error_message="Tool execution failed. Please try again.",
            )

        # 7. Validate output against output schema
        try:
            self._validate_schema(raw_result, definition.output_schema, "output")
        except ToolExecutionError:
            self._audit_sink.record(
                AuditEvent(
                    event_type=AuditEventType.TOOL_VALIDATION_ERROR,
                    request_id=request_id,
                    domain_id=domain_id,
                    tenant_id=principal.tenant_id,
                    tool_name=tool_name,
                    principal_id=principal.principal_id,
                    execution_status=ToolExecutionStatus.VALIDATION_ERROR.value,
                    metadata={"reason": "Output schema validation failed."},
                )
            )
            return ToolExecutionResult(
                tool_name=tool_name,
                status=ToolExecutionStatus.VALIDATION_ERROR,
                error_message="Tool produced invalid output.",
            )

        # 8. Success
        self._audit_sink.record(
            AuditEvent(
                event_type=AuditEventType.TOOL_EXECUTION,
                request_id=request_id,
                domain_id=domain_id,
                tenant_id=principal.tenant_id,
                tool_name=tool_name,
                principal_id=principal.principal_id,
                decision=PolicyDecision.ALLOW.value,
                execution_status=ToolExecutionStatus.SUCCESS.value,
            )
        )

        return ToolExecutionResult(
            tool_name=tool_name,
            status=ToolExecutionStatus.SUCCESS,
            result=raw_result,
        )

    @staticmethod
    def _validate_schema(
        data: dict[str, Any],
        schema: dict[str, Any],
        label: str,
    ) -> None:
        """Validate data against a JSON Schema.

        Raises:
            ToolExecutionError: If validation fails.
        """
        try:
            jsonschema.validate(instance=data, schema=schema)
        except jsonschema.ValidationError as exc:
            raise ToolExecutionError(f"Tool {label} validation failed: {exc.message}") from exc
        except jsonschema.SchemaError as exc:
            raise ToolExecutionError(f"Tool {label} schema is invalid: {exc.message}") from exc
