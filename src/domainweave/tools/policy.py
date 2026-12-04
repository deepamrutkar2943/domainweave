"""Policy Engine — deterministic authorization for tool execution.

The Policy Engine evaluates whether a tool invocation is permitted
given the current domain, tool definition, and execution principal.

Design rules:
- Default-deny: unknown tools, missing permissions, invalid context → DENY.
- Identity and permissions come from trusted server-side context, never
  from the user request body.
- PolicyDecision is the only output: ALLOW, DENY, or REQUIRE_APPROVAL.
- This module does not execute tools or modify registry state.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

from domainweave.tools.schemas import ToolDefinition

logger = logging.getLogger("domainweave.tools.policy")


class PolicyDecision(str, Enum):
    """Outcome of a policy evaluation."""

    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"


@dataclass(frozen=True)
class ExecutionPrincipal:
    """Trusted execution context for the requesting actor.

    This is constructed by server-side code, never from client input.
    When authentication is not implemented, use the default unauthenticated
    principal which has no permissions and no privileged identity.

    Attributes:
        principal_id: Stable identifier for the actor (e.g. user ID, service name).
        permissions:  Set of permission identifiers the actor holds.
        is_authenticated: Whether the actor's identity has been verified.
    """

    principal_id: str = "anonymous"
    permissions: frozenset[str] = field(default_factory=frozenset)
    is_authenticated: bool = False

    @classmethod
    def unauthenticated(cls) -> ExecutionPrincipal:
        """Create the default unauthenticated principal with no permissions."""
        return cls()


@dataclass(frozen=True)
class PolicyResult:
    """Full result of a policy evaluation.

    Attributes:
        decision:  The authorization decision.
        reason:    Human-readable explanation of the decision.
        tool_name: The tool that was evaluated.
    """

    decision: PolicyDecision
    reason: str
    tool_name: str


class PolicyEngine:
    """Evaluates tool execution authorization.

    Checks are evaluated in strict order:
    1. Tool exists in the registry.
    2. Tool is enabled.
    3. Domain allows the tool.
    4. Principal has required permissions.
    5. Tool requires approval.
    6. Otherwise: ALLOW.

    Usage::

        engine = PolicyEngine()
        result = engine.evaluate(
            tool_definition=defn,
            domain_allowed_tools=["lookup_payment_status"],
            principal=ExecutionPrincipal.unauthenticated(),
        )
    """

    def evaluate(
        self,
        tool_definition: ToolDefinition,
        domain_allowed_tools: list[str],
        principal: ExecutionPrincipal,
    ) -> PolicyResult:
        """Evaluate whether a tool execution is permitted.

        Args:
            tool_definition:    The tool's validated definition.
            domain_allowed_tools: Tool names the active domain permits.
            principal:          The execution principal (server-side).

        Returns:
            A PolicyResult with the decision and reason.
        """
        tool_name = tool_definition.name

        # 1. Tool must be enabled
        if not tool_definition.enabled:
            logger.info("DENY: Tool '%s' is disabled.", tool_name)
            return PolicyResult(
                decision=PolicyDecision.DENY,
                reason=f"Tool '{tool_name}' is currently disabled.",
                tool_name=tool_name,
            )

        # 2. Domain must allow the tool
        if tool_name not in domain_allowed_tools:
            logger.info("DENY: Tool '%s' not in domain allowed list.", tool_name)
            return PolicyResult(
                decision=PolicyDecision.DENY,
                reason=(
                    f"Tool '{tool_name}' is not permitted in the active domain. "
                    f"Allowed tools: {sorted(domain_allowed_tools)}."
                ),
                tool_name=tool_name,
            )

        # 3. Principal must have required permissions
        required = set(tool_definition.required_permissions)
        if required:
            held = set(principal.permissions)
            missing = required - held
            if missing:
                logger.info(
                    "DENY: Principal '%s' missing permissions %s for tool '%s'.",
                    principal.principal_id,
                    sorted(missing),
                    tool_name,
                )
                return PolicyResult(
                    decision=PolicyDecision.DENY,
                    reason=(
                        f"Principal '{principal.principal_id}' lacks required "
                        f"permissions: {sorted(missing)}."
                    ),
                    tool_name=tool_name,
                )

        # 4. Tool requires approval
        if tool_definition.requires_approval:
            logger.info("REQUIRE_APPROVAL: Tool '%s' requires explicit approval.", tool_name)
            return PolicyResult(
                decision=PolicyDecision.REQUIRE_APPROVAL,
                reason=f"Tool '{tool_name}' requires explicit approval before execution.",
                tool_name=tool_name,
            )

        # 5. All checks passed
        logger.info("ALLOW: Tool '%s' authorized for principal '%s'.", tool_name, principal.principal_id)
        return PolicyResult(
            decision=PolicyDecision.ALLOW,
            reason="All policy checks passed.",
            tool_name=tool_name,
        )

