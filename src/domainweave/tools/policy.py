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

    Constructed exclusively by server-side authentication dependencies,
    never from client request bodies or unverified headers.
    """

    principal_id: str = "anonymous"
    tenant_id: str = "default"
    roles: frozenset[str] = field(default_factory=frozenset)
    permissions: frozenset[str] = field(default_factory=frozenset)
    is_authenticated: bool = False
    auth_method: str = "unauthenticated"

    @classmethod
    def unauthenticated(cls, *, tenant_id: str = "default") -> ExecutionPrincipal:
        """Create an explicit unauthenticated principal with zero roles/permissions."""
        return cls(
            principal_id="anonymous",
            tenant_id=tenant_id,
            roles=frozenset(),
            permissions=frozenset(),
            is_authenticated=False,
            auth_method="unauthenticated",
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize principal context into a plain JSON-safe dictionary."""
        return {
            "principal_id": self.principal_id,
            "tenant_id": self.tenant_id,
            "roles": sorted(self.roles),
            "permissions": sorted(self.permissions),
            "is_authenticated": self.is_authenticated,
            "auth_method": self.auth_method,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object] | None) -> ExecutionPrincipal:
        """Reconstruct a server-side ExecutionPrincipal from internal state."""
        if not data:
            return cls.unauthenticated()
        raw_roles = data.get("roles") or []
        raw_perms = data.get("permissions") or []
        return cls(
            principal_id=str(data.get("principal_id") or "anonymous"),
            tenant_id=str(data.get("tenant_id") or "default"),
            roles=frozenset(str(r) for r in raw_roles)
            if isinstance(raw_roles, (list, set, tuple, frozenset))
            else frozenset(),
            permissions=frozenset(str(p) for p in raw_perms)
            if isinstance(raw_perms, (list, set, tuple, frozenset))
            else frozenset(),
            is_authenticated=bool(data.get("is_authenticated", False)),
            auth_method=str(data.get("auth_method") or "unauthenticated"),
        )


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
        logger.info(
            "ALLOW: Tool '%s' authorized for principal '%s'.", tool_name, principal.principal_id
        )
        return PolicyResult(
            decision=PolicyDecision.ALLOW,
            reason="All policy checks passed.",
            tool_name=tool_name,
        )
