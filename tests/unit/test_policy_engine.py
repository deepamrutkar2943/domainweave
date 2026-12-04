"""Unit tests for the Policy Engine and Principal permissions."""

from domainweave.tools.policy import (
    ExecutionPrincipal,
    PolicyDecision,
    PolicyEngine,
)
from domainweave.tools.schemas import RiskLevel, ToolDefinition


def make_tool_defn(
    name: str = "sample_tool",
    enabled: bool = True,
    requires_approval: bool = False,
    required_permissions: list[str] | None = None,
) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description="Sample tool for policy tests",
        input_schema={"type": "object"},
        output_schema={"type": "object"},
        risk_level=RiskLevel.READ_ONLY,
        enabled=enabled,
        requires_approval=requires_approval,
        required_permissions=required_permissions or [],
    )


class TestPolicyEngine:
    def test_allow_when_all_checks_pass(self) -> None:
        engine = PolicyEngine()
        tool = make_tool_defn("lookup_data")
        principal = ExecutionPrincipal.unauthenticated()

        result = engine.evaluate(
            tool_definition=tool,
            domain_allowed_tools=["lookup_data"],
            principal=principal,
        )
        assert result.decision == PolicyDecision.ALLOW
        assert "passed" in result.reason.lower()

    def test_deny_when_tool_is_disabled(self) -> None:
        engine = PolicyEngine()
        tool = make_tool_defn("disabled_tool", enabled=False)

        result = engine.evaluate(
            tool_definition=tool,
            domain_allowed_tools=["disabled_tool"],
            principal=ExecutionPrincipal.unauthenticated(),
        )
        assert result.decision == PolicyDecision.DENY
        assert "disabled" in result.reason.lower()

    def test_deny_when_tool_not_allowed_by_domain(self) -> None:
        engine = PolicyEngine()
        tool = make_tool_defn("restricted_tool")

        result = engine.evaluate(
            tool_definition=tool,
            domain_allowed_tools=["other_tool"],
            principal=ExecutionPrincipal.unauthenticated(),
        )
        assert result.decision == PolicyDecision.DENY
        assert "not permitted in the active domain" in result.reason

    def test_deny_when_principal_lacks_permission(self) -> None:
        engine = PolicyEngine()
        tool = make_tool_defn("admin_tool", required_permissions=["admin:write"])
        unprivileged_principal = ExecutionPrincipal(
            principal_id="user_1",
            permissions=frozenset(["read:general"]),
            is_authenticated=True,
        )

        result = engine.evaluate(
            tool_definition=tool,
            domain_allowed_tools=["admin_tool"],
            principal=unprivileged_principal,
        )
        assert result.decision == PolicyDecision.DENY
        assert "lacks required permissions" in result.reason

    def test_allow_when_principal_has_required_permission(self) -> None:
        engine = PolicyEngine()
        tool = make_tool_defn("admin_tool", required_permissions=["admin:write"])
        privileged_principal = ExecutionPrincipal(
            principal_id="admin_1",
            permissions=frozenset(["admin:write"]),
            is_authenticated=True,
        )

        result = engine.evaluate(
            tool_definition=tool,
            domain_allowed_tools=["admin_tool"],
            principal=privileged_principal,
        )
        assert result.decision == PolicyDecision.ALLOW

    def test_require_approval_decision(self) -> None:
        engine = PolicyEngine()
        tool = make_tool_defn("refund_tool", requires_approval=True)

        result = engine.evaluate(
            tool_definition=tool,
            domain_allowed_tools=["refund_tool"],
            principal=ExecutionPrincipal.unauthenticated(),
        )
        assert result.decision == PolicyDecision.REQUIRE_APPROVAL
        assert "explicit approval" in result.reason.lower()

    def test_unauthenticated_principal_has_no_permissions(self) -> None:
        principal = ExecutionPrincipal.unauthenticated()
        assert principal.permissions == frozenset()
        assert principal.is_authenticated is False
        assert principal.principal_id == "anonymous"
