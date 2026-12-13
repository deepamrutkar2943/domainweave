"""Agent Registry — centralized registration and validation of specialist agents.

Design rules:
- All specialists are registered through trusted Python application code.
- No dynamic imports, YAML-defined executable code, or plugin marketplaces.
- Duplicate agent IDs and unknown agent lookups raise AgentRegistryError.
- Metadata exposure (`get_definition`, `list_definitions`) never leaks
  internal runner/subgraph callables.
- Delegation validation enforces default-deny across agent enabled status,
  domain allowlists (`domain.allowed_agents`), agent `permitted_domains`,
  task types, tool scopes, and delegation depth.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from domainweave.agents.schemas import AgentDefinition, AgentResult, AgentTask
from domainweave.core.exceptions import AgentDelegationError, AgentRegistryError

logger = logging.getLogger("domainweave.agents.registry")

# Type alias for a trusted specialist runner (sync or async) wrapping a LangGraph subgraph.
AgentRunner = Callable[[AgentTask], AgentResult | Awaitable[AgentResult]]


class AgentRegistry:
    """Centralized registry mapping AgentDefinitions to trusted specialist runners."""

    def __init__(self) -> None:
        self._agents: dict[str, tuple[AgentDefinition, AgentRunner]] = {}

    def register(
        self,
        definition: AgentDefinition,
        runner: AgentRunner,
    ) -> None:
        """Register an approved specialist agent definition and its runtime runner."""
        if definition.agent_id in self._agents:
            raise AgentRegistryError(
                f"Agent '{definition.agent_id}' is already registered. "
                "Duplicate agent registrations are not allowed."
            )
        if not callable(runner):
            raise AgentRegistryError(f"Runner for agent '{definition.agent_id}' must be callable.")

        self._agents[definition.agent_id] = (definition, runner)
        logger.info(
            "Registered specialist agent '%s' (tasks=%s).",
            definition.agent_id,
            definition.supported_task_types,
        )

    def get(self, agent_id: str) -> tuple[AgentDefinition, AgentRunner]:
        """Retrieve both the AgentDefinition and its runtime runner."""
        if agent_id not in self._agents:
            raise AgentRegistryError(
                f"Agent '{agent_id}' is not registered. Available agents: {sorted(self._agents)}."
            )
        return self._agents[agent_id]

    def get_definition(self, agent_id: str) -> AgentDefinition:
        """Return safe AgentDefinition metadata without exposing internal runners."""
        defn, _ = self.get(agent_id)
        return defn

    def has_agent(self, agent_id: str) -> bool:
        """Return True if an agent with the given ID is registered."""
        return agent_id in self._agents

    def list_agents(self) -> list[str]:
        """Return sorted list of registered specialist agent IDs."""
        return sorted(self._agents)

    def list_definitions(self) -> list[AgentDefinition]:
        """Return all registered AgentDefinitions sorted by agent_id."""
        return [
            defn for defn, _ in sorted(self._agents.values(), key=lambda item: item[0].agent_id)
        ]

    def list_permitted_agents(
        self,
        *,
        domain_id: str,
        domain_allowed_agents: list[str],
    ) -> list[AgentDefinition]:
        """Return enabled AgentDefinitions permitted for the active domain."""
        permitted: list[AgentDefinition] = []
        for defn in self.list_definitions():
            if not defn.enabled:
                continue
            if defn.agent_id not in domain_allowed_agents:
                continue
            if "*" not in defn.permitted_domains and domain_id not in defn.permitted_domains:
                continue
            permitted.append(defn)
        return permitted

    def validate_delegation(
        self,
        task: AgentTask,
        *,
        domain_allowed_agents: list[str],
        domain_allowed_tools: list[str],
        domain_allowed_collections: list[str],
        max_delegation_depth: int,
    ) -> AgentDefinition:
        """Strictly validate a proposed AgentTask against registry and domain policy.

        Raises:
            AgentDelegationError: If the agent is unknown, disabled, not permitted
                in the domain, exceeds depth limits, or requests unauthorized tools/collections.
        """
        if task.delegation_depth > max_delegation_depth:
            raise AgentDelegationError(
                f"Task '{task.task_id}' delegation depth ({task.delegation_depth}) "
                f"exceeds maximum allowed depth ({max_delegation_depth})."
            )

        if not self.has_agent(task.assigned_agent_id):
            raise AgentDelegationError(
                f"Unknown specialist agent '{task.assigned_agent_id}' requested."
            )

        defn = self.get_definition(task.assigned_agent_id)

        if not defn.enabled:
            raise AgentDelegationError(f"Agent '{defn.agent_id}' is currently disabled.")

        if defn.agent_id not in domain_allowed_agents:
            raise AgentDelegationError(
                f"Agent '{defn.agent_id}' is not allowlisted in domain '{task.requesting_domain}'."
            )

        if (
            "*" not in defn.permitted_domains
            and task.requesting_domain not in defn.permitted_domains
        ):
            raise AgentDelegationError(
                f"Agent '{defn.agent_id}' does not permit domain '{task.requesting_domain}'."
            )

        if defn.supported_task_types and task.step_type not in defn.supported_task_types:
            raise AgentDelegationError(
                f"Agent '{defn.agent_id}' does not support task type '{task.step_type}'."
            )

        if task.tool_name:
            if not defn.allowed_tool_names:
                raise AgentDelegationError(
                    f"Agent '{defn.agent_id}' is read-only and cannot invoke tools ('{task.tool_name}')."
                )
            if task.tool_name not in defn.allowed_tool_names:
                raise AgentDelegationError(
                    f"Tool '{task.tool_name}' is outside agent '{defn.agent_id}' allowed_tool_names."
                )
            if task.tool_name not in domain_allowed_tools:
                raise AgentDelegationError(
                    f"Tool '{task.tool_name}' is not allowed in domain '{task.requesting_domain}'."
                )

        if task.collections:
            unauthorized = [c for c in task.collections if c not in domain_allowed_collections]
            if unauthorized:
                raise AgentDelegationError(
                    f"Collections {unauthorized} are not permitted in domain '{task.requesting_domain}'."
                )

        return defn
