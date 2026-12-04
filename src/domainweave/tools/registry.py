"""Tool Registry — centralized registration and retrieval of tool definitions.

The registry maps validated ToolDefinition objects to trusted Python
implementations.  All tool registration happens through application code
at startup, never through user requests, model outputs, or YAML config.

Design rules:
- Duplicate registrations are rejected.
- Unknown tools raise ToolRegistryError.
- Tool metadata is exposed without exposing implementation internals.
- Implementations are plain Python callables: (dict) -> dict.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from domainweave.core.exceptions import ToolRegistryError
from domainweave.tools.schemas import ToolDefinition

logger = logging.getLogger("domainweave.tools.registry")

# Type alias for tool implementations.
# A tool implementation receives validated arguments and returns a result dict.
ToolImplementation = Callable[[dict[str, Any]], dict[str, Any]]


class ToolRegistry:
    """Centralized registry for tool definitions and their implementations.

    Usage::

        registry = ToolRegistry()
        registry.register(definition, implementation_fn)
        defn, impl = registry.get("tool_name")
    """

    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolDefinition, ToolImplementation]] = {}

    def register(
        self,
        definition: ToolDefinition,
        implementation: ToolImplementation,
    ) -> None:
        """Register a tool definition with its trusted implementation.

        Args:
            definition:     Validated tool metadata.
            implementation: Trusted Python callable that executes the tool.

        Raises:
            ToolRegistryError: If a tool with the same name is already registered.
        """
        if definition.name in self._tools:
            raise ToolRegistryError(
                f"Tool '{definition.name}' is already registered. "
                "Duplicate registrations are not allowed."
            )
        if not callable(implementation):
            raise ToolRegistryError(
                f"Implementation for tool '{definition.name}' is not callable."
            )
        self._tools[definition.name] = (definition, implementation)
        logger.info("Registered tool '%s' (risk=%s).", definition.name, definition.risk_level.value)

    def get(self, tool_name: str) -> tuple[ToolDefinition, ToolImplementation]:
        """Retrieve a tool definition and its implementation by name.

        Args:
            tool_name: Unique tool identifier.

        Returns:
            A tuple of (ToolDefinition, ToolImplementation).

        Raises:
            ToolRegistryError: If the tool is not registered.
        """
        if tool_name not in self._tools:
            raise ToolRegistryError(
                f"Tool '{tool_name}' is not registered. "
                f"Available tools: {sorted(self._tools)}."
            )
        return self._tools[tool_name]

    def get_definition(self, tool_name: str) -> ToolDefinition:
        """Retrieve only the tool definition (no implementation exposed).

        Args:
            tool_name: Unique tool identifier.

        Returns:
            The ToolDefinition for the named tool.

        Raises:
            ToolRegistryError: If the tool is not registered.
        """
        defn, _ = self.get(tool_name)
        return defn

    def has_tool(self, tool_name: str) -> bool:
        """Check whether a tool is registered."""
        return tool_name in self._tools

    def list_tools(self) -> list[str]:
        """Return sorted list of registered tool names."""
        return sorted(self._tools)

    def list_definitions(self) -> list[ToolDefinition]:
        """Return all registered tool definitions (sorted by name).

        Does not expose implementation callables.
        """
        return [defn for defn, _ in sorted(self._tools.values(), key=lambda t: t[0].name)]

