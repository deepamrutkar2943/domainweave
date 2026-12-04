"""Unit tests for the Tool Registry."""

import pytest

from domainweave.core.exceptions import ToolRegistryError
from domainweave.tools.registry import ToolRegistry
from domainweave.tools.schemas import RiskLevel, ToolDefinition


def sample_tool_definition(name: str = "test_tool") -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description="A test tool",
        input_schema={"type": "object", "properties": {"val": {"type": "string"}}},
        output_schema={"type": "object", "properties": {"res": {"type": "string"}}},
        risk_level=RiskLevel.READ_ONLY,
    )


def sample_implementation(args: dict) -> dict:
    return {"res": f"Processed {args.get('val', '')}"}


class TestToolRegistry:
    def test_register_and_retrieve_tool(self) -> None:
        registry = ToolRegistry()
        defn = sample_tool_definition("my_tool")
        registry.register(defn, sample_implementation)

        retrieved_defn, retrieved_impl = registry.get("my_tool")
        assert retrieved_defn.name == "my_tool"
        assert retrieved_impl == sample_implementation
        assert registry.has_tool("my_tool") is True

    def test_register_duplicate_tool_raises_error(self) -> None:
        registry = ToolRegistry()
        defn = sample_tool_definition("duplicate_tool")
        registry.register(defn, sample_implementation)

        with pytest.raises(ToolRegistryError) as exc_info:
            registry.register(defn, sample_implementation)
        assert "already registered" in str(exc_info.value)

    def test_get_unknown_tool_raises_error(self) -> None:
        registry = ToolRegistry()
        with pytest.raises(ToolRegistryError) as exc_info:
            registry.get("non_existent_tool")
        assert "not registered" in str(exc_info.value)

    def test_get_definition_does_not_expose_implementation(self) -> None:
        registry = ToolRegistry()
        defn = sample_tool_definition("safe_tool")
        registry.register(defn, sample_implementation)

        retrieved = registry.get_definition("safe_tool")
        assert isinstance(retrieved, ToolDefinition)
        assert not callable(retrieved)

    def test_list_tools_returns_sorted_names(self) -> None:
        registry = ToolRegistry()
        registry.register(sample_tool_definition("tool_b"), sample_implementation)
        registry.register(sample_tool_definition("tool_a"), sample_implementation)

        assert registry.list_tools() == ["tool_a", "tool_b"]

    def test_reject_non_callable_implementation(self) -> None:
        registry = ToolRegistry()
        defn = sample_tool_definition("invalid_impl_tool")
        with pytest.raises(ToolRegistryError) as exc_info:
            registry.register(defn, "not_a_function")  # type: ignore[arg-type]
        assert "not callable" in str(exc_info.value)
