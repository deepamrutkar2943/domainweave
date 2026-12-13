"""Pydantic contracts for Multi-Agent Architecture and Collaboration.

Defines typed contracts for:
1. AgentExecutionLimits — per-specialist timeout, retry, and invocation caps.
2. AgentDefinition — immutable metadata registered in trusted Python code.
3. AgentTask — validated delegation payload sent from Supervisor to a specialist.
4. AgentResult — validated result returned from a specialist subgraph.
5. DelegationProposal — optional LLM-suggested specialist selection (untrusted).
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class AgentExecutionStatus(str, Enum):
    """Normalized outcome statuses returned by specialist agents."""

    COMPLETED = "completed"
    FAILED = "failed"
    DENIED = "denied"
    PENDING_APPROVAL = "pending_approval"
    SKIPPED = "skipped"
    TIMEOUT = "timeout"


class AgentExecutionLimits(BaseModel):
    """Execution bounds enforced for a specialist agent."""

    model_config = {"frozen": True}

    max_invocations_per_run: int = Field(default=5, ge=1, le=20)
    max_retries: int = Field(default=1, ge=0, le=3)
    timeout_seconds: float = Field(default=45.0, gt=0.0, le=300.0)
    max_tokens: int | None = Field(default=None, ge=64, le=32768)


class AgentDefinition(BaseModel):
    """Declarative metadata describing a registered specialist agent."""

    model_config = {"frozen": True}

    agent_id: str = Field(
        description="Unique lower-snake-case agent identifier (e.g. 'knowledge_research_agent').",
        min_length=1,
        max_length=128,
    )
    name: str = Field(description="Human-readable display name.", min_length=1, max_length=128)
    description: str = Field(
        description="Description of specialist responsibilities.",
        min_length=1,
        max_length=1024,
    )
    supported_task_types: list[str] = Field(
        default_factory=list,
        description="Plan step types or task categories handled (e.g. ['knowledge_lookup']).",
    )
    permitted_domains: list[str] = Field(
        default_factory=list,
        description="Domains where this agent may run (['*'] permits any explicitly allowlisted domain).",
    )
    approved_model_profile: str = Field(
        description="Model Gateway profile name approved for this agent.",
        min_length=1,
        max_length=64,
    )
    allowed_tool_names: list[str] = Field(
        default_factory=list,
        description="Subset of ToolRegistry tools this specialist may request (always gated by domain policy).",
    )
    enabled: bool = Field(
        default=True,
        description="When False, the agent cannot be selected or invoked.",
    )
    execution_limits: AgentExecutionLimits = Field(
        default_factory=AgentExecutionLimits,
        description="Execution limits enforced for this specialist.",
    )

    @field_validator("agent_id")
    @classmethod
    def validate_agent_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("agent_id must not be empty.")
        if stripped != stripped.lower():
            raise ValueError(f"agent_id must be lower-case. Got: '{stripped}'.")
        if " " in stripped:
            raise ValueError(f"agent_id must not contain spaces. Got: '{stripped}'.")
        return stripped


class AgentTask(BaseModel):
    """Validated task payload delegated from Supervisor to a specialist subgraph."""

    task_id: str = Field(min_length=1, max_length=128)
    parent_execution_id: str = Field(min_length=1, max_length=128)
    requesting_domain: str = Field(min_length=1, max_length=64)
    assigned_agent_id: str = Field(min_length=1, max_length=128)
    task_description: str = Field(min_length=1, max_length=1024)
    step_id: str | None = None
    step_type: str = Field(default="knowledge_lookup", min_length=1, max_length=64)
    tool_name: str | None = None
    tool_arguments: dict[str, Any] = Field(default_factory=dict)
    query: str | None = None
    collections: list[str] = Field(default_factory=list)
    context: dict[str, Any] = Field(
        default_factory=dict,
        description="Minimal scoped context required for this task only.",
    )
    expected_output_type: str = Field(default="structured_json", min_length=1, max_length=64)
    idempotency_key: str | None = None
    delegation_depth: int = Field(default=1, ge=1, le=3)


class AgentResult(BaseModel):
    """Normalized, validated output returned from a specialist subgraph."""

    task_id: str = Field(min_length=1, max_length=128)
    agent_id: str = Field(min_length=1, max_length=128)
    status: AgentExecutionStatus
    structured_result: dict[str, Any] = Field(default_factory=dict)
    evidence_references: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
    requires_approval: bool = False
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Safe observability metadata (duration_ms, profile, validation status).",
    )


class DelegationProposal(BaseModel):
    """Untrusted model-suggested specialist selection before registry/domain validation."""

    assigned_agent_id: str = Field(min_length=1, max_length=128)
    rationale: str = Field(default="", max_length=512)
