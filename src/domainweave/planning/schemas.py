"""Pydantic schemas and contracts for Multi-Step Planning & Orchestration.

Defines typed contracts for:
1. PlanStep & ExecutionPlan — LLM-proposed (untrusted) multi-step plans.
2. StepResult — normalized outcome from executing a single step.
3. StepEvaluation & ReplanDecision — outcome checking and bounded replanning.
4. PlanBudget — hard per-run resource and safety limits.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class StepType(str, Enum):
    """Supported operation types inside a multi-step plan."""

    TOOL_CALL = "tool_call"
    KNOWLEDGE_LOOKUP = "knowledge_lookup"
    REASONING = "reasoning"


class StepStatus(str, Enum):
    """Execution status of an individual plan step."""

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    PENDING_APPROVAL = "pending_approval"
    DENIED = "denied"


class PlanStatus(str, Enum):
    """Overall lifecycle status of a multi-step execution plan."""

    PENDING = "pending"
    VALIDATED = "validated"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    PENDING_APPROVAL = "pending_approval"
    DENIED = "denied"
    BUDGET_EXHAUSTED = "budget_exhausted"


class PlanStep(BaseModel):
    """A single step inside an ExecutionPlan."""

    step_id: str = Field(
        description="Unique step identifier within the plan (e.g. 'step_1').",
        min_length=1,
        max_length=64,
    )
    step_type: StepType = Field(
        description="Category of step: 'tool_call', 'knowledge_lookup', or 'reasoning'.",
    )
    description: str = Field(
        description="Clear description of what this step should accomplish.",
        min_length=1,
        max_length=512,
    )
    tool_name: str | None = Field(
        default=None,
        description="Registered tool name when step_type is 'tool_call'.",
    )
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments for tool_call steps.",
    )
    query: str | None = Field(
        default=None,
        description="Search query when step_type is 'knowledge_lookup'.",
    )
    collections: list[str] = Field(
        default_factory=list,
        description="Optional knowledge collection subset for knowledge_lookup steps.",
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="Step IDs that must complete before this step can execute.",
    )
    expected_outcome: str = Field(
        description="Observable condition indicating this step succeeded.",
        min_length=1,
        max_length=512,
    )
    idempotency_key: str | None = Field(
        default=None,
        description="Stable key preventing duplicate execution of side-effecting steps.",
    )
    max_retries: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Maximum retries for transient step failures.",
    )

    @field_validator("step_id")
    @classmethod
    def validate_step_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("step_id must not be empty.")
        return stripped


class ExecutionPlan(BaseModel):
    """Structured multi-step execution plan proposed by the Task Planner."""

    goal: str = Field(
        description="Concise restatement of the user's overall objective.",
        min_length=1,
        max_length=512,
    )
    rationale: str = Field(
        default="",
        max_length=1024,
        description="Brief explanation of why these steps and dependencies were chosen.",
    )
    steps: list[PlanStep] = Field(
        description="Ordered list of steps in the execution plan.",
        min_length=1,
    )


class StepResult(BaseModel):
    """Normalized result captured after executing one PlanStep."""

    step_id: str
    step_type: StepType
    status: StepStatus
    output: dict[str, Any] | str | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    error_message: str | None = None
    requires_approval: bool = False
    idempotency_key: str | None = None
    attempts: int = 1


class StepEvaluation(BaseModel):
    """Structured outcome assessment produced after a step runs."""

    step_id: str
    achieved_expected_outcome: bool
    goal_satisfied: bool = False
    should_replan: bool = False
    reason: str = ""


class ReplanDecision(BaseModel):
    """Structured replanning proposal when a step fails or new info emerges."""

    should_continue: bool = Field(
        description="False if the goal cannot be completed safely.",
    )
    updated_steps: list[PlanStep] = Field(
        default_factory=list,
        description="Remaining steps to replace unexecuted steps in the plan.",
    )
    rationale: str = Field(
        default="",
        max_length=512,
    )


class PlanBudget(BaseModel):
    """Hard execution limits enforced on every multi-step run."""

    model_config = {"frozen": True}

    max_steps: int = Field(default=6, ge=1, le=20)
    max_tool_calls: int = Field(default=5, ge=0, le=50)
    max_replan_iterations: int = Field(default=2, ge=0, le=5)
    execution_timeout_seconds: float = Field(default=120.0, gt=0.0, le=600.0)
