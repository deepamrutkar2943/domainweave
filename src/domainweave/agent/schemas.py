"""Pydantic schemas and types for the Cognitive Core.

These schemas define the structured contracts for:
1. Incoming AgentRunRequest
2. Structured IntentAnalysisResult (from the LLM)
3. GraphState (internal LangGraph state)
4. AgentRunResult (normalized API response)
"""

from __future__ import annotations

from enum import Enum
from typing import Any, TypedDict

from pydantic import BaseModel, Field, field_validator

from domainweave.knowledge.schemas import Citation


class IntentCategory(str, Enum):
    """Supported high-level intent categories."""

    INFORMATIONAL = "informational"
    EXPLANATION = "explanation"
    SUMMARIZATION = "summarization"
    ACTION = "action"
    UNKNOWN = "unknown"


class TaskType(str, Enum):
    """Specific task classification."""

    DIRECT_ANSWER = "direct_answer"
    ANALYSIS = "analysis"
    ACTION_REQUEST = "action_request"
    MULTI_STEP = "multi_step"
    UNSUPPORTED = "unsupported"


class RouteChoice(str, Enum):
    """Deterministic routing decisions."""

    GENERATE_RESPONSE = "generate_response"
    RETRIEVE_AND_GENERATE = "retrieve_and_generate"
    EXECUTE_TOOL = "execute_tool"
    MULTI_STEP_PLAN = "multi_step_plan"
    UNSUPPORTED_ACTION = "unsupported_action"
    FAIL = "fail"


class RunStatus(str, Enum):
    """Final execution status of an agent run."""

    COMPLETED = "completed"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"
    DENIED = "denied"
    PENDING_APPROVAL = "pending_approval"


# ---------------------------------------------------------------------------
# API Input / Output Schemas
# ---------------------------------------------------------------------------


class AgentRunRequest(BaseModel):
    """Validated API request to trigger a cognitive run."""

    domain_id: str = Field(
        ...,
        description="Target domain identifier (e.g. 'general').",
        min_length=1,
        max_length=64,
    )
    message: str = Field(
        ...,
        description="User prompt or instruction.",
        min_length=1,
        max_length=8192,
    )
    thread_id: str | None = Field(
        default=None,
        description="Optional conversation/workflow thread ID for checkpointed continuation.",
        min_length=1,
        max_length=64,
    )

    @field_validator("domain_id")
    @classmethod
    def normalise_domain_id(cls, v: str) -> str:
        return v.strip().lower()

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Message cannot be empty or whitespace only.")
        return stripped


class IntentAnalysisResult(BaseModel):
    """Structured output expected from the Intent Analyzer."""

    category: IntentCategory = Field(
        default=IntentCategory.UNKNOWN,
        description="Classified request category.",
    )
    task_type: TaskType = Field(
        default=TaskType.UNSUPPORTED,
        description="Specific task type identified.",
    )
    rationale: str = Field(
        default="",
        max_length=512,
        description="Short rationale explaining the classification.",
    )
    required_capabilities: list[str] = Field(
        default_factory=list,
        description="List of capability names if the user requested an action.",
    )
    is_complex: bool = Field(
        default=False,
        description="True when the request requires multiple coordinated steps.",
    )


class AgentRunMetadata(BaseModel):
    """Safe execution metadata returned to the caller."""

    request_id: str = ""
    thread_id: str = ""
    domain_id: str
    tenant_id: str = "default"
    principal_id: str = "anonymous"
    route_taken: str
    intent_category: str
    model_profile_used: str | None = None
    tool_name: str | None = None
    tool_execution_status: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    plan_steps_executed: int = 0
    replan_count: int = 0
    agent_invocations: int = 0
    duration_ms: float | None = None
    token_usage_status: str = "unavailable"
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class AgentRunResult(BaseModel):
    """Normalized output schema returned by the platform."""

    status: RunStatus
    response: str
    metadata: AgentRunMetadata


# ---------------------------------------------------------------------------
# LangGraph State Definition
# ---------------------------------------------------------------------------


class CognitiveGraphState(TypedDict, total=False):
    """Typed state dictionary passed through LangGraph nodes."""

    # Inputs & Resolved Context
    domain_id: str
    message: str
    principal: dict[str, Any]
    permitted_profiles: list[str]
    enabled_capabilities: list[str]
    knowledge_collections: list[str]
    require_citations: bool

    # Multi-Step Policies & Budgets (Milestone 6)
    allow_multi_step: bool
    max_plan_steps: int
    max_tool_calls_per_run: int
    max_replan_iterations: int
    execution_timeout_seconds: float
    allowed_agents: list[str]
    max_agent_invocations: int
    max_delegation_depth: int
    allow_parallel_agents: bool

    # Cognitive Decision Outputs
    analysis: dict[str, Any]
    route: str

    # Knowledge / RAG Fields (Milestone 5B)
    retrieved_context: str
    citations: list[dict[str, Any]]

    # Tool Execution Fields (Milestone 4)
    tool_name: str
    tool_arguments: dict[str, Any]
    tool_result: dict[str, Any]
    tool_execution_status: str
    request_id: str

    # Planning & Orchestration Fields (Milestone 6)
    plan: dict[str, Any]
    plan_status: str
    plan_validation_error: str | None
    current_step_id: str | None
    step_results: list[dict[str, Any]]
    executed_idempotency_keys: list[str]
    last_evaluation: dict[str, Any]
    replan_count: int
    tool_calls_used: int
    run_started_at: float
    agent_results: list[dict[str, Any]]
    agent_invocations_used: int

    # Execution Outputs & Status
    response: str
    status: str
    error_message: str | None
    model_profile_used: str | None
