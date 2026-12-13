"""Pydantic schemas for domain configuration.

A domain configuration file (YAML) is the primary way to onboard a new
business domain without modifying shared platform code.  Every field is
validated on load so configuration errors surface immediately at startup,
not during a live request.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class DomainPolicies(BaseModel):
    """Domain-level policy overrides.

    All fields have platform-wide defaults.  A domain YAML only needs to
    specify values that differ from those defaults.
    """

    max_tool_calls_per_run: int = Field(
        default=5,
        ge=0,
        le=50,
        description="Maximum number of tool calls allowed within a single run.",
    )
    require_citations: bool = Field(
        default=False,
        description="When True, the Response Synthesizer must include source citations.",
    )
    allow_multi_step: bool = Field(
        default=False,
        description="When True, the Planner may generate multi-step execution plans.",
    )
    max_plan_steps: int = Field(
        default=6,
        ge=1,
        le=20,
        description="Maximum total steps allowed in a single execution plan.",
    )
    max_replan_iterations: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum replanning loops allowed within a single run.",
    )
    execution_timeout_seconds: float = Field(
        default=120.0,
        gt=0.0,
        le=600.0,
        description="Maximum wall-clock budget in seconds for a multi-step run.",
    )
    max_agent_invocations: int = Field(
        default=6,
        ge=1,
        le=20,
        description="Maximum specialist agent invocations allowed per run.",
    )
    max_delegation_depth: int = Field(
        default=1,
        ge=1,
        le=3,
        description="Maximum allowed delegation depth from Supervisor to specialists.",
    )
    allow_parallel_agents: bool = Field(
        default=True,
        description="When True, Supervisor may execute independent safe specialist tasks concurrently.",
    )


class DomainConfig(BaseModel):
    """Validated representation of one domain's YAML configuration file.

    Instances are created by the Domain Registry after loading and parsing
    a YAML file.  They are immutable after construction.
    """

    model_config = {"frozen": True}

    domain_id: str = Field(
        description="Stable, lower-snake-case identifier for the domain (e.g. 'hr_support')."
    )
    version: str = Field(description="Configuration schema version string (e.g. '1.0').")
    display_name: str = Field(description="Human-readable domain name shown in UIs and logs.")
    description: str = Field(default="", description="Short description of the domain's purpose.")

    permitted_model_profiles: list[str] = Field(
        default_factory=list,
        description="Model profile names this domain may use. Must match registered profiles.",
    )
    enabled_capabilities: list[str] = Field(
        default_factory=list,
        description="Capability identifiers available to this domain.",
    )
    knowledge_collections: list[str] = Field(
        default_factory=list,
        description="Knowledge collection identifiers accessible to this domain.",
    )
    allowed_agents: list[str] = Field(
        default_factory=list,
        description="Specialist agent IDs allowed for delegation in this domain.",
    )
    allowed_tenants: list[str] = Field(
        default_factory=list,
        description="Tenant IDs allowed to invoke this domain (empty or ['*'] allows any valid tenant).",
    )
    required_roles: list[str] = Field(
        default_factory=list,
        description="Principal roles required to access this domain (any match permits).",
    )
    required_permissions: list[str] = Field(
        default_factory=list,
        description="Principal permissions required to access this domain (all required).",
    )
    allow_unauthenticated: bool = Field(
        default=True,
        description="When False, rejects unauthenticated principals even in dev/test mode.",
    )
    policies: DomainPolicies = Field(
        default_factory=DomainPolicies,
        description="Domain-level policy overrides.",
    )

    @field_validator("domain_id")
    @classmethod
    def validate_domain_id(cls, value: str) -> str:
        """Enforce lower-snake-case domain identifiers."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("domain_id must not be empty.")
        if stripped != stripped.lower():
            raise ValueError(
                f"domain_id must be lower-case. Got: '{stripped}'. "
                f"Use '{stripped.lower()}' instead."
            )
        if " " in stripped:
            raise ValueError(
                f"domain_id must not contain spaces. Got: '{stripped}'. Use underscores instead."
            )
        return stripped

    @field_validator(
        "permitted_model_profiles",
        "allowed_agents",
        "allowed_tenants",
        "required_roles",
        "required_permissions",
    )
    @classmethod
    def validate_non_empty_entries(cls, values: list[str]) -> list[str]:
        """Reject lists that contain blank identifier entries."""
        for v in values:
            if not v.strip():
                raise ValueError("Configured list entries must not be blank.")
        return values
