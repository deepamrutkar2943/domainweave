"""Common exception hierarchy for the platform.

Design rules:
- Every application exception inherits from AppError so callers can
  catch the entire hierarchy with a single except clause.
- Each exception carries a stable, machine-readable error_code so that
  API error responses and log correlation do not depend on message strings.
- Human-readable messages must be safe to surface to callers; they must not
  contain credentials, internal stack details, or sensitive data.
"""

from __future__ import annotations


class AppError(Exception):
    """Base exception for all application-defined errors.

    Attributes:
        error_code: Stable, upper-snake-case identifier for the error
                    category (e.g. 'CONFIGURATION_ERROR').  Never changes
                    once published; used by clients and log parsers.
        message:    Human-readable description safe to surface to callers.
    """

    error_code: str = "APP_ERROR"

    def __init__(self, message: str, error_code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code

    def __repr__(self) -> str:
        return f"{type(self).__name__}(error_code={self.error_code!r}, message={self.message!r})"


class ConfigurationError(AppError):
    """Raised when application configuration is missing or invalid.

    Use this when a required setting is absent, a value fails validation,
    or a configuration file cannot be parsed.  Do not include the raw
    invalid value in the message if it might be a secret.
    """

    error_code: str = "CONFIGURATION_ERROR"

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code=self.error_code)


class DomainNotFoundError(AppError):
    """Raised when a requested domain identifier is not registered.

    Carries the requested domain_id so callers can include it in error
    responses without re-parsing the message string.
    """

    error_code: str = "DOMAIN_NOT_FOUND"

    def __init__(self, domain_id: str) -> None:
        super().__init__(
            f"Domain '{domain_id}' is not registered.",
            error_code=self.error_code,
        )
        self.domain_id = domain_id


class ModelGatewayError(AppError):
    """Raised when the Model Gateway cannot fulfil a request.

    Covers unknown profiles, provider initialisation failures, and
    normalised provider errors.  Never includes raw credentials or
    full provider stack traces in the message.
    """

    error_code: str = "MODEL_GATEWAY_ERROR"

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code=self.error_code)


class ToolRegistryError(AppError):
    """Raised when a tool registry operation fails.

    Covers duplicate registrations, unknown tool lookups, and
    invalid tool definitions.
    """

    error_code: str = "TOOL_REGISTRY_ERROR"

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code=self.error_code)


class ToolExecutionError(AppError):
    """Raised when tool execution fails in a controlled manner.

    Covers argument validation failures, output schema mismatches,
    and implementation errors.  Never exposes raw stack traces or
    internal details to the API consumer.
    """

    error_code: str = "TOOL_EXECUTION_ERROR"

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code=self.error_code)


class PolicyDeniedError(AppError):
    """Raised when the Policy Engine denies a tool execution request.

    Carries the tool name and reason so callers can produce
    informative denial messages.
    """

    error_code: str = "POLICY_DENIED"

    def __init__(self, tool_name: str, reason: str) -> None:
        super().__init__(
            f"Policy denied execution of tool '{tool_name}': {reason}",
            error_code=self.error_code,
        )
        self.tool_name = tool_name
        self.reason = reason


class KnowledgeError(AppError):
    """Raised when knowledge ingestion, storage, or retrieval fails."""

    error_code: str = "KNOWLEDGE_ERROR"

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code=self.error_code)


class PlanValidationError(AppError):
    """Raised when an execution plan fails safety, budget, or schema validation."""

    error_code: str = "PLAN_VALIDATION_ERROR"

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code=self.error_code)


class PlanExecutionError(AppError):
    """Raised when multi-step plan orchestration fails unexpectedly."""

    error_code: str = "PLAN_EXECUTION_ERROR"

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code=self.error_code)


class AgentRegistryError(AppError):
    """Raised when an Agent Registry operation fails (duplicate or unknown agent)."""

    error_code: str = "AGENT_REGISTRY_ERROR"

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code=self.error_code)


class AgentDelegationError(AppError):
    """Raised when specialist delegation violates domain, depth, or schema rules."""

    error_code: str = "AGENT_DELEGATION_ERROR"

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code=self.error_code)


class AuthenticationError(AppError):
    """Raised when caller identity cannot be verified."""

    error_code: str = "AUTHENTICATION_ERROR"

    def __init__(self, message: str = "Authentication failed.") -> None:
        super().__init__(message, error_code=self.error_code)


class AuthorizationError(AppError):
    """Raised when an authenticated principal lacks permission for a resource or domain."""

    error_code: str = "AUTHORIZATION_ERROR"

    def __init__(self, message: str = "Access denied.") -> None:
        super().__init__(message, error_code=self.error_code)


class RateLimitExceededError(AppError):
    """Raised when a principal or tenant exceeds configured request rate limits."""

    error_code: str = "RATE_LIMIT_EXCEEDED"

    def __init__(
        self,
        message: str = "Rate limit exceeded. Retry later.",
        *,
        retry_after_seconds: int = 60,
    ) -> None:
        super().__init__(message, error_code=self.error_code)
        self.retry_after_seconds = retry_after_seconds


class PayloadTooLargeError(AppError):
    """Raised when an HTTP request body exceeds the configured byte limit."""

    error_code: str = "PAYLOAD_TOO_LARGE"

    def __init__(self, message: str = "Request payload exceeds maximum allowed size.") -> None:
        super().__init__(message, error_code=self.error_code)


class ConcurrencyLimitExceededError(AppError):
    """Raised when global or per-tenant concurrent execution capacity is exhausted."""

    error_code: str = "CONCURRENCY_LIMIT_EXCEEDED"

    def __init__(self, message: str = "Too many concurrent executions in progress.") -> None:
        super().__init__(message, error_code=self.error_code)


class ExecutionTimeoutError(AppError):
    """Raised when a cognitive run exceeds its configured wall-clock timeout."""

    error_code: str = "EXECUTION_TIMEOUT"

    def __init__(self, message: str = "Execution timed out.") -> None:
        super().__init__(message, error_code=self.error_code)


class IdempotencyConflictError(AppError):
    """Raised when an Idempotency-Key is reused with a different request payload."""

    error_code: str = "IDEMPOTENCY_CONFLICT"

    def __init__(
        self, message: str = "Idempotency-Key was already used with a different request."
    ) -> None:
        super().__init__(message, error_code=self.error_code)


class BudgetExceededError(AppError):
    """Raised when a run exceeds its configured token or resource budget."""

    error_code: str = "BUDGET_EXCEEDED"

    def __init__(self, message: str = "Configured token budget exceeded.") -> None:
        super().__init__(message, error_code=self.error_code)
