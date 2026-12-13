"""Application settings for DomainWeave.

Settings are loaded from environment variables and an optional .env file.
All values have safe defaults so the application can start without a .env
file in local development. Secrets must never be committed to version control.
"""

from enum import Enum

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    """Deployment environment identifiers."""

    DEVELOPMENT = "development"
    TESTING = "testing"
    PRODUCTION = "production"


class LogLevel(str, Enum):
    """Allowed log level names (case-insensitive in env vars)."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class AppSettings(BaseSettings):
    """Top-level application settings.

    Every field maps to an environment variable of the same name (upper-cased).
    A local .env file is loaded automatically when present; it never overrides
    real environment variables.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
    )

    # --- Identity ---
    app_name: str = Field(default="DomainWeave", description="Human-readable application name.")
    app_version: str = Field(default="0.1.0", description="Application version string.")

    # --- Runtime environment ---
    environment: Environment = Field(
        default=Environment.DEVELOPMENT,
        description="Deployment environment. Controls behaviour differences between dev/test/prod.",
    )

    # --- Logging ---
    log_level: LogLevel = Field(
        default=LogLevel.INFO,
        description="Minimum log level emitted by the application logger.",
    )
    log_format: str = Field(
        default="text",
        description="Log output format: 'text' (human-readable) or 'json' (structured JSON).",
    )
    metrics_enabled: bool = Field(
        default=True,
        description="Enable aggregate operational metrics collection and /metrics endpoint.",
    )

    # --- API ---
    api_host: str = Field(default="0.0.0.0", description="Host address the API server binds to.")
    api_port: int = Field(
        default=8000, ge=1, le=65535, description="Port the API server listens on."
    )

    # --- Domain Registry ---
    domains_config_dir: str = Field(
        default="configs/domains",
        description="Directory containing domain YAML configuration files.",
    )

    # --- Model Gateway ---
    model_provider: str = Field(
        default="nvidia_nim",
        description="Active model provider identifier. Supported: 'nvidia_nim', 'openai'.",
    )
    nvidia_nim_api_key: str = Field(
        default="",
        description="API key for NVIDIA NIM. Primary LLM provider.",
    )
    nvidia_nim_base_url: str = Field(
        default="https://integrate.api.nvidia.com/v1",
        description="Base URL for the NVIDIA NIM OpenAI-compatible endpoint.",
    )
    openai_api_key: str = Field(
        default="",
        description="API key for OpenAI. Used as fallback or secondary provider.",
    )

    # --- Database (Milestone 5A) ---
    database_url: str = Field(
        default="mysql+asyncmy://root:root@localhost:3306/domainweave",
        description="Async database connection URL. Supports MySQL and SQLite.",
    )
    db_pool_size: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Database connection pool size.",
    )
    db_max_overflow: int = Field(
        default=10,
        ge=0,
        le=50,
        description="Maximum overflow connections in the pool.",
    )
    db_pool_timeout: float = Field(
        default=30.0,
        ge=1.0,
        description="Connection pool acquisition timeout in seconds.",
    )
    db_pool_recycle: int = Field(
        default=3600,
        ge=60,
        description="Seconds after which connections are recycled (avoids MySQL timeouts).",
    )
    db_echo: bool = Field(
        default=False,
        description="Enable SQL statement logging for debugging.",
    )
    db_retry_attempts: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum attempts for transient database write operations.",
    )
    db_retry_backoff_seconds: float = Field(
        default=0.25,
        ge=0.0,
        le=10.0,
        description="Initial exponential backoff delay between transient DB retries.",
    )
    db_auto_create_tables: bool = Field(
        default=True,
        description="Run create_all at startup in non-production environments. Disabled in production (use Alembic).",
    )

    # --- Checkpointing (Milestone 8) ---
    checkpoint_backend: str = Field(
        default="auto",
        description="Checkpointer backend: 'auto' (database in dev/prod, memory in testing), 'database', or 'memory'.",
    )
    checkpoint_retention_days: int = Field(
        default=30,
        ge=1,
        le=3650,
        description="Retention window in days before old checkpoints are pruned.",
    )
    # ---- Vector Store ---
    vector_db_dir: str = Field(
        default="data/vectorstore",
        description="Local directory path for persistent ChromaDB storage",
    )

    # --- Authentication & Tenant Security (Milestone 8) ---
    auth_enabled: bool = Field(
        default=False,
        description="Require Bearer JWT authentication. Automatically enforced in production.",
    )
    auth_allow_unauthenticated_dev: bool = Field(
        default=True,
        description="Allow ExecutionPrincipal.unauthenticated() in development/testing when auth_enabled=False.",
    )
    auth_jwt_issuer: str = Field(
        default="",
        description="Expected JWT 'iss' claim when validating bearer tokens.",
    )
    auth_jwt_audience: str = Field(
        default="",
        description="Expected JWT 'aud' claim when validating bearer tokens.",
    )
    auth_jwks_url: str = Field(
        default="",
        description="OIDC JWKS endpoint URL for asymmetric JWT signature verification.",
    )
    auth_jwt_public_key: str = Field(
        default="",
        description="PEM-encoded RSA/EC public key for asymmetric JWT verification.",
    )
    auth_jwt_secret_key: str = Field(
        default="",
        description="HS256 shared secret for non-OIDC JWT verification (inject via env/secrets).",
    )
    auth_jwt_algorithms: list[str] = Field(
        default_factory=lambda: ["RS256", "ES256", "HS256"],
        description="Allowed JWT signature verification algorithms.",
    )
    auth_require_tenant_claim: bool = Field(
        default=True,
        description="Require a non-empty tenant claim (tenant_id/tid/org_id) on verified JWTs.",
    )
    default_tenant_id: str = Field(
        default="default",
        description="Tenant ID assigned only to explicit unauthenticated dev/test runs.",
    )

    # --- API Security, Rate Limiting & Resource Management (Milestone 8 Stage 4) ---
    api_max_request_bytes: int = Field(
        default=1_048_576,
        ge=1024,
        le=52_428_800,
        description="Maximum HTTP request body size in bytes (default: 1 MiB).",
    )
    rate_limit_enabled: bool = Field(
        default=True,
        description="Enable cross-process database-backed rate limiting per tenant and principal.",
    )
    rate_limit_window_seconds: int = Field(
        default=60,
        ge=1,
        le=3600,
        description="Fixed rate-limit window duration in seconds.",
    )
    rate_limit_requests_per_minute: int = Field(
        default=60,
        ge=1,
        le=100_000,
        description="Maximum requests per window for an individual principal.",
    )
    rate_limit_tenant_requests_per_minute: int = Field(
        default=300,
        ge=1,
        le=500_000,
        description="Maximum aggregate requests per window across a tenant.",
    )
    max_concurrent_runs: int = Field(
        default=50,
        ge=1,
        le=10_000,
        description="Maximum concurrent graph executions handled by this worker.",
    )
    max_concurrent_runs_per_tenant: int = Field(
        default=10,
        ge=1,
        le=1000,
        description="Maximum concurrent graph executions per tenant on this worker.",
    )
    graph_recursion_limit: int = Field(
        default=60,
        ge=10,
        le=500,
        description="Maximum LangGraph state transitions per run.",
    )
    max_tokens_per_run: int | None = Field(
        default=None,
        ge=1,
        description="Optional per-run total token budget enforced when provider usage metadata is available.",
    )
    idempotency_ttl_seconds: int = Field(
        default=86400,
        ge=60,
        le=2_592_000,
        description="TTL in seconds for cached API Idempotency-Key responses.",
    )
    cors_allowed_origins: list[str] = Field(
        default_factory=list,
        description="Explicitly allowed CORS origins (empty disables permissive CORS).",
    )
    trusted_hosts: list[str] = Field(
        default_factory=lambda: ["*"],
        description="Allowed Host header values enforced by TrustedHostMiddleware.",
    )
    proxy_headers_enabled: bool = Field(
        default=True,
        description="Respect X-Forwarded-For / X-Forwarded-Proto from trusted reverse proxies.",
    )
    forwarded_allow_ips: str = Field(
        default="127.0.0.1",
        description="Comma-separated trusted proxy IPs for Uvicorn proxy headers.",
    )

    @field_validator("log_level", mode="before")
    @classmethod
    def normalise_log_level(cls, value: object) -> str:
        """Accept log level strings in any case (e.g. 'debug', 'INFO')."""
        if isinstance(value, str):
            return value.upper()
        return value  # type: ignore[return-value]

    @field_validator("model_provider", mode="before")
    @classmethod
    def normalise_provider(cls, value: object) -> str:
        """Normalise the provider name to lower-case."""
        if isinstance(value, str):
            return value.lower()
        return value  # type: ignore[return-value]

    @property
    def is_development(self) -> bool:
        return self.environment == Environment.DEVELOPMENT

    @property
    def is_testing(self) -> bool:
        return self.environment == Environment.TESTING

    @property
    def is_production(self) -> bool:
        return self.environment == Environment.PRODUCTION


def get_settings() -> AppSettings:
    """Return a fully validated AppSettings instance.

    Callers should treat this as a singleton in production code.  Tests may
    create additional instances directly with keyword arguments to override
    individual fields.
    """
    return AppSettings()


database_url: str = "mysql+asyncmy://root:password@localhost:3306/domainweave"
db_pool_size: int = 10
db_max_overflow: int = 20
db_pool_recycle: int = 3600  # Crucial for MySQL to avoid idle disconnects
