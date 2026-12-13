"""FastAPI route handlers for Cognitive Agent runs and tenant-scoped run queries."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status

from domainweave.agent.schemas import AgentRunRequest, AgentRunResult
from domainweave.auth.authorization import authorize_resource_access, is_tenant_admin
from domainweave.auth.dependencies import get_current_principal
from domainweave.core.exceptions import (
    AuthorizationError,
    BudgetExceededError,
    ConcurrencyLimitExceededError,
    DomainNotFoundError,
    ExecutionTimeoutError,
    IdempotencyConflictError,
    RateLimitExceededError,
)
from domainweave.db.repositories.run_repo import RunRepository
from domainweave.runtime.service import AgentRuntimeService
from domainweave.security.limits import IdempotencyStore
from domainweave.tools.policy import ExecutionPrincipal

router = APIRouter(prefix="/api/v1/agent", tags=["Agent"])


def get_agent_service(request: Request) -> AgentRuntimeService:
    """Dependency resolver for AgentRuntimeService from app.state."""
    service = getattr(request.app.state, "agent_service", None)
    if not service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent runtime service is not initialized.",
        )
    return service


_agent_service_dep = Depends(get_agent_service)
_principal_dep = Depends(get_current_principal)


@router.post(
    "/run",
    response_model=AgentRunResult,
    summary="Execute an agent run",
    description="Submits a message and domain ID to the Cognitive Core.",
)
async def run_agent(
    payload: AgentRunRequest,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    principal: ExecutionPrincipal = _principal_dep,  # noqa: B008
    service: AgentRuntimeService = _agent_service_dep,  # noqa: B008
) -> AgentRunResult:
    rate_limiter = getattr(request.app.state, "rate_limiter", None)
    if rate_limiter is not None:
        try:
            await rate_limiter.check_and_consume(
                tenant_id=principal.tenant_id,
                principal_id=principal.principal_id,
            )
        except RateLimitExceededError as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=str(exc),
                headers={"Retry-After": str(exc.retry_after_seconds)},
            ) from exc

    idempotency_store: IdempotencyStore | None = getattr(
        request.app.state, "idempotency_store", None
    )
    request_hash: str | None = None
    if idempotency_key and idempotency_store is not None:
        request_hash = IdempotencyStore.compute_request_hash(
            domain_id=payload.domain_id,
            message=payload.message,
            thread_id=payload.thread_id,
        )
        try:
            cached = await idempotency_store.get_cached_response(
                tenant_id=principal.tenant_id,
                principal_id=principal.principal_id,
                idempotency_key=idempotency_key,
                request_hash=request_hash,
            )
        except IdempotencyConflictError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        if cached is not None:
            return AgentRunResult.model_validate(cached)

    try:
        result = await service.execute_run(payload, principal=principal)
    except AuthorizationError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except DomainNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Domain '{exc.domain_id}' was not found.",
        ) from exc
    except ConcurrencyLimitExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": "5"},
        ) from exc
    except BudgetExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except ExecutionTimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while executing the cognitive run.",
        ) from exc

    if idempotency_key and idempotency_store is not None and request_hash is not None:
        await idempotency_store.store_response(
            tenant_id=principal.tenant_id,
            principal_id=principal.principal_id,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
            response_json=result.model_dump(mode="json"),
        )

    return result


@router.get(
    "/runs/{request_id}",
    summary="Get an agent run by request ID",
    description="Retrieves a persisted agent run strictly scoped by tenant and principal ownership.",
)
async def get_run_by_id(
    request_id: str,
    request: Request,
    principal: ExecutionPrincipal = _principal_dep,  # noqa: B008
) -> dict[str, Any]:
    """Retrieve one persisted agent run with strict tenant & ownership checks."""
    db_manager = getattr(request.app.state, "db_manager", None)
    if db_manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Persistence database is not configured.",
        )

    record = None
    async for session in db_manager.get_session():
        repo = RunRepository(session)
        record = await repo.get_by_request_id(request_id)

    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run '{request_id}' not found.",
        )

    try:
        authorize_resource_access(
            principal,
            resource_tenant_id=record.tenant_id,
            resource_owner_id=record.principal_id,
        )
    except AuthorizationError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc

    return {
        "request_id": record.request_id,
        "thread_id": record.thread_id,
        "domain_id": record.domain_id,
        "tenant_id": record.tenant_id,
        "principal_id": record.principal_id,
        "status": record.status,
        "route_taken": record.route_taken,
        "intent_category": record.intent_category,
        "model_profile_used": record.model_profile_used,
        "tool_name": record.tool_name,
        "tool_execution_status": record.tool_execution_status,
        "response_text": record.response_text,
        "created_at": record.created_at.isoformat() if record.created_at else None,
    }


@router.get(
    "/runs",
    summary="List agent runs for caller tenant",
    description="Lists persisted agent runs belonging to the caller's tenant.",
)
async def list_runs(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    principal: ExecutionPrincipal = _principal_dep,  # noqa: B008
) -> list[dict[str, Any]]:
    """List persisted runs strictly scoped to the caller's tenant (and principal unless admin)."""
    db_manager = getattr(request.app.state, "db_manager", None)
    if db_manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Persistence database is not configured.",
        )

    can_read_all = is_tenant_admin(principal) or "runs:read_all" in principal.permissions
    owner_filter = None if can_read_all else principal.principal_id

    records = []
    async for session in db_manager.get_session():
        repo = RunRepository(session)
        records = await repo.list_by_tenant(
            principal.tenant_id,
            principal_id=owner_filter,
            limit=limit,
        )

    return [
        {
            "request_id": r.request_id,
            "thread_id": r.thread_id,
            "domain_id": r.domain_id,
            "tenant_id": r.tenant_id,
            "principal_id": r.principal_id,
            "status": r.status,
            "route_taken": r.route_taken,
            "intent_category": r.intent_category,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in records
    ]
