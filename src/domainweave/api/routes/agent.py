"""FastAPI route handler for Cognitive Agent runs."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from domainweave.agent.schemas import AgentRunRequest, AgentRunResult
from domainweave.core.exceptions import DomainNotFoundError
from domainweave.runtime.service import AgentRuntimeService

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


@router.post(
    "/run",
    response_model=AgentRunResult,
    summary="Execute an agent run",
    description="Submits a message and domain ID to the Cognitive Core.",
)
async def run_agent(
    payload: AgentRunRequest,
    service: AgentRuntimeService = _agent_service_dep,  # noqa: B008
) -> AgentRunResult:
    try:
        return await service.execute_run(payload)
    except DomainNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Domain '{exc.domain_id}' was not found.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while executing the cognitive run.",
        ) from exc
