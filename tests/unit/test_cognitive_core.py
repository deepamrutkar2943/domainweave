"""Unit tests for Milestone 3 Cognitive Core and API endpoint.

Tests run offline using mocks/fakes without live LLM calls.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from domainweave.agent.schemas import (
    AgentRunMetadata,
    AgentRunRequest,
    AgentRunResult,
    IntentAnalysisResult,
    IntentCategory,
    RouteChoice,
    RunStatus,
    TaskType,
)
from domainweave.core.config import AppSettings, Environment
from domainweave.core.exceptions import DomainNotFoundError
from domainweave.domains.registry import DomainRegistry
from domainweave.main import create_app
from domainweave.models.gateway import ModelGateway
from domainweave.runtime.service import AgentRuntimeService


@pytest.fixture()
def mock_domain_registry():
    registry = MagicMock(spec=DomainRegistry)
    domain_config = MagicMock()
    domain_config.domain_id = "general"
    domain_config.permitted_model_profiles = ["classification", "general_response"]
    domain_config.enabled_capabilities = []
    registry.get_domain.side_effect = lambda did: (
        domain_config if did == "general" else (_ for _ in ()).throw(DomainNotFoundError(did))
    )
    return registry


@pytest.fixture()
def mock_model_gateway():
    gateway = MagicMock(spec=ModelGateway)

    # Mock classification model
    mock_classif_model = MagicMock()
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = IntentAnalysisResult(
        category=IntentCategory.INFORMATIONAL,
        task_type=TaskType.DIRECT_ANSWER,
        rationale="Informational query.",
    )
    mock_classif_model.with_structured_output.return_value = mock_structured

    # Mock response model
    mock_gen_model = MagicMock()
    mock_resp = MagicMock()
    mock_resp.content = "Here is the answer to your question."
    mock_gen_model.invoke.return_value = mock_resp

    def get_chat_model(profile_name, **kwargs):
        if profile_name == "classification":
            return mock_classif_model
        return mock_gen_model

    gateway.get_chat_model.side_effect = get_chat_model
    return gateway


@pytest.mark.asyncio
async def test_cognitive_core_informational_flow(mock_domain_registry, mock_model_gateway):
    """Test successful informational query path."""
    service = AgentRuntimeService(
        domain_registry=mock_domain_registry,
        model_gateway=mock_model_gateway,
    )

    request = AgentRunRequest(domain_id="general", message="What is agentic AI?")
    result = await service.execute_run(request)

    assert result.status == RunStatus.COMPLETED
    assert result.response == "Here is the answer to your question."
    assert result.metadata.domain_id == "general"
    assert result.metadata.route_taken == RouteChoice.GENERATE_RESPONSE.value


@pytest.mark.asyncio
async def test_cognitive_core_unsupported_action(mock_domain_registry, mock_model_gateway):
    """Test that actions without enabled capabilities are rejected safely."""
    # Setup structured classifier to return an ACTION
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = IntentAnalysisResult(
        category=IntentCategory.ACTION,
        task_type=TaskType.ACTION_REQUEST,
        rationale="User wants to delete database.",
        required_capabilities=["db_delete"],
    )
    mock_classif = MagicMock()
    mock_classif.with_structured_output.return_value = mock_structured
    mock_model_gateway.get_chat_model.side_effect = lambda p, **kw: mock_classif

    service = AgentRuntimeService(
        domain_registry=mock_domain_registry,
        model_gateway=mock_model_gateway,
    )

    request = AgentRunRequest(domain_id="general", message="Delete the database now")
    result = await service.execute_run(request)

    assert result.status == RunStatus.UNSUPPORTED
    assert "not supported or permitted" in result.response
    assert result.metadata.route_taken == RouteChoice.UNSUPPORTED_ACTION.value


@pytest.mark.asyncio
async def test_cognitive_core_unknown_domain(mock_domain_registry, mock_model_gateway):
    """Test that requesting an unknown domain raises DomainNotFoundError."""
    service = AgentRuntimeService(
        domain_registry=mock_domain_registry,
        model_gateway=mock_model_gateway,
    )

    request = AgentRunRequest(domain_id="unknown_domain", message="Hello")
    with pytest.raises(DomainNotFoundError):
        await service.execute_run(request)


def test_api_agent_run_endpoint():
    """Test the POST /api/v1/agent/run endpoint via FastAPI TestClient."""
    settings = AppSettings(environment=Environment.TESTING)
    app = create_app(settings=settings)

    # Return a real AgentRunResult instance so FastAPI response_model validation passes
    mock_service = MagicMock(spec=AgentRuntimeService)
    mock_result = AgentRunResult(
        status=RunStatus.COMPLETED,
        response="FastAPI test client response.",
        metadata=AgentRunMetadata(
            domain_id="general",
            route_taken="generate_response",
            intent_category="informational",
            model_profile_used="general_response",
        ),
    )
    mock_service.execute_run = AsyncMock(return_value=mock_result)
    app.state.agent_service = mock_service

    client = TestClient(app)
    response = client.post(
        "/api/v1/agent/run",
        json={"domain_id": "general", "message": "Explain quantum computing."},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "completed"
    assert data["response"] == "FastAPI test client response."
    assert data["metadata"]["domain_id"] == "general"


def test_api_agent_run_invalid_payload():
    """Test validation errors for empty messages or invalid JSON."""
    settings = AppSettings(environment=Environment.TESTING)
    app = create_app(settings=settings)
    client = TestClient(app)

    response = client.post(
        "/api/v1/agent/run",
        json={"domain_id": "general", "message": "   "},
    )
    assert response.status_code == 422
