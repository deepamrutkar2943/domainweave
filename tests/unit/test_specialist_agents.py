"""Unit tests for Knowledge Research and Domain Operations specialist subgraphs."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.embeddings import Embeddings

from domainweave.agents.schemas import AgentExecutionStatus, AgentTask
from domainweave.agents.specialists import (
    DOMAIN_OPERATIONS_AGENT_ID,
    KNOWLEDGE_RESEARCH_AGENT_ID,
    create_knowledge_agent_runner,
    create_operations_agent_runner,
)
from domainweave.knowledge.chunking import build_document
from domainweave.knowledge.ingestion import KnowledgeIngestor
from domainweave.knowledge.retriever import KnowledgeRetriever
from domainweave.knowledge.store import ChromaKnowledgeStore
from domainweave.models.gateway import ModelGateway
from domainweave.tools.audit import AuditSink
from domainweave.tools.demo.banking_tools import register_demo_banking_tools
from domainweave.tools.executor import ToolExecutor
from domainweave.tools.policy import PolicyEngine
from domainweave.tools.registry import ToolRegistry
from domainweave.tools.schemas import RiskLevel, ToolDefinition


class MockEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.1] if "threshold" in text.lower() else [0.1, 1.0]


class TestSpecialistAgents:
    @pytest.mark.asyncio
    async def test_knowledge_agent_retrieves_evidence_and_preserves_citations(
        self, test_settings, tmp_path: Path
    ) -> None:
        store = ChromaKnowledgeStore(persist_dir=tmp_path / "chroma")
        embeddings = MockEmbeddings()
        KnowledgeIngestor(store=store, embeddings=embeddings).ingest_document(
            domain_id="banking",
            document=build_document(
                content="## 1. Threshold\nCharges over $1,000 require review.",
                source="spending_policies.md",
                collection="banking_policies",
            ),
        )
        retriever = KnowledgeRetriever(store=store, embeddings=embeddings, min_score=0.3)

        gateway = ModelGateway(settings=test_settings)
        mock_chat = MagicMock()
        mock_chat.invoke.return_value = MagicMock(
            content="Charges over $1,000 require review [Doc-1]."
        )
        gateway.get_chat_model = MagicMock(return_value=mock_chat)

        runner = create_knowledge_agent_runner(
            model_gateway=gateway,
            knowledge_store=store,
            retriever=retriever,
            use_llm_synthesis=True,
        )

        task = AgentTask(
            task_id="req_1:s1",
            parent_execution_id="req_1",
            requesting_domain="banking",
            assigned_agent_id=KNOWLEDGE_RESEARCH_AGENT_ID,
            task_description="Check threshold policy",
            step_type="knowledge_lookup",
            query="What is the threshold?",
            collections=["banking_policies"],
            context={
                "domain_allowed_collections": ["banking_policies"],
                "permitted_profiles": ["general_response"],
                "approved_model_profile": "general_response",
                "secret_parent_leak_test": "should_not_appear_in_result",
            },
        )

        result = await runner(task)
        assert result.status == AgentExecutionStatus.COMPLETED
        assert result.agent_id == KNOWLEDGE_RESEARCH_AGENT_ID
        assert "[Doc-1]" in result.structured_result["summary"]
        assert len(result.evidence_references) == 1
        assert result.evidence_references[0]["source"] == "spending_policies.md"
        assert "secret_parent_leak_test" not in result.model_dump()

    @pytest.mark.asyncio
    async def test_operations_agent_uses_tool_executor_and_never_bypasses_auth(self) -> None:
        registry = ToolRegistry()
        register_demo_banking_tools(registry)
        secret_spy = MagicMock(return_value={"status": "ok"})
        registry.register(
            ToolDefinition(
                name="admin_secret_tool",
                description="Protected write tool.",
                input_schema={"type": "object"},
                output_schema={"type": "object"},
                risk_level=RiskLevel.DESTRUCTIVE,
                requires_approval=True,
                required_permissions=["admin:root"],
            ),
            secret_spy,
        )

        audit_sink = AuditSink()
        executor = ToolExecutor(
            registry=registry, policy_engine=PolicyEngine(), audit_sink=audit_sink
        )
        runner = create_operations_agent_runner(tool_registry=registry, tool_executor=executor)

        # 1. Authorized read-only tool succeeds
        ok_task = AgentTask(
            task_id="req_2:s1",
            parent_execution_id="req_2",
            requesting_domain="banking",
            assigned_agent_id=DOMAIN_OPERATIONS_AGENT_ID,
            task_description="Fetch transactions",
            step_type="tool_call",
            tool_name="list_recent_transactions",
            tool_arguments={"limit": 2},
            context={
                "domain_allowed_tools": ["list_recent_transactions", "flag_suspicious_transaction"],
                "agent_allowed_tools": ["list_recent_transactions", "flag_suspicious_transaction"],
                "executed_idempotency_keys": [],
            },
        )
        ok_res = await runner(ok_task)
        assert ok_res.status == AgentExecutionStatus.COMPLETED
        assert ok_res.structured_result["count"] == 2

        # 2. Approval-required tool stops at PENDING_APPROVAL without side effects
        approval_task = ok_task.model_copy(
            update={
                "task_id": "req_2:s2",
                "tool_name": "flag_suspicious_transaction",
                "tool_arguments": {"transaction_id": "TXN-1003", "reason": "Unusual"},
            }
        )
        approval_res = await runner(approval_task)
        assert approval_res.status == AgentExecutionStatus.PENDING_APPROVAL
        assert approval_res.requires_approval is True

        # 3. Unprivileged principal cannot run admin_secret_tool even if allowlisted
        denied_task = AgentTask(
            task_id="req_2:s3",
            parent_execution_id="req_2",
            requesting_domain="banking",
            assigned_agent_id=DOMAIN_OPERATIONS_AGENT_ID,
            task_description="Try admin tool",
            step_type="tool_call",
            tool_name="admin_secret_tool",
            tool_arguments={},
            context={
                "domain_allowed_tools": ["admin_secret_tool"],
                "agent_allowed_tools": ["admin_secret_tool"],
                "executed_idempotency_keys": [],
            },
        )
        denied_res = await runner(denied_task)
        assert denied_res.status == AgentExecutionStatus.DENIED
        secret_spy.assert_not_called()
