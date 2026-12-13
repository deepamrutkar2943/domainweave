"""End-to-end unit tests for Milestone 7 multi-agent LangGraph orchestration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.embeddings import Embeddings
from langgraph.checkpoint.memory import InMemorySaver

from domainweave.agent.graph import build_cognitive_graph
from domainweave.agent.schemas import (
    CognitiveGraphState,
    IntentAnalysisResult,
    IntentCategory,
    RouteChoice,
    RunStatus,
    TaskType,
)
from domainweave.agents.registry import AgentRegistry
from domainweave.agents.specialists import (
    DOMAIN_OPERATIONS_AGENT_ID,
    KNOWLEDGE_RESEARCH_AGENT_ID,
    create_knowledge_agent_definition,
    create_knowledge_agent_runner,
    create_operations_agent_definition,
    create_operations_agent_runner,
)
from domainweave.knowledge.chunking import build_document
from domainweave.knowledge.ingestion import KnowledgeIngestor
from domainweave.knowledge.retriever import KnowledgeRetriever
from domainweave.knowledge.store import ChromaKnowledgeStore
from domainweave.models.gateway import ModelGateway
from domainweave.planning.schemas import ExecutionPlan, PlanStep, StepType
from domainweave.tools.audit import AuditSink
from domainweave.tools.demo.banking_tools import register_demo_banking_tools
from domainweave.tools.executor import ToolExecutor
from domainweave.tools.policy import PolicyEngine
from domainweave.tools.registry import ToolRegistry


class MultiAgentOfflineEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.1] if "unusual" in text.lower() else [0.1, 1.0]


def make_multi_agent_graph_env(test_settings, tmp_path: Path):
    tool_registry = ToolRegistry()
    register_demo_banking_tools(tool_registry)
    audit_sink = AuditSink()
    tool_executor = ToolExecutor(
        registry=tool_registry,
        policy_engine=PolicyEngine(),
        audit_sink=audit_sink,
    )

    store = ChromaKnowledgeStore(persist_dir=tmp_path / "chroma")
    embeddings = MultiAgentOfflineEmbeddings()
    KnowledgeIngestor(store=store, embeddings=embeddings).ingest_document(
        domain_id="banking",
        document=build_document(
            content="## 1. Unusual Spending\nTransactions over $1,000 USD are unusual.",
            source="spending_policies.md",
            collection="banking_policies",
        ),
    )
    retriever = KnowledgeRetriever(store=store, embeddings=embeddings, min_score=0.3)

    gateway = ModelGateway(settings=test_settings)

    agent_registry = AgentRegistry()
    agent_registry.register(
        create_knowledge_agent_definition(),
        create_knowledge_agent_runner(
            model_gateway=gateway,
            knowledge_store=store,
            retriever=retriever,
            use_llm_synthesis=False,
        ),
    )
    agent_registry.register(
        create_operations_agent_definition(allowed_tool_names=tool_registry.list_tools()),
        create_operations_agent_runner(
            tool_registry=tool_registry,
            tool_executor=tool_executor,
        ),
    )

    return gateway, tool_registry, tool_executor, store, retriever, agent_registry, audit_sink


class TestMultiAgentGraphOrchestration:
    @pytest.mark.asyncio
    async def test_parallel_fanout_and_reasoning_fanin_with_checkpointing(
        self, test_settings, tmp_path: Path
    ) -> None:
        (
            gateway,
            tool_registry,
            tool_executor,
            store,
            retriever,
            agent_registry,
            audit_sink,
        ) = make_multi_agent_graph_env(test_settings, tmp_path)

        mock_classif = MagicMock()
        mock_classif.with_structured_output.return_value.invoke.side_effect = [
            IntentAnalysisResult(
                category=IntentCategory.INFORMATIONAL,
                task_type=TaskType.MULTI_STEP,
                rationale="Requires transactions and policy lookup in parallel, then analysis.",
                is_complex=True,
            ),
            # Both s1 and s2 have no dependencies -> dispatched concurrently by Supervisor!
            ExecutionPlan(
                goal="Fetch transactions and policy, then analyze.",
                steps=[
                    PlanStep(
                        step_id="s1",
                        step_type=StepType.TOOL_CALL,
                        description="List recent transactions.",
                        tool_name="list_recent_transactions",
                        arguments={"limit": 4},
                        expected_outcome="Transactions retrieved.",
                    ),
                    PlanStep(
                        step_id="s2",
                        step_type=StepType.KNOWLEDGE_LOOKUP,
                        description="Retrieve unusual spending policy.",
                        query="unusual spending threshold",
                        collections=["banking_policies"],
                        expected_outcome="Policy retrieved.",
                    ),
                    PlanStep(
                        step_id="s3",
                        step_type=StepType.REASONING,
                        description="Identify unusual transactions.",
                        depends_on=["s1", "s2"],
                        expected_outcome="Anomalies listed.",
                    ),
                ],
            ),
        ]

        mock_gen = MagicMock()
        mock_gen.invoke.side_effect = [
            MagicMock(content="TXN-1003 exceeds $1,000."),
            MagicMock(content="Final Report: TXN-1003 ($4,850) is flagged [Doc-1]."),
        ]
        gateway.get_chat_model = MagicMock(
            side_effect=lambda name, **kw: mock_classif if name == "classification" else mock_gen
        )

        checkpointer = InMemorySaver()
        graph = build_cognitive_graph(
            model_gateway=gateway,
            tool_registry=tool_registry,
            tool_executor=tool_executor,
            knowledge_store=store,
            retriever=retriever,
            agent_registry=agent_registry,
            audit_sink=audit_sink,
            checkpointer=checkpointer,
        )

        final_state = await graph.ainvoke(
            CognitiveGraphState(
                domain_id="banking",
                message="Check my recent transactions and identify unusual spending.",
                permitted_profiles=["classification", "general_response"],
                enabled_capabilities=["list_recent_transactions", "flag_suspicious_transaction"],
                knowledge_collections=["banking_policies"],
                allowed_agents=[KNOWLEDGE_RESEARCH_AGENT_ID, DOMAIN_OPERATIONS_AGENT_ID],
                require_citations=True,
                allow_multi_step=True,
                allow_parallel_agents=True,
                max_agent_invocations=6,
                max_delegation_depth=1,
                request_id="ma_req_1",
            ),
            config={"configurable": {"thread_id": "ma_req_1"}, "recursion_limit": 60},
        )

        assert final_state["status"] == RunStatus.COMPLETED.value
        assert final_state["route"] == RouteChoice.MULTI_STEP_PLAN.value
        assert final_state["agent_invocations_used"] == 2
        assert len(final_state["step_results"]) == 3
        assert len(final_state["citations"]) == 1
        assert "TXN-1003" in final_state["response"]

    @pytest.mark.asyncio
    async def test_invocation_budget_exhausted_stops_orchestration_safely(
        self, test_settings, tmp_path: Path
    ) -> None:
        (
            gateway,
            tool_registry,
            tool_executor,
            store,
            retriever,
            agent_registry,
            audit_sink,
        ) = make_multi_agent_graph_env(test_settings, tmp_path)

        mock_classif = MagicMock()
        mock_classif.with_structured_output.return_value.invoke.side_effect = [
            IntentAnalysisResult(
                category=IntentCategory.ACTION,
                task_type=TaskType.MULTI_STEP,
                rationale="Two sequential specialist calls.",
                is_complex=True,
            ),
            ExecutionPlan(
                goal="Sequential two-step lookup.",
                steps=[
                    PlanStep(
                        step_id="s1",
                        step_type=StepType.TOOL_CALL,
                        description="Read txns",
                        tool_name="list_recent_transactions",
                        arguments={"limit": 2},
                        expected_outcome="Done",
                    ),
                    PlanStep(
                        step_id="s2",
                        step_type=StepType.KNOWLEDGE_LOOKUP,
                        description="Lookup policy",
                        query="unusual spending",
                        collections=["banking_policies"],
                        depends_on=["s1"],
                        expected_outcome="Done",
                    ),
                ],
            ),
        ]
        mock_gen = MagicMock()
        mock_gen.invoke.return_value = MagicMock(content="Partial report.")
        gateway.get_chat_model = MagicMock(
            side_effect=lambda name, **kw: mock_classif if name == "classification" else mock_gen
        )

        graph = build_cognitive_graph(
            model_gateway=gateway,
            tool_registry=tool_registry,
            tool_executor=tool_executor,
            knowledge_store=store,
            retriever=retriever,
            agent_registry=agent_registry,
            audit_sink=audit_sink,
        )

        # Hard limit of 1 specialist invocation forces stop before s2 runs
        final_state = await graph.ainvoke(
            CognitiveGraphState(
                domain_id="banking",
                message="Check transactions then policy.",
                permitted_profiles=["classification", "general_response"],
                enabled_capabilities=["list_recent_transactions"],
                knowledge_collections=["banking_policies"],
                allowed_agents=[KNOWLEDGE_RESEARCH_AGENT_ID, DOMAIN_OPERATIONS_AGENT_ID],
                allow_multi_step=True,
                max_agent_invocations=1,
                request_id="ma_req_2",
            ),
            config={"recursion_limit": 60},
        )

        assert final_state["status"] == RunStatus.FAILED.value
        assert final_state["agent_invocations_used"] == 1
        assert "budget" in final_state["response"].lower()
