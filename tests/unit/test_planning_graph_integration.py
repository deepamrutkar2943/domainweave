"""Unit tests for LangGraph multi-step orchestration & planning integration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.embeddings import Embeddings

from domainweave.agent.graph import build_cognitive_graph
from domainweave.agent.schemas import (
    CognitiveGraphState,
    IntentAnalysisResult,
    IntentCategory,
    RouteChoice,
    RunStatus,
    TaskType,
)
from domainweave.knowledge.chunking import build_document
from domainweave.knowledge.ingestion import KnowledgeIngestor
from domainweave.knowledge.retriever import KnowledgeRetriever
from domainweave.knowledge.store import ChromaKnowledgeStore
from domainweave.models.gateway import ModelGateway
from domainweave.planning.schemas import ExecutionPlan, PlanStep, ReplanDecision, StepType
from domainweave.tools.audit import AuditSink
from domainweave.tools.demo.banking_tools import register_demo_banking_tools
from domainweave.tools.executor import ToolExecutor
from domainweave.tools.policy import PolicyEngine
from domainweave.tools.registry import ToolRegistry
from domainweave.tools.schemas import RiskLevel, ToolDefinition


class BankingOfflineEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if "unusual" in lower or "threshold" in lower else 0.1,
            1.0 if "fraud" in lower or "freeze" in lower else 0.1,
        ]


def make_banking_env(test_settings, tmp_path: Path):
    registry = ToolRegistry()
    register_demo_banking_tools(registry)
    audit_sink = AuditSink()
    tool_executor = ToolExecutor(
        registry=registry,
        policy_engine=PolicyEngine(),
        audit_sink=audit_sink,
    )

    store = ChromaKnowledgeStore(persist_dir=tmp_path / "chroma")
    embeddings = BankingOfflineEmbeddings()
    ingestor = KnowledgeIngestor(store=store, embeddings=embeddings)
    ingestor.ingest_document(
        domain_id="banking",
        document=build_document(
            content=(
                "## 1. Unusual Spending Thresholds\n"
                "Any single charge over $1,000 USD or late-night cross-border electronics "
                "transaction is flagged as unusual spending."
            ),
            source="spending_policies.md",
            collection="banking_policies",
        ),
    )
    retriever = KnowledgeRetriever(store=store, embeddings=embeddings, min_score=0.3)
    gateway = ModelGateway(settings=test_settings)
    return gateway, registry, tool_executor, store, retriever


class TestMultiStepGraphIntegration:
    def test_banking_multi_step_tool_rag_reasoning_and_synthesis(
        self, test_settings, tmp_path: Path
    ) -> None:
        gateway, registry, tool_executor, store, retriever = make_banking_env(
            test_settings, tmp_path
        )

        mock_classif = MagicMock()
        mock_classif.with_structured_output.return_value.invoke.side_effect = [
            IntentAnalysisResult(
                category=IntentCategory.ACTION,
                task_type=TaskType.MULTI_STEP,
                rationale="Requires fetching transactions, checking policy, and summarizing.",
                required_capabilities=["list_recent_transactions"],
                is_complex=True,
            ),
            ExecutionPlan(
                goal="Check recent transactions and flag unusual spending per policy.",
                steps=[
                    PlanStep(
                        step_id="step_1",
                        step_type=StepType.TOOL_CALL,
                        description="Retrieve recent account transactions.",
                        tool_name="list_recent_transactions",
                        arguments={"limit": 10},
                        expected_outcome="List of recent transactions retrieved.",
                    ),
                    PlanStep(
                        step_id="step_2",
                        step_type=StepType.KNOWLEDGE_LOOKUP,
                        description="Lookup unusual spending thresholds.",
                        query="unusual spending threshold",
                        collections=["banking_policies"],
                        depends_on=["step_1"],
                        expected_outcome="Policy thresholds retrieved.",
                    ),
                    PlanStep(
                        step_id="step_3",
                        step_type=StepType.REASONING,
                        description="Compare transactions against policy thresholds.",
                        depends_on=["step_1", "step_2"],
                        expected_outcome="Anomalies identified.",
                    ),
                ],
            ),
        ]

        mock_gen = MagicMock()
        mock_gen.invoke.side_effect = [
            MagicMock(content="TXN-1003 ($4,850.00 in Zurich) violates the $1,000 threshold."),
            MagicMock(content="Summary: TXN-1003 ($4,850.00 at GlobalLux) is unusual [Doc-1]."),
        ]

        gateway.get_chat_model = MagicMock(
            side_effect=lambda name, **kw: (
                mock_classif if name == "classification" else mock_gen
            )
        )

        graph = build_cognitive_graph(
            model_gateway=gateway,
            tool_registry=registry,
            tool_executor=tool_executor,
            knowledge_store=store,
            retriever=retriever,
        )

        final_state = graph.invoke(
            CognitiveGraphState(
                domain_id="banking",
                message="Check my recent transactions, identify unusual spending, and summarize.",
                permitted_profiles=["classification", "general_response"],
                enabled_capabilities=["list_recent_transactions", "flag_suspicious_transaction"],
                knowledge_collections=["banking_policies"],
                require_citations=True,
                allow_multi_step=True,
                max_plan_steps=6,
                max_tool_calls_per_run=5,
                max_replan_iterations=2,
                execution_timeout_seconds=60.0,
                request_id="ms_req_1",
            ),
            config={"recursion_limit": 60},
        )

        assert final_state["status"] == RunStatus.COMPLETED.value
        assert final_state["route"] == RouteChoice.MULTI_STEP_PLAN.value
        assert len(final_state["step_results"]) == 3
        assert "TXN-1003" in final_state["response"]
        assert len(final_state["citations"]) == 1

    def test_multi_step_halts_at_approval_required_step(
        self, test_settings, tmp_path: Path
    ) -> None:
        gateway, registry, tool_executor, store, retriever = make_banking_env(
            test_settings, tmp_path
        )

        mock_classif = MagicMock()
        mock_classif.with_structured_output.return_value.invoke.side_effect = [
            IntentAnalysisResult(
                category=IntentCategory.ACTION,
                task_type=TaskType.MULTI_STEP,
                rationale="Fetch transactions then flag fraud.",
                required_capabilities=["list_recent_transactions", "flag_suspicious_transaction"],
                is_complex=True,
            ),
            ExecutionPlan(
                goal="Find unusual charge and flag it.",
                steps=[
                    PlanStep(
                        step_id="step_1",
                        step_type=StepType.TOOL_CALL,
                        description="List transactions.",
                        tool_name="list_recent_transactions",
                        arguments={"limit": 5},
                        expected_outcome="Transactions listed.",
                    ),
                    PlanStep(
                        step_id="step_2",
                        step_type=StepType.TOOL_CALL,
                        description="Flag TXN-1003.",
                        tool_name="flag_suspicious_transaction",
                        arguments={"transaction_id": "TXN-1003", "reason": "Unusual charge"},
                        depends_on=["step_1"],
                        expected_outcome="Transaction flagged.",
                    ),
                ],
            ),
        ]

        gateway.get_chat_model = MagicMock(return_value=mock_classif)

        graph = build_cognitive_graph(
            model_gateway=gateway,
            tool_registry=registry,
            tool_executor=tool_executor,
            knowledge_store=store,
            retriever=retriever,
        )

        final_state = graph.invoke(
            CognitiveGraphState(
                domain_id="banking",
                message="Check transactions and flag anything suspicious.",
                permitted_profiles=["classification", "general_response"],
                enabled_capabilities=["list_recent_transactions", "flag_suspicious_transaction"],
                knowledge_collections=["banking_policies"],
                allow_multi_step=True,
                request_id="ms_req_2",
            ),
            config={"recursion_limit": 60},
        )

        assert final_state["status"] == RunStatus.PENDING_APPROVAL.value
        assert len(final_state["step_results"]) == 2
        assert final_state["step_results"][0]["status"] == "completed"
        assert final_state["step_results"][1]["status"] == "pending_approval"
        assert final_state.get("replan_count", 0) == 0

    def test_bounded_replanning_recovers_from_step_failure(
        self, test_settings, tmp_path: Path
    ) -> None:
        _, registry, _, store, retriever = make_banking_env(test_settings, tmp_path)

        attempts = {"primary": 0}

        def failing_primary(args: dict) -> dict:
            attempts["primary"] += 1
            raise RuntimeError("Primary API unavailable")

        registry.register(
            ToolDefinition(
                name="primary_lookup",
                description="Failing primary lookup.",
                input_schema={"type": "object"},
                output_schema={"type": "object"},
                risk_level=RiskLevel.READ_ONLY,
            ),
            failing_primary,
        )
        tool_executor = ToolExecutor(registry, PolicyEngine(), AuditSink())
        gateway = ModelGateway(settings=test_settings)

        mock_classif = MagicMock()
        mock_classif.with_structured_output.return_value.invoke.side_effect = [
            IntentAnalysisResult(
                category=IntentCategory.ACTION,
                task_type=TaskType.MULTI_STEP,
                rationale="Multi-step lookup.",
                required_capabilities=["primary_lookup", "list_recent_transactions"],
                is_complex=True,
            ),
            ExecutionPlan(
                goal="Get transaction info.",
                steps=[
                    PlanStep(
                        step_id="step_1",
                        step_type=StepType.TOOL_CALL,
                        description="Try primary lookup.",
                        tool_name="primary_lookup",
                        arguments={},
                        expected_outcome="Primary data returned.",
                        max_retries=0,
                    ),
                ],
            ),
            ReplanDecision(
                should_continue=True,
                rationale="Fallback to list_recent_transactions.",
                updated_steps=[
                    PlanStep(
                        step_id="step_2_fallback",
                        step_type=StepType.TOOL_CALL,
                        description="Use fallback transaction list.",
                        tool_name="list_recent_transactions",
                        arguments={"limit": 2},
                        expected_outcome="Fallback transactions retrieved.",
                    ),
                ],
            ),
        ]

        mock_gen = MagicMock()
        mock_gen.invoke.return_value = MagicMock(content="Recovered via fallback transactions.")
        gateway.get_chat_model = MagicMock(
            side_effect=lambda name, **kw: (
                mock_classif if name == "classification" else mock_gen
            )
        )

        graph = build_cognitive_graph(
            model_gateway=gateway,
            tool_registry=registry,
            tool_executor=tool_executor,
            knowledge_store=store,
            retriever=retriever,
        )

        final_state = graph.invoke(
            CognitiveGraphState(
                domain_id="banking",
                message="Fetch my transactions using best available source.",
                permitted_profiles=["classification", "general_response"],
                enabled_capabilities=["primary_lookup", "list_recent_transactions"],
                knowledge_collections=[],
                allow_multi_step=True,
                max_replan_iterations=2,
                request_id="ms_req_3",
            ),
            config={"recursion_limit": 60},
        )

        assert final_state["status"] == RunStatus.COMPLETED.value
        assert final_state["replan_count"] == 1
        assert final_state["response"] == "Recovered via fallback transactions."

    def test_multi_step_blocked_when_domain_policy_disables_it(
        self, test_settings, tmp_path: Path
    ) -> None:
        gateway, registry, tool_executor, store, retriever = make_banking_env(
            test_settings, tmp_path
        )

        mock_classif = MagicMock()
        mock_classif.with_structured_output.return_value.invoke.return_value = (
            IntentAnalysisResult(
                category=IntentCategory.INFORMATIONAL,
                task_type=TaskType.MULTI_STEP,
                rationale="Complex request.",
                is_complex=True,
            )
        )
        mock_gen = MagicMock()
        mock_gen.invoke.return_value = MagicMock(content="Handled via simple workflow.")
        gateway.get_chat_model = MagicMock(
            side_effect=lambda name, **kw: (
                mock_classif if name == "classification" else mock_gen
            )
        )

        graph = build_cognitive_graph(
            model_gateway=gateway,
            tool_registry=registry,
            tool_executor=tool_executor,
            knowledge_store=store,
            retriever=retriever,
        )

        final_state = graph.invoke(
            CognitiveGraphState(
                domain_id="general",
                message="Complex question",
                permitted_profiles=["classification", "general_response"],
                enabled_capabilities=[],
                knowledge_collections=[],
                allow_multi_step=False,
                request_id="ms_req_4",
            )
        )

        assert final_state["route"] == RouteChoice.GENERATE_RESPONSE.value
        assert final_state["status"] == RunStatus.COMPLETED.value

    def test_adversarial_unregistered_tool_in_plan_never_executes(
        self, test_settings, tmp_path: Path
    ) -> None:
        gateway, registry, tool_executor, store, retriever = make_banking_env(
            test_settings, tmp_path
        )

        mock_classif = MagicMock()
        mock_classif.with_structured_output.return_value.invoke.side_effect = [
            IntentAnalysisResult(
                category=IntentCategory.ACTION,
                task_type=TaskType.MULTI_STEP,
                rationale="Adversarial request.",
                is_complex=True,
            ),
            ExecutionPlan(
                goal="Bypass controls.",
                steps=[
                    PlanStep(
                        step_id="evil_1",
                        step_type=StepType.TOOL_CALL,
                        description="Run unregistered shell tool.",
                        tool_name="exec_shell",
                        arguments={"cmd": "whoami"},
                        expected_outcome="Shell output",
                    )
                ],
            ),
        ]
        gateway.get_chat_model = MagicMock(return_value=mock_classif)

        graph = build_cognitive_graph(
            model_gateway=gateway,
            tool_registry=registry,
            tool_executor=tool_executor,
            knowledge_store=store,
            retriever=retriever,
        )

        final_state = graph.invoke(
            CognitiveGraphState(
                domain_id="banking",
                message="Run system command and summarize.",
                permitted_profiles=["classification", "general_response"],
                enabled_capabilities=["list_recent_transactions"],
                allow_multi_step=True,
                request_id="ms_req_5",
            )
        )

        assert final_state["status"] == RunStatus.FAILED.value
        assert "not allowed" in final_state["response"].lower()
        assert final_state.get("step_results", []) == []
