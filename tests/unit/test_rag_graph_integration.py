"""Unit tests for LangGraph RAG context retrieval integration."""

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


class OfflineEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.2] if "refund" in text.lower() else [0.1, 1.0]


class TestRagGraphIntegration:
    def test_informational_query_with_collections_retrieves_and_cites(
        self, test_settings, tmp_path: Path
    ) -> None:
        store = ChromaKnowledgeStore(persist_dir=tmp_path / "chroma")
        embeddings = OfflineEmbeddings()
        ingestor = KnowledgeIngestor(store=store, embeddings=embeddings)
        ingestor.ingest_document(
            domain_id="payments",
            document=build_document(
                content="## 1. Window\nRefunds are allowed within 30 calendar days.",
                source="refund_rules.md",
                collection="payment_policies",
            ),
        )
        retriever = KnowledgeRetriever(store=store, embeddings=embeddings, min_score=0.4)

        gateway = ModelGateway(settings=test_settings)
        mock_classif = MagicMock()
        mock_classif.with_structured_output.return_value.invoke.return_value = (
            IntentAnalysisResult(
                category=IntentCategory.INFORMATIONAL,
                task_type=TaskType.DIRECT_ANSWER,
                rationale="User asks about refund window policy.",
            )
        )
        mock_gen = MagicMock()
        mock_gen.invoke.return_value.content = "Refunds are allowed within 30 days [Doc-1]."

        gateway.get_chat_model = MagicMock(
            side_effect=lambda name, **kw: (
                mock_classif if name == "classification" else mock_gen
            )
        )

        graph = build_cognitive_graph(
            model_gateway=gateway,
            knowledge_store=store,
            retriever=retriever,
        )

        final_state = graph.invoke(
            CognitiveGraphState(
                domain_id="payments",
                message="What is the refund window?",
                permitted_profiles=["classification", "general_response"],
                enabled_capabilities=[],
                knowledge_collections=["payment_policies"],
                require_citations=True,
                request_id="rag_req_1",
            )
        )

        assert final_state["status"] == RunStatus.COMPLETED.value
        assert final_state["route"] == RouteChoice.RETRIEVE_AND_GENERATE.value
        assert "[Doc-1]" in final_state["retrieved_context"]
        assert len(final_state["citations"]) == 1
        assert final_state["citations"][0]["source"] == "refund_rules.md"

        # Verify SystemMessage with context & citation instructions was sent to LLM
        sent_messages = mock_gen.invoke.call_args[0][0]
        assert len(sent_messages) == 2
        assert "30 calendar days" in sent_messages[0].content
        assert "[Doc-1]" in sent_messages[0].content

    def test_informational_query_without_collections_skips_retrieval(
        self, test_settings, tmp_path: Path
    ) -> None:
        store = ChromaKnowledgeStore(persist_dir=tmp_path / "chroma")
        gateway = ModelGateway(settings=test_settings)

        mock_classif = MagicMock()
        mock_classif.with_structured_output.return_value.invoke.return_value = (
            IntentAnalysisResult(
                category=IntentCategory.INFORMATIONAL,
                task_type=TaskType.DIRECT_ANSWER,
                rationale="General question.",
            )
        )
        mock_gen = MagicMock()
        mock_gen.invoke.return_value.content = "Direct answer without RAG."

        gateway.get_chat_model = MagicMock(
            side_effect=lambda name, **kw: (
                mock_classif if name == "classification" else mock_gen
            )
        )

        graph = build_cognitive_graph(model_gateway=gateway, knowledge_store=store)
        final_state = graph.invoke(
            CognitiveGraphState(
                domain_id="general",
                message="What is agentic AI?",
                permitted_profiles=["classification", "general_response"],
                enabled_capabilities=[],
                knowledge_collections=[],
                require_citations=False,
                request_id="rag_req_2",
            )
        )

        assert final_state["status"] == RunStatus.COMPLETED.value
        assert final_state["route"] == RouteChoice.GENERATE_RESPONSE.value
        assert final_state.get("citations", []) == []
