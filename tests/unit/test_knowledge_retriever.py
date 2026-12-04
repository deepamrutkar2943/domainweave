"""Unit tests for KnowledgeRetriever scoping, thresholding, and citations."""

from __future__ import annotations

from pathlib import Path

from langchain_core.embeddings import Embeddings

from domainweave.knowledge.chunking import build_document
from domainweave.knowledge.ingestion import KnowledgeIngestor
from domainweave.knowledge.retriever import KnowledgeRetriever
from domainweave.knowledge.store import ChromaKnowledgeStore


class KeywordEmbeddings(Embeddings):
    """Deterministic embeddings producing clear separation for threshold tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        lower = text.lower()
        if "refund" in lower:
            return [1.0, 0.0, 0.0]
        if "cooking" in lower:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


class TestKnowledgeRetriever:
    def test_retriever_enforces_allowed_collections_and_threshold(
        self, tmp_path: Path
    ) -> None:
        store = ChromaKnowledgeStore(persist_dir=tmp_path / "chroma")
        embeddings = KeywordEmbeddings()
        ingestor = KnowledgeIngestor(store=store, embeddings=embeddings)

        ingestor.ingest_document(
            domain_id="payments",
            document=build_document(
                content="## Refund Window\nRefunds are allowed within 30 days.",
                source="refund_rules.md",
                collection="payment_policies",
            ),
        )
        ingestor.ingest_document(
            domain_id="payments",
            document=build_document(
                content="## Secret Admin\nRefund override admin code is XYZ.",
                source="admin.md",
                collection="internal_secrets",
            ),
        )
        ingestor.ingest_document(
            domain_id="payments",
            document=build_document(
                content="## Pasta\nBoil water for cooking pasta.",
                source="cooking.md",
                collection="payment_policies",
            ),
        )

        retriever = KnowledgeRetriever(
            store=store,
            embeddings=embeddings,
            min_score=0.5,
            default_top_k=4,
        )

        ctx = retriever.retrieve(
            domain_id="payments",
            query="What is the refund window?",
            allowed_collections=["payment_policies"],
        )

        # Only refund_rules.md passes both collection scope and threshold
        assert len(ctx.results) == 1
        assert ctx.results[0].provenance.source == "refund_rules.md"
        assert ctx.results[0].provenance.citation_tag == "[Doc-1]"
        assert "[Doc-1] (source: refund_rules.md | section: ## Refund Window)" in ctx.formatted_text
        assert "internal_secrets" not in ctx.formatted_text
        assert "cooking pasta" not in ctx.formatted_text

        citations = KnowledgeRetriever.build_citations(ctx.results)
        assert len(citations) == 1
        assert citations[0].tag == "[Doc-1]"
        assert citations[0].section == "## Refund Window"

    def test_empty_allowed_collections_returns_empty_context(self, tmp_path: Path) -> None:
        store = ChromaKnowledgeStore(persist_dir=tmp_path / "chroma")
        retriever = KnowledgeRetriever(store=store, embeddings=KeywordEmbeddings())

        ctx = retriever.retrieve(
            domain_id="payments",
            query="Anything",
            allowed_collections=[],
        )
        assert ctx.formatted_text == ""
        assert ctx.results == []
