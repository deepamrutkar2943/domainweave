"""Unit tests for ChromaKnowledgeStore and KnowledgeIngestor."""

from __future__ import annotations

from pathlib import Path

from langchain_core.embeddings import Embeddings

from domainweave.knowledge.chunking import MarkdownChunker, build_document
from domainweave.knowledge.ingestion import KnowledgeIngestor
from domainweave.knowledge.store import ChromaKnowledgeStore


class FakeEmbeddings(Embeddings):
    """Deterministic offline embeddings mapping keywords to 4D unit vectors."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if "refund" in lower else 0.01,
            1.0 if "settlement" in lower or "days" in lower else 0.01,
            1.0 if "approval" in lower else 0.01,
            0.1,
        ]


class TestStoreAndIngestion:
    def test_idempotent_ingestion_skips_unchanged_and_reindexes_updates(
        self, tmp_path: Path
    ) -> None:
        store = ChromaKnowledgeStore(persist_dir=tmp_path / "chroma")
        embeddings = FakeEmbeddings()
        ingestor = KnowledgeIngestor(
            store=store,
            embeddings=embeddings,
            chunker=MarkdownChunker(chunk_size=400, chunk_overlap=50),
        )

        doc_v1 = build_document(
            doc_id="doc_refund",
            content="## 1. Window\nRefund requests are valid for 30 days.",
            source="refund.md",
            collection="payment_policies",
        )

        first = ingestor.ingest_document(domain_id="payments", document=doc_v1)
        assert first.skipped is False
        assert first.chunks_indexed == 1

        # Second ingestion with identical content must skip embedding & upsert
        second = ingestor.ingest_document(domain_id="payments", document=doc_v1)
        assert second.skipped is True
        assert second.chunks_indexed == 0

        # Updating content triggers re-indexing and replaces old chunks
        doc_v2 = build_document(
            doc_id="doc_refund",
            content="## 1. Window\nRefund window is 14 days.\n\n## 2. Fees\nNo refund fee applies.",
            source="refund.md",
            collection="payment_policies",
        )
        third = ingestor.ingest_document(domain_id="payments", document=doc_v2)
        assert third.skipped is False
        assert third.chunks_indexed == 2

    def test_domain_isolation_prevents_cross_domain_reads(self, tmp_path: Path) -> None:
        store = ChromaKnowledgeStore(persist_dir=tmp_path / "chroma")
        embeddings = FakeEmbeddings()
        ingestor = KnowledgeIngestor(store=store, embeddings=embeddings)

        doc = build_document(
            content="## Refund\nPayments refund takes 5 days.",
            source="payments.md",
            collection="shared_name",
        )
        ingestor.ingest_document(domain_id="payments", document=doc)

        qvec = embeddings.embed_query("refund")
        payments_hits = store.query("payments", "shared_name", qvec, top_k=3)
        general_hits = store.query("general", "shared_name", qvec, top_k=3)

        assert len(payments_hits) == 1
        assert general_hits == []
