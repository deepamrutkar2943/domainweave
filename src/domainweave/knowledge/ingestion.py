"""Idempotent document ingestion pipeline for the Knowledge Engine."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from pydantic import BaseModel

from domainweave.core.exceptions import KnowledgeError
from domainweave.knowledge.chunking import MarkdownChunker, build_document
from domainweave.knowledge.schemas import Document
from domainweave.knowledge.store import ChromaKnowledgeStore

logger = logging.getLogger("domainweave.knowledge.ingestion")


class IngestionResult(BaseModel):
    """Summary returned after ingesting a document or file."""

    doc_id: str
    source: str
    collection: str
    chunks_indexed: int
    skipped: bool = False
    reason: str = ""


class KnowledgeIngestor:
    """Chunks, embeds, and indexes documents into ChromaKnowledgeStore."""

    def __init__(
        self,
        store: ChromaKnowledgeStore,
        embeddings: Embeddings,
        chunker: MarkdownChunker | None = None,
    ) -> None:
        self._store = store
        self._embeddings = embeddings
        self._chunker = chunker or MarkdownChunker()

    def ingest_document(self, domain_id: str, document: Document) -> IngestionResult:
        """Ingest a Document idempotently using its SHA-256 content_hash."""
        existing_hash = self._store.get_document_hash(
            domain_id=domain_id,
            collection=document.collection,
            doc_id=document.doc_id,
        )
        if existing_hash == document.content_hash:
            logger.info(
                "Skipping unchanged document '%s' (%s) in domain '%s'.",
                document.source,
                document.doc_id,
                domain_id,
            )
            return IngestionResult(
                doc_id=document.doc_id,
                source=document.source,
                collection=document.collection,
                chunks_indexed=0,
                skipped=True,
                reason="Document unchanged (content hash match).",
            )

        chunks = self._chunker.chunk_document(document)
        if not chunks:
            raise KnowledgeError(
                f"Document '{document.source}' produced zero indexable chunks."
            )

        try:
            vectors = self._embeddings.embed_documents([c.text for c in chunks])
        except Exception as exc:
            raise KnowledgeError(
                f"Failed to compute embeddings for '{document.source}': {exc}"
            ) from exc

        # Replace stale chunks before upserting updated chunks
        self._store.delete_document(
            domain_id=domain_id,
            collection=document.collection,
            doc_id=document.doc_id,
        )
        indexed = self._store.upsert_chunks(
            domain_id=domain_id,
            collection=document.collection,
            chunks=chunks,
            embeddings=vectors,
        )

        return IngestionResult(
            doc_id=document.doc_id,
            source=document.source,
            collection=document.collection,
            chunks_indexed=indexed,
            skipped=False,
            reason="Indexed successfully.",
        )

    def ingest_file(
        self,
        *,
        domain_id: str,
        file_path: str | Path,
        collection: str,
        source_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        """Read a Markdown or text file from disk and ingest it."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise KnowledgeError(f"Knowledge file not found: '{path}'.")

        try:
            content = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise KnowledgeError(f"Cannot read knowledge file '{path}': {exc}") from exc

        if not content.strip():
            raise KnowledgeError(f"Knowledge file is empty: '{path}'.")

        doc = build_document(
            content=content,
            source=source_name or path.name,
            collection=collection,
            metadata=metadata,
        )
        return self.ingest_document(domain_id=domain_id, document=doc)
