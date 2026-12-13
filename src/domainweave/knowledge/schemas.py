"""Pydantic schemas and typed contracts for the Knowledge Engine (RAG).

Defines the data structures for:
1. Document: Ingested source document.
2. DocumentChunk: Individual split chunk ready for vector indexing.
3. Provenance: Verifiable source attribution (source, section, tag).
4. SearchResult: Matched chunk with similarity score and provenance.
5. RetrievedContext: Formatted context block injected into the LLM prompt.
6. Citation: Verified citation reference returned in AgentRunMetadata.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A raw or preprocessed document before chunking."""

    model_config = {"frozen": True}

    doc_id: str = Field(description="Unique identifier for the document.")
    content: str = Field(description="Full text content of the document.", min_length=1)
    source: str = Field(description="Source identifier (e.g. 'refund_policy.md' or URL).")
    collection: str = Field(description="Target knowledge collection (e.g. 'payment_policies').")
    content_hash: str = Field(description="SHA-256 hash of the content for deduplication.")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Arbitrary document metadata."
    )
    tenant_id: str = Field(
        default="shared", description="Owning tenant ID or 'shared' for platform-wide domain docs."
    )


class DocumentChunk(BaseModel):
    """An individual text chunk stored in the vector database."""

    model_config = {"frozen": True}

    chunk_id: str = Field(description="Unique chunk identifier (e.g. 'doc123#c0').")
    doc_id: str = Field(description="ID of the parent document.")
    text: str = Field(description="Chunk text content.", min_length=1)
    chunk_index: int = Field(ge=0, description="Sequential index within the parent document.")
    section_header: str | None = Field(
        default=None, description="Nearest section heading (e.g. '## 2. Refund Window')."
    )
    source: str = Field(description="Source document name or path.")
    collection: str = Field(description="Knowledge collection name.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Combined chunk metadata.")


class Provenance(BaseModel):
    """Verifiable source attribution for a chunk."""

    model_config = {"frozen": True}

    doc_id: str
    source: str
    section: str | None = None
    chunk_index: int
    citation_tag: str = Field(description="Tag used by the LLM in responses (e.g. '[Doc-1]').")


class SearchResult(BaseModel):
    """A single chunk match returned from similarity search."""

    model_config = {"frozen": True}

    chunk: DocumentChunk
    score: float = Field(
        description="Relevance or cosine similarity score (higher is more relevant)."
    )
    provenance: Provenance


class RetrievedContext(BaseModel):
    """Aggregated context injected into the LLM prompt."""

    formatted_text: str = Field(
        description="Pre-formatted text block with citation tags for prompt injection."
    )
    results: list[SearchResult] = Field(default_factory=list, description="Raw search results.")
    collections_queried: list[str] = Field(
        default_factory=list, description="Collections that were searched."
    )


class Citation(BaseModel):
    """Structured citation reference returned in the API metadata."""

    tag: str = Field(description="Citation tag (e.g. '[Doc-1]').")
    source: str = Field(description="Source document name.")
    section: str | None = Field(default=None, description="Section heading cited.")
    excerpt: str = Field(description="Snippet of the chunk cited.")
