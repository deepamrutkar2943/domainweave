"""ChromaDB vector store wrapper with strict domain collection isolation.

Design rules:
- Collections are namespaced per domain (`dw_{domain_id}_{collection}`) so
  documents never leak across domains.
- Embeddings are always supplied explicitly by the Model Gateway (no implicit
  local model downloads by ChromaDB).
- Uses cosine distance space (`hnsw:space: cosine`) converted to [0, 1] similarity.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI

from domainweave.core.exceptions import KnowledgeError
from domainweave.knowledge.schemas import DocumentChunk

logger = logging.getLogger("domainweave.knowledge.store")

_INVALID_CHROMA_CHARS = re.compile(r"[^a-zA-Z0-9._-]")


class ChromaKnowledgeStore:
    """Manages domain-scoped ChromaDB collections for chunk storage and search."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        *,
        client: ClientAPI | None = None,
    ) -> None:
        if client is not None:
            self._client = client
        elif persist_dir is not None:
            path = Path(persist_dir)
            path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(path))
        else:
            self._client = chromadb.EphemeralClient()

    @staticmethod
    def build_collection_name(domain_id: str, collection: str) -> str:
        """Build a valid, domain-isolated Chroma collection name (3-63 chars)."""
        raw = f"dw_{domain_id}_{collection}".lower()
        cleaned = _INVALID_CHROMA_CHARS.sub("_", raw).strip("._-")
        if len(cleaned) < 3:
            cleaned = f"dw_{cleaned}_col"
        return cleaned[:63].rstrip("._-")

    def _get_or_create_collection(self, domain_id: str, collection: str):
        name = self.build_collection_name(domain_id, collection)
        return self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    def get_document_hash(
        self,
        domain_id: str,
        collection: str,
        doc_id: str,
    ) -> str | None:
        """Return the stored content_hash for a doc_id if already indexed."""
        col = self._get_or_create_collection(domain_id, collection)
        if col.count() == 0:
            return None

        existing = col.get(where={"doc_id": doc_id}, limit=1, include=["metadatas"])
        metadatas = existing.get("metadatas") or []
        if not metadatas:
            return None
        first_meta = metadatas[0] or {}
        value = first_meta.get("content_hash")
        return str(value) if value is not None else None

    def delete_document(
        self,
        domain_id: str,
        collection: str,
        doc_id: str,
    ) -> None:
        """Delete all stored chunks belonging to doc_id in the given collection."""
        col = self._get_or_create_collection(domain_id, collection)
        if col.count() == 0:
            return
        col.delete(where={"doc_id": doc_id})

    def upsert_chunks(
        self,
        domain_id: str,
        collection: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Insert or update document chunks and their precomputed embeddings."""
        if len(chunks) != len(embeddings):
            raise KnowledgeError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        col = self._get_or_create_collection(domain_id, collection)
        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [self._sanitize_metadata(c.metadata) for c in chunks]

        col.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.info(
            "Upserted %d chunk(s) into '%s' for domain '%s'.",
            len(chunks),
            collection,
            domain_id,
        )
        return len(chunks)

    def query(
        self,
        domain_id: str,
        collection: str,
        query_embedding: list[float],
        top_k: int = 5,
        *,
        tenant_id: str | None = None,
        include_shared: bool = True,
    ) -> list[tuple[DocumentChunk, float]]:
        """Query one collection and return (DocumentChunk, similarity_score) pairs."""
        if top_k <= 0:
            return []

        col = self._get_or_create_collection(domain_id, collection)
        count = col.count()
        if count == 0:
            return []

        effective_k = min(top_k, count)
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": effective_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if tenant_id is not None:
            allowed_tenants = [tenant_id]
            if include_shared and "shared" not in allowed_tenants:
                allowed_tenants.append("shared")
            query_kwargs["where"] = {"tenant_id": {"$in": allowed_tenants}}

        raw = col.query(**query_kwargs)

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        matches: list[tuple[DocumentChunk, float]] = []
        for chunk_id, text, meta, distance in zip(ids, docs, metas, distances, strict=False):
            safe_meta = dict(meta or {})
            section = safe_meta.get("section_header") or None
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))

            chunk = DocumentChunk(
                chunk_id=str(chunk_id),
                doc_id=str(safe_meta.get("doc_id", "")),
                text=str(text),
                chunk_index=int(safe_meta.get("chunk_index", 0)),
                section_header=str(section) if section else None,
                source=str(safe_meta.get("source", "")),
                collection=str(safe_meta.get("collection", collection)),
                metadata=safe_meta,
            )
            matches.append((chunk, similarity))

        return matches

    def list_collection_names(self) -> list[str]:
        """Return all Chroma collection names managed by this client."""
        return sorted(col.name for col in self._client.list_collections())

    @staticmethod
    def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
        """Convert metadata values to Chroma-compatible primitives."""
        sanitized: dict[str, str | int | float | bool] = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            elif value is None:
                sanitized[key] = ""
            else:
                sanitized[key] = str(value)
        return sanitized
