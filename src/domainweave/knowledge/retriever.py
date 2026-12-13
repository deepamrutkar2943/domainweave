"""Domain-scoped hybrid retriever and provenance formatter."""

from __future__ import annotations

import logging
import re

from langchain_core.embeddings import Embeddings

from domainweave.core.exceptions import KnowledgeError
from domainweave.knowledge.schemas import (
    Citation,
    DocumentChunk,
    Provenance,
    RetrievedContext,
    SearchResult,
)
from domainweave.knowledge.store import ChromaKnowledgeStore

logger = logging.getLogger("domainweave.knowledge.retriever")

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_-]{2,}")


class KnowledgeRetriever:
    """Retrieves relevant chunks strictly from the domain's allowed collections."""

    def __init__(
        self,
        store: ChromaKnowledgeStore,
        embeddings: Embeddings,
        *,
        min_score: float = 0.25,
        default_top_k: int = 4,
        keyword_boost_weight: float = 0.15,
    ) -> None:
        self._store = store
        self._embeddings = embeddings
        self._min_score = min_score
        self._default_top_k = default_top_k
        self._keyword_boost_weight = keyword_boost_weight

    def retrieve(
        self,
        *,
        domain_id: str,
        query: str,
        allowed_collections: list[str],
        top_k: int | None = None,
        min_score: float | None = None,
        tenant_id: str | None = None,
        include_shared: bool = True,
    ) -> RetrievedContext:
        """Search allowed collections and return formatted context with provenance."""
        cleaned_query = query.strip()
        if not cleaned_query or not allowed_collections:
            return RetrievedContext(
                formatted_text="",
                results=[],
                collections_queried=[],
            )

        effective_k = top_k if top_k is not None else self._default_top_k
        threshold = min_score if min_score is not None else self._min_score

        try:
            query_vector = self._embeddings.embed_query(cleaned_query)
        except Exception as exc:
            raise KnowledgeError(f"Failed to embed retrieval query: {exc}") from exc

        query_tokens = set(_TOKEN_RE.findall(cleaned_query.lower()))
        raw_candidates: list[tuple[DocumentChunk, float]] = []

        for collection in allowed_collections:
            matches = self._store.query(
                domain_id=domain_id,
                collection=collection,
                query_embedding=query_vector,
                top_k=effective_k,
                tenant_id=tenant_id,
                include_shared=include_shared,
            )
            for chunk, vector_score in matches:
                if vector_score < threshold:
                    continue
                boosted = self._apply_keyword_boost(
                    vector_score=vector_score,
                    query_tokens=query_tokens,
                    text=chunk.text,
                )
                raw_candidates.append((chunk, boosted))

        # Deduplicate by chunk_id (keeping highest score) and sort descending
        best_by_id: dict[str, tuple[DocumentChunk, float]] = {}
        for chunk, score in raw_candidates:
            prev = best_by_id.get(chunk.chunk_id)
            if prev is None or score > prev[1]:
                best_by_id[chunk.chunk_id] = (chunk, score)

        ranked = sorted(
            best_by_id.values(),
            key=lambda item: item[1],
            reverse=True,
        )[:effective_k]

        search_results: list[SearchResult] = []
        context_blocks: list[str] = []

        for idx, (chunk, score) in enumerate(ranked, start=1):
            tag = f"[Doc-{idx}]"
            provenance = Provenance(
                doc_id=chunk.doc_id,
                source=chunk.source,
                section=chunk.section_header,
                chunk_index=chunk.chunk_index,
                citation_tag=tag,
            )
            search_results.append(
                SearchResult(
                    chunk=chunk,
                    score=round(score, 4),
                    provenance=provenance,
                )
            )
            header_label = f" | section: {chunk.section_header}" if chunk.section_header else ""
            context_blocks.append(f"{tag} (source: {chunk.source}{header_label})\n{chunk.text}")

        return RetrievedContext(
            formatted_text="\n\n".join(context_blocks),
            results=search_results,
            collections_queried=list(allowed_collections),
        )

    @staticmethod
    def build_citations(results: list[SearchResult], max_excerpt_len: int = 180) -> list[Citation]:
        """Convert SearchResult items into normalized Citation objects for API output."""
        citations: list[Citation] = []
        for item in results:
            text = item.chunk.text.strip().replace("\n", " ")
            excerpt = f"{text[: max_excerpt_len - 3]}..." if len(text) > max_excerpt_len else text
            citations.append(
                Citation(
                    tag=item.provenance.citation_tag,
                    source=item.provenance.source,
                    section=item.provenance.section,
                    excerpt=excerpt,
                )
            )
        return citations

    def _apply_keyword_boost(
        self,
        *,
        vector_score: float,
        query_tokens: set[str],
        text: str,
    ) -> float:
        """Blend lexical token overlap with cosine similarity for exact-term precision."""
        if not query_tokens or self._keyword_boost_weight <= 0:
            return vector_score
        doc_tokens = set(_TOKEN_RE.findall(text.lower()))
        overlap = len(query_tokens & doc_tokens) / len(query_tokens)
        combined = vector_score + (self._keyword_boost_weight * overlap)
        return min(1.0, combined)
