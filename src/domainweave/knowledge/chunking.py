"""Header-aware Markdown chunking and SHA-256 deduplication helpers.

Design rules:
- Splits Markdown along heading boundaries (#, ##, ###, ####) while ignoring
  comments inside fenced code blocks.
- Preserves nearest section_header on every DocumentChunk for verifiable citations.
- Oversized sections are recursively split by paragraph, line, and word boundaries
  with configurable overlap.
- Computes normalized SHA-256 content hashes for idempotent ingestion.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from domainweave.knowledge.schemas import Document, DocumentChunk

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*```")


def compute_content_hash(content: str) -> str:
    """Return a deterministic SHA-256 hex digest for normalized text content."""
    normalized = content.replace("\r\n", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def generate_doc_id(collection: str, source: str) -> str:
    """Create a stable document ID from its collection and source identifier."""
    raw = f"{collection.strip()}::{source.strip()}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"doc_{digest}"


def build_document(
    *,
    content: str,
    source: str,
    collection: str,
    doc_id: str | None = None,
    tenant_id: str = "shared",
    metadata: dict[str, Any] | None = None,
) -> Document:
    """Build an immutable Document with an automatically computed content_hash."""
    stripped = content.strip()
    if not stripped:
        raise ValueError("Document content cannot be empty.")

    resolved_id = doc_id or generate_doc_id(collection=collection, source=source)
    return Document(
        doc_id=resolved_id,
        content=stripped,
        source=source,
        collection=collection,
        tenant_id=tenant_id,
        content_hash=compute_content_hash(stripped),
        metadata=dict(metadata or {}),
    )


class MarkdownChunker:
    """Splits Markdown documents into section-aware, overlapping DocumentChunks."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, document: Document) -> list[DocumentChunk]:
        """Split a Document into ordered DocumentChunk instances."""
        sections = self._split_by_headers(document.content)
        chunks: list[DocumentChunk] = []
        chunk_index = 0

        for section_header, section_body in sections:
            for piece in self._split_text(section_body):
                text = piece.strip()
                if not text:
                    continue

                # Keep metadata flat with primitive values compatible with ChromaDB
                chunk_meta: dict[str, Any] = {
                    **document.metadata,
                    "doc_id": document.doc_id,
                    "source": document.source,
                    "collection": document.collection,
                    "tenant_id": document.tenant_id,
                    "content_hash": document.content_hash,
                    "chunk_index": chunk_index,
                    "section_header": section_header or "",
                }

                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{document.doc_id}#c{chunk_index}",
                        doc_id=document.doc_id,
                        text=text,
                        chunk_index=chunk_index,
                        section_header=section_header,
                        source=document.source,
                        collection=document.collection,
                        metadata=chunk_meta,
                    )
                )
                chunk_index += 1

        return chunks

    def _split_by_headers(self, content: str) -> list[tuple[str | None, str]]:
        """Group text into (section_header, body) tuples, respecting fenced code blocks."""
        lines = content.replace("\r\n", "\n").splitlines()
        sections: list[tuple[str | None, str]] = []
        current_header: str | None = None
        buffer: list[str] = []
        in_code_block = False

        for line in lines:
            if _FENCE_RE.match(line):
                in_code_block = not in_code_block
                buffer.append(line)
                continue

            if not in_code_block:
                match = _HEADING_RE.match(line)
                if match:
                    body = "\n".join(buffer).strip()
                    if body:
                        sections.append((current_header, body))
                    hashes, title = match.groups()
                    current_header = f"{hashes} {title}"
                    buffer = [line]
                    continue

            buffer.append(line)

        trailing = "\n".join(buffer).strip()
        if trailing:
            sections.append((current_header, trailing))

        return sections

    def _split_text(self, text: str) -> list[str]:
        """Recursively split a section into pieces no larger than chunk_size."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        for separator in ("\n\n", "\n", ". ", " "):
            if separator in cleaned:
                units = [u for u in cleaned.split(separator) if u.strip()]
                if len(units) > 1:
                    return self._merge_units(units, separator)

        # Fallback: hard slice when a single token exceeds chunk_size
        step = self.chunk_size - self.chunk_overlap
        return [cleaned[i : i + self.chunk_size] for i in range(0, len(cleaned), step)]

    def _merge_units(self, units: list[str], separator: str) -> list[str]:
        """Pack split units into chunks up to chunk_size, keeping overlap."""
        result: list[str] = []
        current: list[str] = []
        current_len = 0

        for unit in units:
            if len(unit) > self.chunk_size:
                if current:
                    result.append(separator.join(current).strip())
                    current = []
                    current_len = 0
                result.extend(self._split_text(unit))
                continue

            added_len = len(unit) + (len(separator) if current else 0)
            if current and current_len + added_len > self.chunk_size:
                result.append(separator.join(current).strip())

                # Build overlap tail from the end of the previous chunk
                overlap_units: list[str] = []
                overlap_len = 0
                for prev in reversed(current):
                    next_len = len(prev) + (len(separator) if overlap_units else 0)
                    if overlap_len + next_len > self.chunk_overlap:
                        break
                    overlap_units.insert(0, prev)
                    overlap_len += next_len

                current = overlap_units
                current_len = overlap_len

            current.append(unit)
            current_len += len(unit) + (len(separator) if len(current) > 1 else 0)

        if current:
            result.append(separator.join(current).strip())

        return result
