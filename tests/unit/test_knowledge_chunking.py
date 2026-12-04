"""Unit tests for MarkdownChunker and SHA-256 deduplication."""

from domainweave.knowledge.chunking import (
    MarkdownChunker,
    build_document,
    compute_content_hash,
)


class TestKnowledgeChunking:
    def test_content_hash_normalizes_line_endings(self) -> None:
        h1 = compute_content_hash("Line 1\r\nLine 2\r\n")
        h2 = compute_content_hash("Line 1\nLine 2\n")
        assert h1 == h2

    def test_header_aware_chunking_preserves_sections_and_ignores_code_fences(self) -> None:
        md = (
            "# Title\n"
            "Intro paragraph.\n\n"
            "## 1. Code Example\n"
            "```python\n"
            "# Not a markdown heading\n"
            "x = 1\n"
            "```\n\n"
            "## 2. Final Section\n"
            "Refunds take 5-7 business days."
        )
        doc = build_document(
            content=md,
            source="guide.md",
            collection="payment_policies",
        )
        chunker = MarkdownChunker(chunk_size=500, chunk_overlap=50)
        chunks = chunker.chunk_document(doc)

        assert len(chunks) == 3
        assert chunks[0].section_header == "# Title"
        assert chunks[1].section_header == "## 1. Code Example"
        assert "# Not a markdown heading" in chunks[1].text
        assert chunks[2].section_header == "## 2. Final Section"
        assert [c.chunk_index for c in chunks] == [0, 1, 2]

    def test_oversized_section_splits_with_overlap(self) -> None:
        body = "## Big Section\n" + " ".join(f"word{i}" for i in range(80))
        doc = build_document(
            content=body,
            source="big.md",
            collection="payment_policies",
        )
        chunker = MarkdownChunker(chunk_size=120, chunk_overlap=25)
        chunks = chunker.chunk_document(doc)

        assert len(chunks) > 2
        assert all(len(c.text) <= 120 for c in chunks)
        assert all(c.section_header == "## Big Section" for c in chunks)
        assert all(c.metadata["content_hash"] == doc.content_hash for c in chunks)
