"""CLI helper to ingest domain knowledge Markdown files into ChromaDB.

Usage:
    uv run python scripts/ingest_knowledge.py --domain payments --collection payment_policies
"""

from __future__ import annotations

import argparse
from pathlib import Path

from domainweave.core.config import get_settings
from domainweave.domains.registry import DomainRegistry
from domainweave.knowledge.ingestion import KnowledgeIngestor
from domainweave.knowledge.store import ChromaKnowledgeStore
from domainweave.models.gateway import ModelGateway


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest domain knowledge files.")
    parser.add_argument("--domain", required=True, help="Target domain_id (e.g. payments).")
    parser.add_argument("--collection", required=True, help="Target collection name.")
    parser.add_argument(
        "--source-dir",
        default=None,
        help="Directory with .md files (defaults to data/knowledge/<domain>).",
    )
    args = parser.parse_args()

    cfg = get_settings()
    domains = DomainRegistry(config_dir=cfg.domains_config_dir)
    domains.load()
    domain_cfg = domains.get_domain(args.domain)

    if args.collection not in domain_cfg.knowledge_collections:
        raise SystemExit(
            f"Collection '{args.collection}' is not configured for domain '{args.domain}'."
        )

    source_dir = Path(args.source_dir or f"data/knowledge/{args.domain}")
    files = sorted(source_dir.glob("*.md"))
    if not files:
        raise SystemExit(f"No .md files found in '{source_dir}'.")

    gateway = ModelGateway(settings=cfg)
    embeddings = gateway.get_embeddings_model(
        "embeddings",
        permitted_profiles=domain_cfg.permitted_model_profiles,
    )
    store = ChromaKnowledgeStore(persist_dir=cfg.vector_db_dir)
    ingestor = KnowledgeIngestor(store=store, embeddings=embeddings)

    for path in files:
        res = ingestor.ingest_file(
            domain_id=args.domain,
            file_path=path,
            collection=args.collection,
        )
        print(
            f"{path.name}: skipped={res.skipped}, chunks={res.chunks_indexed}, reason={res.reason}"
        )


if __name__ == "__main__":
    main()
