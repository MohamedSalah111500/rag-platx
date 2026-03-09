"""
Document ingestion pipeline.

Flow:  raw text → chunk → embed (batched) → upsert to Pinecone with metadata.
"""

from __future__ import annotations

import logging

from app.pipelines.chunking import chunk_text
from app.services.embedding_service import embed_texts
from app.services.pinecone_service import upsert_vectors
from app.config import get_settings

logger = logging.getLogger(__name__)


def ingest(
    content: str,
    tenant_id: str,
    data_type: str,
    source_id: str,
) -> int:
    """Run the full ingestion pipeline for a piece of content.

    Returns the number of chunks stored.
    """
    settings = get_settings()

    # 1. Chunk
    chunks = chunk_text(
        content,
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
    if not chunks:
        logger.warning("No chunks produced for tenant=%s source=%s", tenant_id, source_id)
        return 0

    logger.info(
        "Ingesting %d chunks for tenant=%s type=%s source=%s",
        len(chunks), tenant_id, data_type, source_id,
    )

    # 2. Embed (batched)
    embeddings = embed_texts(chunks)

    # 3. Store in Pinecone
    stored = upsert_vectors(
        embeddings=embeddings,
        chunks=chunks,
        tenant_id=tenant_id,
        data_type=data_type,
        source_id=source_id,
    )

    return stored
