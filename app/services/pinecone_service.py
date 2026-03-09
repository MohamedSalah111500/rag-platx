"""
Pinecone vector-database service.

Uses a **single index** with metadata-based tenant isolation.  Every vector
carries `tenant_id` in its metadata and all queries include a metadata filter
so that tenants can never see each other's data.

For thousands of tenants this approach scales well because Pinecone handles
metadata filtering at query time with minimal overhead.  If you need even
stronger isolation you can use Pinecone *namespaces* (one per tenant) — the
change is a two-line swap.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from pinecone import Pinecone, ServerlessSpec

from app.config import get_settings

logger = logging.getLogger(__name__)

_index_cache: dict[str, object] = {}


def _get_index():
    settings = get_settings()
    if "idx" not in _index_cache:
        pc = Pinecone(api_key=settings.PINECONE_API_KEY)

        # Create index if it doesn't exist
        existing = [i.name for i in pc.list_indexes()]
        if settings.PINECONE_INDEX_NAME not in existing:
            logger.info("Creating Pinecone index: %s", settings.PINECONE_INDEX_NAME)
            pc.create_index(
                name=settings.PINECONE_INDEX_NAME,
                dimension=settings.EMBEDDING_DIMENSION,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=settings.PINECONE_CLOUD,
                    region=settings.PINECONE_REGION,
                ),
            )

        _index_cache["idx"] = pc.Index(settings.PINECONE_INDEX_NAME)
    return _index_cache["idx"]


def upsert_vectors(
    embeddings: list[list[float]],
    chunks: list[str],
    tenant_id: str,
    data_type: str,
    source_id: str,
) -> int:
    """Store embedding vectors with metadata in Pinecone.

    Returns the number of vectors upserted.
    """
    index = _get_index()
    now = datetime.now(timezone.utc).isoformat()

    records = []
    for i, (embedding, chunk) in enumerate(zip(embeddings, chunks)):
        vec_id = f"{tenant_id}:{source_id}:{uuid.uuid4().hex[:8]}"
        metadata = {
            "tenant_id": tenant_id,
            "data_type": data_type,
            "source_id": source_id,
            "chunk_index": i,
            "text": chunk[:1000],  # Pinecone metadata limit safeguard
            "timestamp": now,
        }
        records.append({"id": vec_id, "values": embedding, "metadata": metadata})

    # Upsert in batches of 100 (Pinecone recommended batch size)
    batch_size = 100
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        index.upsert(vectors=batch)

    logger.info(
        "Upserted %d vectors for tenant=%s source=%s",
        len(records), tenant_id, source_id,
    )
    return len(records)


def query_vectors(
    query_embedding: list[float],
    tenant_id: str,
    top_k: int = 5,
    data_type: str | None = None,
) -> list[dict]:
    """Query Pinecone for the most relevant chunks, filtered by tenant_id.

    Returns a list of dicts with keys: text, score, source_id, data_type.
    """
    index = _get_index()

    # Build metadata filter — tenant_id is ALWAYS required
    meta_filter = {"tenant_id": {"$eq": tenant_id}}
    if data_type:
        meta_filter["data_type"] = {"$eq": data_type}

    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True,
        filter=meta_filter,
    )

    matches = []
    for match in results.get("matches", []):
        meta = match.get("metadata", {})
        matches.append({
            "text": meta.get("text", ""),
            "score": match.get("score", 0.0),
            "source_id": meta.get("source_id", ""),
            "data_type": meta.get("data_type", ""),
            "timestamp": meta.get("timestamp", ""),
        })

    return matches


def list_sources(tenant_id: str) -> list[dict]:
    """List distinct source_ids stored for a tenant.

    Because Pinecone doesn't support aggregation natively, we do a broad
    metadata-only query and deduplicate in Python.  For large-scale production
    you'd maintain a separate sources table in a relational DB.
    """
    index = _get_index()

    # Fetch a sample of vectors to discover sources (zero-vector trick)
    dimension = get_settings().EMBEDDING_DIMENSION
    dummy_vector = [0.0] * dimension

    results = index.query(
        vector=dummy_vector,
        top_k=10_000,
        include_metadata=True,
        filter={"tenant_id": {"$eq": tenant_id}},
    )

    source_map: dict[str, dict] = {}
    for match in results.get("matches", []):
        meta = match.get("metadata", {})
        sid = meta.get("source_id", "unknown")
        if sid not in source_map:
            source_map[sid] = {
                "source_id": sid,
                "data_type": meta.get("data_type", ""),
                "chunk_count": 0,
            }
        source_map[sid]["chunk_count"] += 1

    return list(source_map.values())


def delete_source(tenant_id: str, source_id: str) -> None:
    """Delete all vectors for a given tenant + source."""
    index = _get_index()
    # Use metadata filter delete (supported on serverless indexes)
    index.delete(
        filter={
            "tenant_id": {"$eq": tenant_id},
            "source_id": {"$eq": source_id},
        }
    )
    logger.info("Deleted vectors for tenant=%s source=%s", tenant_id, source_id)
