"""
Embedding service using sentence-transformers (all-MiniLM-L6-v2).

This model produces 384-dimensional vectors, runs locally on CPU, and is
well-suited for Pinecone.  For production at scale, swap this for an API-based
embedding provider (e.g., OpenAI, Cohere) without changing the interface.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    settings = get_settings()
    logger.info("Loading embedding model: %s", settings.EMBEDDING_MODEL)
    return SentenceTransformer(settings.EMBEDDING_MODEL)


def embed_texts(texts: list[str], batch_size: int = 64) -> list[list[float]]:
    """Return a list of embedding vectors for the given *texts*.

    Uses batched encoding for efficiency.
    """
    model = _load_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return embeddings.tolist()


def embed_query(text: str) -> list[float]:
    """Embed a single query string."""
    return embed_texts([text])[0]
