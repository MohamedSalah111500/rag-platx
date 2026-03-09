"""
Text chunking strategies for the ingestion pipeline.

Chunking splits large documents into smaller, overlapping pieces so that:
  1. Each chunk fits within the embedding model's token window.
  2. Overlap preserves context across chunk boundaries.
  3. Retrieval returns focused, relevant passages rather than entire documents.
"""

from __future__ import annotations

import re
import logging

logger = logging.getLogger(__name__)


def chunk_text(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[str]:
    """Split *text* into chunks of approximately *chunk_size* characters with
    *chunk_overlap* characters of overlap between consecutive chunks.

    The algorithm tries to break on sentence boundaries (`.`, `!`, `?`) so that
    chunks are semantically coherent.  If a sentence is longer than
    *chunk_size* it is kept whole to avoid mid-word splits.

    Returns a list of non-empty chunk strings.
    """
    if not text or not text.strip():
        return []

    # Normalise whitespace
    text = re.sub(r"\s+", " ", text.strip())

    # Split into sentences (keep the delimiter attached)
    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks: list[str] = []
    current_chunk = ""

    for sentence in sentences:
        # If adding this sentence exceeds chunk_size, finalise current chunk
        if current_chunk and len(current_chunk) + len(sentence) + 1 > chunk_size:
            chunks.append(current_chunk.strip())
            # Start next chunk with overlap from the tail of the previous chunk
            if chunk_overlap > 0 and len(current_chunk) > chunk_overlap:
                current_chunk = current_chunk[-chunk_overlap:] + " " + sentence
            else:
                current_chunk = sentence
        else:
            current_chunk = (current_chunk + " " + sentence).strip()

    # Flush remaining text
    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    logger.debug("Chunked text into %d pieces (size=%d, overlap=%d)",
                 len(chunks), chunk_size, chunk_overlap)
    return chunks
