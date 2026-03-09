"""
RAG orchestration service.

Ties together: embedding → Pinecone retrieval → context building → DeepSeek LLM.
"""

from __future__ import annotations

import logging

from app.config import get_settings
from app.services.embedding_service import embed_query
from app.services.pinecone_service import query_vectors
from app.services.deepseek_service import generate_answer

logger = logging.getLogger(__name__)


def _build_context(matches: list[dict], max_chars: int) -> str:
    """Concatenate retrieved chunks into a single context string, respecting
    the character budget so we don't blow the LLM's context window.
    """
    parts: list[str] = []
    total = 0
    for m in matches:
        text = m["text"]
        if total + len(text) > max_chars:
            break
        parts.append(text)
        total += len(text)
    return "\n---\n".join(parts)


async def ask(
    question: str,
    tenant_id: str,
    top_k: int = 5,
    data_type: str | None = None,
) -> dict:
    """Full RAG flow:

    1. Embed the question.
    2. Search Pinecone (filtered by tenant_id).
    3. Build a context string from top-k results.
    4. Send context + question to DeepSeek.
    5. Return the answer with source metadata.
    """
    settings = get_settings()

    # Step 1 — embed the question
    query_vec = embed_query(question)

    # Step 2 — retrieve relevant chunks
    matches = query_vectors(
        query_embedding=query_vec,
        tenant_id=tenant_id,
        top_k=top_k,
        data_type=data_type,
    )

    if not matches:
        return {
            "tenant_id": tenant_id,
            "question": question,
            "answer": "I couldn't find any relevant information in your knowledge base.",
            "sources_used": [],
        }

    # Step 3 — build context (respect token budget)
    context = _build_context(matches, max_chars=settings.MAX_CONTEXT_TOKENS * 4)

    # Step 4 — generate answer
    answer = await generate_answer(question, context)

    # Step 5 — return structured response
    sources = [
        {
            "source_id": m["source_id"],
            "data_type": m["data_type"],
            "score": round(m["score"], 4),
        }
        for m in matches
    ]

    return {
        "tenant_id": tenant_id,
        "question": question,
        "answer": answer,
        "sources_used": sources,
    }
