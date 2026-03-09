"""
DeepSeek LLM service.

Uses the OpenAI-compatible chat completions API that DeepSeek exposes.
"""

from __future__ import annotations

import logging

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an AI assistant for the PLATX education platform. "
    "Answer the user's question based ONLY on the provided context. "
    "If the context does not contain enough information to answer, "
    "say so honestly. Do not make up information."
)


async def generate_answer(question: str, context: str) -> str:
    """Send *question* + *context* to DeepSeek and return the assistant reply."""
    settings = get_settings()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context:\n{context}\n\n"
                f"Question: {question}\n\n"
                "Answer based only on the context above."
            ),
        },
    ]

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            f"{settings.DEEPSEEK_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.DEEPSEEK_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.DEEPSEEK_MODEL,
                "messages": messages,
                "temperature": 0.3,
                "max_tokens": 1024,
            },
        )
        response.raise_for_status()
        data = response.json()

    answer = data["choices"][0]["message"]["content"]
    logger.info("DeepSeek returned %d chars for question: %.60s…", len(answer), question)
    return answer
