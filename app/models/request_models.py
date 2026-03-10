"""
Pydantic request models for the API.
"""

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=1_000_000)
    source_id: str = Field(..., min_length=1, max_length=256)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
