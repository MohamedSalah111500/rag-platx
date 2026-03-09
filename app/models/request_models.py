"""
Pydantic request models for the API.
"""

from pydantic import BaseModel, Field
from enum import Enum


class DataType(str, Enum):
    CHAT = "chat"
    NEWS = "news"
    NOTIFICATION = "notification"
    EXAM = "exam"


class IngestRequest(BaseModel):
    data_type: DataType
    content: str = Field(..., min_length=1, max_length=1_000_000)
    source_id: str = Field(..., min_length=1, max_length=256)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    data_type: DataType | None = Field(
        default=None,
        description="Optional filter to restrict retrieval to a specific data type",
    )
