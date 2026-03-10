"""
Pydantic response models for the API.
"""

from pydantic import BaseModel


class IngestResponse(BaseModel):
    status: str
    tenant_id: str
    source_id: str
    chunks_stored: int


class AskResponse(BaseModel):
    answer: str
    score: float


class SourceRecord(BaseModel):
    source_id: str
    chunk_count: int


class SourcesResponse(BaseModel):
    tenant_id: str
    sources: list[SourceRecord]
