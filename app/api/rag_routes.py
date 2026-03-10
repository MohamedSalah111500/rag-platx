"""
FastAPI router for RAG endpoints (ingest & ask).
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Path

from app.models.request_models import IngestRequest, AskRequest
from app.models.response_models import IngestResponse, AskResponse, SourceRecord, SourcesResponse
from app.pipelines.ingestion_pipeline import ingest
from app.services.rag_service import ask
from app.services.pinecone_service import list_sources, delete_tenant, delete_source as pinecone_delete_source

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tenants/{tenant_id}", tags=["RAG"])


def _validate_tenant_id(tenant_id: str) -> str:
    tid = tenant_id.strip()
    if not tid or len(tid) > 128:
        raise HTTPException(status_code=400, detail="Invalid tenant_id")
    return tid


# ── Ingest ──────────────────────────────────────────────────────────────────

@router.post("/ingest", response_model=IngestResponse)
async def ingest_data(
    body: IngestRequest,
    tenant_id: str = Path(..., description="Unique tenant identifier"),
):
    """Ingest content into the tenant's knowledge base."""
    tid = _validate_tenant_id(tenant_id)

    try:
        chunks_stored = ingest(
            content=body.content,
            tenant_id=tid,
            source_id=body.source_id,
        )
    except Exception as exc:
        logger.exception("Ingestion failed for tenant=%s", tid)
        raise HTTPException(status_code=500, detail=str(exc))

    return IngestResponse(
        status="ok",
        tenant_id=tid,
        source_id=body.source_id,
        chunks_stored=chunks_stored,
    )


# ── Ask ─────────────────────────────────────────────────────────────────────

@router.post("/ask", response_model=AskResponse)
async def ask_question(
    body: AskRequest,
    tenant_id: str = Path(..., description="Unique tenant identifier"),
):
    """Ask a question — answered using the tenant's knowledge base (RAG)."""
    tid = _validate_tenant_id(tenant_id)

    try:
        result = await ask(
            question=body.question,
            tenant_id=tid,
            top_k=body.top_k,
        )
    except Exception as exc:
        logger.exception("RAG query failed for tenant=%s", tid)
        raise HTTPException(status_code=500, detail=str(exc))

    return AskResponse(**result)


# ── Sources (from Pinecone) ────────────────────────────────────────────────

@router.get("/sources", response_model=SourcesResponse)
async def get_sources(
    tenant_id: str = Path(..., description="Unique tenant identifier"),
):
    """List all indexed sources for a tenant (directly from Pinecone)."""
    tid = _validate_tenant_id(tenant_id)

    try:
        sources = list_sources(tid)
    except Exception as exc:
        logger.exception("List sources failed for tenant=%s", tid)
        raise HTTPException(status_code=500, detail=str(exc))

    records = [SourceRecord(**s) for s in sources]
    return SourcesResponse(tenant_id=tid, sources=records)


@router.delete("", status_code=204)
async def remove_tenant_data(
    tenant_id: str = Path(..., description="Unique tenant identifier"),
):
    """Delete all vectors for a tenant from Pinecone."""
    tid = _validate_tenant_id(tenant_id)
    try:
        delete_tenant(tid)
    except Exception as exc:
        logger.exception("Delete tenant failed for tenant=%s", tid)
        raise HTTPException(status_code=500, detail=str(exc))


@router.delete("/sources/{source_id}", status_code=204)
async def remove_source(
    tenant_id: str = Path(...),
    source_id: str = Path(...),
):
    """Delete all vectors for a specific source from Pinecone."""
    tid = _validate_tenant_id(tenant_id)
    try:
        pinecone_delete_source(tid, source_id)
    except Exception as exc:
        logger.exception("Delete failed for tenant=%s source=%s", tid, source_id)
        raise HTTPException(status_code=500, detail=str(exc))
