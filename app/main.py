"""
PLATX RAG — Multi-Tenant Retrieval Augmented Generation API.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.api.rag_routes import router as rag_router

# ── Logging ─────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


# ── App ─────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="PLATX RAG API",
    version="1.0.0",
    description="Multi-tenant RAG system for the PLATX education platform.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Optional API-key gate ───────────────────────────────────────────────────

@app.middleware("http")
async def api_key_middleware(request: Request, call_next):
    settings = get_settings()
    if settings.API_KEY:
        key = request.headers.get("X-API-Key", "")
        if key != settings.API_KEY:
            return JSONResponse(status_code=401, content={"detail": "Invalid API key"})
    return await call_next(request)


# ── Routes ──────────────────────────────────────────────────────────────────

app.include_router(rag_router)


@app.get("/health")
async def health():
    return {"status": "healthy"}
