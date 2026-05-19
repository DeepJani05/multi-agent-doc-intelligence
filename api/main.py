"""FastAPI application exposing the document intelligence pipeline.

Routes:
    POST /auth/token          – issue a JWT (dev-only; replace with Entra ID)
    POST /ingest              – upload a document into the pipeline
    POST /query               – natural-language Q&A over the corpus
    GET  /status/{doc_id}     – current document state
    GET  /health              – readiness probe
"""
from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from agents.rag_agent import rag_query
from agents.state import DocumentState
from api import schemas
from api.auth import issue_token, verify_token
from api.deps import get_graph, status_store
from config.logging import configure_logging
from config.settings import settings

configure_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Multi-Agent Document Intelligence",
    description="Production multi-agent LLM pipeline for document processing.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Auth ----------


@app.post("/auth/token", response_model=schemas.TokenResponse)
def auth_token(req: schemas.TokenRequest) -> schemas.TokenResponse:
    """Dev-only token endpoint. Replace with Entra ID in production."""
    # In real life: validate credentials against an IdP.
    if not req.username or not req.password:
        raise HTTPException(status_code=400, detail="username + password required")
    token = issue_token(subject=req.username, scopes=["ingest", "query"])
    return schemas.TokenResponse(
        access_token=token,
        expires_in_seconds=settings.jwt_ttl_minutes * 60,
    )


# ---------- Pipeline ----------


def _run_pipeline(document_id: str, raw: bytes, mime_type: str) -> None:
    """Background task: execute the full LangGraph pipeline."""
    trace_id = str(uuid.uuid4())
    state: DocumentState = {
        "document_id": document_id,
        "blob_path": f"inbound/{document_id}",
        "raw_bytes": raw,
        "mime_type": mime_type,
        "trace_id": trace_id,
        "errors": [],
        "retries": 0,
    }
    try:
        graph = get_graph()
        final_state: dict[str, Any] = graph.invoke(state)
        status_store[document_id] = final_state
        logger.info(
            "pipeline.complete",
            extra={"document_id": document_id, "trace_id": trace_id},
        )
    except Exception as e:  # pragma: no cover - top-level safety net
        logger.exception("pipeline.crash", extra={"document_id": document_id})
        status_store[document_id] = {
            "document_id": document_id,
            "errors": [str(e)],
        }


@app.post("/ingest", response_model=schemas.IngestResponse)
async def ingest(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    _claims: dict = Depends(verify_token),
) -> schemas.IngestResponse:
    """Accept a document and process it in the background."""
    if file.content_type not in {
        "application/pdf",
        "text/plain",
        "application/json",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }:
        raise HTTPException(status_code=415, detail=f"unsupported: {file.content_type}")

    raw = await file.read()
    document_id = f"doc_{uuid.uuid4().hex[:8]}"
    trace_id = str(uuid.uuid4())

    status_store[document_id] = {
        "document_id": document_id,
        "status": "processing",
        "trace_id": trace_id,
    }
    background_tasks.add_task(_run_pipeline, document_id, raw, file.content_type)
    return schemas.IngestResponse(
        document_id=document_id, status="accepted", trace_id=trace_id
    )


@app.get("/status/{document_id}", response_model=schemas.DocumentStatus)
def status(document_id: str, _claims: dict = Depends(verify_token)) -> schemas.DocumentStatus:
    state = status_store.get(document_id)
    if state is None:
        raise HTTPException(status_code=404, detail="document not found")
    return schemas.DocumentStatus(
        document_id=document_id,
        doc_type=state.get("doc_type"),
        validation_passed=state.get("validation_passed"),
        needs_human_review=state.get("needs_human_review"),
        sql_row_id=state.get("sql_row_id"),
        lake_uri=state.get("lake_uri"),
        errors=state.get("errors", []),
    )


# ---------- RAG ----------


@app.post("/query", response_model=schemas.QueryResponse)
def query(
    req: schemas.QueryRequest, _claims: dict = Depends(verify_token)
) -> schemas.QueryResponse:
    """Natural-language Q&A grounded in the indexed corpus."""
    result = rag_query(req.question, top_k=req.top_k)
    return schemas.QueryResponse(
        answer=result.answer,
        citations=[
            schemas.CitationOut(doc_id=c.doc_id, page=c.page, score=c.score)
            for c in result.citations
        ],
        latency_ms=result.latency_ms,
    )


# ---------- Health ----------


@app.get("/health", response_model=schemas.HealthResponse)
def health() -> schemas.HealthResponse:
    return schemas.HealthResponse(status="ok", version=app.version)
