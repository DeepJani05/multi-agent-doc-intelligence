"""Pydantic request / response schemas for the API."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class TokenRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_seconds: int


class IngestResponse(BaseModel):
    document_id: str
    status: str
    trace_id: str


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)


class CitationOut(BaseModel):
    doc_id: str
    page: int | None = None
    score: float


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    latency_ms: int


class DocumentStatus(BaseModel):
    document_id: str
    doc_type: str | None = None
    validation_passed: bool | None = None
    needs_human_review: bool | None = None
    sql_row_id: str | None = None
    lake_uri: str | None = None
    errors: list[Any] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    version: str
