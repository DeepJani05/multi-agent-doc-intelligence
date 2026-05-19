"""Shared state object passed between LangGraph nodes."""
from __future__ import annotations

from typing import Any, Literal, TypedDict


class DocumentState(TypedDict, total=False):
    """State propagated through the multi-agent graph.

    Every agent reads from and writes to this state. Keys are added as the
    document moves through the pipeline; downstream agents must be defensive
    about missing keys when upstream steps fail.
    """

    # Inbound
    document_id: str
    blob_path: str
    raw_bytes: bytes | None
    mime_type: str

    # Ingestion output
    doc_type: Literal["invoice", "purchase_order", "contract", "statement", "unknown"]
    language: str
    page_count: int

    # Extraction output
    extracted: dict[str, Any]
    extraction_confidence: float

    # Validation output
    validation_passed: bool
    validation_errors: list[dict[str, str]]
    needs_human_review: bool

    # Loader output
    sql_row_id: str | None
    lake_uri: str | None

    # Cross-cutting
    trace_id: str
    errors: list[str]
    retries: int
