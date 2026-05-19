"""Ingestion Agent.

Responsible for:
  1. Pulling raw bytes from Azure Blob Storage (or accepting in-memory).
  2. Detecting MIME type and language.
  3. Classifying the document into a known business type using GPT-4
     with structured output, so downstream agents can branch on `doc_type`.
"""
from __future__ import annotations

import logging
from typing import Any

from azure.storage.blob import BlobServiceClient
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import AzureChatOpenAI
from pydantic import BaseModel, Field

from agents.state import DocumentState
from config.settings import settings

logger = logging.getLogger(__name__)


class Classification(BaseModel):
    """Structured output schema for the classifier LLM call."""

    doc_type: str = Field(
        description="One of: invoice, purchase_order, contract, statement, unknown",
    )
    language: str = Field(description="ISO 639-1 code, e.g. 'en', 'hi'")
    confidence: float = Field(ge=0.0, le=1.0)


_CLASSIFY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a document classifier for a finance operations team. "
            "Given the first ~2000 chars of a business document, return its "
            "type, language, and your confidence. Be conservative: prefer "
            "'unknown' over guessing when signals are weak.",
        ),
        ("user", "Document content:\n\n{snippet}"),
    ]
)


def _build_llm() -> AzureChatOpenAI:
    return AzureChatOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_key,
        azure_deployment=settings.azure_openai_deployment,
        api_version=settings.azure_openai_api_version,
        temperature=0.0,
    )


def _fetch_blob_bytes(blob_path: str) -> bytes:
    """Download a blob's raw bytes. Caller wraps errors."""
    client = BlobServiceClient.from_connection_string(
        settings.azure_storage_connection_string
    )
    container, _, blob_name = blob_path.partition("/")
    blob = client.get_blob_client(container=container, blob=blob_name)
    return blob.download_blob().readall()


def _extract_snippet(raw: bytes, mime_type: str) -> str:
    """Pull a small text snippet to feed the classifier.

    Real implementation uses pypdf / python-docx etc.; here we keep it
    straightforward so the agent stays testable.
    """
    if mime_type == "text/plain":
        return raw[:2000].decode(errors="ignore")
    # PDFs / docx go through dedicated extractors in production
    try:
        from io import BytesIO

        from pypdf import PdfReader  # lazy import

        reader = PdfReader(BytesIO(raw))
        text = "\n".join(page.extract_text() or "" for page in reader.pages[:2])
        return text[:2000]
    except Exception:  # pragma: no cover - tolerant of unknown formats
        return raw[:2000].decode(errors="ignore")


def ingestion_agent(state: DocumentState) -> dict[str, Any]:
    """LangGraph node: load + classify a document.

    Returns a partial state dict — LangGraph merges it back into the
    running state object.
    """
    trace_id = state.get("trace_id", "n/a")
    logger.info("ingestion_agent.start", extra={"trace_id": trace_id})

    raw = state.get("raw_bytes")
    if raw is None:
        raw = _fetch_blob_bytes(state["blob_path"])

    snippet = _extract_snippet(raw, state.get("mime_type", "application/pdf"))

    llm = _build_llm().with_structured_output(Classification)
    chain = _CLASSIFY_PROMPT | llm
    result: Classification = chain.invoke({"snippet": snippet})

    logger.info(
        "ingestion_agent.classified",
        extra={
            "trace_id": trace_id,
            "doc_type": result.doc_type,
            "confidence": result.confidence,
        },
    )

    return {
        "raw_bytes": raw,
        "doc_type": result.doc_type,
        "language": result.language,
        "page_count": snippet.count("\f") + 1,
    }
