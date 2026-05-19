"""Extraction Agent.

Uses GPT-4 with function-calling (via LangChain structured output) to pull
entities, line items, and metadata out of the document. Per-doc-type
Pydantic schemas guarantee downstream consumers get valid JSON.
"""
from __future__ import annotations

import logging
from datetime import date
from typing import Any, Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import AzureChatOpenAI
from pydantic import BaseModel, Field

from agents.state import DocumentState
from config.settings import settings

logger = logging.getLogger(__name__)


# ---------- Per-doc-type schemas ----------


class LineItem(BaseModel):
    description: str
    quantity: float
    unit_price: float
    total: float


class InvoiceFields(BaseModel):
    invoice_number: str
    vendor_name: str
    invoice_date: date | None = None
    due_date: date | None = None
    currency: str = "USD"
    subtotal: float
    tax: float = 0.0
    total: float
    line_items: list[LineItem] = Field(default_factory=list)


class PurchaseOrderFields(BaseModel):
    po_number: str
    vendor_name: str
    issue_date: date | None = None
    requested_delivery_date: date | None = None
    currency: str = "USD"
    total: float
    line_items: list[LineItem] = Field(default_factory=list)


class ContractFields(BaseModel):
    counterparty: str
    effective_date: date | None = None
    expiry_date: date | None = None
    contract_value: float | None = None
    renewal_terms: str | None = None


class StatementFields(BaseModel):
    account_holder: str
    account_number: str
    period_start: date | None = None
    period_end: date | None = None
    opening_balance: float
    closing_balance: float


SCHEMA_BY_TYPE: dict[str, type[BaseModel]] = {
    "invoice": InvoiceFields,
    "purchase_order": PurchaseOrderFields,
    "contract": ContractFields,
    "statement": StatementFields,
}


_EXTRACT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You extract structured business data from documents. "
            "Return values exactly as they appear; do not invent fields. "
            "If a value is missing or unreadable, omit it rather than guessing. "
            "Dates must be in ISO 8601 (YYYY-MM-DD).",
        ),
        ("user", "Document type: {doc_type}\n\nDocument text:\n\n{content}"),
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


def _full_text(raw: bytes, mime_type: str) -> str:
    """Full-text extraction. Real impl uses Document Intelligence / pypdf."""
    if mime_type == "text/plain":
        return raw.decode(errors="ignore")
    try:
        from io import BytesIO

        from pypdf import PdfReader

        reader = PdfReader(BytesIO(raw))
        return "\n".join(p.extract_text() or "" for p in reader.pages)
    except Exception:
        return raw.decode(errors="ignore")


def extraction_agent(state: DocumentState) -> dict[str, Any]:
    """LangGraph node: extract structured fields from the document."""
    trace_id = state.get("trace_id", "n/a")
    doc_type = state.get("doc_type", "unknown")

    schema = SCHEMA_BY_TYPE.get(doc_type)
    if schema is None:
        logger.warning(
            "extraction_agent.unknown_type",
            extra={"trace_id": trace_id, "doc_type": doc_type},
        )
        return {
            "extracted": {},
            "extraction_confidence": 0.0,
            "errors": [*state.get("errors", []), f"no schema for {doc_type}"],
        }

    content = _full_text(state["raw_bytes"], state.get("mime_type", ""))
    llm = _build_llm().with_structured_output(schema)
    chain = _EXTRACT_PROMPT | llm

    try:
        result: BaseModel = chain.invoke({"doc_type": doc_type, "content": content})
        extracted = result.model_dump(mode="json")
        confidence = 0.9  # In prod: derived from logprobs + field-completeness
        logger.info(
            "extraction_agent.success",
            extra={"trace_id": trace_id, "fields": list(extracted.keys())},
        )
        return {"extracted": extracted, "extraction_confidence": confidence}
    except Exception as e:
        logger.exception("extraction_agent.failed", extra={"trace_id": trace_id})
        return {
            "extracted": {},
            "extraction_confidence": 0.0,
            "errors": [*state.get("errors", []), f"extraction failure: {e}"],
        }
