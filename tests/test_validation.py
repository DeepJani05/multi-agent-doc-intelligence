"""Unit tests for the validation agent.

These tests deliberately avoid hitting Azure or LLM endpoints — they
exercise the pure-Python rule engine, which is where the actual business
logic for catching bad data lives.
"""
from __future__ import annotations

from agents.state import DocumentState
from agents.validation_agent import validation_agent


def _state(extracted: dict, doc_type: str = "invoice", confidence: float = 0.95) -> DocumentState:
    return {
        "document_id": "doc_test",
        "trace_id": "trace_test",
        "doc_type": doc_type,
        "extracted": extracted,
        "extraction_confidence": confidence,
        "errors": [],
        "retries": 0,
    }


def test_invoice_with_reconciling_totals_passes():
    state = _state(
        {
            "invoice_number": "INV-001",
            "vendor_name": "Acme",
            "subtotal": 100.0,
            "tax": 10.0,
            "total": 110.0,
            "line_items": [
                {"description": "Widget", "quantity": 1, "unit_price": 100.0, "total": 100.0}
            ],
        }
    )
    result = validation_agent(state)
    assert result["validation_passed"] is True
    assert result["validation_errors"] == []
    assert result["needs_human_review"] is False


def test_totals_mismatch_flagged():
    state = _state(
        {
            "invoice_number": "INV-002",
            "vendor_name": "Acme",
            "subtotal": 100.0,
            "tax": 10.0,
            "total": 999.0,  # wrong
        }
    )
    result = validation_agent(state)
    assert result["validation_passed"] is False
    assert any("totals do not reconcile" in e["message"] for e in result["validation_errors"])
    assert result["needs_human_review"] is True


def test_missing_required_field_flagged():
    state = _state({"vendor_name": "Acme", "subtotal": 50.0, "tax": 0.0, "total": 50.0})
    result = validation_agent(state)
    assert result["validation_passed"] is False
    assert any("invoice_number" in e["message"] for e in result["validation_errors"])


def test_low_confidence_triggers_review_even_when_rules_pass():
    state = _state(
        {
            "invoice_number": "INV-003",
            "vendor_name": "Acme",
            "subtotal": 100.0,
            "tax": 10.0,
            "total": 110.0,
        },
        confidence=0.5,
    )
    result = validation_agent(state)
    assert result["validation_passed"] is True
    assert result["needs_human_review"] is True


def test_line_items_must_sum_to_subtotal():
    state = _state(
        {
            "invoice_number": "INV-004",
            "vendor_name": "Acme",
            "subtotal": 100.0,
            "tax": 0.0,
            "total": 100.0,
            "line_items": [
                {"description": "Widget", "quantity": 1, "unit_price": 90.0, "total": 90.0}
            ],
        }
    )
    result = validation_agent(state)
    assert result["validation_passed"] is False
    assert any("line items sum" in e["message"] for e in result["validation_errors"])
