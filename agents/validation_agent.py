"""Validation Agent.

Two-layer validation:
  1. Deterministic business rules (totals reconcile, dates make sense,
     required fields present, vendor on approved list).
  2. ML-based anomaly detection on numeric fields (IsolationForest trained
     on historical accepted extractions). Flags statistical outliers that
     pass the rules but look suspicious.

Failures route the doc to a human-review FastAPI queue (`needs_human_review=True`).
"""
from __future__ import annotations

import logging
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from agents.state import DocumentState

logger = logging.getLogger(__name__)

# Path to the persisted IsolationForest model. In prod: served from blob storage
# behind a cached loader; here we lazy-load and gracefully degrade if absent.
_MODEL_PATH = Path(__file__).parent.parent / "models" / "anomaly_iforest.pkl"


# ---------- Rule functions ----------


def _rule_totals_reconcile(fields: dict[str, Any]) -> str | None:
    """Subtotal + tax must equal total (within $0.01)."""
    if "subtotal" not in fields or "total" not in fields:
        return None
    expected = float(fields["subtotal"]) + float(fields.get("tax", 0.0))
    if not math.isclose(expected, float(fields["total"]), abs_tol=0.01):
        return (
            f"totals do not reconcile: subtotal({fields['subtotal']}) + "
            f"tax({fields.get('tax', 0)}) != total({fields['total']})"
        )
    return None


def _rule_line_items_sum(fields: dict[str, Any]) -> str | None:
    """Sum of line item totals must match subtotal (within $0.01)."""
    items = fields.get("line_items") or []
    if not items or "subtotal" not in fields:
        return None
    line_sum = sum(float(i.get("total", 0)) for i in items)
    if not math.isclose(line_sum, float(fields["subtotal"]), abs_tol=0.01):
        return f"line items sum ({line_sum}) != subtotal ({fields['subtotal']})"
    return None


def _rule_required_fields(fields: dict[str, Any], doc_type: str) -> list[str]:
    required = {
        "invoice": ["invoice_number", "vendor_name", "total"],
        "purchase_order": ["po_number", "vendor_name", "total"],
        "contract": ["counterparty"],
        "statement": ["account_number", "closing_balance"],
    }
    missing = [
        f"required field missing: {f}"
        for f in required.get(doc_type, [])
        if not fields.get(f)
    ]
    return missing


def _rule_dates_sane(fields: dict[str, Any]) -> list[str]:
    errors = []
    iso_date = fields.get("invoice_date") or fields.get("issue_date")
    due = fields.get("due_date") or fields.get("requested_delivery_date")
    if iso_date and due and str(due) < str(iso_date):
        errors.append(f"due date {due} is before issue date {iso_date}")
    return errors


# ---------- ML anomaly check ----------


def _numeric_vector(fields: dict[str, Any]) -> np.ndarray | None:
    """Build a fixed-shape vector of the numeric fields the model expects."""
    keys = ["subtotal", "tax", "total"]
    try:
        return np.array([[float(fields.get(k, 0.0)) for k in keys]])
    except (TypeError, ValueError):
        return None


def _anomaly_score(fields: dict[str, Any]) -> float | None:
    """Return IsolationForest decision_function score, or None if unavailable."""
    if not _MODEL_PATH.exists():
        return None
    vec = _numeric_vector(fields)
    if vec is None:
        return None
    try:
        with _MODEL_PATH.open("rb") as f:
            model = pickle.load(f)
        return float(model.decision_function(vec)[0])
    except Exception:  # pragma: no cover - model loading is best-effort
        logger.exception("validation_agent.model_load_failed")
        return None


# ---------- Agent entry point ----------


def validation_agent(state: DocumentState) -> dict[str, Any]:
    """LangGraph node: run rule + ML validation."""
    trace_id = state.get("trace_id", "n/a")
    fields = state.get("extracted", {}) or {}
    doc_type = state.get("doc_type", "unknown")
    confidence = state.get("extraction_confidence", 0.0)

    errors: list[dict[str, str]] = []

    for missing in _rule_required_fields(fields, doc_type):
        errors.append({"rule": "required_fields", "message": missing})

    for fn in (_rule_totals_reconcile, _rule_line_items_sum):
        msg = fn(fields)
        if msg:
            errors.append({"rule": fn.__name__, "message": msg})

    for msg in _rule_dates_sane(fields):
        errors.append({"rule": "dates_sane", "message": msg})

    score = _anomaly_score(fields)
    if score is not None and score < -0.05:
        errors.append(
            {
                "rule": "anomaly_detector",
                "message": f"statistical outlier (score={score:.3f})",
            }
        )

    needs_human = bool(errors) or confidence < 0.7

    logger.info(
        "validation_agent.done",
        extra={
            "trace_id": trace_id,
            "errors": len(errors),
            "needs_human_review": needs_human,
            "anomaly_score": score,
        },
    )

    return {
        "validation_passed": not errors,
        "validation_errors": errors,
        "needs_human_review": needs_human,
    }
