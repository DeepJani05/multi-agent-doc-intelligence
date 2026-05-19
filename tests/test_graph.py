"""Tests for the graph construction itself.

We test the routing decision functions in isolation — that way we can
verify the conditional edge logic without spinning up Azure clients.
"""
from __future__ import annotations

from agents.graph import _after_extraction, _after_ingestion, build_graph


def test_unknown_doc_type_routes_to_review():
    assert _after_ingestion({"doc_type": "unknown"}) == "review"


def test_known_doc_type_routes_to_extraction():
    assert _after_ingestion({"doc_type": "invoice"}) == "extract"


def test_failed_extraction_routes_to_review():
    assert _after_extraction({"extracted": {}}) == "review"


def test_successful_extraction_routes_to_validation():
    assert _after_extraction({"extracted": {"invoice_number": "INV-1"}}) == "validate"


def test_graph_compiles():
    graph = build_graph()
    assert graph is not None
    # Compiled graph must expose an invoke method
    assert hasattr(graph, "invoke")
