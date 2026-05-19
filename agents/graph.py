"""LangGraph orchestrator wiring the four agents together.

Flow:
    ingestion -> extraction -> validation -> loader -> END

Conditional edges:
    - If ingestion classifies as `unknown` with low confidence, skip
      extraction and route straight to loader (with needs_human_review=True).
    - If extraction fails, skip validation and route to loader for triage.
"""
from __future__ import annotations

import logging
from typing import Literal

from langgraph.graph import END, StateGraph

from agents.extraction_agent import extraction_agent
from agents.ingestion_agent import ingestion_agent
from agents.loader_agent import loader_agent
from agents.state import DocumentState
from agents.validation_agent import validation_agent

logger = logging.getLogger(__name__)


def _after_ingestion(state: DocumentState) -> Literal["extract", "review"]:
    if state.get("doc_type") == "unknown":
        return "review"
    return "extract"


def _after_extraction(state: DocumentState) -> Literal["validate", "review"]:
    if not state.get("extracted"):
        return "review"
    return "validate"


def _mark_for_review(state: DocumentState) -> dict:
    """Tiny passthrough node that flags the doc and falls through to loader."""
    return {"needs_human_review": True}


def build_graph():
    """Construct and compile the multi-agent graph."""
    g = StateGraph(DocumentState)

    g.add_node("ingestion", ingestion_agent)
    g.add_node("extraction", extraction_agent)
    g.add_node("validation", validation_agent)
    g.add_node("mark_for_review", _mark_for_review)
    g.add_node("loader", loader_agent)

    g.set_entry_point("ingestion")

    g.add_conditional_edges(
        "ingestion",
        _after_ingestion,
        {"extract": "extraction", "review": "mark_for_review"},
    )
    g.add_conditional_edges(
        "extraction",
        _after_extraction,
        {"validate": "validation", "review": "mark_for_review"},
    )
    g.add_edge("validation", "loader")
    g.add_edge("mark_for_review", "loader")
    g.add_edge("loader", END)

    compiled = g.compile()
    logger.info("graph.compiled")
    return compiled
