"""Shared FastAPI dependencies.

`get_graph` lazily compiles the LangGraph orchestrator once per process.
`status_store` is an in-memory dict keyed by document_id for demo purposes;
swap to Redis or Azure Cosmos DB in production for cross-instance reads.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from agents.graph import build_graph


@lru_cache
def get_graph():
    """Compile the graph once per process."""
    return build_graph()


# Simple in-memory document status tracker. In production this is Redis.
status_store: dict[str, dict[str, Any]] = {}
