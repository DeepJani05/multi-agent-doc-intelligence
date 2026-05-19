"""Multi-agent LLM document intelligence pipeline.

We deliberately do NOT eagerly import the graph here. Heavy dependencies
(langgraph, azure SDKs, openai) load only when the relevant submodule is
imported directly. This keeps unit tests for the pure-Python rule engine
fast and dependency-light.
"""
from agents.state import DocumentState

__all__ = ["DocumentState"]
