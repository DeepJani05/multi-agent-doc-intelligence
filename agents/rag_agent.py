"""RAG Agent.

Provides a hybrid (BM25 + vector) retrieval surface over the indexed
document corpus via Azure AI Search, then answers natural-language
questions with grounded citations.

Why hybrid?
  - Pure vector misses exact-match queries like "INV-44219".
  - Pure BM25 misses paraphrase ("biggest vendor last quarter").
  - Hybrid + reranking gives the best F1 on our internal eval set.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from pydantic import BaseModel, Field

from config.settings import settings

logger = logging.getLogger(__name__)


class Citation(BaseModel):
    doc_id: str
    page: int | None = None
    score: float


class RAGResponse(BaseModel):
    answer: str = Field(description="Final natural-language answer.")
    citations: list[Citation] = Field(default_factory=list)
    latency_ms: int


_ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about a corpus of business documents. "
            "Use ONLY the provided context. If the context is insufficient, "
            "say so plainly — do not speculate. Cite document IDs inline.",
        ),
        ("user", "Question: {question}\n\nContext:\n{context}"),
    ]
)


def _embed(query: str) -> list[float]:
    embedder = AzureOpenAIEmbeddings(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_key,
        azure_deployment=settings.azure_embedding_deployment,
        api_version=settings.azure_openai_api_version,
    )
    return embedder.embed_query(query)


def _hybrid_search(question: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Run hybrid search: BM25 over `content` + vector over `content_vector`."""
    client = SearchClient(
        endpoint=settings.azure_search_endpoint,
        index_name=settings.azure_search_index,
        credential=AzureKeyCredential(settings.azure_search_key),
    )
    vector_query = VectorizedQuery(
        vector=_embed(question),
        k_nearest_neighbors=top_k,
        fields="content_vector",
    )
    results = client.search(
        search_text=question,
        vector_queries=[vector_query],
        select=["doc_id", "page", "content"],
        top=top_k,
    )
    return [
        {
            "doc_id": r["doc_id"],
            "page": r.get("page"),
            "content": r["content"],
            "score": r["@search.score"],
        }
        for r in results
    ]


def rag_query(question: str, top_k: int = 5) -> RAGResponse:
    """Answer a natural-language question grounded in retrieved passages."""
    t0 = time.perf_counter()

    hits = _hybrid_search(question, top_k=top_k)
    if not hits:
        return RAGResponse(
            answer="No relevant documents were found in the corpus.",
            citations=[],
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )

    context = "\n\n---\n\n".join(
        f"[doc_id={h['doc_id']} page={h.get('page')}]\n{h['content']}" for h in hits
    )

    llm = AzureChatOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_key,
        azure_deployment=settings.azure_openai_deployment,
        api_version=settings.azure_openai_api_version,
        temperature=0.0,
    )
    chain = _ANSWER_PROMPT | llm
    answer = chain.invoke({"question": question, "context": context}).content

    citations = [
        Citation(doc_id=h["doc_id"], page=h.get("page"), score=h["score"])
        for h in hits
    ]
    latency = int((time.perf_counter() - t0) * 1000)
    logger.info("rag_query.success", extra={"latency_ms": latency, "hits": len(hits)})

    return RAGResponse(answer=str(answer), citations=citations, latency_ms=latency)
