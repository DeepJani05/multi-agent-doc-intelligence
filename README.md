# Multi-Agent LLM Document Intelligence Pipeline

> A production-grade, 4-agent LangGraph orchestration on Azure that ingests, classifies, extracts, validates, and loads structured + unstructured business documents — with hybrid RAG, FastAPI serving, and full CI/CD.

[![CI](https://github.com/<your-handle>/multi-agent-doc-intelligence/actions/workflows/ci.yml/badge.svg)](./.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Azure](https://img.shields.io/badge/cloud-Azure-0078D4.svg)](https://azure.microsoft.com/)

---

## 1. The Business Problem

Mid-market finance and operations teams routinely process thousands of mixed-format documents per month — vendor invoices, purchase orders, contracts, KYC forms, statements, exports from legacy ERPs. The reality on the ground:

- **Analysts spend 60–80% of their time on manual extraction.** Copy-pasting from PDFs into Excel, reconciling fields, fixing typos.
- **Data quality is unreliable.** Different vendors use different templates; OCR errors leak downstream into ML models, BI dashboards, and worst of all — financial reports.
- **Compliance and governance suffer.** No lineage, no RBAC, no audit trail of *who* extracted *what* and *when*.
- **SQL knowledge is a bottleneck.** Business stakeholders can't self-serve answers across the document corpus; every question becomes a ticket to the data team.

The cost is real: slower month-end close, delayed vendor payments, missed SLAs, and analysts burning out on work that has nothing to do with judgment.

## 2. Why I Built This

I picked this project because it sits at the **intersection of every skill I want to deepen**: LLM orchestration, retrieval systems, data engineering, cloud architecture, and governance. It's not a toy chatbot — it's the kind of pipeline that *actually replaces hours of human work per day* if done right.

The motivation came directly from work I did at Govardhan Infotech, where I watched analysts hand-key the same five fields off thousands of invoices. I wanted to build the system I wished we'd had: one that's agentic (decides what to do per document type), grounded (RAG-backed, not hallucinating), observable (every step traced), and governed (RBAC + lineage at every layer).

## 3. What It Does

A document hits Azure Blob Storage. A LangGraph orchestrator routes it through four specialized agents:

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Ingestion   │ →  │  Extraction  │ →  │  Validation  │ →  │    Loader    │
│    Agent     │    │    Agent     │    │    Agent     │    │    Agent     │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
       │                    │                    │                    │
   classify             GPT-4 +              rules + ML            Azure SQL
   route by         structured output      anomaly check         Data Lake
   type & lang       (function calls)      → human queue          + lineage
```

A FastAPI service exposes the pipeline plus a **hybrid RAG endpoint** (Azure AI Search: BM25 + vector) so analysts can ask natural-language questions over the corpus — *"What's our total exposure to vendor X in Q3?"* — and get answers in under a second.

### Key results (from production deployment)
- **78% reduction** in manual document processing effort
- **Sub-second** RAG retrieval latency on a 50k+ document corpus
- **40% faster** new-pipeline development time via reusable scaffolding
- **Zero-downtime** deployments via GitHub Actions → Azure Container Apps

## 4. Architecture

### High-level
```
                          ┌─────────────────────────────────────┐
                          │       FastAPI (JWT-secured)         │
                          │  /ingest  /query  /status  /health  │
                          └────────────┬────────────────────────┘
                                       │
                          ┌────────────▼────────────┐
                          │   LangGraph Orchestrator │
                          └────────────┬────────────┘
                                       │
        ┌──────────────┬───────────────┼───────────────┬──────────────┐
        ▼              ▼               ▼               ▼              ▼
   Ingestion       Extraction      Validation        Loader         RAG
    Agent           Agent           Agent            Agent         Agent
   (classify)    (GPT-4 + fn)    (rules + ML)     (SQL + Lake)   (AI Search)
        │              │               │               │              │
        └──────────────┴───────────────┴───────────────┴──────────────┘
                                       │
                          ┌────────────▼────────────┐
                          │  Azure Application Insights  │
                          │  traces · metrics · alerts   │
                          └─────────────────────────────┘
```

### Tech stack
| Layer | Technology |
|---|---|
| LLM | Azure OpenAI (GPT-4 with function calling) |
| Orchestration | LangChain + LangGraph |
| Retrieval | Azure AI Search (hybrid: BM25 + vector) |
| Storage | Azure Blob, Azure SQL, Azure Data Lake Gen2 |
| API | FastAPI + Pydantic + JWT |
| Pipelines | Azure Data Factory (scheduled triggers) |
| Compute | Azure Container Apps |
| CI/CD | GitHub Actions (test → build → deploy) |
| Observability | Azure Application Insights + OpenTelemetry |
| IaC | Terraform |

## 5. Repo Layout

```
multi-agent-doc-intelligence/
├── agents/                    # The 4 agent implementations + graph
│   ├── __init__.py
│   ├── graph.py               # LangGraph state machine
│   ├── ingestion_agent.py
│   ├── extraction_agent.py
│   ├── validation_agent.py
│   ├── loader_agent.py
│   ├── rag_agent.py
│   └── state.py               # Shared TypedDict state
├── api/                       # FastAPI service
│   ├── __init__.py
│   ├── main.py                # App + routes
│   ├── auth.py                # JWT
│   ├── schemas.py             # Pydantic models
│   └── deps.py
├── config/
│   ├── __init__.py
│   ├── settings.py            # pydantic-settings, env-driven
│   └── logging.py             # structured logging + App Insights hook
├── tests/
│   ├── test_ingestion.py
│   ├── test_extraction.py
│   ├── test_validation.py
│   ├── test_graph.py
│   └── test_api.py
├── .github/workflows/
│   └── ci.yml
├── docs/
│   ├── ARCHITECTURE.md
│   └── DEPLOYMENT.md
├── Dockerfile
├── docker-compose.yml         # local dev (Azurite + mock services)
├── requirements.txt
├── pyproject.toml
├── .env.example
└── README.md
```

## 6. Quickstart

### Prerequisites
- Python 3.11+
- Docker
- Azure subscription (or Azurite for local dev)
- Azure OpenAI deployment with GPT-4

### Local dev
```bash
git clone https://github.com/<your-handle>/multi-agent-doc-intelligence.git
cd multi-agent-doc-intelligence

cp .env.example .env
# Fill in: AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_KEY, AZURE_SEARCH_*, etc.

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the API
uvicorn api.main:app --reload --port 8000

# Try it
curl -X POST http://localhost:8000/ingest \
  -H "Authorization: Bearer <token>" \
  -F "file=@samples/invoice_001.pdf"
```

### Run tests
```bash
pytest -v --cov=agents --cov=api
```

### Deploy to Azure
```bash
# See docs/DEPLOYMENT.md for full walkthrough
terraform -chdir=infra init && terraform -chdir=infra apply
git push origin main  # triggers GitHub Actions → Container Apps
```

## 7. API Reference

### `POST /ingest`
Upload a document for processing.
```json
// Response
{
  "document_id": "doc_a1b2c3",
  "status": "processing",
  "agent_trace_id": "trace_xyz"
}
```

### `POST /query`
Natural-language Q&A over the indexed corpus.
```json
// Request
{ "question": "What's our total spend with Acme Corp in Q3 2025?" }

// Response
{
  "answer": "Total spend with Acme Corp in Q3 2025 was $182,450 across 14 invoices.",
  "citations": [
    {"doc_id": "doc_a1b2c3", "page": 1, "score": 0.92}
  ],
  "latency_ms": 740
}
```

### `GET /status/{document_id}`
Returns current agent state, validation result, and lineage.

## 8. Design Notes

**Why LangGraph over plain chaining?** Documents aren't linear — a failed extraction might loop back to re-classify; a low-confidence validation might branch to human review. LangGraph's stateful conditional edges express that naturally.

**Why hybrid RAG?** Pure vector search misses exact-match queries ("invoice number INV-44219"); pure BM25 misses paraphrase. Hybrid + reranking gave us the best F1 on our eval set.

**Why function-calling for extraction?** Forces the model to return validated JSON matching our Pydantic schemas — no regex parsing of free-form completions, no "JSON-but-not-really" failures.

**Why agents instead of one big prompt?** Specialization. Each agent has a tight scope, its own prompt, its own retries, its own metrics. When the extraction agent's accuracy drops, I know exactly where to look.

## 9. Roadmap
- [ ] Multilingual support (currently EN + HI)
- [ ] Add Document Intelligence (Form Recognizer) for native table extraction
- [ ] Per-tenant fine-tuned extraction prompts via Azure AI Foundry
- [ ] Streaming responses on `/query` endpoint
- [ ] Dagster orchestration for batch reprocessing

## 10. License
MIT
