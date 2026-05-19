# Architecture

## Why multi-agent?
A single monolithic prompt would try to classify, extract, validate, and
load in one shot. That's tempting but fragile: errors compound, retries
are coarse, and you can't observe where things went wrong. Splitting the
work into four specialized agents gives us:

- **Per-step retries** — extraction failures don't re-trigger classification
- **Targeted metrics** — accuracy of each stage tracked independently
- **Cheap routing** — bad documents short-circuit to human review immediately
- **Easier evals** — each agent gets its own golden test set

## Agent contracts

### Ingestion
- **Input**: raw bytes + mime type
- **Output**: `doc_type`, `language`, `page_count`
- **Failure mode**: low confidence → route to human review

### Extraction
- **Input**: raw bytes + `doc_type`
- **Output**: validated Pydantic dict matching the per-type schema
- **Failure mode**: returns empty dict → route to human review

### Validation
- **Input**: extracted dict + doc_type
- **Output**: `validation_passed`, `validation_errors`, `needs_human_review`
- **Layers**: deterministic rules + IsolationForest anomaly detection

### Loader
- **Input**: full state
- **Output**: SQL row id + Data Lake URI
- **Routing**: `docs_production` table vs. `docs_pending_review`

## Observability
Every node logs a structured event tagged with `trace_id`. The trace flows
through to Azure Application Insights, where we can:

- See the per-document flame graph
- Alert on `validation_passed=false` rate spikes
- Track p50/p95/p99 of each agent's latency

## Governance
- **RBAC** at every storage layer (Blob, SQL, AI Search)
- **Lineage** captured in the canonical JSON written to the lake
- **Audit trail** via App Insights traces

## Scaling
Container Apps scales on HTTP concurrency. The pipeline itself is
naturally parallel — each document is processed independently — so we
get horizontal scale for free.
