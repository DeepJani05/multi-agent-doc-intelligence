"""Loader Agent.

Persists validated records to Azure SQL (for transactional queries) and
writes the canonical JSON to Azure Data Lake Gen2 (for downstream ML and
audit). Lineage metadata is tagged on every write.

Records flagged for human review are routed instead to a dedicated
`docs_pending_review` table, leaving the production tables clean.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import pyodbc
from azure.storage.blob import BlobServiceClient, ContentSettings

from agents.state import DocumentState
from config.settings import settings

logger = logging.getLogger(__name__)


def _insert_into_sql(table: str, payload: dict[str, Any], trace_id: str) -> str:
    """Insert a JSON payload into a typed Azure SQL staging table.

    The staging schema has a `payload NVARCHAR(MAX)` column plus lineage
    columns — the proper typed columns are populated by a downstream SQL
    stored procedure. This keeps the loader schema-agnostic.
    """
    row_id = str(uuid.uuid4())
    conn_str = settings.azure_sql_connection_string
    with pyodbc.connect(conn_str) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"INSERT INTO {table} (row_id, payload, trace_id, ingested_at) "
                f"VALUES (?, ?, ?, ?)",
                row_id,
                json.dumps(payload),
                trace_id,
                datetime.now(timezone.utc),
            )
            conn.commit()
    return row_id


def _write_to_lake(state: DocumentState) -> str:
    """Write canonical JSON + lineage to Data Lake Gen2.

    Path convention:
        <container>/<doc_type>/<yyyy>/<mm>/<dd>/<document_id>.json
    """
    now = datetime.now(timezone.utc)
    blob_path = (
        f"{state.get('doc_type', 'unknown')}/"
        f"{now:%Y/%m/%d}/{state['document_id']}.json"
    )

    canonical = {
        "document_id": state["document_id"],
        "doc_type": state.get("doc_type"),
        "language": state.get("language"),
        "extracted": state.get("extracted", {}),
        "lineage": {
            "trace_id": state.get("trace_id"),
            "source_blob": state.get("blob_path"),
            "ingested_at": now.isoformat(),
            "extraction_confidence": state.get("extraction_confidence"),
            "validation_passed": state.get("validation_passed"),
        },
    }

    client = BlobServiceClient.from_connection_string(
        settings.azure_storage_connection_string
    )
    blob = client.get_blob_client(
        container=settings.azure_lake_container, blob=blob_path
    )
    blob.upload_blob(
        json.dumps(canonical, default=str).encode(),
        overwrite=True,
        content_settings=ContentSettings(content_type="application/json"),
    )
    return f"{settings.azure_lake_container}/{blob_path}"


def loader_agent(state: DocumentState) -> dict[str, Any]:
    """LangGraph node: persist the validated record."""
    trace_id = state.get("trace_id", "n/a")

    table = (
        "docs_pending_review"
        if state.get("needs_human_review")
        else "docs_production"
    )

    try:
        sql_row_id = _insert_into_sql(table, state.get("extracted", {}), trace_id)
        lake_uri = _write_to_lake(state)
    except Exception as e:
        logger.exception("loader_agent.failed", extra={"trace_id": trace_id})
        return {
            "errors": [*state.get("errors", []), f"loader failure: {e}"],
            "sql_row_id": None,
            "lake_uri": None,
        }

    logger.info(
        "loader_agent.success",
        extra={
            "trace_id": trace_id,
            "table": table,
            "sql_row_id": sql_row_id,
            "lake_uri": lake_uri,
        },
    )
    return {"sql_row_id": sql_row_id, "lake_uri": lake_uri}
