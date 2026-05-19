"""Smoke tests for the FastAPI service.

We avoid background pipeline execution (which would hit Azure) by patching
the LangGraph at the module level.
"""
from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from api.auth import issue_token
from api.main import app


client = TestClient(app)


def _auth_headers() -> dict[str, str]:
    token = issue_token("test-user", scopes=["ingest", "query"])
    return {"Authorization": f"Bearer {token}"}


def test_health_is_open():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_protected_route_requires_token():
    r = client.get("/status/doc_doesntmatter")
    assert r.status_code == 403  # HTTPBearer default with no creds


def test_token_endpoint_issues_jwt():
    r = client.post("/auth/token", json={"username": "u", "password": "p"})
    assert r.status_code == 200
    payload = r.json()
    assert payload["token_type"] == "bearer"
    assert len(payload["access_token"]) > 20


@patch("api.main._run_pipeline")  # don't actually run the graph
def test_ingest_accepts_pdf(mock_run):
    r = client.post(
        "/ingest",
        headers=_auth_headers(),
        files={"file": ("test.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert r.status_code == 200
    assert r.json()["status"] == "accepted"
    mock_run.assert_called_once()


def test_ingest_rejects_unsupported_mime():
    r = client.post(
        "/ingest",
        headers=_auth_headers(),
        files={"file": ("hack.exe", b"MZ", "application/x-msdownload")},
    )
    assert r.status_code == 415
