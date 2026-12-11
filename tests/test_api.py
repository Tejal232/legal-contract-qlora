"""Behavior: API health, UPL fields, abstention reporting with the Echo engine."""

from fastapi.testclient import TestClient

from legal_qlora.api.main import create_app
from legal_qlora.infer.engine import EchoEngine

DOC = "Section 8. Neither party may assign this Agreement without prior written consent."


def client(canned: str) -> TestClient:
    return TestClient(create_app(engine=EchoEngine(canned), categories=["Anti-Assignment"]))


def test_health_reports_engine_name() -> None:
    r = client("No Response").get("/health")
    assert r.status_code == 200
    assert r.json()["engine"] == "echo"


def test_analyze_echo_abstention_carries_upl_fields() -> None:
    r = client("No Response").post("/v1/analyze", json={"doc_id": "d1", "text": DOC})
    assert r.status_code == 200
    body = r.json()
    assert body["requires_human_review"] is True
    assert "not legal advice" in body["disclaimer"].lower()
    assert body["spans"] == []
    assert body["abstained_categories"] == ["Anti-Assignment"]


def test_analyze_resolves_spans_and_rejects_tiny_input() -> None:
    c = client("prior written consent")
    r = c.post("/v1/analyze", json={"doc_id": "d1", "text": DOC})
    body = r.json()
    assert body["hallucination_count"] == 0
    (span,) = body["spans"]
    assert DOC[span["start"]:span["end"]] == "prior written consent"
    assert c.post("/v1/analyze", json={"doc_id": "d", "text": "short"}).status_code == 422


def test_hallucinated_echo_counted_not_returned_as_span() -> None:
    r = client("indemnify all future claims forever").post(
        "/v1/analyze", json={"doc_id": "d1", "text": DOC}
    )
    body = r.json()
    assert body["hallucination_count"] == 1 and body["spans"] == []
