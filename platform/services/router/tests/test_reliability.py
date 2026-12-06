import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from router.main import create_app

TEXT = "I was charged a fee on my credit card."
VALID = {"model_name": "fallback", "model_version": "v1", "team": "T03",
         "team_confidence": .8, "top_issues": [], "auto_route": False,
         "request_id": "test", "latency_ms": 1}


@respx.mock
def test_invalid_success_uses_fallback(monkeypatch):
    monkeypatch.setenv("PRIMARY_URL", "http://primary.test")
    monkeypatch.setenv("FALLBACK_URL", "http://fallback.test")
    respx.post("http://primary.test/predict").respond(200, json={})
    fallback = respx.post("http://fallback.test/predict").respond(200, json=VALID)
    with TestClient(create_app()) as c:
        response = c.post("/predict", json={"text": TEXT})
    assert response.status_code == 200 and fallback.called
    assert response.headers["X-ClariCase-Served-By"] == "fallback"


@respx.mock
def test_non_json_rejection_is_safe(monkeypatch):
    monkeypatch.setenv("PRIMARY_URL", "http://primary.test")
    respx.post("http://primary.test/predict").respond(400, text="private upstream HTML")
    with TestClient(create_app()) as c:
        response = c.post("/predict", json={"text": TEXT})
    assert response.status_code == 400
    assert "private" not in response.text


@respx.mock
def test_primary_adapter_path(monkeypatch):
    monkeypatch.setenv("PRIMARY_URL", "http://issues.test")
    monkeypatch.setenv("PRIMARY_PATH", "/route")
    route = respx.post("http://issues.test/route").respond(200, json={**VALID,
        "issue_result": {"status": "unavailable"}, "review_required": True})
    with TestClient(create_app()) as c:
        response = c.post("/predict", json={"text": TEXT})
    assert route.called and response.json()["review_required"]


def test_request_auth_limits_and_validation(monkeypatch):
    monkeypatch.setenv("CLARICASE_SERVICE_TOKEN", "test-service-token")
    with TestClient(create_app()) as c:
        assert c.post("/predict", json={"text": TEXT}).status_code == 401
        headers = {"Authorization": "Bearer test-service-token"}
        assert c.post("/predict", headers=headers, json={"text": " " * 20}).status_code == 422
        assert c.post("/predict", headers=headers, json={"text": "x" * 20001}).status_code == 422
        assert c.post("/predict", headers=headers, content=b"x" * 128001).status_code == 413


def test_production_api_refuses_missing_token(monkeypatch):
    monkeypatch.setenv("CLARICASE_ENV", "production")
    monkeypatch.delenv("CLARICASE_SERVICE_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="requires"):
        with TestClient(create_app()):
            pass
