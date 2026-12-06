import json
import httpx
from fastapi.testclient import TestClient
from issue_api.main import create_app
from issue_api.config import Settings
from claricase_platform_shared.contracts import PredictResponse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def test_provider_boundary_redacts_and_combined_failure_keeps_team():
    received = []
    def handle(request):
        payload = json.loads(request.content)
        received.append(payload)
        if request.url.host == "product.test":
            return httpx.Response(200, json={"model_name": "ensemble", "model_version": "v1",
                "team": "T03", "team_confidence": .9, "top_issues": [], "auto_route": True,
                "request_id": payload["request_id"], "latency_ms": 1})
        return httpx.Response(503, text="private provider message")
    cfg = Settings(catalog_dir=ROOT / "data/processed", backend="openai_compat",
                   api_key="fixture", model="fixture", base_url="http://llm.test",
                   product_url="http://product.test")
    with TestClient(create_app(cfg, transport=httpx.MockTransport(handle))) as c:
        response = c.post("/route", json={"text": "My card fee is wrong. Email alice@example.com."})
    assert response.status_code == 200
    result = PredictResponse.model_validate(response.json())
    assert result.team == "T03" and result.review_required and not result.auto_route
    assert result.issue_result["status"] == "unavailable"
    assert "alice@example.com" not in json.dumps(received)
    assert "private provider" not in response.text
