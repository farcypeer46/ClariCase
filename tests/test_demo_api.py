import base64
import hashlib
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from src.app import demo_api, web_api
from src.app.storage import LocalStore

PASSWORD = "test-only-random-demo-password-123456789"
TEXT = "I paid my credit card bill but was charged a late fee."
PREDICTION = {"predicted_team_id": "T03", "predicted_team_name": "Credit Card Team", "confidence": .82,
              "route": "review", "top_k": [],
              "issue_top_k": [{"issue_id": "T03_I004", "issue_label": "Credit card :: Fees or interest", "confidence": .7}]}


@pytest.fixture
def demo(tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>ClariCase presentation</html>")
    (dist / "assets/main-hash.js").write_text("console.log('studio')")
    monkeypatch.setenv("CLARICASE_ENV", "demo")
    # Keep these persistence tests local even if a developer has Supabase configured.
    monkeypatch.setenv("CLARICASE_STORAGE", "sqlite")
    monkeypatch.delenv("CLARICASE_DEMO_PUBLIC", raising=False)
    monkeypatch.setenv("CLARICASE_DATA_DIR", str(tmp_path / "persistent"))
    monkeypatch.setenv("CLARICASE_PUBLIC_ORIGIN", "https://claricase.example")
    monkeypatch.setenv("CLARICASE_DEMO_PASSWORD_SHA256", hashlib.sha256(PASSWORD.encode()).hexdigest())
    monkeypatch.setenv("CLARICASE_STATIC_DIR", str(dist))
    monkeypatch.setattr(demo_api, "local_model", lambda: object())
    monkeypatch.setattr(web_api, "predict", lambda text: PREDICTION)
    web_api.get_store.cache_clear()
    web_api.get_runner.cache_clear()
    app = demo_api.create_app()
    with TestClient(app, base_url="https://claricase.example", client=("198.51.100.10", 1234)) as client:
        yield client, tmp_path


def test_anonymous_visitors_cannot_read_static_ui_or_any_workspace_data(demo):
    client, _ = demo
    for path in ["/", "/assets/main-hash.js", "/api/catalog", "/api/complaints", "/api/analytics", "/api/batches/example/export"]:
        response = client.get(path)
        assert response.status_code == 401
        assert response.headers["www-authenticate"].startswith("Basic ")
    assert client.get("/healthz").json() == {"status": "ok"}


def test_remote_authenticated_browser_gets_same_origin_ui_api_and_cache_policy(demo):
    client, _ = demo
    client.auth = ("presenter", PASSWORD)
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["mode"] == "demo"
    assert len(client.get("/api/catalog").json()["teams"]) == 11
    assert client.get("/api/complaints").headers["cache-control"] == "no-store"
    assert "immutable" in client.get("/assets/main-hash.js").headers["cache-control"]
    assert client.get("/").headers["x-frame-options"] == "DENY"


def test_rejects_http_bad_host_and_cross_site_requests_even_with_password(demo):
    client, _ = demo
    client.auth = ("presenter", PASSWORD)
    for headers in [{"Host": "attacker.example"}, {"Origin": "https://attacker.example"}, {"Sec-Fetch-Site": "cross-site"}]:
        assert client.post("/api/complaints", json={"text": TEXT}, headers=headers).status_code == 403
    assert client.get("http://claricase.example/api/complaints").status_code == 403
    assert client.get("/api/analytics").json()["total"] == 0


def test_presenter_can_follow_a_link_but_cross_site_api_and_frames_stay_blocked(demo):
    client, _ = demo
    navigation = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}
    assert client.get("/", headers=navigation).status_code == 401
    client.auth = ("presenter", PASSWORD)
    assert client.get("/", headers=navigation).status_code == 200
    assert client.get("/api/complaints", headers=navigation).status_code == 403
    assert client.get("/", headers={**navigation, "Sec-Fetch-Dest": "iframe"}).status_code == 403


def test_body_limit_and_missing_api_dont_return_the_frontend(demo):
    client, _ = demo
    client.auth = ("presenter", PASSWORD)
    assert client.post("/api/complaints", content=b"x" * (web_api.MAX_BODY + 1)).status_code == 413
    assert client.get("/api/does-not-exist").status_code == 404
    assert client.get("/assets/missing.js").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_submission_replay_review_and_persistent_demo_database(demo):
    client, path = demo
    client.auth = ("presenter", PASSWORD)
    payload = {"text": TEXT, "request_id": str(uuid4())}
    row = client.post("/api/complaints", json=payload, headers={"Origin": "https://claricase.example"}).json()["record"]
    assert client.post("/api/complaints", json=payload).json()["replayed"] is True
    review = client.post(f'/api/complaints/{row["tracking_id"]}/review',
                         json={"team_id": "T03", "issue_id": "T03_I004", "expected_version": 0})
    assert review.status_code == 200
    assert review.json()["reviewed_by"] == "presenter"
    # Reopen the volume independently, as after a service restart.
    store = LocalStore(path / "persistent/complaints.db")
    assert store.get(row["tracking_id"])["status"] == "Assigned"


def test_wrong_credentials_and_malformed_authorization_are_rejected(demo):
    client, _ = demo
    assert client.get("/", auth=("presenter", "wrong")).status_code == 401
    for header in ["Basic !!!", "Bearer token", "Basic " + base64.b64encode(b"no-colon").decode()]:
        assert client.get("/", headers={"Authorization": header}).status_code == 401


def test_config_fails_closed_without_mode_secret_https_build_or_persistent_path(tmp_path, monkeypatch):
    monkeypatch.delenv("CLARICASE_DEMO_PUBLIC", raising=False)
    monkeypatch.setenv("CLARICASE_ENV", "production")
    with pytest.raises(RuntimeError, match="CLARICASE_ENV=demo"):
        demo_api.DemoConfig.from_env()
    monkeypatch.setenv("CLARICASE_ENV", "demo")
    monkeypatch.setenv("CLARICASE_PUBLIC_ORIGIN", "http://example.com")
    with pytest.raises(RuntimeError, match="HTTPS"):
        demo_api.DemoConfig.from_env()
    monkeypatch.setenv("CLARICASE_PUBLIC_ORIGIN", "https://example.com")
    monkeypatch.setenv("CLARICASE_DEMO_PASSWORD_SHA256", "weak")
    with pytest.raises(RuntimeError, match="login"):
        demo_api.DemoConfig.from_env()
    monkeypatch.setenv("CLARICASE_DEMO_PASSWORD_SHA256", "a" * 64)
    monkeypatch.setenv("CLARICASE_STATIC_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="Build"):
        demo_api.DemoConfig.from_env()
    (tmp_path / "index.html").write_text("demo")
    monkeypatch.delenv("CLARICASE_DATA_DIR", raising=False)
    with pytest.raises(RuntimeError, match="persistent"):
        demo_api.DemoConfig.from_env()


def test_public_demo_without_credentials_supports_ui_submission_and_review(demo, monkeypatch):
    monkeypatch.setenv("CLARICASE_DEMO_PUBLIC", "true")
    monkeypatch.delenv("CLARICASE_DEMO_PASSWORD_SHA256", raising=False)
    assert demo_api.DemoConfig.from_env().require_login is False
    with TestClient(demo_api.create_app(), base_url="https://claricase.example") as client:
        for path in ["/", "/assets/main-hash.js", "/api/catalog", "/api/complaints", "/api/analytics"]:
            response = client.get(path)
            assert response.status_code == 200
            assert "www-authenticate" not in response.headers
        row = client.post("/api/complaints", json={"text": TEXT, "request_id": str(uuid4())}).json()["record"]
        review = client.post(f'/api/complaints/{row["tracking_id"]}/review',
                             json={"team_id": "T03", "issue_id": "T03_I004", "expected_version": 0})
        assert review.status_code == 200
        assert review.json()["reviewed_by"] == "public demo visitor"
        # A cached browser login must not cause a new prompt in public mode.
        assert client.get("/", auth=("old-user", "old-password")).status_code == 200
        assert client.get("/api/catalog", headers={"Origin": "https://unrelated.example"}).status_code == 403
        assert client.get("http://claricase.example/").status_code == 403
        assert client.get("/", headers={"Host": "unrelated.example"}).status_code == 403
        assert client.post("/api/complaints", content=b"x" * (web_api.MAX_BODY + 1)).status_code == 413
