import base64
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from src.app import web_api
from src.app.jobs import BatchRunner
from src.app.storage import LocalStore

TEXT = "I paid my credit card bill but was charged a late fee."
PREDICTION = {"predicted_team_id": "T03", "predicted_team_name": "Credit Card Team", "confidence": .82,
              "route": "review", "top_k": [],
              "issue_top_k": [{"issue_id": "T03_I004", "issue_label": "Credit card :: Fees or interest", "confidence": .7}]}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CLARICASE_ENV", "development")
    store = LocalStore(tmp_path / "complaints.db")
    runner = BatchRunner(tmp_path / "batches")
    monkeypatch.setattr(web_api, "get_store", lambda: store)
    monkeypatch.setattr(web_api, "get_runner", lambda: runner)
    monkeypatch.setattr(web_api, "predict", lambda text: PREDICTION)
    with TestClient(web_api.app, base_url="http://127.0.0.1:8001", client=("127.0.0.1", 1234)) as c:
        yield c
    runner.pool.shutdown()


def test_replay_is_idempotent_and_public_tracking_never_contains_body(client):
    request_id = str(uuid4())
    first = client.post("/api/complaints", json={"text": TEXT, "request_id": request_id})
    assert first.status_code == 200
    row = first.json()["record"]
    repeated = client.post("/api/complaints", json={"text": TEXT, "request_id": request_id})
    assert repeated.json()["replayed"] is True
    assert repeated.json()["record"]["tracking_id"] == row["tracking_id"]
    assert client.get("/api/analytics").json()["total"] == 1
    tracked = client.get("/api/track/" + row["tracking_id"]).json()
    assert "complaint_text" not in tracked and "prediction_metadata" not in tracked
    conflict = client.post("/api/complaints", json={"text": TEXT + " Another problem.", "request_id": request_id})
    assert conflict.status_code == 409


def test_review_validates_membership_and_concurrent_changes(client):
    tid = client.post("/api/complaints", json={"text": TEXT}).json()["record"]["tracking_id"]
    route = f"/api/complaints/{tid}/review"
    assert client.post(route, json={"team_id": "T06", "issue_id": "T03_I004", "expected_version": 0}).status_code == 422
    reviewed = client.post(route, json={"team_id": "T06", "issue_id": "T06_I001", "note": "Verified", "expected_version": 0})
    assert reviewed.status_code == 200
    assert reviewed.json()["status"] == "Assigned"
    assert reviewed.json()["review_history"][0]["before"]["issue_id"] == "T03_I004"
    assert client.post(route, json={"team_id": "T06", "issue_id": "T06_I001", "expected_version": 0}).status_code == 409


def test_local_boundary_rejects_production_remote_hosts_and_cross_origin(client, monkeypatch):
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/complaints", headers={"Host": "attacker.example"}).status_code == 403
    assert client.get("/api/complaints", headers={"Origin": "https://attacker.example"}).status_code == 403
    with TestClient(web_api.app, base_url="http://127.0.0.1:8001", client=("198.51.100.1", 1234)) as remote:
        assert remote.get("/api/complaints").status_code == 403
    monkeypatch.setenv("CLARICASE_ENV", "production")
    assert client.get("/api/health").status_code == 503


def test_prediction_receives_masked_text_and_failures_are_safe(client, monkeypatch):
    seen = []
    def predict(text):
        seen.append(text)
        raise RuntimeError("secret provider payload")
    monkeypatch.setattr(web_api, "predict", predict)
    response = client.post("/api/complaints", json={"text": TEXT + " Contact me at person@example.com"})
    assert response.status_code == 503
    assert seen and "person@example.com" not in seen[0]
    assert "secret provider payload" not in response.text
    assert client.get("/api/analytics").json()["total"] == 0


def test_batch_retains_every_row_and_exports_safely(client):
    data = "ref,narrative\n=BAD,\"" + TEXT + "\"\n2,short\n"
    response = client.post("/api/batches", json={"filename": "complaints.csv", "content_base64": base64.b64encode(data.encode()).decode()})
    assert response.status_code == 200
    job_id = response.json()["id"]
    web_api.get_runner().futures[job_id].result(timeout=10)
    state = client.get("/api/batches/" + job_id).json()
    assert state["completed"] == state["total"] == 2
    assert [r["status"] for r in state["results"]] == ["Under review", "Skipped"]
    export = client.get(f"/api/batches/{job_id}/export")
    assert "'=BAD" in export.text


def test_catalog_and_pending_filters(client):
    catalog = client.get("/api/catalog").json()
    assert len(catalog["teams"]) == 11 and len(catalog["issues"]) >= 70
    client.post("/api/complaints", json={"text": TEXT})
    rows = client.get("/api/complaints", params={"status": "Under review", "team": "T03"}).json()
    assert rows["total"] == 1 and len(rows["items"]) == 1
    assert client.get("/api/complaints", params={"status": "Under review", "team": "T06"}).json()["total"] == 0


def test_atlas_activity_has_all_teams_and_no_complaint_content(client):
    empty = client.get('/api/atlas-activity').json()
    assert len(empty['teams']) == 11
    assert all(row['count'] == row['pending'] == 0 for row in empty['teams'])
    record = client.post('/api/complaints', json={'text': TEXT}).json()['record']
    snapshot = client.get('/api/atlas-activity').json()
    row = next(r for r in snapshot['teams'] if r['id'] == 'T03')
    assert row == {'id': 'T03', 'count': 1, 'pending': 1}
    assert snapshot['scope'] == 'newest 50000 records'
    assert snapshot['updated_at']
    assert TEXT not in str(snapshot) and record['tracking_id'] not in str(snapshot)
    client.post(f"/api/complaints/{record['tracking_id']}/review", json={
        'team_id': 'T06', 'issue_id': 'T06_I001', 'expected_version': 0})
    updated = client.get('/api/atlas-activity').json()
    assert next(r for r in updated['teams'] if r['id'] == 'T06') == {'id':'T06','count':1,'pending':0}
    assert next(r for r in updated['teams'] if r['id'] == 'T03')['count'] == 0
    assert set(web_api.get_store().activity_rows()[0]) == {'team_id','status','submitted_at'}
