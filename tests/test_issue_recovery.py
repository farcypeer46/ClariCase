"""Regression checks for issue recovery, parallel intake, and current exports.

All inference is synthetic: these tests make no provider calls.
"""
import base64
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
import csv
import io
import threading
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from src.app import inference, processing, web_api
from src.app.jobs import BatchRunner
from src.app.storage import LocalStore

TEXT = "My credit card payment was posted but I was charged a late fee."
PRED = {"predicted_team_id": "T03", "predicted_team_name": "Credit Card Team",
        "confidence": .8, "route": "review", "top_k": [], "issue_top_k": [],
        "issue_result": {"status": "unavailable", "reason": "Temporary issue service failure"}}


def recovered(_text, prediction):
    return {**deepcopy(prediction), "request_id": "retry-test",
            "issue_top_k": [{"issue_id": "T03_I004", "issue_label": "Fees", "confidence": None}],
            "issue_result": {"status": "classified", "issue_id": "T03_I004"}}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("CLARICASE_ENV", "development")
    store = LocalStore(tmp_path / "data.db")
    runner = BatchRunner(tmp_path / "jobs")
    monkeypatch.setattr(web_api, "get_store", lambda: store)
    monkeypatch.setattr(web_api, "get_runner", lambda: runner)
    monkeypatch.setattr(web_api, "predict", lambda text: deepcopy(PRED))
    monkeypatch.setattr(web_api, "retry_issue", recovered)
    monkeypatch.setattr(processing, "_prediction_slots", threading.BoundedSemaphore(2))
    with TestClient(web_api.app, base_url="http://127.0.0.1:8001", client=("127.0.0.1", 1234)) as client:
        yield client, store, runner
    runner.pool.shutdown()


def submit(client, request_id=None):
    return client.post("/api/complaints", json={"text": TEXT, "request_id": request_id or str(uuid4())})


def batch(client, runner, count=1):
    data = "narrative\n" + (f'"{TEXT}"\n' * count)
    response = client.post("/api/batches", json={"filename": "synthetic.csv",
        "content_base64": base64.b64encode(data.encode()).decode()})
    assert response.status_code == 200
    job = response.json()["id"]
    runner.futures[job].result(timeout=5)
    return job, client.get(f"/api/batches/{job}").json()["results"]


def test_issue_retry_updates_same_receipt_and_preserves_original(workspace, monkeypatch):
    client, store, _ = workspace
    rid = str(uuid4())
    original = submit(client, rid).json()["record"]
    tid = original["tracking_id"]
    monkeypatch.setattr(web_api, "predict", lambda _: pytest.fail("Team inference must not run again"))
    response = client.post(f"/api/complaints/{tid}/retry-issue", json={"expected_version": 0})
    assert response.status_code == 200
    row = response.json()["record"]
    assert row["tracking_id"] == tid and row["submitted_at"] == original["submitted_at"]
    assert row["team_id"] == original["team_id"] and row["confidence"] == original["confidence"]
    assert row["issue_id"] == "T03_I004" and row["issue_status"] == "classified"
    assert row["version"] == 1 and row["status"] == "Under review"
    assert row["prediction_metadata"]["original_prediction"] == PRED
    assert len(row["prediction_metadata"]["issue_retry_history"]) == 1
    replay = submit(client, rid).json()
    assert replay["replayed"] and replay["prediction"]["issue_result"]["status"] == "classified"
    assert len(store.fetch_recent()) == 1
    assert client.post(f"/api/complaints/{tid}/retry-issue", json={"expected_version": 0}).status_code == 409


def test_still_unavailable_remains_retryable_and_versioned(workspace, monkeypatch):
    client, store, _ = workspace
    tid = submit(client).json()["record"]["tracking_id"]
    monkeypatch.setattr(web_api, "retry_issue", lambda text, prediction: deepcopy(PRED))
    first = client.post(f"/api/complaints/{tid}/retry-issue", json={"expected_version": 0})
    assert first.status_code == 200 and first.json()["record"]["issue_status"] == "unavailable"
    monkeypatch.setattr(web_api, "retry_issue", recovered)
    assert client.post(f"/api/complaints/{tid}/retry-issue", json={"expected_version": 1}).status_code == 200
    assert len(store.get(tid)["prediction_metadata"]["issue_retry_history"]) == 2


def test_review_during_retry_wins_atomically(workspace, monkeypatch):
    client, store, _ = workspace
    tid = submit(client).json()["record"]["tracking_id"]
    def racing_retry(text, prediction):
        store.assign(tid, "T06", "Mortgage Team", issue_id="T06_I001", expected_version=0)
        return recovered(text, prediction)
    monkeypatch.setattr(web_api, "retry_issue", racing_retry)
    response = client.post(f"/api/complaints/{tid}/retry-issue", json={"expected_version": 0})
    assert response.status_code == 409
    row = store.get(tid)
    assert row["status"] == "Assigned" and row["issue_id"] == "T06_I001"
    assert len(row["review_history"]) == 1
    monkeypatch.setattr(web_api, "retry_issue", lambda *args: pytest.fail("Reviewed case must not be retried"))
    assert client.post(f"/api/complaints/{tid}/retry-issue", json={"expected_version": 1}).status_code == 409


def test_parallel_intake_allows_two_and_rejects_excess_without_saving(workspace, monkeypatch):
    client, store, _ = workspace
    entered = threading.Barrier(3)
    release = threading.Event()
    def slow_predict(text):
        entered.wait(timeout=5)
        assert release.wait(5)
        return deepcopy(PRED)
    monkeypatch.setattr(web_api, "predict", slow_predict)
    with ThreadPoolExecutor(max_workers=2) as pool:
        requests = [pool.submit(submit, client) for _ in range(2)]
        try:
            entered.wait(timeout=5)  # Both are inside inference at the same time.
            response = submit(client)
            assert response.status_code == 429 and response.headers["retry-after"] == "2"
        finally:
            release.set()
        assert [r.result(timeout=5).status_code for r in requests] == [200, 200]
    assert len(store.fetch_recent()) == 2
    assert not processing._receipt_locks


def test_duplicate_concurrent_submissions_call_model_once(workspace, monkeypatch):
    client, store, _ = workspace
    started, release = threading.Event(), threading.Event()
    calls = []
    def slow_predict(text):
        calls.append(text)
        started.set()
        assert release.wait(5)
        return deepcopy(PRED)
    monkeypatch.setattr(web_api, "predict", slow_predict)
    rid = str(uuid4())
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(submit, client, rid)
        assert started.wait(5)
        second = pool.submit(submit, client, rid)
        release.set()
        responses = [first.result(timeout=5), second.result(timeout=5)]
    assert all(r.status_code == 200 for r in responses)
    assert sorted(r.json()["replayed"] for r in responses) == [False, True]
    assert len(calls) == len(store.fetch_recent()) == 1
    assert not processing._receipt_locks


def test_batch_retries_unavailable_only_and_exports_current_reviews(workspace, monkeypatch):
    client, store, runner = workspace
    job, rows = batch(client, runner, count=2)
    reviewed_tid = rows[0]["tracking_id"]
    store.assign(reviewed_tid, "T06", "Mortgage Team", issue_id="T06_I001", expected_version=0)
    calls = []
    def retry(text, prediction):
        calls.append(text)
        return recovered(text, prediction)
    monkeypatch.setattr(web_api, "retry_issue", retry)
    monkeypatch.setattr(web_api, "predict", lambda _: pytest.fail("Saved rows must not repeat team inference"))
    assert client.post(f"/api/batches/{job}/retry").status_code == 200
    runner.futures[job].result(timeout=5)
    results = client.get(f"/api/batches/{job}").json()["results"]
    assert len(calls) == 1
    assert results[0]["team"] == "Mortgage Team" and results[0]["status"] == "Assigned"
    assert results[0]["confidence"] is None
    assert results[1]["issue_status"] == "classified" and not results[1]["error"]
    assert len(store.fetch_recent()) == 2
    # Another correction after processing must appear in both status and export.
    store.assign(rows[1]["tracking_id"], "T06", "Mortgage Team", issue_id="T06_I001", expected_version=1)
    exported = list(csv.DictReader(io.StringIO(client.get(f"/api/batches/{job}/export").text)))
    assert all(r["team"] == "Mortgage Team" and r["status"] == "Assigned" for r in exported)
    assert all("Applying for a mortgage" in r["issue"] for r in exported)
    # Reading live results must not rewrite the original checkpoint.
    assert runner.read(job)["rows"][1]["result"]["status"] == "Under review"


def test_retry_receipt_is_queued_even_before_worker_starts(workspace, monkeypatch):
    client, _, runner = workspace
    job, _ = batch(client, runner)
    waiting = Future()
    monkeypatch.setattr(runner.pool, "submit", lambda *a, **kw: waiting)
    assert client.post(f"/api/batches/{job}/retry").status_code == 200
    status = client.get(f"/api/batches/{job}").json()
    assert status["state"] == "queued" and not status["complete"]
    waiting.cancel()


def test_issue_retry_calls_only_issue_service_and_validates_evidence(monkeypatch):
    monkeypatch.setenv("CLARICASE_ISSUE_URL", "http://issue.test")
    monkeypatch.setattr(inference, "local_predict", lambda *a, **k: pytest.fail("No team inference"))
    calls = []
    def post(url, endpoint, payload):
        calls.append((url, endpoint, payload))
        return {"status": "classified", "issue_id": "T03_I004", "candidate_issue_ids": [],
                "evidence": ["charged a late fee"], "reason": "Fee dispute", "team": "T03",
                "team_name": "Credit Card Team", "product": "Credit card", "issue_label": "Fees",
                "review_required": True, "model": "test", "backend": "test", "catalog_version": "test",
                "prompt_version": "test", "request_id": payload["request_id"], "latency_ms": 1}
    monkeypatch.setattr(inference, "_post", post)
    result = inference.retry_issue(TEXT, PRED)
    assert len(calls) == 1 and calls[0][1] == "/classify-issue" and calls[0][2]["team"] == "T03"
    assert result["issue_result"]["status"] == "classified" and result["confidence"] == .8
    assert PRED["issue_result"]["status"] == "unavailable"  # Original stays intact.
    invalid = inference.retry_issue("This complaint has no such evidence in it.", PRED)
    assert invalid["issue_result"]["status"] == "unavailable" and not invalid["issue_top_k"]
