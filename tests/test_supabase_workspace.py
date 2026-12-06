from copy import deepcopy
import json
from pathlib import Path

import httpx
import pytest
from supabase import ClientOptions, create_client

from scripts.migrate_workspace_to_supabase import equivalent, migrate, read_records
from src.app import storage
from src.app.storage import LocalStore, ReviewConflict, SupabaseStore, build_record

TEXT = "Synthetic complaint about an unexpected credit card late fee."
PRED = {"predicted_team_id": "T03", "predicted_team_name": "Credit Card Team",
        "confidence": .8, "route": "review", "top_k": [], "issue_top_k": [],
        "issue_result": {"status": "unavailable", "reason": "Temporary failure"}}


def mocked_store(handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = SupabaseStore.__new__(SupabaseStore)
    store.client = create_client("https://synthetic.supabase.co", "sb_secret_test_only",
        options=ClientOptions(httpx_client=client, auto_refresh_token=False, persist_session=False,
                              postgrest_client_retry=False))
    return store, client


def test_supabase_retry_uses_atomic_version_and_retains_original():
    row = {**build_record(TEXT, PRED), "version": 0, "review_history": []}
    requests = []
    def handler(request):
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(200, json=[row])
        assert request.method == "PATCH"
        assert request.url.params["version"] == "eq.0"
        assert request.url.params["status"] == "neq.Assigned"
        assert request.url.params["issue_status"] == "eq.unavailable"
        fields = json.loads(request.content)
        return httpx.Response(200, json=[{**row, **fields}])
    store, client = mocked_store(handler)
    with client:
        updated = store.save_issue_retry(row["tracking_id"], {
            **PRED, "issue_result": {"status": "classified"},
            "issue_top_k": [{"issue_id": "T03_I004"}]}, 0)
    assert updated["version"] == 1 and updated["issue_id"] == "T03_I004"
    assert updated["prediction_metadata"]["original_prediction"] == PRED
    assert updated["review_history"] == []
    assert len(requests) == 2


def test_supabase_retry_cannot_overwrite_concurrent_review():
    row = {**build_record(TEXT, PRED), "version": 0}
    store, client = mocked_store(lambda request: httpx.Response(200, json=[row] if request.method == "GET" else []))
    with client, pytest.raises(ReviewConflict):
        store.save_issue_retry(row["tracking_id"], deepcopy(PRED), 0)


def test_supabase_batches_read_bounded_current_decisions():
    seen = []
    def handler(request):
        seen.append(request)
        assert len(str(request.url)) < 6000
        assert "complaint_text" not in request.url.params["select"]
        ids = request.url.params["tracking_id"][4:-1].replace('"', '').split(',')
        return httpx.Response(200, json=[{"tracking_id": tid, "status": "Assigned", "team_name": "Mortgage"} for tid in ids])
    store, client = mocked_store(handler)
    ids = [f"CC-{number:032x}" for number in range(201)]
    with client:
        rows = store.batch_outcomes(ids + ids[:2])
    assert len(seen) == 3 and set(rows) == set(ids)
    assert all(r["status"] == "Assigned" for r in rows.values())


def test_supabase_missing_migration_fails_without_local_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPABASE_URL", "https://synthetic.supabase.co")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "sb_secret_test_only")
    monkeypatch.setenv("CLARICASE_STORAGE", "supabase")
    monkeypatch.setenv("CLARICASE_DATA_DIR", str(tmp_path))
    store, client = mocked_store(lambda request: httpx.Response(400, json={"code": "42703", "message": "column missing", "details": None, "hint": None}))
    monkeypatch.setattr(storage, "SupabaseStore", lambda *args: store)
    with client, pytest.raises(RuntimeError, match="schema"):
        storage.workspace_store()
    assert not (tmp_path / "complaints.db").exists()


def test_workspace_requires_server_credentials(monkeypatch):
    monkeypatch.setenv("CLARICASE_STORAGE", "supabase")
    monkeypatch.setenv("SUPABASE_URL", "https://synthetic.supabase.co")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "sb_publishable_not_a_server_key")
    with pytest.raises(RuntimeError, match="backend-only"):
        storage.workspace_store()


class MigrationDestination:
    def __init__(self):
        self.rows = {}
    def get(self, tid):
        return deepcopy(self.rows.get(tid))
    def add(self, record):
        self.rows.setdefault(record["tracking_id"], deepcopy(record))


def test_migration_backs_up_preserves_reviews_and_is_repeatable(tmp_path):
    source = tmp_path / "source.db"
    local = LocalStore(source)
    record = build_record(TEXT, PRED)
    local.add(record)
    local.assign(record["tracking_id"], "T06", "Mortgage Team", issue_id="T06_I001", expected_version=0)
    destination = MigrationDestination()
    dry = migrate(source, tmp_path / "backups", destination)
    assert dry["rows_to_copy"] == 1 and not destination.rows
    result = migrate(source, tmp_path / "backups", destination, apply=True)
    assert result["verified"] and result["copied"] == 1
    assert read_records(source) == read_records(Path(result["backup"]))
    saved = destination.get(record["tracking_id"])
    assert saved["issue_id"] == "T06_I001" and saved["review_history"]
    assert migrate(source, tmp_path / "backups", destination, apply=True)["copied"] == 0
    saved["confidence"] = .800000011920929
    assert equivalent(destination.rows[record["tracking_id"]], saved)


def test_migration_refuses_to_overwrite_cloud_changes(tmp_path):
    source = tmp_path / "source.db"
    local = LocalStore(source)
    record = build_record(TEXT, PRED)
    local.add(record)
    destination = MigrationDestination()
    destination.rows[record["tracking_id"]] = {**read_records(source)[0], "team_id": "T06"}
    with pytest.raises(RuntimeError, match="different data"):
        migrate(source, tmp_path / "backups", destination, apply=True)
    assert destination.rows[record["tracking_id"]]["team_id"] == "T06"
    assert read_records(source)[0]["team_id"] == "T03"


def test_atlas_reads_only_aggregate_source_columns():
    seen = []
    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=[{'team_id':'T03','status':'Under review','submitted_at':'2026-12-05T00:00:00Z'}])
    store, client = mocked_store(handler)
    with client:
        rows = store.activity_rows()
    assert rows[0]['team_id'] == 'T03'
    assert len(seen) == 1 and seen[0].method == 'GET'
    assert seen[0].url.params['select'].replace(' ','') == 'team_id,status,submitted_at'
