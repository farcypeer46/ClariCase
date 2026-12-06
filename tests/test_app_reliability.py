import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from src.app import bulk, inference
from src.app.storage import LocalStore, ReviewConflict, build_record, make_store
from src.app.pii import mask
from src.app.security import RateLimiter

TEXT = "I paid my credit card bill but the bank charged a late fee."
PRED = {"predicted_team_id": "T03", "predicted_team_name": "Credit Card Team",
        "confidence": .8, "route": "review", "model_name": "test",
        "top_k": [{"team_id": "T03", "team_name": "Credit Card Team", "confidence": .8}],
        "issue_top_k": [{"issue_id": "T03_I004", "issue_label": "Credit card :: Fees or interest", "confidence": .7}]}


def test_review_is_consistent_and_preserves_history(tmp_path):
    store = LocalStore(tmp_path / "test.db")
    record = build_record(TEXT, PRED)
    store.add(record)
    store.update(record["tracking_id"], {"explanation": {"consumer_summary": "Card fee"}})
    row = store.assign(record["tracking_id"], "T06", "Mortgage Team", issue_id="T06_I001",
                       reviewer="reviewer-a", expected_version=0)
    assert row["issue_id"].startswith("T06_")
    assert row["explanation"] is None and row["decision_record"] is None
    saved = store.get(record["tracking_id"])
    assert saved["prediction_metadata"]["original_prediction"] == PRED
    assert saved["review_history"][0]["before"]["issue_id"] == "T03_I004"
    assert saved["reviewed_by"] == "reviewer-a" and saved["version"] == 1
    with pytest.raises(ReviewConflict):
        store.assign(record["tracking_id"], "T03", "Card", expected_version=0)
    with pytest.raises(ValueError):
        store.assign(record["tracking_id"], "T06", "Mortgage", issue_id="T03_I004")


def test_unresolved_reassignment_never_retains_old_issue(tmp_path):
    store = LocalStore(tmp_path / "test.db")
    row = build_record(TEXT, PRED)
    store.add(row)
    changed = store.assign(row["tracking_id"], "T06", "Mortgage")
    assert changed["issue_id"] is None and changed["issue_status"] == "unresolved"


def test_retry_does_not_overwrite_a_review(tmp_path):
    store = LocalStore(tmp_path / "test.db")
    record = build_record(TEXT, PRED)
    store.add_many([record])
    store.assign(record["tracking_id"], "T06", "Mortgage")
    store.add_many([record])
    assert len(store.fetch_recent()) == 1
    assert store.get(record["tracking_id"])["team_id"] == "T06"


def test_old_pending_rows_not_limited_by_recent_analytics(tmp_path):
    store = LocalStore(tmp_path / "test.db")
    old = build_record(TEXT, PRED)
    old["submitted_at"] = "2020-01-01T00:00:00+00:00"
    recent = build_record(TEXT, {**PRED, "route": "auto"})
    store.add_many([old, recent])
    assert store.fetch_recent(limit=1)[0]["tracking_id"] == recent["tracking_id"]
    rows, count = store.pending_page(limit=1)
    assert count == 1 and rows[0]["tracking_id"] == old["tracking_id"]


def test_bulk_failure_is_accounted_and_exported():
    def broken(_):
        raise RuntimeError("private provider content")
    records, results, skipped = bulk.route_rows([TEXT, "short"], ["a", "b"], broken)
    assert not records and len(results) + len(skipped) == 2
    assert results[0]["status"] == "Failed"
    assert "private provider content" not in bulk.export_csv(results).decode()
    assert bulk.summarise(results)["failed"] == 1


def test_upload_limits_and_normalized_headers():
    with pytest.raises(bulk.BulkError, match="unique"):
        bulk.read_upload("test.csv", b"complaint, complaint\na,b\n")
    with pytest.raises(bulk.BulkError, match="large"):
        bulk.read_upload("test.csv", b"a" * (bulk.MAX_UPLOAD_BYTES + 1))
    with pytest.raises(bulk.BulkError):
        bulk.read_upload("test.xls", b"not an xls")
    assert bulk.upload_signature(b"ab", "text", None) != bulk.upload_signature(b"cd", "text", None)
    assert bulk.upload_signature(b"ab", "text", None) != bulk.upload_signature(b"ab", "other", None)


def test_formula_export_and_stable_batch_ids():
    records, results, _ = bulk.route_rows([TEXT], ["=1+1"], lambda _: PRED, batch_id="private-nonce")
    again, _, _ = bulk.route_rows([TEXT], None, lambda _: PRED, batch_id="private-nonce")
    assert records[0]["tracking_id"] == again[0]["tracking_id"]
    assert "'=1+1" in bulk.export_csv(results).decode()


def test_redaction_and_production_configuration(monkeypatch):
    text = "My name is Alice Example and I live at 123 maple street. Email alice@example.com."
    result = mask(text)
    assert all(x not in result for x in ("Alice Example", "123 maple street", "alice@example.com"))
    assert mask(result) == result
    monkeypatch.setenv("CLARICASE_ENV", "production")
    with pytest.raises(RuntimeError, match="Supabase"):
        make_store({})
    monkeypatch.delenv("CLARICASE_PRODUCT_URL", raising=False)
    monkeypatch.delenv("CLARICASE_ISSUE_URL", raising=False)
    with pytest.raises(RuntimeError, match="requires product"):
        inference.predict(TEXT)


def test_limits_do_not_depend_on_browser_session():
    limit = RateLimiter(2, 60)
    assert limit.allow("client") and limit.allow("client")
    assert not limit.allow("client")


@pytest.fixture
def connected(monkeypatch):
    monkeypatch.setenv("CLARICASE_PRODUCT_URL", "http://product.test")
    monkeypatch.setenv("CLARICASE_ISSUE_URL", "http://issue.test")
    monkeypatch.setenv("CLARICASE_ENV", "development")


def test_product_then_issue_orchestration_and_provenance(connected, monkeypatch):
    calls = []
    def post(url, path, payload):
        calls.append((url, path, payload))
        if "product" in url:
            return {"model_name": "ensemble", "model_version": "v1", "team": "T03",
                    "team_confidence": .9, "top_issues": [], "auto_route": True,
                    "request_id": payload["request_id"], "latency_ms": 1}
        return {"status": "classified", "issue_id": "T03_I004", "candidate_issue_ids": [],
                "evidence": ["charged a late fee"], "reason": "Fee dispute", "team": "T03",
                "team_name": "Credit Card Team", "product": "Credit card", "issue_label": "Fees or interest",
                "review_required": True, "model": "test-llm", "backend": "openai_compat",
                "catalog_version": "original73", "prompt_version": "v1",
                "request_id": payload["request_id"], "latency_ms": 2}
    monkeypatch.setattr(inference, "_post", post)
    result = inference.predict(TEXT + " Email alice@example.com.")
    assert len(calls) == 2 and "alice@example.com" not in calls[1][2]["text"]
    assert calls[1][2]["team"] == "T03"
    assert result["issue_top_k"][0]["issue_id"] == "T03_I004"
    assert result["issue_top_k"][0]["confidence"] is None
    assert result["route"] == "review" and result["model_version"] == "v1"


def test_issue_failure_preserves_team_and_requires_review(connected, monkeypatch):
    def post(url, path, payload):
        if "issue" in url:
            raise httpx.ReadTimeout("timeout")
        return {"model_name": "ensemble", "model_version": "v1", "team": "T03",
                "team_confidence": .9, "top_issues": [{"issue": "T03_I004", "prob": .99}],
                "auto_route": True, "request_id": payload["request_id"], "latency_ms": 1}
    monkeypatch.setattr(inference, "_post", post)
    result = inference.predict(TEXT)
    assert result["predicted_team_id"] == "T03"
    assert result["issue_top_k"] == [] and result["route"] == "review"
    assert result["issue_result"]["status"] == "unavailable"


def test_ui_preserves_draft_when_model_fails(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.setenv("CLARICASE_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.delenv("CLARICASE_PRODUCT_URL", raising=False)
    monkeypatch.delenv("CLARICASE_ISSUE_URL", raising=False)
    store = LocalStore(tmp_path / "test.db")
    path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    with patch("src.app.storage.make_store", return_value=store), \
         patch("src.app.inference.predict", side_effect=RuntimeError("synthetic")), \
         patch("src.improved_model_1.predict.load_model", return_value={}):
        app = AppTest.from_file(str(path)).run()
        app.text_area(key="complaint_text").set_value(TEXT)
        next(b for b in app.button if b.label == "Route").click().run()
        assert not app.exception
        assert app.text_area(key="complaint_text").value == TEXT
        assert any("draft is retained" in e.value for e in app.error)
        app.text_area(key="complaint_text").set_value("too short")
        next(b for b in app.button if b.label == "Route").click().run()
        assert app.text_area(key="complaint_text").value == "too short"
        assert app.warning
    st.cache_resource.clear()


def test_delayed_explanation_cannot_override_review(tmp_path):
    store = LocalStore(tmp_path / "test.db")
    record = build_record(TEXT, PRED)
    store.add(record)
    store.assign(record["tracking_id"], "T06", "Mortgage")
    with pytest.raises(ReviewConflict):
        store.update(record["tracking_id"], {"explanation": {"consumer_summary": "Old card decision"}})
    assert store.get(record["tracking_id"])["explanation"] is None


def test_ui_renders_llm_issue_without_a_fake_probability(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.setenv("CLARICASE_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.delenv("CLARICASE_PRODUCT_URL", raising=False)
    store = LocalStore(tmp_path / "test.db")
    proposed = {**PRED, "issue_top_k": [{"issue_id": "T03_I004", "issue_label": "Credit card :: Fees or interest", "confidence": None}],
                "issue_result": {"status": "classified", "reason": "A fee is disputed.", "evidence": ["late fee"]}}
    path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    with patch("src.app.storage.make_store", return_value=store), \
         patch("src.app.inference.predict", return_value=proposed), \
         patch("src.improved_model_1.predict.load_model", return_value={}):
        app = AppTest.from_file(str(path)).run()
        app.text_area(key="complaint_text").set_value(TEXT)
        next(b for b in app.button if b.label == "Route").click().run()
        assert not app.exception
        assert any("A fee is disputed" in m.value for m in app.markdown)
        row = store.fetch_recent()[0]
        assert row["issue_id"] == "T03_I004"
    st.cache_resource.clear()


def test_excel_duplicate_headers_rejected_before_pandas_mangling():
    from openpyxl import Workbook
    from io import BytesIO
    workbook = Workbook()
    workbook.active.append(["narrative", "narrative"])
    workbook.active.append([TEXT, TEXT])
    stream = BytesIO()
    workbook.save(stream)
    with pytest.raises(bulk.BulkError, match="unique"):
        bulk.read_upload("complaints.xlsx", stream.getvalue())


def test_offline_issue_parsing_and_context_budget():
    from src.agentic_issue_classifier.agents import _coerce_to_valid
    from src.agentic_issue_classifier.llm import GroqBackend, OpenAIBackend
    from src.agentic_issue_classifier.prompts import build_classifier_prompt
    from src.agentic_issue_classifier.config import MAX_COMPLAINT_CHARS
    choices = ["T03_I004", "T03_I005"]
    for parser in [GroqBackend._extract_choice, OpenAIBackend._extract_choice]:
        assert parser(" T03_I004 ", choices) == "T03_I004"
        assert parser("T03_I004 or T03_I005", choices) == ""
        assert parser("not T03_I004", choices) == ""
    assert _coerce_to_valid("not T03_I004", choices) == "UNK"
    with pytest.raises(ValueError, match="context budget"):
        build_classifier_prompt("x" * (MAX_COMPLAINT_CHARS + 1), "T03", [])
