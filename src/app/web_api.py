"""Loopback-only development bridge for the interactive web workspace.

Run with uvicorn src.app.web_api:app --host 127.0.0.1 --port 8100.
This is deliberately not a production authentication or deployment boundary.
"""
from __future__ import annotations

import base64
import binascii
from collections import Counter
from functools import lru_cache
import ipaddress
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, field_validator

from src.app import bulk
from src.app.inference import predict, pipeline_name, retry_issue
from src.app.jobs import BatchRunner, summary
from src.app.pii import mask
from src.app.processing import (PredictionBusy, current_prediction, receipt_lock,
                                retry_saved_issue, run_prediction)
from src.app.security import RateLimiter
from src.app.settings import production, data_directory
from src.app.storage import ReviewConflict, build_record, normalise_tracking_id, workspace_store
from src.app.taxonomy import issue_catalog, team_catalog

ROOT = Path(__file__).resolve().parents[2]
MAX_BODY = 14 * 1024 * 1024


@lru_cache(maxsize=1)
def get_store():
    return workspace_store()


@lru_cache(maxsize=1)
def get_runner():
    return BatchRunner(data_directory() / "web-batches")


def _loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except (ValueError, TypeError):
        return False


class LocalBoundary:
    """Reject remote clients, DNS rebinding and browser cross-origin mutations."""
    def __init__(self, app):
        self.app = app
        self.limiter = RateLimiter(600, 60)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        client = (scope.get("client") or ("",))[0]
        host = urlsplit("http://" + headers.get(b"host", b"").decode()).hostname
        origin = headers.get(b"origin", b"").decode()
        origin_host = urlsplit(origin).hostname if origin else None
        if production():
            return await JSONResponse({"detail": "This development bridge is disabled in production."}, 503)(scope, receive, send)
        if not _loopback(client) or not _loopback(host) or (origin and not _loopback(origin_host)):
            return await JSONResponse({"detail": "Local workspace access only."}, 403)(scope, receive, send)
        if not self.limiter.allow(client):
            return await JSONResponse({"detail": "Too many requests; retry shortly."}, 429)(scope, receive, send)
        body = bytearray()
        while True:
            part = await receive()
            if part["type"] == "http.disconnect":
                return
            body.extend(part.get("body", b""))
            if len(body) > MAX_BODY:
                return await JSONResponse({"detail": "Upload exceeds the 10 MB file limit."}, 413)(scope, receive, send)
            if not part.get("more_body", False):
                break
        delivered = False
        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()
        await self.app(scope, replay, send)


class ComplaintInput(BaseModel):
    text: str = Field(min_length=10, max_length=20000)
    request_id: UUID | None = None

    @field_validator("text")
    @classmethod
    def words(cls, value):
        if len(value.split()) < 5:
            raise ValueError("Describe the complaint in at least five words.")
        return value.strip()


class ReviewInput(BaseModel):
    team_id: str
    issue_id: str
    note: str = Field(default="", max_length=500)
    expected_version: int = Field(ge=0)


class IssueRetryInput(BaseModel):
    expected_version: int = Field(ge=0)


class BatchInput(BaseModel):
    filename: str = Field(max_length=255)
    content_base64: str = Field(max_length=14 * 1024 * 1024)
    text_column: str | None = None
    reference_column: str | None = None
    request_id: UUID | None = None


app = FastAPI(title="ClariCase local workspace", docs_url=None, redoc_url=None)
app.add_middleware(LocalBoundary)
router = APIRouter()


@app.exception_handler(Exception)
async def safe_failure(request: Request, exc: Exception):
    return JSONResponse({"detail": "The service could not finish this request. Please retry."}, 503)


@router.get("/api/health")
def health():
    return {"status": "ok", "mode": "demo" if os.getenv("CLARICASE_ENV") == "demo" else "local development", "pipeline": pipeline_name(),
            "issue_service": bool(os.getenv("CLARICASE_ISSUE_URL")), "storage": get_store().backend}


@router.get("/api/catalog")
def catalog():
    return {"teams": [{"id": key, "name": value} for key, value in team_catalog().items()],
            "issues": [{"id": key, **value} for key, value in issue_catalog().items()]}


@router.post("/api/complaints")
def submit(payload: ComplaintInput):
    text = mask(payload.text)
    tid = "CC-" + (payload.request_id or uuid4()).hex.upper()
    with receipt_lock(tid):
        existing = get_store().get(tid)
        if existing:
            if existing["complaint_text"] != text:
                raise HTTPException(409, "This submission receipt belongs to a different complaint.")
            return {"record": existing, "prediction": current_prediction(existing), "replayed": True}
        try:
            prediction = run_prediction(predict, text)
            record = build_record(text, prediction)
            record["tracking_id"] = tid
            get_store().add(record)
        except PredictionBusy:
            raise HTTPException(429, "Classification is busy; retry shortly.", headers={"Retry-After": "2"}) from None
        except Exception:
            raise HTTPException(503, "Classification or saving is unavailable. Your draft can be retried.") from None
        return {"record": get_store().get(tid), "prediction": prediction, "replayed": False}


@router.post("/api/complaints/{tracking_id}/retry-issue")
def retry_complaint_issue(tracking_id: str, payload: IssueRetryInput):
    try:
        record = retry_saved_issue(get_store(), normalise_tracking_id(tracking_id),
                                   payload.expected_version, retry_issue)
        return {"record": record, "prediction": current_prediction(record), "replayed": False}
    except KeyError:
        raise HTTPException(404, "Complaint not found.") from None
    except ReviewConflict:
        raise HTTPException(409, "The complaint changed or no longer needs an issue retry. Reload the latest decision.") from None
    except PredictionBusy:
        raise HTTPException(429, "Classification is busy; retry shortly.", headers={"Retry-After": "2"}) from None
    except Exception:
        raise HTTPException(503, "Issue retry could not be saved. Reload the complaint before trying again.") from None


@router.get("/api/track/{tracking_id}")
def track(tracking_id: str):
    tid = normalise_tracking_id(tracking_id)
    if len(tid) > 80:
        raise HTTPException(404, "Receipt not found.")
    record = get_store().get(tid)
    if not record:
        raise HTTPException(404, "Receipt not found.")
    return {key: record.get(key) for key in ("tracking_id", "submitted_at", "team_id", "team_name", "status", "issue_id", "issue_label", "issue_status", "reviewed_at")}


@router.get("/api/complaints")
def complaints(status: str | None = None, team: str | None = None, q: str = "",
               offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200)):
    # Independent pending query ensures old unresolved records remain accessible.
    if status == "Under review" and not q:
        rows, total = get_store().pending_page(offset, limit, team)
        return {"items": rows, "total": total, "offset": offset, "limit": limit}
    rows = get_store().fetch_recent()
    rows = [r for r in rows if (not status or r["status"] == status)
            and (not team or r["team_id"] == team)
            and (not q or q.lower() in (r["tracking_id"] + " " + r["complaint_text"] + " " + (r.get("issue_label") or "")).lower())]
    return {"items": rows[offset:offset + limit], "total": len(rows), "offset": offset, "limit": limit,
            "scope": "newest 50000 records"}


@router.get("/api/atlas-activity")
def atlas_activity():
    rows = get_store().activity_rows()
    counts = Counter(r["team_id"] for r in rows)
    pending = Counter(r["team_id"] for r in rows if r["status"] == "Under review")
    return {"teams": [{"id": tid, "count": counts[tid], "pending": pending[tid]}
                      for tid in team_catalog()],
            "scope": "newest 50000 records", "updated_at": datetime.now(timezone.utc).isoformat()}


@router.get("/api/analytics")
def analytics():
    rows = get_store().fetch_recent()
    teams = Counter(r["team_id"] for r in rows)
    statuses = Counter(r["status"] for r in rows)
    _, pending = get_store().pending_page(limit=1)
    scores = [r["confidence"] for r in rows if r["status"] != "Assigned" and r.get("confidence") is not None]
    return {"total": len(rows), "pending": pending, "reviewed": statuses.get("Assigned", 0),
            "automatic": statuses.get("Routed", 0),
            "average_confidence": sum(scores) / len(scores) if scores else None,
            "team_counts": [{"id": tid, "name": name, "count": teams[tid]} for tid, name in team_catalog().items()],
            "status_counts": dict(statuses), "recent": rows[:8], "scope": "newest 50000 records"}


@router.get("/api/complaints/{tracking_id}")
def complaint_detail(tracking_id: str):
    record = get_store().get(normalise_tracking_id(tracking_id))
    if not record:
        raise HTTPException(404, "Complaint not found.")
    return record


@router.post("/api/complaints/{tracking_id}/review")
def review(tracking_id: str, payload: ReviewInput, request: Request):
    teams = team_catalog()
    if payload.team_id not in teams:
        raise HTTPException(422, "Unknown team.")
    try:
        return get_store().assign(normalise_tracking_id(tracking_id), payload.team_id, teams[payload.team_id],
               payload.note, issue_id=payload.issue_id, reviewer=request.scope.get("demo_user", "local workspace reviewer"), expected_version=payload.expected_version)
    except ReviewConflict:
        raise HTTPException(409, "Another review changed this complaint. Reload the latest decision.") from None
    except KeyError:
        raise HTTPException(404, "Complaint not found.") from None
    except ValueError:
        raise HTTPException(422, "The issue must belong to the selected team.") from None


@router.post("/api/batches")
def start_batch(payload: BatchInput):
    try:
        data = base64.b64decode(payload.content_base64, validate=True)
        frame = bulk.read_upload(payload.filename, data)
        text_col = payload.text_column or bulk.guess_text_column(frame)
        ref_col = payload.reference_column or bulk.guess_ref_column(frame, text_col)
        if text_col not in frame.columns or (ref_col and ref_col not in frame.columns):
            raise ValueError("Select valid complaint and reference columns.")
        job_id = (payload.request_id or uuid4()).hex
        runner = get_runner()
        texts = frame[text_col].astype(str).tolist()
        refs = frame[ref_col].astype(str).tolist() if ref_col else None
        # Reject request-id reuse with different content rather than opening an unrelated job.
        try:
            old = runner.read(job_id)
        except FileNotFoundError:
            old = None
        if old and [(r["text"], r["reference"]) for r in old["rows"]] != [(mask(t.strip()), mask(refs[i]) if refs else "") for i, t in enumerate(texts)]:
            raise HTTPException(409, "This batch receipt belongs to a different upload.")
        runner.start(job_id, texts, refs, predict, get_store())
        return {"id": job_id, "total": len(frame), "text_column": text_col, "reference_column": ref_col}
    except (bulk.BulkError, ValueError, binascii.Error) as exc:
        raise HTTPException(422, str(exc) if isinstance(exc, bulk.BulkError) else "The upload or selected columns are invalid.") from None
    except RuntimeError:
        raise HTTPException(429, "The batch queue is busy; retry after a batch finishes.") from None


def _batch(job_id):
    try:
        return get_runner().read(job_id)
    except (ValueError, FileNotFoundError):
        raise HTTPException(404, "Batch receipt not found.") from None


@router.get("/api/batches/{job_id}")
def batch_status(job_id: str):
    state = _batch(job_id)
    return {"id": job_id, "state": state["state"], "completed": state["completed"], **summary(state, get_store())}


@router.post("/api/batches/{job_id}/retry")
def batch_retry(job_id: str):
    _batch(job_id)
    try:
        get_runner().start(job_id, [], None, predict, get_store(), retry_issue_fn=retry_issue)
    except RuntimeError:
        raise HTTPException(429, "The batch queue is busy; retry shortly.") from None
    return {"id": job_id}


@router.get("/api/batches/{job_id}/export")
def batch_export(job_id: str):
    state = _batch(job_id)
    results = summary(state, get_store())["results"]
    return Response(bulk.export_csv(results), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="claricase-results.csv"'})


app.include_router(router)
