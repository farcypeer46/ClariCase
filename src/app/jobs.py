"""Resumable local batch worker. Checkpoint every row; never repeat a saved receipt.

The job directory must be a persistent, private disk in production. Run one app
instance per job directory. Remote multi-instance workers need a shared queue.
"""
import hashlib
import fcntl
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime, timezone

from src.app.bulk import MIN_WORDS, MAX_ROWS, MAX_TEXT_CHARS, issue_name
from src.app.pii import mask
from src.app.processing import issue_retryable, retry_saved_issue, run_prediction
from src.app.storage import ReviewConflict, build_record


def current_outcome(result, record):
    return {**result, "tracking_id": record["tracking_id"], "team": record["team_name"],
            "issue": issue_name(record.get("issue_label") or ""),
            "confidence": None if record["status"] == "Assigned" else record["confidence"],
            "status": record["status"], "issue_status": record.get("issue_status"),
            "error": "issue_unavailable" if record.get("issue_status") == "unavailable" else ""}


class BatchRunner:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="complaint-batch")
        self.lock = threading.Lock()
        self.futures = {}

    def _path(self, job_id):
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise ValueError("Invalid batch receipt")
        return self.directory / (job_id + ".json")

    def read(self, job_id):
        return json.loads(self._path(job_id).read_text())

    def _write(self, state):
        path = self._path(state["id"])
        temp = path.with_suffix(".tmp")
        with open(temp, "w", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600)) as f:
            json.dump(state, f)
        os.replace(temp, path)

    def start(self, job_id, texts, refs, predict_fn, store, *, retry_issue_fn=None):
        with self.lock:
            future = self.futures.get(job_id)
            if future and not future.done():
                return
            if sum(not f.done() for f in self.futures.values()) >= 4:
                raise RuntimeError("Batch queue is full; try again after a batch finishes")
            self.futures = {k: f for k, f in self.futures.items() if not f.done()}
            if not self._path(job_id).exists():
                if not 0 < len(texts) <= MAX_ROWS:
                    raise ValueError("Invalid batch size")
                if sum(len(str(t)) for t in texts) > 10 * 1024 * 1024:
                    raise ValueError("Batch text exceeds 10 MB")
                state = {"id": job_id, "started_at": datetime.now(timezone.utc).isoformat(),
                         "state": "queued", "total": len(texts), "completed": 0,
                         "rows": [{"text": mask(str(t).strip()), "reference": mask(str(refs[i])) if refs else "",
                                   "result": None, "record": None} for i, t in enumerate(texts)]}
            else:
                state = self.read(job_id)
                state["state"] = "queued"
            # Publish the new state before returning the retry receipt. Otherwise
            # a fast poll may see the old "complete" and never watch the retry.
            self._write(state)
            self.futures[job_id] = self.pool.submit(self._run, job_id, predict_fn, store, retry_issue_fn)

    def _run(self, job_id, predict_fn, store, retry_issue_fn=None):
        lock_path = self._path(job_id).with_suffix(".lock")
        with open(lock_path, "w", opener=lambda p, f: os.open(p, f, 0o600)) as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            self._run_locked(job_id, predict_fn, store, retry_issue_fn)

    def _run_locked(self, job_id, predict_fn, store, retry_issue_fn=None):
        state = self.read(job_id)
        state["state"] = "running"
        self._write(state)
        try:
            for i, row in enumerate(state["rows"]):
                previous = row["result"]
                tid = "CC-" + hashlib.sha256(f"{job_id}:{i}".encode()).hexdigest()[:32].upper()
                if previous and previous["status"] not in ("Failed", "Not saved"):
                    saved = store.get(tid) if retry_issue_fn else None
                    if not saved or not issue_retryable(saved):
                        continue
                text = row["text"]
                result = {"row": i + 1, "reference": row["reference"], "tracking_id": "",
                          "team": "", "issue": "", "confidence": None,
                          "complaint": text[:140], "status": "Failed", "error": "prediction_failed"}
                if len(text.split()) < MIN_WORDS or len(text) > MAX_TEXT_CHARS:
                    result.update(status="Skipped", error="invalid_length")
                else:
                    try:
                        saved = store.get(tid)
                        record = saved or row["record"]
                        if record is None:
                            record = build_record(text, run_prediction(predict_fn, text, wait=True))
                            record["tracking_id"] = tid
                            row["record"] = record
                            self._write(state)
                        result.update(team=record["team_name"], issue=issue_name(record.get("issue_label") or ""),
                                      confidence=None if record["status"] == "Assigned" else record["confidence"], status="Not saved", error="save_failed")
                        if saved is None:
                            store.add(record)
                        # Only explicit retries revisit a saved unavailable issue.
                        # Do not run a second call on a newly predicted row.
                        if retry_issue_fn and saved and issue_retryable(saved):
                            try:
                                record = retry_saved_issue(store, tid, int(saved.get("version") or 0),
                                                           retry_issue_fn, wait=True)
                            except ReviewConflict:
                                record = store.get(tid)  # Preserve a concurrent human decision.
                        result = current_outcome(result, store.get(tid) or record)
                    except Exception:
                        # Never persist provider exception text or credentials.
                        pass
                row["result"] = result
                state["completed"] = sum(r["result"] is not None for r in state["rows"])
                self._write(state)
            state["state"] = "complete"
        except Exception:
            state["state"] = "interrupted"
        finally:
            self._write(state)


def summary(state, store=None):
    results = [dict(r["result"]) for r in state["rows"] if r["result"] is not None]
    if store is not None:
        records = store.batch_outcomes(r["tracking_id"] for r in results if r.get("tracking_id"))
        results = [current_outcome(r, records[r["tracking_id"]])
                   if r.get("tracking_id") in records else r for r in results]
    return {"results": results, "skipped": [r for r in results if r["status"] == "Skipped"],
            "not_saved": sum(r["status"] == "Not saved" for r in results),
            "total": state["total"], "elapsed": 0,
            "complete": state["state"] == "complete"}
