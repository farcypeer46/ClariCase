"""Bounded inference and receipt-scoped coordination for the single app worker."""
from contextlib import contextmanager
import threading

from src.app.storage import ReviewConflict


class PredictionBusy(RuntimeError):
    pass


_prediction_slots = threading.BoundedSemaphore(2)
_receipt_guard = threading.Lock()
_receipt_locks = {}


@contextmanager
def receipt_lock(tracking_id):
    # Count waiters as well as owners so a lock cannot be replaced while in use.
    with _receipt_guard:
        entry = _receipt_locks.setdefault(tracking_id, [threading.Lock(), 0])
        entry[1] += 1
    try:
        with entry[0]:
            yield
    finally:
        with _receipt_guard:
            entry[1] -= 1
            if entry[1] == 0:
                del _receipt_locks[tracking_id]


def run_prediction(fn, *args, wait=False):
    # Interactive requests fail promptly when busy; background batches can wait.
    if not _prediction_slots.acquire(blocking=wait):
        raise PredictionBusy("Classification is busy; retry shortly.")
    try:
        return fn(*args)
    finally:
        _prediction_slots.release()


def current_prediction(record):
    metadata = record.get("prediction_metadata") or {}
    return metadata.get("latest_prediction") or metadata.get("original_prediction") or {}


def issue_retryable(record):
    return record.get("issue_status") == "unavailable" and record.get("status") != "Assigned"


def retry_saved_issue(store, tracking_id, expected_version, retry_fn, *, wait=False):
    with receipt_lock(tracking_id):
        record = store.get(tracking_id)
        if record is None:
            raise KeyError(tracking_id)
        if int(record.get("version") or 0) != expected_version or not issue_retryable(record):
            raise ReviewConflict("This complaint changed or no longer needs an issue retry.")
        prediction = run_prediction(retry_fn, record["complaint_text"], current_prediction(record), wait=wait)
        # A human may have reviewed the case during inference. The store checks
        # the version again atomically before saving, without holding a DB lock.
        return store.save_issue_retry(tracking_id, prediction, expected_version)
