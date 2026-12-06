from src.app.jobs import BatchRunner, summary
from src.app.storage import LocalStore

TEXT = "My credit card was charged a late fee."
PRED = {"predicted_team_id": "T03", "predicted_team_name": "Card", "confidence": .8,
        "route": "review", "issue_top_k": [{"issue_id": "T03_I004", "issue_label": "Fees"}]}


def test_batch_resume_retries_only_failed_and_keeps_saved_decisions(tmp_path):
    store = LocalStore(tmp_path / "data.db")
    runner = BatchRunner(tmp_path / "jobs")
    calls = []
    def predict(text):
        calls.append(text)
        if "second" in text:
            raise RuntimeError("private error")
        return PRED
    job = "a" * 32
    runner.start(job, [TEXT, TEXT + " second", "short"], None, predict, store)
    runner.futures[job].result(timeout=10)
    first = runner.read(job)
    assert [r["result"]["status"] for r in first["rows"]] == ["Under review", "Failed", "Skipped"]
    tid = first["rows"][0]["result"]["tracking_id"]
    store.assign(tid, "T06", "Mortgage")
    # A new worker simulates a server restart, reading the durable checkpoint.
    restarted = BatchRunner(tmp_path / "jobs")
    retry_calls = []
    def succeeds(text):
        retry_calls.append(text)
        return PRED
    restarted.start(job, [], None, succeeds, store)
    restarted.futures[job].result(timeout=10)
    assert len(retry_calls) == 1 and "second" in retry_calls[0]
    assert len(store.fetch_recent()) == 2 and store.get(tid)["team_id"] == "T06"
    state = restarted.read(job)
    assert len(summary(state)["results"]) == state["total"] == 3
    assert "private error" not in str(state)
    assert (tmp_path / "jobs" / (job + ".json")).stat().st_mode & 0o077 == 0
    runner.pool.shutdown()
    restarted.pool.shutdown()


def test_save_retry_does_not_repeat_inference(tmp_path):
    store = LocalStore(tmp_path / "data.db")
    runner = BatchRunner(tmp_path / "jobs")
    original = store.add
    store.add = lambda _: (_ for _ in ()).throw(RuntimeError("database down"))
    calls = []
    def predict(text):
        calls.append(text)
        return PRED
    job = "b" * 32
    runner.start(job, [TEXT], None, predict, store)
    runner.futures[job].result(timeout=10)
    assert runner.read(job)["rows"][0]["result"]["status"] == "Not saved"
    store.add = original
    runner.start(job, [], None, predict, store)
    runner.futures[job].result(timeout=10)
    assert len(calls) == 1 and len(store.fetch_recent()) == 1
    runner.pool.shutdown()
