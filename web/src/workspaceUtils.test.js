import test from "node:test";
import assert from "node:assert/strict";
import {
  clampPageOffset,
  isBatchStatus,
  isQueuePage,
  parseCsvHeader,
  readCsvHeader,
  startBatchPolling,
} from "./workspaceUtils.js";

test("queue returns to the last existing page after its final case is reviewed", () => {
  assert.equal(clampPageOffset(30, 31), 30);
  assert.equal(clampPageOffset(30, 30), 0);
  assert.equal(clampPageOffset(60, 60), 30);
  assert.equal(clampPageOffset(30, 0), 0);
  assert.equal(clampPageOffset(0, 100), 0);
});

test("CSV headers preserve commas, embedded newlines and escaped quotes", () => {
  assert.deepEqual(
    parseCsvHeader(
      '\uFEFF"complaint ""text""","case,reference","multi\nline"\r\nignored,row,data',
    ),
    ['complaint "text"', "case,reference", "multi\nline"],
  );
  assert.deepEqual(parseCsvHeader(" narrative ,reference\ntext,id"), [
    "narrative",
    "reference",
  ]);
  assert.deepEqual(parseCsvHeader("narrative,,reference\ntext,,id"), [
    "narrative",
    "Unnamed: 1",
    "reference",
  ]);
});

test("CSV prefix reads wait for the complete first record", () => {
  assert.equal(parseCsvHeader('"complaint "', false), null);
  assert.equal(parseCsvHeader('"complaint ""text""",reference', false), null);
  assert.deepEqual(parseCsvHeader('"complaint ""text""",reference\n', false), [
    'complaint "text"',
    "reference",
  ]);
  assert.deepEqual(parseCsvHeader('"complaint"', true), ["complaint"]);
});

test("CSV rejects ambiguous headers and broken quoting with actionable errors", () => {
  assert.throws(() => parseCsvHeader("Narrative, narrative\n"), /unique/);
  assert.throws(() => parseCsvHeader('"narrative'), /unclosed quotation/);
  assert.throws(() => parseCsvHeader('"narrative"x,ref\n'), /invalid quoted/);
  assert.throws(() => parseCsvHeader(""), /empty/);
});

test("CSV reader grows its prefix to include a long quoted header", async () => {
  const longName = "n".repeat(16381) + '"x';
  const file = new Blob([
    '"' + longName.replaceAll('"', '""') + '",reference\ncomplaint,ref',
  ]);
  assert.deepEqual(await readCsvHeader(file), [longName, "reference"]);
  await assert.rejects(readCsvHeader(new Blob([])), /empty/);
});

test("workspace validators reject cross-receipt data and unusable rows", () => {
  const status = {
    id: "new",
    state: "running",
    total: 1,
    completed: 0,
    results: [],
  };
  assert.equal(isBatchStatus(status, "new"), true);
  assert.equal(isBatchStatus(status, "old"), false);
  assert.equal(isBatchStatus({ ...status, completed: 2 }, "new"), false);
  assert.equal(isBatchStatus({ ...status, results: [null] }, "new"), false);
  assert.equal(
    isQueuePage({ total: 0, items: [], scope: "newest 50000 records" }),
    true,
  );
  assert.equal(
    isQueuePage({ total: 1, items: [{ tracking_id: "one" }] }),
    false,
  );
  assert.equal(isQueuePage({ total: 0, items: [], scope: {} }), false);
});

const flush = () => new Promise((resolve) => setImmediate(resolve));

function pollingHarness(load) {
  const timers = [],
    data = [],
    errors = [];
  let completions = 0;
  const stop = startBatchPolling({
    load,
    onData: (value) => data.push(value),
    onError: (error, retry) => errors.push({ error, ...retry }),
    onComplete: () => completions++,
    setTimer: (fn, delay) => {
      const timer = { fn, delay, cleared: false };
      timers.push(timer);
      return timer;
    },
    clearTimer: (timer) => {
      if (timer) timer.cleared = true;
    },
  });
  return { stop, timers, data, errors, completions: () => completions };
}

test("switching batches cancels the old read and ignores its late result", async () => {
  let finish, signal;
  const h = pollingHarness((requestSignal) => {
    signal = requestSignal;
    return new Promise((resolve) => {
      finish = resolve;
    });
  });
  h.stop();
  assert.equal(signal.aborted, true);
  finish({ id: "old", state: "complete" });
  await flush();
  assert.equal(h.data.length, 0);
  assert.equal(h.errors.length, 0);
  assert.equal(h.completions(), 0);
  assert.equal(h.timers.length, 0);
});

test("temporary polling failures retry with backoff and recover without duplicate completion", async () => {
  let calls = 0;
  const h = pollingHarness(async () => {
    if (++calls < 3)
      throw Object.assign(new Error("Unavailable"), { status: 503 });
    return { state: "complete" };
  });
  await flush();
  assert.equal(h.timers[0].delay, 1000);
  await h.timers[0].fn();
  assert.equal(h.timers[1].delay, 2000);
  await h.timers[1].fn();
  assert.equal(h.data.length, 1);
  assert.equal(h.completions(), 1);
  assert.equal(h.timers.length, 2);
  h.stop();
});

test("poll retries stop after three attempts so a persistent failure stays actionable", async () => {
  const h = pollingHarness(async () => {
    throw Object.assign(new Error("Offline"), { code: "network", status: 0 });
  });
  await flush();
  for (let index = 0; index < 3; index++) await h.timers[index].fn();
  assert.deepEqual(
    h.timers.map((timer) => timer.delay),
    [1000, 2000, 4000],
  );
  assert.equal(h.errors.length, 4);
  assert.equal(h.errors.at(-1).retrying, false);
  h.stop();
});

test("invalid receipts and malformed replies do not enter automatic retry loops", async () => {
  for (const properties of [
    { code: "http", status: 404 },
    { code: "invalid_response", status: 200 },
  ]) {
    const h = pollingHarness(async () => {
      throw Object.assign(new Error("Invalid"), properties);
    });
    await flush();
    assert.equal(h.timers.length, 0);
    assert.equal(h.errors[0].retrying, false);
    h.stop();
  }
});

test("interrupted batches wait for explicit retry; leaving cancels scheduled polling", async () => {
  const interrupted = pollingHarness(async () => ({ state: "interrupted" }));
  await flush();
  assert.equal(interrupted.timers.length, 0);
  assert.equal(interrupted.completions(), 0);
  interrupted.stop();
  const running = pollingHarness(async () => ({ state: "running" }));
  await flush();
  assert.equal(running.timers[0].delay, 2000);
  running.stop();
  assert.equal(running.timers[0].cleared, true);
});
