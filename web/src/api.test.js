import assert from "node:assert/strict";
import { test } from "node:test";
import {
  api,
  ApiError,
  validateCatalog,
  validateComplaintResponse,
  validateHealth,
} from "./api.js";

const response = (data, status = 200) =>
  new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json" },
  });
const record = {
  tracking_id: "CC-SYNTHETIC",
  team_id: "T03",
  team_name: "Credit Card Team",
  status: "Routed",
  confidence: 0.91,
  issue_id: "T03_I004",
  issue_label: "Credit card :: Fees or interest",
};
function waitForAbort(_url, { signal }) {
  return new Promise((_resolve, reject) => {
    if (signal.aborted) reject(new DOMException("Aborted", "AbortError"));
    else
      signal.addEventListener(
        "abort",
        () => reject(new DOMException("Aborted", "AbortError")),
        { once: true },
      );
  });
}

test("downloads fresh server CSV and still reports export errors", async (t) => {
  let path;
  t.mock.method(globalThis, "fetch", async (url) => {
    path = url;
    return new Response("team,issue\nMortgage,Reviewed issue\n", {
      headers: { "Content-Type": "text/csv" },
    });
  });
  const blob = await api("/batches/example/export", undefined, {
    responseType: "blob",
  });
  assert.equal(path, "/api/batches/example/export");
  assert.match(await blob.text(), /Mortgage,Reviewed issue/);
  t.mock.method(globalThis, "fetch", async () =>
    response({ detail: "Batch receipt not found." }, 404),
  );
  await assert.rejects(
    api("/batches/missing/export", undefined, { responseType: "blob" }),
    { status: 404 },
  );
});

test("rejects HTTP 200 non-JSON rather than returning a fake success object", async (t) => {
  t.mock.method(
    globalThis,
    "fetch",
    async () => new Response("<html>Service unavailable</html>"),
  );
  await assert.rejects(
    api("/catalog"),
    (error) => error instanceof ApiError && error.code === "invalid_response",
  );
});

test("rejects missing catalog fields and unknown issue-to-team links", async (t) => {
  t.mock.method(globalThis, "fetch", async () => response({}));
  await assert.rejects(
    api("/catalog", undefined, { validate: validateCatalog }),
    { code: "invalid_response" },
  );
  const good = {
    teams: [{ id: "T03", name: "Credit cards" }],
    issues: [{ id: "T03_I004", team_id: "T03", label: "Fees or interest" }],
  };
  assert.equal(validateCatalog(good), true);
  assert.equal(
    validateCatalog({
      ...good,
      issues: [{ ...good.issues[0], team_id: "T99" }],
    }),
    false,
  );
  assert.equal(
    validateCatalog({ ...good, teams: [...good.teams, good.teams[0]] }),
    false,
  );
});

test("requires a healthy named pipeline and a complete complaint record", async (t) => {
  assert.equal(validateHealth({ status: "ok", pipeline: "Local SVM" }), true);
  assert.equal(
    validateHealth({ status: "unavailable", pipeline: "Local SVM" }),
    false,
  );
  t.mock.method(globalThis, "fetch", async () => response({ record: null }));
  await assert.rejects(
    api(
      "/complaints",
      { text: "Synthetic complaint text" },
      { validate: validateComplaintResponse },
    ),
    { code: "invalid_response" },
  );
  assert.equal(validateComplaintResponse({ record }), true);
  assert.equal(
    validateComplaintResponse({ record: { ...record, confidence: NaN } }),
    false,
  );
  assert.equal(
    validateComplaintResponse({ record: { ...record, team_name: {} } }),
    false,
  );
});

test("accepts LLM issues with null confidence while validating displayed alternatives", () => {
  const prediction = {
    top_k: [{ team_id: "T03", confidence: 0.91 }],
    issue_top_k: [
      {
        issue_id: "T03_I004",
        confidence: null,
        issue_label: "Fees or interest",
      },
    ],
    issue_result: { reason: "An unexpected fee", evidence: ["Charged a fee"] },
  };
  assert.equal(validateComplaintResponse({ record, prediction }), true);
  assert.equal(
    validateComplaintResponse({
      record,
      prediction: { ...prediction, top_k: {} },
    }),
    false,
  );
  assert.equal(
    validateComplaintResponse({
      record,
      prediction: { ...prediction, issue_result: { evidence: [{}] } },
    }),
    false,
  );
});

test("preserves HTTP status and conflict details for review recovery", async (t) => {
  const data = { detail: "Another review changed this complaint." };
  t.mock.method(globalThis, "fetch", async () => response(data, 409));
  await assert.rejects(api("/complaints/CC-SYNTHETIC/review", {}), (error) => {
    assert.equal(error.status, 409);
    assert.equal(error.code, "http");
    assert.deepEqual(error.data, data);
    assert.equal(error.message, data.detail);
    return true;
  });
});

test("aborts a stalled request after its deadline", async (t) => {
  t.mock.method(globalThis, "fetch", waitForAbort);
  await assert.rejects(api("/complaints", {}, { timeoutMs: 10 }), {
    code: "timeout",
  });
});

test("caller cancellation is distinct from a timeout", async (t) => {
  t.mock.method(globalThis, "fetch", waitForAbort);
  const controller = new AbortController();
  const pending = api("/catalog", undefined, { signal: controller.signal });
  controller.abort();
  await assert.rejects(pending, { code: "aborted" });
});

test("does not start a request whose caller already canceled", async (t) => {
  const fetch = t.mock.method(globalThis, "fetch", async () => response({}));
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(
    api("/catalog", undefined, { signal: controller.signal }),
    { code: "aborted" },
  );
  assert.equal(fetch.mock.callCount(), 0);
});

test("deadline also covers stalled response-body reading", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, options) => ({
    ok: true,
    status: 200,
    json: () => waitForAbort(url, options),
  }));
  await assert.rejects(api("/catalog", undefined, { timeoutMs: 10 }), {
    code: "timeout",
  });
});

test("retries preserve the caller's request ID and never auto-submit twice", async (t) => {
  let calls = 0;
  const bodies = [];
  t.mock.method(globalThis, "fetch", async (_url, options) => {
    bodies.push(JSON.parse(options.body));
    if (++calls === 1) throw new TypeError("Connection lost");
    return response({ record });
  });
  const body = { text: "Synthetic complaint", request_id: "stable-request-id" };
  await assert.rejects(api("/complaints", body), { code: "network" });
  assert.equal(calls, 1);
  await api("/complaints", body, { validate: validateComplaintResponse });
  assert.deepEqual(bodies, [body, body]);
});
