import test from "node:test";
import assert from "node:assert/strict";
import { createOverviewResource } from "./workspaceOverview.js";

test("hover and opening share a request and reuse the recent snapshot", async () => {
  let calls = 0;
  const data = { total: 547 };
  const resource = createOverviewResource(async () => {
    calls++;
    return data;
  });
  const hover = resource.load(0);
  assert.equal(resource.load(0), hover);
  await hover;
  assert.equal(await resource.load(0), data);
  assert.equal(calls, 1);
});

test("expired snapshots remain readable while refreshing, including on failure", async () => {
  let now = 0,
    calls = 0;
  const resource = createOverviewResource(
    async () => {
      if (++calls > 1) throw new Error("offline");
      return { total: 547 };
    },
    () => now,
  );
  await resource.load(0);
  now = 30001;
  const refresh = resource.load(0);
  assert.equal(resource.read(0).data.total, 547);
  await assert.rejects(refresh, /offline/);
  assert.equal(resource.read(0).data.total, 547);
  assert.equal(calls, 2);
});

test("a saved case invalidates counts and an older response cannot overwrite them", async () => {
  const responses = [];
  const resource = createOverviewResource(
    () => new Promise((resolve) => responses.push(resolve)),
  );
  const old = resource.load(0);
  await Promise.resolve();
  const fresh = resource.load(1);
  await Promise.resolve();
  responses[1]({ total: 548 });
  await fresh;
  responses[0]({ total: 547 });
  await old;
  assert.equal(resource.read(1).data.total, 548);
  assert.equal(resource.read(0), null);
});

test("an explicit retry refreshes a recent snapshot", async () => {
  let count = 0;
  const resource = createOverviewResource(async () => ({ total: ++count }));
  await resource.load(0);
  assert.equal((await resource.load(0, true)).total, 2);
});
