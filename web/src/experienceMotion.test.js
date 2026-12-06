import test from "node:test";
import assert from "node:assert/strict";
import {
  smoothJourney,
  atlasActivity,
  validateAtlasActivity,
} from "./experienceMotion.js";

test("camera travel is monotone, bounded, and settles at both endpoints", () => {
  assert.equal(smoothJourney(-1), 0);
  assert.equal(smoothJourney(2), 1);
  let previous = 0;
  for (let i = 0; i <= 100; i++) {
    const t = smoothJourney(i / 100);
    assert.ok(t >= previous && t <= 1);
    previous = t;
  }
  assert.ok(smoothJourney(0.001) < 1e-7);
  assert.ok(1 - smoothJourney(0.999) < 1e-7);
});
test("atlas volumes stay bounded and zero pending cases create no sparks", () => {
  for (const n of [0, 1, 100, 10000, 50000]) {
    const v = atlasActivity(n, n, 50000);
    assert.ok(v.scale >= 0.9 && v.scale <= 1.13);
    assert.ok(v.sparks <= 24);
  }
  assert.equal(atlasActivity(0, 0, 0).sparks, 0);
  assert.equal(atlasActivity(0, 0, 0).scale, 1);
});
test("live activity rejects impossible counts and malformed payloads", () => {
  const good = {
    teams: [{ id: "T03", count: 12, pending: 2 }],
    scope: "newest 50000 records",
    updated_at: "2026-12-05T00:00:00Z",
  };
  assert.equal(validateAtlasActivity(good), true);
  for (const item of [
    { id: "T03", count: 2, pending: 4 },
    { id: "T03", count: -1, pending: 0 },
    { id: "T03", count: 2.1, pending: 0 },
  ])
    assert.equal(validateAtlasActivity({ ...good, teams: [item] }), false);
  assert.ok(!validateAtlasActivity(null));
});
