import test from "node:test";
import assert from "node:assert/strict";
import {
  CLOSE_UP_CACHE_BYTES,
  sheetBytes,
  sheetEvictions,
  sceneViewport,
} from "./sceneResources.js";

const large = (id, lastUsed) => ({
  id,
  lastUsed,
  size: "lg",
  bytes: sheetBytes(3840, 3840),
});

test("accounts for both decoded pixels and mipmapped GPU storage", () => {
  assert.ok(Math.abs(sheetBytes(3840, 3840) / 1024 ** 2 - 131.25) < 0.01);
});

test("retires least recently used close-ups before their timeout when over budget", () => {
  const entries = [large("old", 10), large("recent", 11), large("visible", 12)];
  assert.deepEqual(
    sheetEvictions(entries, { now: 12, pinned: new Set([entries[2]]) }),
    [entries[0]],
  );
});

test("never retires visible, fading, or incoming artwork under memory pressure", () => {
  const entries = [
    large("visible", 0),
    large("fading", 1),
    large("incoming", 2),
  ];
  assert.deepEqual(
    sheetEvictions(entries, { now: 100, pinned: new Set(entries), budget: 1 }),
    [],
  );
  assert.deepEqual(
    sheetEvictions(entries, { now: 101, pinned: new Set(entries.slice(1)) }),
    [entries[0]],
  );
});

test("paused-scene retirement expires unused close-ups but keeps atlas sheets", () => {
  const small = { ...large("atlas", 0), size: "sm" };
  const old = large("unused", 0);
  const current = large("paused-visible", 0);
  assert.deepEqual(
    sheetEvictions([small, old, current], {
      now: 21,
      pinned: new Set([current]),
    }),
    [old],
  );
});

test("a hundred rapid team changes do not grow the inactive cache without bound", () => {
  let entries = [];
  for (let i = 0; i < 100; i++) {
    const active = large(`team-${i}`, i * 0.1);
    entries.push(active);
    const retired = new Set(
      sheetEvictions(entries, { now: i * 0.1, pinned: new Set([active]) }),
    );
    entries = entries.filter((entry) => !retired.has(entry));
    assert.ok(entries.includes(active));
    assert.ok(
      entries.reduce((sum, entry) => sum + entry.bytes, 0) <=
        CLOSE_UP_CACHE_BYTES,
    );
  }
});

test("desktop keeps bloom, all particles, and Retina resolution after narrow-window fallback", () => {
  const settings = sceneViewport({
    width: 1440,
    height: 900,
    devicePixelRatio: 2,
    mobileQualityReduced: true,
  });
  assert.deepEqual(settings, {
    width: 1440,
    height: 900,
    pixelRatio: 2,
    particles: 24000,
    bloom: true,
  });
});

test("monitor pixel density updates independently of the window dimensions", () => {
  const screen = { width: 1920, height: 1080 };
  assert.equal(sceneViewport({ ...screen, devicePixelRatio: 1 }).pixelRatio, 1);
  assert.equal(sceneViewport({ ...screen, devicePixelRatio: 2 }).pixelRatio, 2);
  assert.equal(sceneViewport({ ...screen, devicePixelRatio: 3 }).pixelRatio, 2);
  assert.equal(sceneViewport({ width: 0, height: 0 }).height, 1);
});
