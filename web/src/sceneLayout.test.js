import test from "node:test";
import assert from "node:assert/strict";
import { placeAtlasLabel, planAtlasLabels } from "./sceneLayout.js";

const base = {
  x: 400,
  y: 400,
  offsetX: 120,
  offsetY: 0,
  labelWidth: 150,
  labelHeight: 44,
  crystalHalfWidth: 30,
  crystalHalfHeight: 30,
  bounds: { left: 12, right: 788, top: 110, bottom: 800 },
};
test("leaves a fitting desktop caption at its exact projected position", () => {
  assert.deepEqual(placeAtlasLabel(base), { x: 520, y: 400 });
});
test("moves clipped captions beside the artwork without covering it", () => {
  const p = placeAtlasLabel({ ...base, x: 740 });
  assert.ok(p.x + 75 <= 788 && p.x - 75 >= 12);
  assert.ok(p.y - 22 >= 434 || p.y + 22 <= 366);
});
test("mobile caption clears the heading and keeps its crystal visible", () => {
  const p = placeAtlasLabel({
    ...base,
    x: 188,
    y: 285,
    offsetX: 0,
    offsetY: -53,
    labelWidth: 114,
    labelHeight: 42,
    bounds: { left: 12, right: 363, top: 96, bottom: 734 },
    obstacles: [{ left: 24, top: 110, right: 274, bottom: 244 }],
  });
  assert.ok(p.y - 21 >= 244 || p.x - 57 >= 274 || p.x + 57 <= 24);
  assert.ok(
    p.y - 21 >= 319 || p.y + 21 <= 251 || p.x - 57 >= 222 || p.x + 57 <= 154,
  );
});
test("all output rectangles remain inside their available bounds", () => {
  for (const x of [-30, 0, 50, 180, 370, 410]) {
    const p = placeAtlasLabel({
      ...base,
      x,
      bounds: { left: 12, right: 378, top: 100, bottom: 740 },
    });
    assert.ok(p.x - 75 >= 12 && p.x + 75 <= 378);
    assert.ok(p.y - 22 >= 100 && p.y + 22 <= 740);
  }
});

test("a retained atlas plan follows each object without changing caption sides", () => {
  const items = [
    { ...base, visible: true },
    { ...base, x: 620, y: 550, offsetX: 0, offsetY: 70, visible: true },
  ];
  const offsets = planAtlasLabels(items, base.bounds);
  for (const shift of [-100, -40, 0, 50]) {
    const positions = items.map((item, i) => ({
      x: item.x + shift + offsets[i].x,
      y: item.y + shift + offsets[i].y,
    }));
    positions.forEach((position, i) => {
      assert.equal(position.x - (items[i].x + shift), offsets[i].x);
      assert.equal(position.y - (items[i].y + shift), offsets[i].y);
    });
  }
  const withCounts = items.map((item) => ({
    ...item,
    count: 1200,
    pending: 93,
  }));
  assert.deepEqual(planAtlasLabels(withCounts, base.bounds), offsets);
});

test("atlas captions clear other objects and previously placed captions", () => {
  const items = [
    { ...base, visible: true },
    { ...base, x: 520, visible: true },
    { ...base, x: 600, y: 200, visible: false },
  ];
  const offsets = planAtlasLabels(items, base.bounds);
  const rects = offsets.slice(0, 2).map((offset, i) => ({
    left: items[i].x + offset.x - 75,
    right: items[i].x + offset.x + 75,
    top: items[i].y + offset.y - 22,
    bottom: items[i].y + offset.y + 22,
  }));
  const overlaps = (a, b) =>
    a.left < b.right &&
    a.right > b.left &&
    a.top < b.bottom &&
    a.bottom > b.top;
  assert.equal(overlaps(rects[0], rects[1]), false);
  for (const rect of rects)
    for (const item of items) {
      assert.equal(
        overlaps(rect, {
          left: item.x - 30,
          right: item.x + 30,
          top: item.y - 30,
          bottom: item.y + 30,
        }),
        false,
      );
    }
  assert.equal(offsets[2], null);
});
