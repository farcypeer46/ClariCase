// Keep projected captions readable without changing any artwork or camera scale.
// Compute this plan from the final camera/object positions, then retain its
// offsets through the journey. Transient camera frames must not choose sides.
export function planAtlasLabels(items, bounds, obstacles = []) {
  const placed = [];
  const objectBoxes = items.map((item) => ({
    left: item.x - item.crystalHalfWidth,
    right: item.x + item.crystalHalfWidth,
    top: item.y - item.crystalHalfHeight,
    bottom: item.y + item.crystalHalfHeight,
  }));
  // Place the destinations constrained by headings/controls first. Otherwise
  // an easy caption can consume their only nearby gap and strand the last one
  // on the opposite side of the scene.
  const constraint = (item) => {
    const box = {
      left: item.x + item.offsetX - item.labelWidth / 2,
      right: item.x + item.offsetX + item.labelWidth / 2,
      top: item.y + item.offsetY - item.labelHeight / 2,
      bottom: item.y + item.offsetY + item.labelHeight / 2,
    };
    return obstacles.reduce(
      (sum, obstacle) =>
        sum +
        Math.max(
          0,
          Math.min(box.right, obstacle.right) -
            Math.max(box.left, obstacle.left),
        ) *
          Math.max(
            0,
            Math.min(box.bottom, obstacle.bottom) -
              Math.max(box.top, obstacle.top),
          ),
      0,
    );
  };
  const order = items
    .map((item, index) => ({ item, index, constraint: constraint(item) }))
    .sort((a, b) => b.constraint - a.constraint || a.index - b.index);
  const plan = items.map(() => null);
  for (const { item, index } of order) {
    if (!item.visible) continue;
    const caption = placeAtlasLabel({
      ...item,
      bounds,
      obstacles: [
        ...obstacles,
        ...placed,
        ...objectBoxes.filter((_, i) => i !== index),
      ],
    });
    placed.push({
      left: caption.x - item.labelWidth / 2,
      right: caption.x + item.labelWidth / 2,
      top: caption.y - item.labelHeight / 2,
      bottom: caption.y + item.labelHeight / 2,
    });
    plan[index] = { x: caption.x - item.x, y: caption.y - item.y };
  }
  return plan;
}

export function placeAtlasLabel({
  x,
  y,
  offsetX,
  offsetY,
  labelWidth,
  labelHeight,
  crystalHalfWidth,
  crystalHalfHeight,
  bounds,
  obstacles = [],
}) {
  const hw = labelWidth / 2,
    hh = labelHeight / 2,
    gap = 10;
  const clamp = (value, lo, hi) =>
    Math.max(lo, Math.min(Math.max(lo, hi), value));
  const rect = (cx, cy) => ({
    left: cx - hw,
    right: cx + hw,
    top: cy - hh,
    bottom: cy + hh,
  });
  const overlap = (a, b) =>
    Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left)) *
    Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
  const crystal = {
    left: x - crystalHalfWidth - 4,
    right: x + crystalHalfWidth + 4,
    top: y - crystalHalfHeight - 4,
    bottom: y + crystalHalfHeight + 4,
  };
  const preferred = { x: x + offsetX, y: y + offsetY };
  const preferredBox = rect(preferred.x, preferred.y);
  if (
    preferredBox.left >= bounds.left &&
    preferredBox.right <= bounds.right &&
    preferredBox.top >= bounds.top &&
    preferredBox.bottom <= bounds.bottom &&
    !overlap(preferredBox, crystal) &&
    !obstacles.some((obstacle) => overlap(preferredBox, obstacle))
  )
    return preferred;
  const positions = [
    preferred,
    { x, y: y + crystalHalfHeight + hh + gap },
    { x, y: y - crystalHalfHeight - hh - gap },
    { x: x + crystalHalfWidth + hw + gap, y },
    { x: x - crystalHalfWidth - hw - gap, y },
  ];
  // Nearby diagonal gaps matter on a shorter desktop. Considering only the
  // four cardinal sides can send a caption across the entire ring even when
  // there is free space just beside its own object. This runs only on layout.
  for (let radius = 24; radius <= 240; radius += 24) {
    for (let step = 0; step < 16; step++) {
      const angle = (step / 16) * Math.PI * 2;
      positions.push(
        {
          x: preferred.x + Math.cos(angle) * radius,
          y: preferred.y + Math.sin(angle) * radius,
        },
        {
          x: x + Math.cos(angle) * radius,
          y: y + Math.sin(angle) * radius,
        },
      );
    }
  }
  for (const obstacle of obstacles) {
    positions.push(
      { x: preferred.x, y: obstacle.top - hh - gap },
      { x: preferred.x, y: obstacle.bottom + hh + gap },
      { x: obstacle.left - hw - gap, y: preferred.y },
      { x: obstacle.right + hw + gap, y: preferred.y },
    );
  }
  const candidates = positions.map((p) => ({
    x: clamp(p.x, bounds.left + hw, bounds.right - hw),
    y: clamp(p.y, bounds.top + hh, bounds.bottom - hh),
  }));
  let best = candidates[0],
    bestScore = Infinity;
  for (const candidate of candidates) {
    const box = rect(candidate.x, candidate.y);
    // Obscuring text or controls matters more than distance from the preferred
    // position. The preferred position remains exact when it already fits.
    const covered = obstacles.reduce(
      (sum, obstacle) => sum + overlap(box, obstacle),
      0,
    );
    const score =
      (covered * 10 + overlap(box, crystal)) * 10000 +
      Math.hypot(candidate.x - preferred.x, candidate.y - preferred.y);
    if (score < bestScore) {
      best = candidate;
      bestScore = score;
    }
  }
  return best;
}
