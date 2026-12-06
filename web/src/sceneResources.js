const MIB = 1024 * 1024;

// Budget only the close-up cache. Small atlas sheets and render targets are
// separate. This includes decoded RGBA pixels and an estimated mipmapped GPU
// copy, even while a sheet is still loading, to avoid a burst of large decodes.
export const CLOSE_UP_CACHE_BYTES = 288 * MIB;

export function sheetBytes(width, height) {
  return Math.ceil(width * height * 4 * (1 + 4 / 3));
}

export function sheetEvictions(
  entries,
  { now, pinned = new Set(), budget = CLOSE_UP_CACHE_BYTES, maxIdle = 20 },
) {
  const large = entries.filter((entry) => entry.size !== "sm");
  let bytes = large.reduce((sum, entry) => sum + entry.bytes, 0);
  const retired = [];
  const candidates = large
    .filter((entry) => !pinned.has(entry))
    .sort((a, b) => a.lastUsed - b.lastUsed);
  for (const entry of candidates) {
    if (now - entry.lastUsed < maxIdle && bytes <= budget) continue;
    retired.push(entry);
    bytes -= entry.bytes;
  }
  // Visible and fading sheets are never evicted, even if temporarily over
  // budget. The next retirement pass releases them after the transition.
  return retired;
}

export function sceneViewport({
  width,
  height,
  devicePixelRatio,
  lowCapability = false,
  mobileQualityReduced = false,
}) {
  const mobile = width < 700;
  return {
    width: Math.max(1, Math.round(width)),
    height: Math.max(1, Math.round(height)),
    pixelRatio:
      mobile && mobileQualityReduced
        ? 1
        : Math.min(Math.max(devicePixelRatio || 1, 1), 2),
    particles: lowCapability
      ? 3000
      : mobile
        ? mobileQualityReduced
          ? 3000
          : 6000
        : 24000,
    bloom: !mobile && !lowCapability,
  };
}
