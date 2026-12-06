export const JOURNEY_SECONDS = 1.15;
export const smoothJourney = (value) => {
  const t = Math.max(0, Math.min(1, value));
  return t * t * t * (t * (t * 6 - 15) + 10);
};

// Bounded encodings keep large teams from consuming their neighbours' space.
export function atlasActivity(count, pending, maximum) {
  const volume =
    maximum > 0
      ? Math.min(1, Math.log1p(Math.max(0, count)) / Math.log1p(maximum))
      : 0;
  return {
    scale: maximum > 0 ? Math.min(1.13, 0.9 + 0.23 * volume) : 1,
    glow: 0.1 + 0.22 * volume,
    sparks: pending > 0 ? Math.min(24, Math.ceil(Math.sqrt(pending) * 2)) : 0,
  };
}

export function validateAtlasActivity(value) {
  return (
    value &&
    Array.isArray(value.teams) &&
    typeof value.scope === "string" &&
    typeof value.updated_at === "string" &&
    value.teams.every(
      (t) =>
        typeof t.id === "string" &&
        Number.isInteger(t.count) &&
        t.count >= 0 &&
        Number.isInteger(t.pending) &&
        t.pending >= 0 &&
        t.pending <= t.count,
    )
  );
}
