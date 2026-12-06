import { api } from "./api.js";

const isCount = (value) => Number.isFinite(value) && value >= 0;
// The same shape the Activity page accepts, plus the overview's own fields.
function validateOverview(value) {
  return (
    value &&
    isCount(value.total) &&
    (value.pending == null || isCount(value.pending)) &&
    (value.reviewed == null || isCount(value.reviewed)) &&
    (value.automatic == null || isCount(value.automatic)) &&
    (value.average_confidence == null ||
      (Number.isFinite(value.average_confidence) &&
        value.average_confidence >= 0 &&
        value.average_confidence <= 1)) &&
    Array.isArray(value.team_counts) &&
    value.team_counts.every(
      (entry) =>
        entry &&
        typeof entry.id === "string" &&
        isCount(entry.count) &&
        (entry.name == null || typeof entry.name === "string"),
    )
  );
}

export function createOverviewResource(fetcher, now = Date.now) {
  let cached = null,
    pending = null;
  const read = (version) => (cached?.version === version ? cached : null);
  return {
    read,
    load(version, force = false) {
      if (pending?.version === version) return pending.promise;
      const current = read(version);
      if (!force && current && now() - current.savedAt < 30000)
        return Promise.resolve(current.data);
      const request = { version };
      pending = request;
      request.promise = Promise.resolve()
        .then(fetcher)
        .then((data) => {
          if (pending === request) cached = { version, data, savedAt: now() };
          return data;
        })
        .finally(() => {
          if (pending === request) pending = null;
        });
      return request.promise;
    },
  };
}
export const overviewResource = createOverviewResource(() =>
  api("/analytics", undefined, { validate: validateOverview }),
);
export const preloadOverview = (version) =>
  overviewResource.load(version).catch(() => {});
