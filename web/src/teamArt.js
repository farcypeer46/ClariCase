// Team objects are rendered in Blender (art/blender/space_objects.py); the
// interface uses one centred frame of each as the team's icon.
const BASE = import.meta.env.BASE_URL || "/";

export const teamIcon = (teamId) =>
  teamId ? `${BASE}objects/${teamId}.icon.webp` : "";

// Short names for compact places (the overview's team row). Same wording as
// the home experience's labels in main.jsx, keyed by team id.
const SHORT_NAMES = {
  T01: "Credit reporting",
  T02: "Debt collection",
  T03: "Credit cards",
  T04: "Bank accounts",
  T05: "Money transfers",
  T06: "Mortgages",
  T07: "Student loans",
  T08: "Vehicle finance",
  T09: "Personal loans",
  T10: "Prepaid cards",
  T11: "Debt management",
};

export const teamShortName = (teamId, fallback = "") =>
  SHORT_NAMES[teamId] || fallback;
